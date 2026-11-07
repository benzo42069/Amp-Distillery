"""File storage behind one small interface (hosting plan, section 7).

SupabaseStorage talks to Supabase Storage's REST API with the service key, for private
buckets and short-lived signed links. LocalStorage keeps files on disk and signs links itself
(HMAC), for development and tests; its links are served by routes in `routes_runs`.
"""
from __future__ import annotations

import hashlib
import hmac
import shutil
import time
from pathlib import Path
from urllib.parse import quote

import httpx

BUCKETS = ("uploads", "outputs")


def _encoded(link: str) -> str:
    """Supabase returns signed links with the object path as-is, so a run named "a b" gives a
    URL with a space that HTTP clients refuse. Encode the path (leaving any %XX already there)."""
    path, sep, query = link.partition("?")
    return quote(path, safe="/%") + sep + query


def _chunks(f, size: int = 1 << 20):
    while chunk := f.read(size):
        yield chunk


def _check(bucket: str, path: str) -> None:
    if bucket not in BUCKETS:
        raise ValueError(f"unknown bucket {bucket}")
    parts = path.split("/")
    if not path or path.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\\" in path:
        raise ValueError(f"bad storage path {path!r}")


class SupabaseStorage:
    def __init__(self, url: str, service_key: str, client: httpx.Client | None = None):
        self.base = f"{url}/storage/v1"
        self.http = client or httpx.Client(timeout=60, headers={
            "Authorization": f"Bearer {service_key}", "apikey": service_key})

    def put(self, bucket: str, path: str, data: bytes | Path, content_type: str) -> None:
        """Store bytes, or stream a file from disk (so a 50 MB upload isn't held in memory)."""
        _check(bucket, path)
        url = f"{self.base}/object/{bucket}/{quote(path)}"
        headers = {"Content-Type": content_type, "x-upsert": "true"}
        if isinstance(data, Path):
            headers["Content-Length"] = str(data.stat().st_size)
            with open(data, "rb") as f:
                r = self.http.post(url, content=_chunks(f), headers=headers)
        else:
            r = self.http.post(url, content=data, headers=headers)
        r.raise_for_status()

    def get(self, bucket: str, path: str) -> bytes:
        _check(bucket, path)
        r = self.http.get(f"{self.base}/object/{bucket}/{quote(path)}")
        r.raise_for_status()
        return r.content

    def delete(self, bucket: str, paths: list[str]) -> None:
        for p in paths:
            _check(bucket, p)
        for i in range(0, len(paths), 500):
            r = self.http.request("DELETE", f"{self.base}/object/{bucket}", json={"prefixes": paths[i:i + 500]})
            r.raise_for_status()

    def download_url(self, bucket: str, path: str, ttl: int, filename: str | None = None) -> str:
        _check(bucket, path)
        r = self.http.post(f"{self.base}/object/sign/{bucket}/{quote(path)}", json={"expiresIn": int(ttl)})
        r.raise_for_status()
        url = self.base + _encoded(r.json()["signedURL"])
        if filename:
            url += "&download=" + quote(filename)
        return url

    def upload_url(self, bucket: str, path: str) -> str:
        """A link the worker can PUT one file to (Supabase signed upload URLs last 2 hours)."""
        _check(bucket, path)
        r = self.http.post(f"{self.base}/object/upload/sign/{bucket}/{quote(path)}", headers={"x-upsert": "true"})
        r.raise_for_status()
        return self.base + _encoded(r.json()["url"])

    def size(self, bucket: str, path: str) -> int | None:
        """The stored size in bytes, or None when there is no such file."""
        _check(bucket, path)
        # Asked for compressed, Supabase sends JSON files (.nam, report.json) with no length.
        r = self.http.head(f"{self.base}/object/{bucket}/{quote(path)}", headers={"Accept-Encoding": "identity"})
        if r.status_code == 404 or r.status_code == 400:
            return None
        r.raise_for_status()
        if r.headers.get("content-length") is not None:
            return int(r.headers["content-length"])
        i = self.http.get(f"{self.base}/object/info/{bucket}/{quote(path)}")
        if i.status_code == 404 or i.status_code == 400:
            return None
        i.raise_for_status()
        info = i.json() if i.content else {}
        n = info.get("size") if isinstance(info, dict) else None
        if n is None and isinstance(info, dict):
            n = (info.get("metadata") or {}).get("size")
        return int(n) if n is not None else 0  # it exists; its size just wasn't given


class LocalStorage:
    """Files on disk, links signed with LINK_SECRET and served at /_storage/..."""

    def __init__(self, root: str | Path, secret: str, public_url: str):
        self.root = Path(root).resolve()
        self.secret = secret.encode()
        self.public_url = public_url.rstrip("/")
        for b in BUCKETS:
            (self.root / b).mkdir(parents=True, exist_ok=True)

    def _file(self, bucket: str, path: str) -> Path:
        _check(bucket, path)
        f = (self.root / bucket / path).resolve()
        if not str(f).startswith(str(self.root / bucket) + "/"):
            raise ValueError("bad storage path")
        return f

    def put(self, bucket: str, path: str, data: bytes | Path, content_type: str = "") -> None:
        f = self._file(bucket, path)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".part")
        if isinstance(data, Path):
            shutil.copyfile(data, tmp)
        else:
            tmp.write_bytes(data)
        tmp.replace(f)

    def get(self, bucket: str, path: str) -> bytes:
        return self._file(bucket, path).read_bytes()

    def delete(self, bucket: str, paths: list[str]) -> None:
        for p in paths:
            f = self._file(bucket, p)
            if f.is_dir():
                shutil.rmtree(f, ignore_errors=True)
            else:
                f.unlink(missing_ok=True)

    def size(self, bucket: str, path: str) -> int | None:
        f = self._file(bucket, path)
        return f.stat().st_size if f.is_file() else None

    def sign(self, verb: str, bucket: str, path: str, exp: int) -> str:
        msg = f"{verb}|{bucket}|{path}|{exp}".encode()
        return hmac.new(self.secret, msg, hashlib.sha256).hexdigest()

    def verify(self, verb: str, bucket: str, path: str, exp: int, sig: str) -> Path:
        _check(bucket, path)
        if exp < time.time() or not hmac.compare_digest(self.sign(verb, bucket, path, exp), sig or ""):
            raise PermissionError("link expired or invalid")
        return self._file(bucket, path)

    def _url(self, verb: str, bucket: str, path: str, ttl: int) -> str:
        exp = int(time.time()) + int(ttl)
        return (f"{self.public_url}/_storage/{bucket}/{quote(path)}?exp={exp}"
                f"&sig={self.sign(verb, bucket, path, exp)}")

    def download_url(self, bucket: str, path: str, ttl: int, filename: str | None = None) -> str:
        url = self._url("GET", bucket, path, ttl)
        return url + ("&download=" + quote(filename) if filename else "")

    def upload_url(self, bucket: str, path: str) -> str:
        return self._url("PUT", bucket, path, 7200)


def from_settings(s):
    if s.storage == "local":
        return LocalStorage(s.local_storage_dir, s.link_secret, s.public_url)
    if not (s.supabase_url and s.supabase_service_key):
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY are needed for storage")
    return SupabaseStorage(s.supabase_url, s.supabase_service_key)
