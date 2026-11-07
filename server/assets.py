"""Cache-busting for the site's scripts and styles.

Cloudflare and browsers keep .js/.css for hours, so a deploy could leave people running old
scripts against a new API. Instead every page links its assets as `/x.js?v=<version>`, where
the version is a hash of all the site's scripts and styles taken when the server starts: a
deploy that changes any of them changes every URL, and an unchanged deploy keeps them.
Versioned files can then be cached for a year; pages themselves are always revalidated.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import parse_qs

from fastapi.responses import HTMLResponse
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles

# A root-relative .js/.css URL inside quotes or url(...), not already carrying a query.
ASSET_RE = re.compile(r"""(["'(])(/[\w./-]+\.(?:js|css))(?=["')])""")
PAGE_HEADERS = {"Cache-Control": "no-cache"}
VERSIONED_HEADERS = {"Cache-Control": "public, max-age=31536000, immutable"}


def version(*dirs: Path) -> str:
    """A short hash of every .js and .css file under the given folders, and of this module: a
    change to how scripts are stamped changes what they serve, so it must change their URLs too
    (Cloudflare keeps a versioned file at its edge for as long as that version exists)."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.suffix in (".js", ".css") and p.is_file():
                h.update(str(p.relative_to(d)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:12]


def stamp(html: str, v: str) -> str:
    """Add ?v=<v> to each root-relative script and stylesheet URL in a page."""
    return ASSET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}?v={v}", html)


class VersionedFiles(StaticFiles):
    """StaticFiles that stamps the HTML pages it serves and lets versioned assets be cached
    for a year. Pages are read and stamped once, then kept in memory."""

    def __init__(self, *args, asset_version: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.v = asset_version
        self.pages: dict[str, str] = {}
        self.scripts: dict[str, str] = {}

    async def get_response(self, path: str, scope):
        r = await super().get_response(path, scope)
        if isinstance(r, FileResponse) and r.status_code == 200:
            if r.media_type == "text/html":
                key = str(r.path)
                if key not in self.pages:
                    self.pages[key] = stamp(Path(key).read_text(), self.v)
                return HTMLResponse(self.pages[key], headers=PAGE_HEADERS)
            v = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("v", [None])[0]
            # Only the current version is immutable; a stale or made-up ?v= must not stick for a year,
            # and an unversioned URL must not pick up Cloudflare's default of four hours either.
            headers = VERSIONED_HEADERS if v is not None and v == self.v else PAGE_HEADERS
            if v is not None and str(r.path).endswith(".js"):
                # A module's own imports ("/auth.js") get the same stamp, so a new index.js never
                # runs against an old auth.js a browser kept from before the deploy.
                key = str(r.path)
                if key not in self.scripts:
                    self.scripts[key] = stamp(Path(key).read_text(), self.v)
                return Response(self.scripts[key], media_type=r.media_type, headers=headers)
            r.headers.update(headers)
        return r
