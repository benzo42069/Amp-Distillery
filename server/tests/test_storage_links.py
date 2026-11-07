"""Signed Supabase links must be valid URLs even when a run's name has spaces."""
import http.client

import httpx

from server.storage import SupabaseStorage, _encoded

PATH = "u/run/5150 x Amp 3.nam"


def test_encoded_keeps_query_and_existing_escapes():
    assert _encoded("/object/upload/sign/outputs/a b/c d.nam?token=t") == \
        "/object/upload/sign/outputs/a%20b/c%20d.nam?token=t"
    assert _encoded("/object/sign/outputs/a%20b.nam?token=t") == "/object/sign/outputs/a%20b.nam?token=t"


def test_signed_links_with_spaces_are_usable():
    def handler(req: httpx.Request) -> httpx.Response:
        raw = req.url.raw_path.decode().split("?")[0]
        tail = raw.split("/sign/", 1)[1].replace("%20", " ")  # Supabase echoes the path unencoded
        key = "url" if "/upload/sign/" in raw else "signedURL"
        prefix = "/object/upload/sign/" if key == "url" else "/object/sign/"
        return httpx.Response(200, json={key: f"{prefix}{tail}?token=abc"})

    s = SupabaseStorage("https://p.supabase.co", "k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    for url in (s.upload_url("outputs", PATH), s.download_url("outputs", PATH, 60, filename="5150 x Amp 3.nam")):
        assert " " not in url.split("?")[0] and "5150%20x%20Amp%203.nam" in url, url
        # The check behind the worker's InvalidURL("URL can't contain control characters").
        assert not http.client._contains_disallowed_url_pchar_re.search(url), url


def _storage(handler):
    return SupabaseStorage("https://p.supabase.co", "k", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_size_of_a_json_file_sent_without_a_length():
    # Production: HEAD on a .nam / report.json came back 200 with no Content-Length, size() said 0,
    # and every finished run was failed as "The finished model didn't arrive".
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, req.headers.get("accept-encoding")))
        if req.method == "HEAD":
            return httpx.Response(200, headers={"content-type": "application/json"})
        assert req.url.path.startswith("/storage/v1/object/info/outputs/")
        return httpx.Response(200, json={"name": PATH, "size": 297582})

    assert _storage(handler).size("outputs", PATH) == 297582
    assert seen[0] == ("HEAD", "/storage/v1/object/outputs/u/run/5150 x Amp 3.nam", "identity")


def test_size_present_even_when_no_size_is_reported():
    def handler(req):
        return httpx.Response(200) if req.method == "HEAD" else httpx.Response(200, json={"metadata": {}})
    assert _storage(handler).size("outputs", PATH) == 0  # exists: callers test `is not None`


def test_size_uses_the_length_when_given_and_none_when_missing():
    assert _storage(lambda req: httpx.Response(200, headers={"content-length": "2880044"})).size("outputs", PATH) == 2880044
    assert _storage(lambda req: httpx.Response(400)).size("outputs", PATH) is None
    assert _storage(lambda req: httpx.Response(404)).size("outputs", PATH) is None
