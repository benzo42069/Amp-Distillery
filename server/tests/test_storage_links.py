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
