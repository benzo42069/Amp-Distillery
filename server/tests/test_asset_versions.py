"""Pages link scripts and styles with ?v=<hash of the site's assets> (server/assets.py)."""
import re

from server.assets import stamp, version

PAGES = ["/", "/account.html", "/credits.html", "/privacy.html", "/terms.html", "/refunds.html", "/app", "/monitor"]


def _asset_urls(html):
    return re.findall(r"""["'(](/[\w./-]+\.(?:js|css)(?:\?[^"')]*)?)["')]""", html)


def test_every_page_links_versioned_assets_that_load(client, services):
    v = services.asset_version
    assert re.fullmatch(r"[0-9a-f]{12}", v)
    for page in PAGES:
        r = client.get(page)
        assert r.status_code == 200, page
        assert r.headers["cache-control"] == "no-cache", page
        urls = _asset_urls(r.text)
        assert urls, page
        for u in urls:
            assert u.endswith(f"?v={v}"), (page, u)
            a = client.get(u)
            assert a.status_code == 200, (page, u)
            assert "immutable" in a.headers["cache-control"], u


def test_hosted_boot_imports_auth_with_its_own_version(client):
    js = client.get("/hosted-boot.js").text
    assert "import(`/auth.js${version}`)" in js


def test_unversioned_assets_still_load_without_the_long_cache(client):
    r = client.get("/site.css")
    assert r.status_code == 200 and "immutable" not in r.headers.get("cache-control", "")


def test_version_follows_file_contents(tmp_path):
    (tmp_path / "a.js").write_text("one")
    (tmp_path / "page.html").write_text("ignored")
    v1 = version(tmp_path)
    (tmp_path / "page.html").write_text("html changes don't matter")
    assert version(tmp_path) == v1
    (tmp_path / "a.js").write_text("two")
    assert version(tmp_path) != v1


def test_stamp_leaves_other_urls_alone():
    html = ('<link href="/site.css"><script src="/static/app.js"></script>'
            '<img src="/static/assets/x.svg"><a href="https://cdn.example/x.js">'
            '<script type="module">import { a } from "/auth.js";</script>'
            '<script src="./vendor/three.js"></script><b style="background:url(/static/a.css)">')
    out = stamp(html, "abc")
    assert '"/site.css?v=abc"' in out and '"/static/app.js?v=abc"' in out and '"/auth.js?v=abc"' in out
    assert "url(/static/a.css?v=abc)" in out
    assert '"/static/assets/x.svg"' in out and '"https://cdn.example/x.js"' in out and '"./vendor/three.js"' in out
