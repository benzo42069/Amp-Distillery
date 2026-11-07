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


def test_versioned_modules_import_auth_at_the_same_version(client, services):
    # A browser that kept an old /auth.js must not run it under a new index.js (missing exports
    # break the whole sign-in page), so each module's imports carry the page's version too.
    v = services.asset_version
    for name in ("index.js", "credits.js", "account.js", "reset.js"):
        r = client.get(f"/{name}?v={v}")
        assert r.status_code == 200 and "immutable" in r.headers["cache-control"], name
        assert r.headers["content-type"].startswith(("text/javascript", "application/javascript")), name
        assert f'from "/auth.js?v={v}"' in r.text, name
        assert 'from "/auth.js"' not in r.text, name
    auth = client.get(f"/auth.js?v={v}").text
    assert f"supabase-2.45.4.min.js?v={v}" in auth
    assert client.get(f"/static/vendor/supabase-2.45.4.min.js?v={v}").status_code == 200


def test_unversioned_and_stale_assets_are_revalidated(client):
    for u in ("/auth.js", "/site.css", "/index.js?v=000000000000"):
        r = client.get(u)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", u
    assert 'from "/auth.js?v=' in client.get("/index.js?v=000000000000").text


def test_version_covers_the_stamping_code(tmp_path, monkeypatch):
    # Served scripts depend on assets.py (it rewrites their imports), so changing it must move every URL.
    import server.assets as A
    (tmp_path / "a.js").write_text("one")
    v1 = version(tmp_path)
    fake = tmp_path / "assets_copy.py"
    fake.write_bytes(open(A.__file__, "rb").read() + b"\n# changed\n")
    monkeypatch.setattr(A, "__file__", str(fake))
    assert A.version(tmp_path) != v1
