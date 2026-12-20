"""The local dashboard serves preview WAVs with byte ranges, so the browser can seek a preview it
hasn't loaded (the seek bar, and switching rows mid-play in the Listen section)."""
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError

import pytest

from distill import dashboard as D


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "RUNS", tmp_path)
    (tmp_path / "r1").mkdir()
    body = bytes(range(256)) * 4
    (tmp_path / "r1" / "preview-c1-s1.wav").write_bytes(body)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), D.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def get(rng=None, path="/files/r1/preview-c1-s1.wav"):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
        if rng:
            req.add_header("Range", rng)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.headers, r.read()
        except HTTPError as e:
            return e.code, e.headers, e.read()
    yield body, get
    httpd.shutdown()


def test_whole_file_says_it_takes_ranges(served):
    body, get = served
    code, h, data = get()
    assert code == 200 and data == body and h["Accept-Ranges"] == "bytes"


def test_range_returns_just_those_bytes(served):
    body, get = served
    code, h, data = get("bytes=100-199")
    assert code == 206 and data == body[100:200] and h["Content-Range"] == f"bytes 100-199/{len(body)}"
    code, h, data = get("bytes=1000-")  # open-ended: to the end
    assert code == 206 and data == body[1000:]
    code, h, data = get("bytes=900-99999")  # past the end: clipped
    assert code == 206 and data == body[900:]


def test_odd_ranges(served):
    body, get = served
    assert get("bytes=5000-")[0] == 416
    assert get("bytes=-100")[2] == body  # suffix ranges aren't handled: the whole file is fine
    assert get("bytes=0-1,5-6")[2] == body


def test_local_entry_points_open_mixer_directly(served):
    _, get = served
    for path in ("/", "/index.html", "/app", "/app.html"):
        code, _, html = get(path=path)
        assert code == 200 and b'id="mixer"' in html
        assert b"hosted-boot" not in html and b"Sign in" not in html
