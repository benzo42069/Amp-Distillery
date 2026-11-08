"""Tone bands in a real browser: the dashboard page served by dashboard.py, driven by Playwright
(bands_browser.js), with the library and /api/train stubbed. Skipped where Node or Playwright
isn't installed."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from distill import dashboard as D

NODE = shutil.which("node")


def _has_playwright() -> bool:
    if not NODE:
        return False
    return subprocess.run([NODE, "-e", "require('playwright')"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _has_playwright(), reason="needs Node and Playwright")
def test_tone_bands_in_the_browser():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), D.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/"
        js = Path(__file__).with_name("bands_browser.js")
        r = subprocess.run([NODE, str(js), url], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout.strip().splitlines()[-1])
    finally:
        httpd.shutdown()

    assert out["hiddenWithOne"]
    assert out["mainPctsOn"] == ["bands", "bands"]
    assert out["zeroLowMsg"] == "Turn up at least one model in the Low band."
    assert out["bandPcts"] == ["100%", "30%", "50%", "0%", "70%", "50%"]
    assert out["mainPctsOff"] == ["50%", "50%"]  # not left saying "bands"
    assert out["slidersOff"] == [False, False]
    assert out["staysClosed"]
    # The second amp was removed and picked again, so it starts over from its plain weight.
    assert [t.get("band_weights") for t in out["sent"]] == [[100, 30, 50], [50, 50, 50]]
    assert out["errors"] == []
