"""Every request the GPU worker makes names itself: Cloudflare blocks Python's default agent
(error 1010), which made every hosted run fail at /worker/start."""
import io

import pytest

from distill import worker as W


@pytest.fixture
def sent(monkeypatch):
    reqs = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        assert not isinstance(req, str), "a bare URL would go out with Python's default agent"
        reqs.append(req)
        return Resp(b"{}")

    monkeypatch.setattr(W.urllib.request, "urlopen", urlopen)
    return reqs


def test_api_download_and_upload_send_the_worker_agent(sent, tmp_path):
    W.Api("https://example.test", "run", "tok").post("/worker/start", {})
    W.download("https://example.test/f", tmp_path / "f", 10)
    (tmp_path / "out.nam").write_text("{}")
    W.upload("https://example.test/put", tmp_path / "out.nam")
    assert len(sent) == 3
    for r in sent:
        ua = r.get_header("User-agent")
        assert ua == W.USER_AGENT and not ua.startswith("Python-urllib")
