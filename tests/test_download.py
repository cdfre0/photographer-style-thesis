"""download_file gives up on a stalled transfer instead of blocking the run."""
from pstyle.data import download


class SlowResp:
    status_code = 200
    headers = {"content-type": "image/jpeg"}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size=1):
        while True:            # never finishes on its own
            yield b"x"


class SlowSession:
    def __init__(self):
        self.calls = 0

    def get(self, url, timeout=None, stream=False):
        assert stream and timeout == (10, 30)
        self.calls += 1
        return SlowResp()


def test_stalled_transfer_is_abandoned(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "MAX_TRANSFER_S", 0.01)
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    s = SlowSession()
    dest = tmp_path / "a.jpg"
    assert download.download_file(s, "https://example.org/a.jpg", dest, retries=2) is False
    assert s.calls == 2 and not dest.exists()
