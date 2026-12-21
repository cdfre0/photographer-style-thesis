"""Shared HTTP helpers for polite, resumable downloads."""
from __future__ import annotations

import time
from pathlib import Path

import requests

USER_AGENT = "pstyle-thesis-research/0.1 (academic research; python-requests)"
MAX_TRANSFER_S = 90


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def get_json(s: requests.Session, url: str, params: dict, delay: float, retries: int = 5) -> dict:
    for attempt in range(retries):
        r = s.get(url, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("Retry-After", delay * 2 ** (attempt + 1)))
            time.sleep(wait)
            continue
        r.raise_for_status()
        if "json" not in r.headers.get("content-type", ""):
            raise RuntimeError(
                f"{url} returned a web page instead of JSON (probably a bot check). "
                "Wait a few minutes, raise request_delay_s, or run from a different network."
            )
        return r.json()
    raise RuntimeError(f"Giving up on {url} after {retries} attempts")


def download_file(s: requests.Session, url: str, dest: Path, retries: int = 4) -> bool:
    """Download to `dest` unless it already exists. Returns True if the file is there afterwards."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            # Short connect/read timeouts plus a cap on the whole transfer: a stalled
            # connection that trickles bytes would otherwise block a run for many minutes.
            with s.get(url, timeout=(10, 30), stream=True) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** (attempt + 2))
                    continue
                if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
                    return False
                start, chunks = time.monotonic(), []
                for chunk in r.iter_content(64 * 1024):
                    chunks.append(chunk)
                    if time.monotonic() - start > MAX_TRANSFER_S:
                        raise requests.Timeout(f"transfer took over {MAX_TRANSFER_S} s")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(b"".join(chunks))
            tmp.replace(dest)
            return True
        except requests.RequestException:
            time.sleep(2 ** (attempt + 2))
    return False
