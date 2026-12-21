"""Unsplash Lite selection and download, on a small synthetic photos table (no network)."""
import pandas as pd
import pytest

from pstyle.config import load_config, path, resolve
from pstyle.data import unsplash


def photos_table():
    """a: 12 photos, b: 8, c: 5, d: 2, plus 3 rows without a username."""
    rows = []
    for user, n in [("a", 12), ("b", 8), ("c", 5), ("d", 2), ("", 3)]:
        for k in range(n):
            rows.append({"photo_id": f"{user or 'x'}{k:02d}",
                         "photo_url": f"https://unsplash.com/photos/{user}{k}",
                         "photo_image_url": f"https://images.unsplash.com/photo-{user}{k}",
                         "photo_submitted_at": f"2020-01-{k % 3 + 1:02d} 10:00:00",
                         "photographer_username": user,
                         "photo_description": f"photo {k}"})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["seed"] = 3
    c["unsplash"] = {"dataset_dir": "data/raw/unsplash-lite", "min_photos": 5,
                     "max_photographers": 2, "max_per_photographer": 6, "image_width": 1024}
    d = resolve(c, c["unsplash"]["dataset_dir"])
    d.mkdir(parents=True)
    photos_table().to_csv(d / "photos.tsv000", sep="\t", index=False)
    return c


def test_select_keeps_columns_caps_and_is_deterministic(cfg):
    table = unsplash.read_photos_table(resolve(cfg, cfg["unsplash"]["dataset_dir"]))
    sel = unsplash.select(table, cfg)
    assert list(sel.columns) == list(table.columns)              # photographer_username kept
    # a, b and c have >= 5 photos; the 2 most prolific are kept, 6 photos each.
    assert sel.photographer_username.value_counts().to_dict() == {"a": 6, "b": 6}
    assert sel.photo_id.is_unique and set(sel.photo_id) <= set(table.photo_id)
    assert sel.photographer_username.is_monotonic_increasing    # ordered by photographer
    assert sel.photo_id.tolist() == unsplash.select(table, cfg).photo_id.tolist()
    assert set(sel.photo_id) != set(unsplash.select(table, {**cfg, "seed": 4}).photo_id)
    # A photographer with fewer photos than the cap gives all of them; no username -> dropped.
    small = unsplash.select(table, {**cfg, "unsplash": {**cfg["unsplash"], "min_photos": 1,
                                                       "max_photographers": 10}})
    assert small.photographer_username.value_counts().to_dict() == {"a": 6, "b": 6, "c": 5, "d": 2}


def test_download_writes_manifest(cfg, monkeypatch):
    urls = []

    def fake_download(s, url, dest, retries=4):
        urls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\xff\xd8 fake jpeg")
        return True

    monkeypatch.setattr(unsplash, "download_file", fake_download)
    monkeypatch.setattr(unsplash.time, "sleep", lambda s: None)
    unsplash.download(cfg)
    m = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert len(m) == 12 == len(urls) and set(m.photographer) == {"a", "b"}
    assert m.image_id.str.match(r"^uns_[ab]\d\d$").all()
    assert set(m.label) == {"unsplash:a", "unsplash:b"}
    assert m.group.str.match(r"^[ab]\|2020-01-0[123]$").all()
    assert all(u.endswith("?w=1024&fm=jpg&q=90") for u in urls)
    assert all(resolve(cfg, p).exists() for p in m.path)
