"""Unsplash Lite dataset (https://github.com/unsplash/datasets).

Download and unzip the Lite dataset into `unsplash.dataset_dir`. The photos table
(photos.tsv000 or photos.csv000, tab-separated) has one row per photo with the
photographer's username. Terms: research use is allowed, redistributing the images is not,
so publish image ids only.
"""
from __future__ import annotations

import time

import pandas as pd
from tqdm import tqdm

from pstyle.config import path, relative, resolve
from pstyle.data.download import download_file, session
from pstyle.data.manifest import make_label, update_manifest


def read_photos_table(dataset_dir) -> pd.DataFrame:
    files = sorted(dataset_dir.glob("photos.*"))
    if not files:
        raise FileNotFoundError(
            f"No photos.* table in {dataset_dir}. Download Unsplash Lite and unzip it there."
        )
    frames = [pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False, quoting=3) for f in files]
    df = pd.concat(frames, ignore_index=True)
    needed = {"photo_id", "photo_image_url", "photographer_username"}
    if missing := needed - set(df.columns):
        raise ValueError(f"Unsplash table lacks columns {missing}; found {list(df.columns)[:20]}")
    return df


def select(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The photos to download: up to max_per_photographer random photos from each of the
    max_photographers most prolific photographers with >= min_photos photos.

    Deterministic for a given cfg["seed"]. All columns are kept; rows are ordered by
    photographer. (groupby().apply() would drop the grouping column under pandas >= 3,
    so the sample is a seeded shuffle followed by groupby().head().)
    """
    u = cfg["unsplash"]
    df = df[df.photographer_username.str.strip() != ""]          # no username -> no label
    counts = df.photographer_username.value_counts()
    keep = counts[counts >= u["min_photos"]].head(u["max_photographers"]).index
    print(f"{(counts >= u['min_photos']).sum()} photographers have >= {u['min_photos']} photos; "
          f"keeping {len(keep)}.")
    df = df[df.photographer_username.isin(keep)]
    picked = (df.sample(frac=1, random_state=cfg["seed"])
                .groupby("photographer_username", sort=False)
                .head(u["max_per_photographer"]))
    return picked.sort_values("photographer_username", kind="stable")


def download(cfg: dict) -> None:
    u = cfg["unsplash"]
    df = select(read_photos_table(resolve(cfg, u["dataset_dir"])), cfg)
    out = path(cfg, "raw_images") / "unsplash"
    s = session()
    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="download unsplash", unit="img"):
        dest = out / r.photographer_username / f"{r.photo_id}.jpg"
        existed = dest.exists()
        url = f"{r.photo_image_url}?w={u['image_width']}&fm=jpg&q=90"
        if not download_file(s, url, dest):
            continue
        if not existed:
            time.sleep(0.2)
        submitted = r.get("photo_submitted_at", "")
        rows.append({
            "image_id": f"uns_{r.photo_id}",
            "source": "unsplash",
            "photographer": r.photographer_username,
            "label": make_label("unsplash", r.photographer_username),
            # Photos uploaded the same day usually come from the same shoot.
            "group": f"{r.photographer_username}|{submitted[:10]}",
            "path": relative(cfg, dest),
            "url": r.get("photo_url", ""),
            "title": r.get("photo_description", ""),
            "date": submitted,
        })
    update_manifest(cfg, "unsplash", rows)
    print(f"Unsplash: {len(rows)} images in manifest.")
