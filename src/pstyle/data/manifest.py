"""The manifest: one row per image, across all sources.

Columns
    image_id      unique id, prefixed by source ("loc_...", "uns_...", "own_...", "com_...")
    source        loc | unsplash | own | commons
    photographer  name as the source writes it
    label         "<source>:<photographer>", the class label used everywhere
    group         shoot / assignment / upload session; splits never cut a group
    path          original image, relative to the project root
    url           where it came from (empty for own photos)
    title, date   metadata, kept for the thesis tables
    license       licence short name, e.g. "CC BY-SA 4.0" (empty where unknown). Added later:
                  older manifests without it are read with an empty column.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from pstyle.config import path, resolve

COLUMNS = ["image_id", "source", "photographer", "label", "group", "path", "url", "title", "date",
           "license"]


def with_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing manifest column as empty strings (older manifests, partial rows)."""
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df


def make_label(source: str, photographer: str) -> str:
    return f"{source}:{photographer}"


def read_manifest(cfg: dict) -> pd.DataFrame:
    p = path(cfg, "manifest")
    if not p.exists():
        raise FileNotFoundError(f"No manifest at {p}. Run a download/import command first.")
    return with_columns(pd.read_csv(p, dtype=str, keep_default_na=False))


def update_manifest(cfg: dict, source: str, rows: list[dict]) -> pd.DataFrame:
    """Replace all rows of `source` with `rows`, keeping other sources."""
    new = with_columns(pd.DataFrame(rows))[COLUMNS]
    p = path(cfg, "manifest")
    if p.exists():
        old = with_columns(pd.read_csv(p, dtype=str, keep_default_na=False))
        new = pd.concat([old[old.source != source], new], ignore_index=True)
    if new.image_id.duplicated().any():
        dups = new.image_id[new.image_id.duplicated()].head().tolist()
        raise ValueError(f"Duplicate image ids in manifest, e.g. {dups}")
    p.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replace: two downloaders may update the manifest at the same time, and a reader
    # must never see a half-written file.
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    new.to_csv(tmp, index=False)
    for attempt in range(20):
        try:
            os.replace(tmp, p)
            break
        except PermissionError:      # Windows: the target is open in another process
            time.sleep(0.25 * (attempt + 1))
    else:
        raise PermissionError(f"Could not replace {p}")
    return new


def proc_path(cfg: dict, image_id: str) -> Path:
    """Where the preprocessed copy of an image lives."""
    return path(cfg, "proc_images") / f"{image_id}.jpg"


def raw_path(cfg: dict, row) -> Path:
    return resolve(cfg, row["path"])


def read_splits(cfg: dict) -> pd.DataFrame:
    p = path(cfg, "splits")
    if not p.exists():
        raise FileNotFoundError(f"No splits at {p}. Run `pstyle split` first.")
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def pool_table(cfg: dict, pool: str) -> pd.DataFrame:
    """Manifest joined with splits, restricted to the sources of one pool."""
    if pool not in cfg["pools"]:
        raise KeyError(f"Unknown pool '{pool}'. Defined pools: {list(cfg['pools'])}")
    m = read_manifest(cfg)
    s = read_splits(cfg)
    t = m.merge(s, on="image_id", how="inner")
    return t[t.source.isin(cfg["pools"][pool])].reset_index(drop=True)
