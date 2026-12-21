"""One prediction format for every method, so all evaluation code is shared.

results/predictions/<method>__<pool>.csv, one row per test or unseen image:
    image_id, source, label (true), split (test|unseen), pred, confidence,
    top        JSON list, best first (up to 5 labels)
    scores     JSON {label: score} over all classes (trained models; lets the
               evaluation re-score them on the LLM's smaller candidate sets)
    candidates JSON list of labels the method could choose from (LLM episodes)
    extra      JSON with anything else (reasons, memorization flags, ...)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pstyle.config import path

COLUMNS = ["image_id", "source", "label", "split", "pred", "confidence",
           "top", "scores", "candidates", "extra"]


def pred_file(cfg: dict, method: str, pool: str) -> Path:
    return path(cfg, "predictions") / f"{method}__{pool}.csv"


def from_scores(table: pd.DataFrame, classes: list[str], S: np.ndarray,
                confidence: np.ndarray | None = None) -> pd.DataFrame:
    """Build prediction rows from a score matrix (rows = images, cols = classes)."""
    order = np.argsort(-S, axis=1)
    cls = np.array(classes)
    return pd.DataFrame({
        "image_id": table.image_id.values,
        "source": table.source.values,
        "label": table.label.values,
        "split": table.split.values,
        "pred": cls[order[:, 0]],
        "confidence": confidence if confidence is not None else S.max(axis=1),
        "top": [json.dumps(cls[o[:5]].tolist()) for o in order],
        "scores": [json.dumps({c: round(float(v), 6) for c, v in zip(classes, row)}) for row in S],
        "candidates": "",
        "extra": "",
    })


def save(cfg: dict, method: str, pool: str, df: pd.DataFrame) -> Path:
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    f = pred_file(cfg, method, pool)
    f.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(f, index=False)
    n_test = (df.split == "test").sum()
    acc = (df.pred[df.split == "test"] == df.label[df.split == "test"]).mean() if n_test else float("nan")
    print(f"Saved {f.name}: {n_test} test images, top-1 = {acc:.3f}")
    return f


def load(f: str | Path) -> pd.DataFrame:
    return pd.read_csv(f, dtype={"image_id": str}, keep_default_na=False)
