"""Metrics for one prediction file: accuracy with bootstrap CIs, macro-F1, top-k,
open-set AUROC, calibration (ECE), and breakdowns by source and memorization."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def correct(df: pd.DataFrame) -> np.ndarray:
    return (df.pred.values == df.label.values).astype(float)


def topk(df: pd.DataFrame, k: int) -> float:
    hits = [lab in json.loads(top)[:k] if top else False for lab, top in zip(df.label, df.top)]
    return float(np.mean(hits)) if len(hits) else float("nan")


def bootstrap_ci(x: np.ndarray, n: int = 10000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of the mean of x (resampling images)."""
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def macro_f1(df: pd.DataFrame) -> float:
    labels = sorted(df.label.unique())
    return float(f1_score(df.label, df.pred, labels=labels, average="macro", zero_division=0))


def ece(conf: np.ndarray, hit: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: gap between confidence and accuracy, averaged over bins."""
    ok = ~np.isnan(conf)
    conf, hit = conf[ok], hit[ok]
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(hit[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def open_set_auroc(df: pd.DataFrame) -> float:
    """How well confidence separates seen photographers (test) from unseen ones."""
    sub = df[df.split.isin(["test", "unseen"])]
    if sub.split.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(sub.split == "test", sub.confidence.astype(float)))


def restrict_to_candidates(trained: pd.DataFrame, cand: dict[str, list[str]]) -> pd.DataFrame:
    """Re-score a trained model on the LLM's candidate set for each image (fair comparison)."""
    t = trained[trained.image_id.isin(cand)].copy()
    preds, confs = [], []
    for iid, scores in zip(t.image_id, t.scores):
        s = json.loads(scores)
        best = max(cand[iid], key=lambda c: s.get(c, -np.inf))
        preds.append(best)
        confs.append(s.get(best, np.nan))
    t["pred"], t["confidence"] = preds, confs
    t["top"] = [json.dumps([p]) for p in preds]
    return t


def summarize(df: pd.DataFrame, n_boot: int = 10000, bins: int = 15) -> dict:
    te = df[df.split == "test"]
    hit = correct(te)
    lo, hi = bootstrap_ci(hit, n_boot)
    conf = pd.to_numeric(te.confidence, errors="coerce").values.astype(float)
    n_classes = te.label.nunique()
    cands = te.candidates[te.candidates != ""]
    chance = (float(np.mean([1 / len(json.loads(c)) for c in cands])) if len(cands)
              else (1 / n_classes if n_classes else float("nan")))
    return {
        "n": len(te),
        "classes": n_classes,
        "chance": chance,
        "top1": float(hit.mean()) if len(te) else float("nan"),
        "top1_lo": lo, "top1_hi": hi,
        "top3": topk(te, 3),
        "macro_f1": macro_f1(te) if len(te) else float("nan"),
        # ECE only for probability-like confidences (not the metric model's cosine scores).
        "ece": (ece(conf, hit, bins) if np.isfinite(conf).any()
                and np.nanmin(conf) >= 0 and np.nanmax(conf) <= 1 else float("nan")),
        "open_auroc": open_set_auroc(df),
        "refused": int((te.pred == "__refused__").sum()),
    }


def by_group(df: pd.DataFrame, key: pd.Series, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    te = df[df.split == "test"]
    for g, sub in te.groupby(key.loc[te.index]):
        hit = correct(sub)
        lo, hi = bootstrap_ci(hit, n_boot)
        rows.append({"group": g, "n": len(sub), "top1": hit.mean(), "top1_lo": lo, "top1_hi": hi})
    return pd.DataFrame(rows)
