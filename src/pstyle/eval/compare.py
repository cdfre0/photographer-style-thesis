"""Paired significance tests between two methods on the same test images.

If one method is an LLM (it saved candidate lists) and the other a trained model (it saved
scores over all classes), the trained model is re-scored on the LLM's candidates first,
so both answer the same multiple-choice question.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from pstyle.config import path
from pstyle.eval.metrics import correct, restrict_to_candidates
from pstyle.eval.predictions import load


def _candidates(df: pd.DataFrame) -> dict[str, list[str]]:
    return {i: json.loads(c) for i, c in zip(df.image_id, df.candidates) if c}


def align(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, b = a[a.split == "test"], b[b.split == "test"]
    ca, cb = _candidates(a), _candidates(b)
    if ca and not cb and (b.scores != "").all():
        b = restrict_to_candidates(b, ca)
    elif cb and not ca and (a.scores != "").all():
        a = restrict_to_candidates(a, cb)
    ids = sorted(set(a.image_id) & set(b.image_id))
    a = a.set_index("image_id").loc[ids].reset_index()
    b = b.set_index("image_id").loc[ids].reset_index()
    return a, b


def paired_test(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> dict:
    ha, hb = correct(a), correct(b)
    n01 = int(((ha == 1) & (hb == 0)).sum())
    n10 = int(((ha == 0) & (hb == 1)).sum())
    table = [[int(((ha == 1) & (hb == 1)).sum()), n01], [n10, int(((ha == 0) & (hb == 0)).sum())]]
    p = mcnemar(table, exact=(n01 + n10) < 25).pvalue
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ha), size=(n_boot, len(ha)))
    diffs = ha[idx].mean(1) - hb[idx].mean(1)
    return {"n": len(ha), "acc_a": ha.mean(), "acc_b": hb.mean(), "diff": ha.mean() - hb.mean(),
            "diff_lo": float(np.quantile(diffs, 0.025)), "diff_hi": float(np.quantile(diffs, 0.975)),
            "a_only": n01, "b_only": n10, "mcnemar_p": float(p)}


def compare_files(fa: str | Path, fb: str | Path, n_boot: int = 10000) -> dict:
    a, b = align(load(fa), load(fb))
    if len(a) == 0:
        raise ValueError("No shared test images between the two files.")
    return {"a": Path(fa).stem, "b": Path(fb).stem, **paired_test(a, b, n_boot)}


def compare_pool(cfg: dict, pool: str) -> pd.DataFrame:
    """All pairs of methods in a pool, with Holm-corrected p-values."""
    files = sorted(path(cfg, "predictions").glob(f"*__{pool}.csv"))
    rows = []
    for fa, fb in combinations(files, 2):
        try:
            rows.append(compare_files(fa, fb, cfg["eval"]["bootstrap"]))
        except ValueError:
            continue
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = multipletests(df.mcnemar_p, method="holm")[1]
        out = path(cfg, "reports") / f"pairwise__{pool}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(df.round(4).to_string(index=False))
        print(f"-> {out}")
    return df
