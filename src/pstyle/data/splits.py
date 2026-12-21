"""Deduplicate, then split by shoot so no shoot is in both train and test.

Split values
    train / val / test   seen photographers, split by group (shoot, assignment, upload day)
    unseen               photographers held out entirely, for the open-set test
    dup                  near-duplicate of another image by the same photographer
    excluded             too few images or shoots, no embedding, source not in a pool, or
                         (Commons) probably not the uploader's own photograph
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pstyle.config import path
from pstyle.data.manifest import read_manifest
from pstyle.features.embed import load_embeddings


def find_duplicates(ids: list[str], X: np.ndarray, threshold: float) -> dict[str, str]:
    """Greedy: keep the first image, drop later ones too similar to a kept image."""
    sims = X @ X.T
    removed: dict[str, str] = {}
    for i in range(len(ids)):
        if ids[i] in removed:
            continue
        for j in np.nonzero(sims[i, i + 1:] > threshold)[0] + i + 1:
            removed.setdefault(ids[j], ids[i])
    return removed


def assign_groups(sizes: dict[str, int], ratios: dict[str, float],
                  rng: np.random.Generator) -> dict[str, str]:
    """Assign whole groups to splits so image counts approach the target ratios.

    The largest group goes to train (a huge group in test would dominate it); then one
    random group each to test and val; the rest go wherever the deficit is largest.
    """
    groups = list(sizes)
    rng.shuffle(groups)
    groups.sort(key=lambda g: -sizes[g])
    total = sum(sizes.values())
    got = {s: 0 for s in ratios}
    out: dict[str, str] = {}

    def put(g, s):
        out[g] = s
        got[s] += sizes[g]

    put(groups.pop(0), "train")
    for s in ("test", "val"):
        if groups:
            put(groups.pop(int(rng.integers(len(groups)))), s)
    for g in groups:
        put(g, max(ratios, key=lambda s: ratios[s] * total - got[s]))
    return out


def make_splits(m: pd.DataFrame, emb: dict[str, np.ndarray], cfg: dict) -> pd.DataFrame:
    sc = cfg["splits"]
    rng = np.random.default_rng(cfg["seed"])
    ratios = {"train": sc["train"], "val": sc["val"], "test": sc["test"]}
    split = dict.fromkeys(m.image_id, "excluded")
    reason = dict.fromkeys(m.image_id, "source not in any pool")

    seen_sources: set[str] = set()
    for srcs in cfg["pools"].values():
        if overlap := seen_sources & set(srcs):
            raise ValueError(f"Source(s) {overlap} appear in more than one pool")
        seen_sources |= set(srcs)

    for iid in m.image_id:
        if iid not in emb:
            reason[iid] = "no embedding (download or preprocessing failed)"
    from pstyle.data.commons import not_own_photographs
    not_own = {i: r for i, r in not_own_photographs(cfg).items() if i in reason}
    for iid, why in not_own.items():
        reason[iid] = why
    if not_own:
        print(f"Excluded {len(not_own)} Commons files that are probably not the uploader's photograph")

    # 1. near-duplicates, within each photographer
    usable = m[m.image_id.isin(emb.keys()) & ~m.image_id.isin(not_own.keys())]
    for _, g in usable.groupby("label"):
        ids = g.image_id.tolist()
        for dup, keep in find_duplicates(ids, np.stack([emb[i] for i in ids]),
                                         sc["dedup_threshold"]).items():
            split[dup], reason[dup] = "dup", f"near-duplicate of {keep}"

    # 2. per pool: eligibility, unseen photographers, grouped splits
    for pool, srcs in cfg["pools"].items():
        t = usable[usable.source.isin(srcs) & usable.image_id.map(lambda i: split[i] != "dup")]
        stats = t.groupby("label").agg(n=("image_id", "size"), groups=("group", "nunique"))
        ok = stats[(stats.n >= sc["min_images"]) & (stats.groups >= sc["min_groups"])].index.tolist()
        for lab in stats.index.difference(ok):
            why = f"too few images ({stats.n[lab]}) or shoots ({stats.groups[lab]})"
            print(f"[{pool}] excluded {lab}: {why}")
            for iid in t.image_id[t.label == lab]:
                reason[iid] = why

        # Never hold out your own photos: they are the clean control for the LLMs.
        candidates = [lab for lab in ok if not lab.startswith("own:")]
        n_unseen = min(sc["unseen_per_pool"], max(0, len(ok) - 2))
        unseen = set(map(str, rng.choice(candidates, size=min(n_unseen, len(candidates)),
                                         replace=False))) if candidates else set()
        if unseen:
            print(f"[{pool}] unseen photographers: {sorted(unseen)}")

        for lab in ok:
            rows = t[t.label == lab]
            if lab in unseen:
                for iid in rows.image_id:
                    split[iid], reason[iid] = "unseen", ""
                continue
            sizes = rows.groupby("group").size().to_dict()
            g2s = assign_groups(sizes, ratios, rng)
            for iid, grp in zip(rows.image_id, rows.group):
                split[iid], reason[iid] = g2s[grp], ""

    out = pd.DataFrame({"image_id": list(split), "split": list(split.values()),
                        "reason": [reason[i] for i in split]})
    return out


def run(cfg: dict) -> pd.DataFrame:
    m = read_manifest(cfg)
    emb = load_embeddings(cfg, cfg["splits"]["dedup_backbone"])
    out = make_splits(m, emb, cfg)
    p = path(cfg, "splits")
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    summary = out.merge(m[["image_id", "source"]]).pivot_table(
        index="source", columns="split", values="image_id", aggfunc="count", fill_value=0)
    print(summary.to_string())
    return out
