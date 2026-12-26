"""Results tables and figures from every prediction file.

    results/reports/summary.csv / summary.md   one row per method x pool (the main table)
    results/reports/by_source.csv              accuracy per source inside each pool
    results/reports/memorization.csv           LLM accuracy on recognised vs unrecognised photos
    results/reports/fair_<pool>.csv            trained models re-scored on LLM candidates
    results/reports/confusion__<file>.png      confusion matrices
    results/reports/umap__<space>.png          style-space maps from the metric model
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from pstyle.config import path
from pstyle.eval.metrics import by_group, correct, restrict_to_candidates, summarize
from pstyle.eval.predictions import load


def _short(label: str) -> str:
    return label.split(":", 1)[-1][:22]


def confusion_png(df: pd.DataFrame, out) -> None:
    te = df[(df.split == "test") & df.pred.isin(set(df.label))]
    labels = sorted(te.label.unique())
    if len(labels) < 2 or len(labels) > 60:
        return
    cm = confusion_matrix(te.label, te.pred, labels=labels, normalize="true")
    size = max(5, 0.35 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), [_short(l) for l in labels], rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), [_short(l) for l in labels], fontsize=8)
    ax.set_xlabel("Predicted photographer")
    ax.set_ylabel("True photographer")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Share of true photographer's test photos")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def umap_png(space_file, out) -> None:
    import umap

    d = np.load(space_file, allow_pickle=False)
    Z = umap.UMAP(n_neighbors=30, min_dist=0.2, metric="cosine", random_state=0).fit_transform(d["Z"])
    labels = d["label"]
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, lab in enumerate(sorted(set(labels))):
        m = labels == lab
        unseen = (d["split"][m] == "unseen").all()
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.6, marker="x" if unseen else "o",
                   label=_short(lab) + (" (unseen)" if unseen else ""), color=plt.cm.tab20(i % 20))
    ax.set_xticks([]), ax.set_yticks([])
    ax.legend(markerscale=3, fontsize=7, ncol=2, loc="best")
    ax.set_title("Style space: each point is a photo, coloured by photographer")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def per_photographer(cfg: dict, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Test accuracy per photographer and method, next to how many images and shoots that
    photographer has in train and test. Few test shoots make a photographer's accuracy depend
    on what those shoots show (place, event) more than on style: read it with the counts."""
    from pstyle.data.manifest import read_manifest
    m = read_manifest(cfg)[["image_id", "group"]]
    rows = []
    for stem, df in tables.items():
        method, pool = stem.rsplit("__", 1)
        t = df.merge(m, on="image_id", how="left")
        for lab, g in t.groupby("label"):
            te, un = g[g.split == "test"], g[g.split == "unseen"]
            rows.append({"pool": pool, "method": method, "photographer": lab,
                         "n_test": len(te), "shoots_test": te.group.nunique(),
                         "n_unseen": len(un),
                         "top1": correct(te).mean() if len(te) else np.nan})
    out = pd.DataFrame(rows)
    sp = pd.read_csv(path(cfg, "splits"), dtype=str, keep_default_na=False)
    tr = sp[sp.split == "train"].merge(read_manifest(cfg)[["image_id", "label", "group"]],
                                       on="image_id")
    counts = tr.groupby("label").agg(n_train=("image_id", "size"), shoots_train=("group", "nunique"))
    return out.merge(counts, left_on="photographer", right_index=True, how="left")


def run(cfg: dict) -> pd.DataFrame:
    pred_dir, rep = path(cfg, "predictions"), path(cfg, "reports")
    rep.mkdir(parents=True, exist_ok=True)
    files = sorted(pred_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No prediction files in {pred_dir}.")
    nb, bins = cfg["eval"]["bootstrap"], cfg["eval"]["ece_bins"]

    summary, sources, memo_rows = [], [], []
    tables = {f.stem: load(f) for f in files}
    for stem, df in tables.items():
        method, pool = stem.rsplit("__", 1)
        row = {"method": method, "pool": pool, **summarize(df, nb, bins)}
        if method.startswith("metric_"):
            row["ece"] = float("nan")  # its confidence is a cosine similarity, not a probability
        summary.append(row)
        src = by_group(df, df.source)
        src.insert(0, "pool", pool)
        src.insert(0, "method", method)
        sources.append(src)
        confusion_png(df, rep / f"confusion__{stem}.png")

        # Memorization breakdown for LLM runs, if the check was run for this provider.
        if method.startswith("llm_"):
            provider = method.split("_")[1]
            mf = rep / f"memorization__{provider}__{pool}.csv"
            if mf.exists():
                from pstyle.llm.run import memo_correct
                m = pd.read_csv(mf, dtype={"image_id": str})
                ok = m.recognized.astype(bool) & memo_correct(m)
                status = pd.Series(np.where(ok, "recognised, right photographer", np.where(
                    m.recognized.astype(bool), "claimed, wrong photographer", "not recognised")),
                    index=m.image_id)
                te = df[df.split == "test"]
                known = te.image_id.map(status).fillna("not checked")
                g = by_group(df, known.reindex(df.index))
                g.insert(0, "pool", pool)
                g.insert(0, "method", method)
                memo_rows.append(g)

    s = pd.DataFrame(summary).sort_values(["pool", "top1"], ascending=[True, False])
    s.to_csv(rep / "summary.csv", index=False)
    per_photographer(cfg, tables).to_csv(rep / "per_photographer.csv", index=False)
    pd.concat(sources).to_csv(rep / "by_source.csv", index=False)
    if memo_rows:
        pd.concat(memo_rows).to_csv(rep / "memorization.csv", index=False)

    # Fair comparison: each trained model on each LLM run's candidate sets.
    for pool in s.pool.unique():
        fair = []
        llm = {k: v for k, v in tables.items() if k.endswith(f"__{pool}") and k.startswith("llm_")}
        trained = {k: v for k, v in tables.items() if k.endswith(f"__{pool}")
                   and not k.startswith("llm_") and (v.scores != "").all()}
        for lk, ldf in llm.items():
            te = ldf[ldf.split == "test"]
            cand = {i: json.loads(c) for i, c in zip(te.image_id, te.candidates) if c}
            fair.append({"method": lk.rsplit("__", 1)[0], "on_candidates_of": lk.rsplit("__", 1)[0],
                         "n": len(te), "top1": correct(te).mean()})
            for tk, tdf in trained.items():
                r = restrict_to_candidates(tdf[tdf.split == "test"], cand)
                fair.append({"method": tk.rsplit("__", 1)[0], "on_candidates_of": lk.rsplit("__", 1)[0],
                             "n": len(r), "top1": correct(r).mean() if len(r) else np.nan})
        if fair:
            pd.DataFrame(fair).to_csv(rep / f"fair_{pool}.csv", index=False)

    for space in path(cfg, "checkpoints").glob("*_space.npz"):
        try:
            umap_png(space, rep / f"umap__{space.stem.removesuffix('_space')}.png")
        except ImportError:
            print("umap-learn not installed; skipping UMAP plots.")
            break

    cols = ["method", "pool", "n", "classes", "chance", "top1", "top1_lo", "top1_hi",
            "top3", "macro_f1", "open_auroc", "ece", "refused"]
    md = s[cols].copy()
    md["top1"] = [f"{t:.3f} [{lo:.3f}, {hi:.3f}]" for t, lo, hi in zip(s.top1, s.top1_lo, s.top1_hi)]
    md = md.drop(columns=["top1_lo", "top1_hi"]).round(3)
    header = "| " + " | ".join(md.columns) + " |\n|" + "---|" * len(md.columns) + "\n"
    body = "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in md.values)
    (rep / "summary.md").write_text(header + body + "\n", encoding="utf-8")
    print(md.to_string(index=False))
    print(f"\nReports in {rep}")
    return s
