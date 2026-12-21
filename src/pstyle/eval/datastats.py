"""Dataset statistics for the Methods and Results chapters.

    results/reports/dataset__<pool>.csv     one row per photographer
    results/reports/dataset_summary.md      the same, pooled, as a Markdown table
    results/reports/examples__<pool>.png    a grid with a few photos per photographer

Counts come from the manifest and splits, so run this after `pstyle split`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from pstyle.config import path
from pstyle.data.manifest import pool_table, proc_path


def _years(dates: pd.Series) -> str:
    y = pd.to_numeric(dates.astype(str).str.extract(r"(\d{4})")[0], errors="coerce").dropna()
    return f"{int(y.min())}-{int(y.max())}" if len(y) else ""


def photographer_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (src, lab), g in t.groupby(["source", "label"]):
        counts = g.split.value_counts()
        kept = g[~g.split.isin(["dup", "excluded"])]
        rows.append({
            "source": src, "photographer": lab.split(":", 1)[1],
            "images": len(kept), "groups": kept.group.nunique(),
            "train": int(counts.get("train", 0)), "val": int(counts.get("val", 0)),
            "test": int(counts.get("test", 0)), "unseen": int(counts.get("unseen", 0)),
            "near_duplicates_removed": int(counts.get("dup", 0)),
            "years": _years(kept.date) if "date" in kept else "",
            "licence": ", ".join(sorted(set(kept.get("license", pd.Series(dtype=str))) - {""}))[:60],
        })
    return pd.DataFrame(rows).sort_values(["source", "images"], ascending=[True, False])


def example_grid(cfg: dict, t: pd.DataFrame, out, per: int = 4, cell: int = 160,
                 seed: int = 0) -> list[str]:
    """Draw the grid; return the image ids shown, row by row (for the credits file)."""
    import matplotlib.pyplot as plt

    labels = sorted(t.label.unique())
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(labels), per, figsize=(per * cell / 100, len(labels) * cell / 100))
    axes = np.atleast_2d(axes)
    shown: list[str] = []
    for r, lab in enumerate(labels):
        g = t[(t.label == lab) & t.split.isin(["train", "unseen"])]
        # One photo from each of `per` different shoots, so the grid shows range, not one day.
        groups = list(g.group.unique())
        rng.shuffle(groups)
        picks = [g[g.group == grp].image_id.iloc[0] for grp in groups[:per]]
        shown += picks
        for c in range(per):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c < len(picks) and proc_path(cfg, picks[c]).exists():
                with Image.open(proc_path(cfg, picks[c])) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cell * 2, cell * 2))
                    ax.imshow(im)
            if c == 0:
                ax.set_ylabel(lab.split(":", 1)[1], rotation=0, ha="right", va="center", fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return shown


def credits(cfg: dict, t: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Author, licence and source page of every image in a figure, in grid order. CC BY and
    CC BY-SA photos (Commons) must be credited where the figure is used, e.g. in its caption
    or in an appendix: author, licence, link."""
    rows = t.set_index("image_id").loc[ids]
    artist = _commons_artists(cfg).reindex(rows.index).fillna("")   # Artist field of the file page
    # Short Artist values are the name to credit; long ones are credit instructions (kept whole
    # in artist_field: some authors state exactly how they want to be credited, follow that).
    author = [a if a and len(a) <= 60 else p for a, p in zip(artist, rows.photographer)]
    return pd.DataFrame({"position": range(1, len(ids) + 1), "image_id": ids,
                         "author": author, "uploader": rows.photographer.values,
                         "artist_field": artist.values,
                         "title": rows.title.values, "licence": rows.license.values,
                         "source_page": rows.url.values})


def _commons_artists(cfg: dict) -> pd.Series:
    from pstyle.config import resolve
    from pstyle.data.commons import _plain
    f = resolve(cfg, (cfg.get("commons") or {}).get("cache_dir", "data/raw/commons")) / "images.csv"
    if not f.exists():
        return pd.Series(dtype=str)
    a = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("image_id").artist.map(_plain)
    return a[a != ""]


def run(cfg: dict) -> None:
    rep = path(cfg, "reports")
    rep.mkdir(parents=True, exist_ok=True)
    md = []
    for pool in cfg["pools"]:
        t = pool_table(cfg, pool)
        if t.empty:
            print(f"[{pool}] no images yet")
            continue
        tab = photographer_table(t)
        tab.to_csv(rep / f"dataset__{pool}.csv", index=False)
        total = tab[["images", "groups", "train", "val", "test", "unseen", "near_duplicates_removed"]].sum()
        md.append(f"## Pool `{pool}`: {len(tab)} photographers, {int(total.images)} images, "
                  f"{int(total.groups)} shoots\n\n" + _md(tab) + "\n")
        print(f"[{pool}]\n{tab.to_string(index=False)}\n")
        shown = example_grid(cfg, t, rep / f"examples__{pool}.png")
        credits(cfg, t, shown).to_csv(rep / f"examples__{pool}__credits.csv", index=False)
    (rep / "dataset_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Reports in {rep}")


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)
