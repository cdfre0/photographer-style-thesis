"""Main results figure: top-1 accuracy with 95% bootstrap CI per method, one panel per pool.

Usage: .venv/Scripts/python.exe scripts/results_figure.py   -> results/reports/main_results.png
Reads results/reports/summary.csv only.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "reports"
MAIN = [("probe_clip_b16", "Probe · CLIP"), ("probe_siglip_b16", "Probe · SigLIP"),
        ("probe_dinov2_b14", "Probe · DINOv2"), ("metric_clip_b16", "Metric learning · CLIP"),
        ("metric_dinov2_b14", "Metric learning · DINOv2"), ("finetune_clip", "Fine-tuned CLIP")]
CONTROLS = [("probe_clip_b16_gray", "Grayscale"), ("probe_clip_b16_c70", "Central 70% crop"),
            ("probe_clip_b16_topics", "Subjects only (51 scores)"),
            ("probe_clip_b16_randsplit", "Random split (leaky)")]
POOLS = [("archive", "FSA/OWI archive"), ("modern", "Wikimedia Commons")]
# Reference palette, light mode: slots 1-2 (validated pair), text and grid inks.
MAIN_C, CTRL_C = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    s = pd.read_csv(R / "summary.csv")
    rows = MAIN + [None] + CONTROLS                       # None = gap between the groups
    y = {m: len(rows) - 1 - i for i, r in enumerate(rows) if r for m in [r[0]]}
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, (pool, title) in zip(axes, POOLS):
        g = s[s.pool == pool].set_index("method")
        if g.empty:
            continue
        for group, color in ((MAIN, MAIN_C), (CONTROLS, CTRL_C)):
            for m, _ in group:
                if m not in g.index:
                    continue
                r = g.loc[m]
                ax.plot([100 * r.top1_lo, 100 * r.top1_hi], [y[m]] * 2, color=color, lw=2,
                        solid_capstyle="round", zorder=3)
                ax.plot(100 * r.top1, y[m], "o", ms=7, color=color, mec="white", mew=1.5,
                        zorder=4)
        chance = 100 * g.chance.iloc[0]
        ax.axvline(chance, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        ax.text(chance + 1, len(rows) - 0.35, f"chance {chance:.1f}%", color=TEXT2, fontsize=8,
                va="bottom")
        n_cls = int(g.classes.iloc[0])
        ax.set_title(f"{title} · {n_cls} photographers", fontsize=10, color=TEXT, loc="left")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Top-1 accuracy on the test set (%), 95% bootstrap CI")
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(TEXT2)
        ax.tick_params(axis="y", length=0)
    labels = [r[1] if r else "" for r in rows]
    axes[0].set_yticks(range(len(rows)), labels[::-1])
    axes[0].set_ylim(-0.7, len(rows) - 0.1)
    handles = [plt.Line2D([], [], color=MAIN_C, marker="o", lw=2, ms=7, mec="white", mew=1.5),
               plt.Line2D([], [], color=CTRL_C, marker="o", lw=2, ms=7, mec="white", mew=1.5)]
    fig.legend(handles, ["Models (shoot-disjoint split)", "Controls (CLIP probe variants)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = R / "main_results.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
