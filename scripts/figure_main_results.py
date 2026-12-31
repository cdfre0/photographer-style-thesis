"""Thesis figure: top-1 accuracy with 95% bootstrap CI per method, both pools.

Plain print style: black and grey only, error bars with caps, the document's font (Calibri),
no title inside the image (the caption goes in the text). Reads results/reports/summary.csv.

Usage (from the project folder): .venv/Scripts/python.exe scripts/figure_main_results.py
Output: results/reports/figure_main_results.png (300 dpi) and .pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reports" / "figure_main_results"

MODELS = [("probe_clip_b16", "Linear probe, CLIP"),
          ("probe_siglip_b16", "Linear probe, SigLIP"),
          ("probe_dinov2_b14", "Linear probe, DINOv2"),
          ("metric_clip_b16", "Metric learning, CLIP"),
          ("metric_dinov2_b14", "Metric learning, DINOv2"),
          ("finetune_clip", "Fine-tuned CLIP")]
CONTROLS = [("probe_clip_b16_gray", "Grayscale"),
            ("probe_clip_b16_c70", "Central 70% crop"),
            ("probe_clip_b16_topics", "Subject scores only"),
            ("probe_clip_b16_randsplit", "Random split (not by shoot)")]
POOLS = [("archive", "(a) FSA/OWI archive\n10 photographers"),
         ("modern", "(b) Wikimedia Commons\n23 photographers")]

plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0,
                     "xtick.major.size": 3, "svg.fonttype": "none", "pdf.fonttype": 42})

s = pd.read_csv(ROOT / "results" / "reports" / "summary.csv")
rows = MODELS + [(None, None)] + CONTROLS          # None = gap with the group heading
y = {m: i for i, (m, _) in enumerate(rows)}

fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=True)
for ax, (pool, title) in zip(axes, POOLS):
    d = s[s.pool == pool].set_index("method")
    chance = 100 * float(d.chance.iloc[0])
    ax.axvline(chance, color="0.45", lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
    ax.text(chance + 1, -0.9, f"chance {chance:.1f}".rstrip("0").rstrip(".") + "%", color="0.35", fontsize=8, va="center")
    for group, filled in ((MODELS, True), (CONTROLS, False)):
        for m, _ in group:
            r = d.loc[m]
            acc, lo, hi = 100 * r.top1, 100 * r.top1_lo, 100 * r.top1_hi
            ax.errorbar(acc, y[m], xerr=[[acc - lo], [hi - acc]], fmt="none",
                        ecolor="black" if filled else "0.4", elinewidth=0.8, capsize=2.2,
                        capthick=0.8, zorder=2)
            ax.plot(acc, y[m], "o", ms=4.2, mec="black" if filled else "0.3", mew=0.8,
                    mfc="black" if filled else "white", zorder=3)
    ax.set_title(title, fontsize=9, loc="left", pad=10, linespacing=1.3)
    ax.set_xlim(0, 80)
    ax.set_xticks(range(0, 81, 20))
    ax.set_xlabel("Top-1 accuracy (%)")
    ax.grid(axis="x", color="0.88", lw=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

axes[0].set_yticks([y[m] for m, _ in rows if m], [lab for m, lab in rows if m])
axes[0].set_ylim(len(rows) - 0.4, -1.4)
gap = y[None]
axes[0].text(-0.02, gap, "Controls (CLIP linear probe)", transform=axes[0].get_yaxis_transform(),
             ha="right", va="center", style="italic", color="0.3")
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT.with_suffix(".png"), dpi=300)
fig.savefig(OUT.with_suffix(".pdf"))
print("->", OUT.with_suffix(".png"))
