"""Markdown tables for thesis_support/results_facts.md, generated from results/reports/*.csv.

Usage: .venv/Scripts/python.exe scripts/facts_tables.py > results/reports/facts_tables.md
Every number in results_facts.md must come from this output (or the CSVs it reads).
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "reports"
NAMES = {
    "probe_clip_b16": "Probe · CLIP ViT-B/16",
    "probe_siglip_b16": "Probe · SigLIP ViT-B/16",
    "probe_dinov2_b14": "Probe · DINOv2-base",
    "metric_clip_b16": "Metric learning · CLIP",
    "metric_dinov2_b14": "Metric learning · DINOv2",
    "finetune_clip": "Fine-tuned CLIP (last 4 blocks)",
    "probe_clip_b16_gray": "Control · CLIP probe, grayscale",
    "probe_clip_b16_c70": "Control · CLIP probe, central 70% crop",
    "probe_clip_b16_topics": "Control · probe on 51 subject scores only",
    "probe_clip_b16_randsplit": "Control · CLIP probe, random image split (leaky)",
}
MAIN = ["probe_clip_b16", "probe_siglip_b16", "probe_dinov2_b14", "metric_clip_b16",
        "metric_dinov2_b14", "finetune_clip"]
CONTROLS = ["probe_clip_b16_gray", "probe_clip_b16_c70", "probe_clip_b16_topics",
            "probe_clip_b16_randsplit"]


def pct(x):
    return "–" if pd.isna(x) else f"{100 * x:.1f}"


def summary_table(s, pool, methods):
    s = s[(s.pool == pool) & s.method.isin(methods)].set_index("method").loc[
        [m for m in methods if m in set(s[s.pool == pool].method)]]
    out = ["| Method | n test | Top-1 % [95% CI] | Top-3 % | Macro-F1 % | ECE | Open-set AUROC |",
           "|---|---|---|---|---|---|---|"]
    for m, r in s.iterrows():
        ece = "–" if pd.isna(r.ece) else f"{r.ece:.3f}"
        out.append(f"| {NAMES.get(m, m)} | {r.n} | {pct(r.top1)} [{pct(r.top1_lo)}, {pct(r.top1_hi)}] "
                   f"| {pct(r.top3)} | {pct(r.macro_f1)} | {ece} | {r.open_auroc:.3f} |")
    return "\n".join(out)


def pair_table(pool, pairs):
    d = pd.read_csv(R / f"pairwise__{pool}.csv")
    d["a"] = d.a.str.replace(f"__{pool}", "", regex=False)
    d["b"] = d.b.str.replace(f"__{pool}", "", regex=False)
    out = ["| A | B | n | A % | B % | A − B (pp) [95% CI] | McNemar p (Holm) |",
           "|---|---|---|---|---|---|---|"]
    for a, b in pairs:
        r = d[((d.a == a) & (d.b == b))]
        sign = 1
        if r.empty:
            r, sign = d[(d.a == b) & (d.b == a)], -1
        if r.empty:
            continue
        r = r.iloc[0]
        accA, accB = (r.acc_a, r.acc_b) if sign == 1 else (r.acc_b, r.acc_a)
        lo, hi = sorted([sign * r.diff_lo, sign * r.diff_hi])
        out.append(f"| {NAMES.get(a, a)} | {NAMES.get(b, b)} | {r.n} | {pct(accA)} | {pct(accB)} | "
                   f"{100 * sign * r['diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                   f"{r.p_holm:.4f} |")
    return "\n".join(out)


def per_photographer(pool):
    d = pd.read_csv(R / "per_photographer.csv")
    d = d[(d.pool == pool) & d.method.isin(["probe_clip_b16", "probe_clip_b16_topics",
                                            "finetune_clip"]) & (d.n_test > 0)]
    p = d.pivot_table(index=["photographer", "n_train", "shoots_train", "n_test", "shoots_test"],
                      columns="method", values="top1").reset_index()
    p = p.sort_values("probe_clip_b16", ascending=False)
    out = ["| Photographer | train img / shoots | test img / shoots | Probe CLIP % | Subjects only % | Fine-tuned % |",
           "|---|---|---|---|---|---|"]
    for _, r in p.iterrows():
        out.append(f"| {r.photographer.split(':', 1)[1]} | {int(r.n_train)} / {int(r.shoots_train)} | "
                   f"{int(r.n_test)} / {int(r.shoots_test)} | {pct(r.probe_clip_b16)} | "
                   f"{pct(r.get('probe_clip_b16_topics'))} | {pct(r.get('finetune_clip'))} |")
    rho = p[["shoots_test", "probe_clip_b16"]].corr(method="spearman").iloc[0, 1]
    out.append(f"\nSpearman correlation, test shoots vs probe accuracy: {rho:+.2f} "
               f"(n = {len(p)} photographers; descriptive only).")
    return "\n".join(out)


def subject_share(s, pool):
    g = s[s.pool == pool].set_index("method")
    chance, full, subj = g.chance.iloc[0], g.top1["probe_clip_b16"], g.top1["probe_clip_b16_topics"]
    return (f"Chance {pct(chance)} %, subjects only {pct(subj)} %, full CLIP {pct(full)} %: subjects "
            f"reach {100 * (subj - chance) / (full - chance):.0f} % of the full probe's gain over chance.")


def topics(pool, k=3):
    t = pd.read_csv(R / f"topics__{pool}.csv", index_col=0)
    out = ["| Photographer | n | Subject entropy (0–1) | Most frequent best-matching subjects |",
           "|---|---|---|---|"]
    for lab, r in t.sort_values("entropy").iterrows():
        top = r.drop(["n", "entropy"]).astype(float).nlargest(k)
        out.append(f"| {lab.split(':', 1)[1]} | {int(r.n)} | {r.entropy:.2f} | "
                   + ", ".join(f"{c} {100 * v:.0f} %" for c, v in top.items()) + " |")
    return "\n".join(out)


def main():
    s = pd.read_csv(R / "summary.csv")
    pairs = [("finetune_clip", "probe_clip_b16"), ("probe_clip_b16", "probe_siglip_b16"),
             ("probe_clip_b16", "probe_dinov2_b14"), ("probe_clip_b16", "metric_clip_b16"),
             ("probe_clip_b16", "probe_clip_b16_topics"), ("probe_clip_b16", "probe_clip_b16_gray"),
             ("probe_clip_b16", "probe_clip_b16_c70")]
    for pool in ["archive", "modern"]:
        if pool not in set(s.pool):
            continue
        g = s[s.pool == pool].iloc[0]
        print(f"\n## Pool `{pool}`: {g.classes} seen photographers, chance {pct(g.chance)} %\n")
        print("### Main models\n")
        print(summary_table(s, pool, MAIN))
        print("\n### Controls\n")
        print(summary_table(s, pool, CONTROLS))
        print("\n" + subject_share(s, pool))
        rs = s[(s.pool == pool) & (s.method == "probe_clip_b16_randsplit")]
        if len(rs):
            full = s[(s.pool == pool) & (s.method == "probe_clip_b16")].top1.iloc[0]
            print(f"Leakage: random image split {pct(rs.top1.iloc[0])} % vs shoot-disjoint "
                  f"{pct(full)} % ({100 * (rs.top1.iloc[0] - full):+.1f} pp; different test images, "
                  f"so not a paired test).")
        print("\n### Paired tests (same test images)\n")
        print(pair_table(pool, pairs))
        print("\n### Per photographer\n")
        print(per_photographer(pool))
        print("\n### Subject profiles (all images of the pool's photographers)\n")
        print(topics(pool))


if __name__ == "__main__":
    main()
