"""Subject-matter control: what a picture shows, as CLIP zero-shot scores over a fixed list of
subjects (config `topics`, written on 2026-12-21 before any subject result was seen).

A probe trained on these scores alone ("subject profile", ~50 numbers per image) measures how
far a photographer can be recognised from *what* they photograph. The gap to the probe on the
full CLIP embedding is the part that subject matter does not explain (light, tone, framing ...,
and anything else CLIP encodes beyond those ~50 subjects).

Outputs
    data/embeddings/<backbone>_topics.npz   ids, X = logit_scale * cos(image, "a photo of <s>.")
    results/reports/topics__<pool>.csv      per photographer: share of images per best subject
    results/reports/topics__<pool>.png      heatmap of the same (most frequent subjects)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pstyle.config import path
from pstyle.data.manifest import pool_table
from pstyle.features.embed import _save, device, emb_file

KEEP = ["train", "val", "test", "unseen"]


def text_features(spec: dict, prompts: list[str], dev: str) -> tuple[np.ndarray, float]:
    import open_clip
    import torch
    model, _, _ = open_clip.create_model_and_transforms(spec["model"], pretrained=spec["pretrained"],
                                                        device=dev)
    tok = open_clip.get_tokenizer(spec["model"])
    with torch.no_grad():
        T = model.encode_text(tok(prompts).to(dev)).float()
        T = torch.nn.functional.normalize(T, dim=-1)
    return T.cpu().numpy(), float(model.logit_scale.exp().item())


def subject_shares(labels: pd.Series, best: np.ndarray, subjects: list[str]) -> pd.DataFrame:
    """Rows: photographers; columns: share of their images whose best-scoring subject is s,
    plus n and the normalised entropy of that distribution (0 = one subject, 1 = all equal)."""
    t = pd.crosstab(labels.values, pd.Categorical([subjects[i] for i in best], categories=subjects),
                    dropna=False)
    share = t.div(t.sum(1), axis=0)
    p = share.to_numpy()
    ent = -(np.where(p > 0, p * np.log(p), 0)).sum(1) / np.log(len(subjects))
    out = share.copy()
    out.insert(0, "entropy", ent)
    out.insert(0, "n", t.sum(1))
    out.index.name = "photographer"
    return out


def heatmap(shares: pd.DataFrame, out, top: int = 20) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = shares.drop(columns=["n", "entropy"])
    cols = s.mean().sort_values(ascending=False).index[:top]
    s = s[cols]
    fig, ax = plt.subplots(figsize=(0.42 * len(cols) + 3, 0.32 * len(s) + 2))
    im = ax.imshow(s.to_numpy(), cmap="Blues", vmin=0, vmax=max(0.5, float(s.to_numpy().max())))
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(s)), [i.split(":", 1)[-1] for i in s.index], fontsize=7)
    fig.colorbar(im, ax=ax, label="Share of the photographer's images")
    ax.set_xlabel("Best-matching subject (CLIP zero-shot)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run(cfg: dict, backbone: str = "clip_b16") -> None:
    spec = cfg["backbones"][backbone]
    if spec["kind"] != "open_clip":
        raise ValueError("The subject control needs a CLIP-type backbone with a text encoder.")
    tc = cfg["topics"]
    subjects = list(tc["subjects"])
    T, scale = text_features(spec, [tc["template"].format(s) for s in subjects], device())
    with np.load(emb_file(cfg, backbone), allow_pickle=False) as d:
        ids, X = d["ids"].tolist(), d["X"]
    S = (X @ T.T * scale).astype(np.float32)
    out = emb_file(cfg, backbone, topics=True)
    _save(out, ids, S)
    print(f"Saved {len(ids)} subject profiles ({len(subjects)} subjects) to {out}")

    best = dict(zip(ids, S.argmax(1)))
    rep = path(cfg, "reports")
    rep.mkdir(parents=True, exist_ok=True)
    for pool in cfg["pools"]:
        try:
            t = pool_table(cfg, pool)
        except FileNotFoundError:
            continue
        t = t[t.split.isin(KEEP) & t.image_id.isin(best.keys())]
        if t.empty:
            continue
        sh = subject_shares(t.label, np.array([best[i] for i in t.image_id]), subjects)
        sh.round(4).to_csv(rep / f"topics__{pool}.csv")
        heatmap(sh, rep / f"topics__{pool}.png")
        top3 = sh.drop(columns=["n", "entropy"]).apply(
            lambda r: ", ".join(f"{c} {v:.0%}" for c, v in r.nlargest(3).items()), axis=1)
        print(f"\n[{pool}] most frequent subjects per photographer (entropy 0-1):")
        for lab, txt in top3.items():
            print(f"  {lab.split(':', 1)[-1]:<24} {sh.entropy[lab]:.2f}  {txt}")
