"""Tier 1: logistic-regression probe on frozen embeddings (runs on CPU in minutes)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from pstyle.eval import predictions
from pstyle.features.embed import variant_suffix
from pstyle.models.common import load_pool


def run(cfg: dict, pool: str, backbone: str, grayscale: bool = False, center: float = 0.0,
        random_split: bool = False, topics: bool = False) -> None:
    d = load_pool(cfg, pool, backbone, grayscale, center, topics)
    if topics:          # subject scores are not unit vectors: put them on one scale
        from sklearn.preprocessing import StandardScaler
        tr_mask = d.table.split.isin(["train"]).values
        d.X = StandardScaler().fit(d.X[tr_mask]).transform(d.X).astype(np.float32)
    if random_split:
        sc = cfg["splits"]
        d = d.random_resplit({"train": sc["train"], "val": sc["val"], "test": sc["test"]},
                             cfg["seed"])
    tr, Xtr = d.part("train")
    va, Xva = d.part("val")
    ytr, yva = d.y(tr), d.y(va)

    # Select C by validation log-loss: it breaks accuracy ties and keeps confidences calibrated.
    best_C, best_loss = None, np.inf
    for C in cfg["probe"]["C_grid"]:
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        P = np.full((len(Xva), len(d.classes)), 1e-9)
        P[:, clf.classes_] = clf.predict_proba(Xva)
        loss = log_loss(yva, P, labels=range(len(d.classes)))
        acc = accuracy_score(yva, P.argmax(1))
        print(f"C={C:<8} val top-1 = {acc:.3f}  log-loss = {loss:.3f}")
        if loss < best_loss:
            best_C, best_loss = C, loss
    print(f"Best C = {best_C}; refitting on train + val")

    trva, Xtrva = d.part("train", "val")
    clf = LogisticRegression(C=best_C, max_iter=5000, class_weight="balanced")
    clf.fit(Xtrva, d.y(trva))

    te, Xte = d.part("test", "unseen")
    S = np.zeros((len(te), len(d.classes)))
    S[:, clf.classes_] = clf.predict_proba(Xte)
    method = (f"probe_{backbone}{variant_suffix(grayscale, center, topics)}"
              f"{'_randsplit' if random_split else ''}")
    predictions.save(cfg, method, pool, predictions.from_scores(te, d.classes, S))
