"""Load a pool's embeddings as arrays ready for training."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pstyle.data.manifest import pool_table
from pstyle.features.embed import load_embeddings


@dataclass
class PoolData:
    table: pd.DataFrame          # manifest + split rows that have an embedding
    X: np.ndarray                # embeddings, aligned with table
    classes: list[str]           # labels of seen photographers (train classes)

    def part(self, *splits: str):
        mask = self.table.split.isin(splits).values
        return self.table[mask].reset_index(drop=True), self.X[mask]

    def y(self, table: pd.DataFrame) -> np.ndarray:
        idx = {c: i for i, c in enumerate(self.classes)}
        return np.array([idx[l] for l in table.label])

    def random_resplit(self, ratios: dict[str, float], seed: int) -> "PoolData":
        """Leakage control: reassign train/val/test per image at random (stratified by
        photographer, same ratios), ignoring shoots, as a random split would. Unseen
        photographers keep their split. Compare with the shoot-disjoint result to measure
        how much frames of the same shoot in train and test inflate accuracy."""
        t = self.table.copy()
        rng = np.random.default_rng(seed)
        names = list(ratios)
        cum = np.cumsum([ratios[n] for n in names]) / sum(ratios.values())
        seen = t.split.isin(names)
        for lab in t.label[seen].unique():
            idx = t.index[seen & (t.label == lab)].to_numpy().copy()
            rng.shuffle(idx)
            bounds = np.round(cum * len(idx)).astype(int)
            for name, part in zip(names, np.split(idx, bounds[:-1])):
                t.loc[part, "split"] = name
        return PoolData(t, self.X, self.classes)


def load_pool(cfg: dict, pool: str, backbone: str, grayscale: bool = False,
              center: float = 0.0, topics: bool = False) -> PoolData:
    t = pool_table(cfg, pool)
    t = t[t.split.isin(["train", "val", "test", "unseen"])]
    emb = load_embeddings(cfg, backbone, grayscale, center, topics)
    t = t[t.image_id.isin(emb.keys())].reset_index(drop=True)
    X = np.stack([emb[i] for i in t.image_id])
    classes = sorted(t.label[t.split == "train"].unique())
    if len(classes) < 2:
        raise ValueError(f"Pool '{pool}' has {len(classes)} trainable photographer(s); need >= 2.")
    return PoolData(t, X, classes)
