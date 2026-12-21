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


def load_pool(cfg: dict, pool: str, backbone: str, grayscale: bool = False,
              center: float = 0.0) -> PoolData:
    t = pool_table(cfg, pool)
    t = t[t.split.isin(["train", "val", "test", "unseen"])]
    emb = load_embeddings(cfg, backbone, grayscale, center)
    t = t[t.image_id.isin(emb.keys())].reset_index(drop=True)
    X = np.stack([emb[i] for i in t.image_id])
    classes = sorted(t.label[t.split == "train"].unique())
    if len(classes) < 2:
        raise ValueError(f"Pool '{pool}' has {len(classes)} trainable photographer(s); need >= 2.")
    return PoolData(t, X, classes)
