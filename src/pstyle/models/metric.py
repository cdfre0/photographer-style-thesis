"""Tier 2: a learned "style space" on top of frozen embeddings.

A small projection head is trained with a supervised contrastive loss, so photos by the
same photographer sit close together. Classification = nearest class prototype (mean of
that photographer's training photos). Because it compares to prototypes, the same model
also scores photographers it never trained on (open-set) and gives the map for UMAP plots.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pstyle.config import device, path, seed_everything
from pstyle.eval import predictions
from pstyle.models.common import load_pool


class Head(nn.Module):
    def __init__(self, d_in: int, dims: list[int]):
        super().__init__()
        layers, d = [], d_in
        for i, h in enumerate(dims):
            layers.append(nn.Linear(d, h))
            if i < len(dims) - 1:
                layers += [nn.GELU(), nn.Dropout(0.1)]
            d = h
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def supcon_loss(z: torch.Tensor, y: torch.Tensor, temperature: float) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalised features."""
    sim = z @ z.T / temperature
    self_mask = torch.eye(len(y), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (y[:, None] == y[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    loss = -(log_prob * pos).sum(1) / n_pos.clamp(min=1)
    return loss[n_pos > 0].mean()


def pk_batch(y: np.ndarray, p: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """P classes x K images each, so every image has positives in the batch."""
    classes = rng.choice(np.unique(y), size=min(p, len(np.unique(y))), replace=False)
    idx = [rng.choice(np.nonzero(y == c)[0], size=k, replace=(y == c).sum() < k) for c in classes]
    return np.concatenate(idx)


def prototypes(z: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    P = np.stack([z[y == c].mean(0) for c in range(n)])
    return P / np.linalg.norm(P, axis=1, keepdims=True)


@torch.no_grad()
def project(head: Head, X: np.ndarray, dev: str) -> np.ndarray:
    head.eval()
    return head(torch.from_numpy(X).to(dev)).cpu().numpy()


def run(cfg: dict, pool: str, backbone: str, grayscale: bool = False) -> None:
    mc = cfg["metric"]
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dev = device()
    d = load_pool(cfg, pool, backbone, grayscale)
    tr, Xtr = d.part("train")
    va, Xva = d.part("val")
    ytr, yva = d.y(tr), d.y(va)
    n = len(d.classes)

    head = Head(Xtr.shape[1], mc["proj_dims"]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=mc["lr"], weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr).to(dev)
    best, best_state, bad = -1.0, None, 0
    for step in range(1, mc["steps"] + 1):
        head.train()
        b = pk_batch(ytr, mc["classes_per_batch"], mc["images_per_class"], rng)
        loss = supcon_loss(head(Xtr_t[b]), torch.from_numpy(ytr[b]).to(dev), mc["temperature"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % mc["eval_every"] == 0:
            P = prototypes(project(head, Xtr, dev), ytr, n)
            acc = ((project(head, Xva, dev) @ P.T).argmax(1) == yva).mean()
            print(f"step {step:5d}  loss {loss.item():.3f}  val top-1 {acc:.3f}")
            if acc > best:
                best, bad = acc, 0
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            else:
                bad += 1
                if bad >= mc["patience"]:
                    break
    head.load_state_dict(best_state)

    trva, Xtrva = d.part("train", "val")
    P = prototypes(project(head, Xtrva, dev), d.y(trva), n)
    te, Xte = d.part("test", "unseen")
    sims = project(head, Xte, dev) @ P.T
    S = torch.softmax(torch.from_numpy(sims) / mc["temperature"], dim=1).numpy()
    method = f"metric_{backbone}{'_gray' if grayscale else ''}"
    # Confidence = cosine similarity to the closest prototype (better for open-set than softmax).
    predictions.save(cfg, method, pool, predictions.from_scores(te, d.classes, S, sims.max(1)))

    out = path(cfg, "checkpoints") / f"{method}__{pool}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": head.state_dict(), "classes": d.classes, "in_dim": Xtr.shape[1],
                "dims": mc["proj_dims"]}, out)
    np.savez(path(cfg, "checkpoints") / f"{method}__{pool}_space.npz",
             ids=d.table.image_id.to_numpy(dtype=str), Z=project(head, d.X, dev),
             label=d.table.label.to_numpy(dtype=str), split=d.table.split.to_numpy(dtype=str))
