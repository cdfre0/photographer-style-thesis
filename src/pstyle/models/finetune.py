"""Tier 3: fine-tune the last blocks of CLIP ViT-B/16 with a classification head.

Fits in 8 GB with mixed precision and batch size 32 at 224 px; lower `batch_size` if not.
Augmentation is deliberately mild: random crops only. No colour jitter or flips,
because colour and composition are part of a photographer's style.
"""
from __future__ import annotations

import json

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from pstyle.config import device, path, seed_everything
from pstyle.data.manifest import pool_table, proc_path
from pstyle.eval import predictions


class Photos(Dataset):
    def __init__(self, cfg, table, classes, tf, grayscale=False):
        self.files = [proc_path(cfg, i) for i in table.image_id]
        idx = {c: k for k, c in enumerate(classes)}
        self.y = [idx.get(l, -1) for l in table.label]
        self.tf, self.gray = tf, grayscale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        if self.gray:
            img = img.convert("L").convert("RGB")
        return self.tf(img), self.y[i]


class StyleNet(nn.Module):
    def __init__(self, clip_model, n_classes: int, unfreeze_last: int):
        super().__init__()
        self.visual = clip_model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        for blk in self.visual.transformer.resblocks[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.visual.ln_post.parameters():
            p.requires_grad = True
        if isinstance(self.visual.proj, nn.Parameter):
            self.visual.proj.requires_grad = True
        self.head = nn.Linear(self.visual.output_dim, n_classes)

    def forward(self, x):
        return self.head(F.normalize(self.visual(x), dim=-1) * 10.0)


def run(cfg: dict, pool: str, grayscale: bool = False) -> None:
    fc = cfg["finetune"]
    seed_everything(cfg["seed"])
    dev = device()
    if dev == "cpu":
        print("warning: no CUDA GPU found; fine-tuning on CPU will be very slow.")

    t = pool_table(cfg, pool)
    t = t[t.image_id.map(lambda i: proc_path(cfg, i).exists())]
    classes = sorted(t.label[t.split == "train"].unique())
    norm = T.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.75, 1.33),
                                              interpolation=T.InterpolationMode.BICUBIC),
                          T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                         T.CenterCrop(224), T.ToTensor(), norm])

    def loader(splits, tf, shuffle):
        part = t[t.split.isin(splits)].reset_index(drop=True)
        ds = Photos(cfg, part, classes, tf, grayscale)
        return part, DataLoader(ds, batch_size=fc["batch_size"], shuffle=shuffle,
                                num_workers=fc["num_workers"], pin_memory=dev == "cuda",
                                persistent_workers=fc["num_workers"] > 0)

    _, train_dl = loader(["train"], train_tf, True)
    val_t, val_dl = loader(["val"], eval_tf, False)
    test_t, test_dl = loader(["test", "unseen"], eval_tf, False)

    clip_model, _, _ = open_clip.create_model_and_transforms(fc["model"], pretrained=fc["pretrained"])
    model = StyleNet(clip_model, len(classes), fc["unfreeze_last"]).to(dev)
    backbone_params = [p for p in model.visual.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": fc["lr_backbone"]},
                             {"params": model.head.parameters(), "lr": fc["lr_head"]}],
                            weight_decay=fc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[fc["lr_backbone"], fc["lr_head"]],
        total_steps=fc["epochs"] * len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    @torch.no_grad()
    def logits_for(dl):
        model.eval()
        out = []
        for x, _ in dl:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out.append(model(x.to(dev)).float().cpu())
        return torch.cat(out)

    method = f"finetune_clip{'_gray' if grayscale else ''}"
    ckpt = path(cfg, "checkpoints") / f"{method}__{pool}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    yva = np.array([classes.index(l) for l in val_t.label])
    best = -1.0
    for epoch in range(fc["epochs"]):
        model.train()
        for x, y in tqdm(train_dl, desc=f"epoch {epoch + 1}/{fc['epochs']}", unit="batch"):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = (logits_for(val_dl).argmax(1).numpy() == yva).mean()
        print(f"epoch {epoch + 1}: val top-1 {acc:.3f}")
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "classes": classes}, ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=dev)["state"])
    S = torch.softmax(logits_for(test_dl), dim=1).numpy()
    predictions.save(cfg, method, pool, predictions.from_scores(test_t, classes, S))
    (ckpt.with_suffix(".json")).write_text(json.dumps({"best_val_top1": float(best), **fc}, indent=2))
