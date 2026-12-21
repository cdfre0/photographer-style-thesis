"""Frozen image embeddings from CLIP, SigLIP (open_clip) or DINOv2 (Hugging Face).

Embeddings are computed once per backbone and cached as
    data/embeddings/<backbone>[_gray][_c<NN>].npz   (_cNN: central NN% crop, edge-shortcut control)   (ids, X: L2-normalised float32, row i = ids[i])
Every trained model and the deduplication step read these files.

A rerun is incremental: only manifest images with a preprocessed file but no row yet are
embedded, and appended. Rows of images no longer in the manifest are kept (harmless: readers
look rows up by id). --force recomputes every row, which is needed after a backbone change
or `pstyle preprocess --force`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from pstyle.config import device, path
from pstyle.data.manifest import proc_path, read_manifest


def load_backbone(spec: dict, dev: str):
    """Returns (encode(batch) -> features, preprocess(PIL) -> tensor)."""
    if spec["kind"] == "open_clip":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(spec["model"],
                                                                     pretrained=spec["pretrained"])
        model = model.eval().to(dev)
        return model.encode_image, preprocess
    if spec["kind"] == "hf":
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained(spec["model"])
        model = AutoModel.from_pretrained(spec["model"]).eval().to(dev)

        def preprocess(img):
            return proc(images=img, return_tensors="pt")["pixel_values"][0]

        def encode(x):
            return model(pixel_values=x).pooler_output  # DINOv2: layer-normed CLS token

        return encode, preprocess
    raise ValueError(f"Unknown backbone kind {spec['kind']}")


class ImageFiles(Dataset):
    def __init__(self, files: list[Path], preprocess, grayscale: bool, center: float = 0.0):
        self.files, self.preprocess, self.gray, self.center = files, preprocess, grayscale, center

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        if self.gray:
            img = img.convert("L").convert("RGB")
        if self.center:
            img = center_crop(img, self.center)
        return self.preprocess(img)


def center_crop(img: Image.Image, frac: float) -> Image.Image:
    """Keep the central `frac` of width and height: removes everything near the edges, where
    archive marks (numbers, film edges) could survive border trimming."""
    w, h = img.size
    dx, dy = int(w * (1 - frac) / 2), int(h * (1 - frac) / 2)
    return img.crop((dx, dy, w - dx, h - dy))


def variant_suffix(grayscale: bool = False, center: float = 0.0, topics: bool = False) -> str:
    return (f"{'_gray' if grayscale else ''}{f'_c{round(center * 100)}' if center else ''}"
            f"{'_topics' if topics else ''}")


def emb_file(cfg: dict, backbone: str, grayscale: bool = False, center: float = 0.0,
             topics: bool = False) -> Path:
    return path(cfg, "embeddings") / f"{backbone}{variant_suffix(grayscale, center, topics)}.npz"


def load_embeddings(cfg: dict, backbone: str, grayscale: bool = False,
                    center: float = 0.0, topics: bool = False) -> dict[str, np.ndarray]:
    f = emb_file(cfg, backbone, grayscale, center, topics)
    if not f.exists():
        raise FileNotFoundError(f"{f} missing. Run `pstyle embed --backbone {backbone}` first.")
    d = np.load(f, allow_pickle=False)
    return dict(zip(d["ids"].tolist(), d["X"]))


def _save(out: Path, ids: list[str], X: np.ndarray) -> None:
    """Atomic write, so an interrupted run never leaves a truncated file behind."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:                      # a file handle: savez adds no suffix
        np.savez(fh, ids=np.array(ids, dtype=str), X=X.astype(np.float32))
    os.replace(tmp, out)


@torch.no_grad()
def run(cfg: dict, backbone: str, grayscale: bool = False, batch_size: int = 64,
        force: bool = False, center: float = 0.0) -> Path:
    """Embed the manifest images that have no embedding yet (all of them with force)."""
    if not 0 <= center < 1:
        raise ValueError("--center is the kept fraction, e.g. 0.7")
    out = emb_file(cfg, backbone, grayscale, center)
    m = read_manifest(cfg)
    ids = [i for i in m.image_id if proc_path(cfg, i).exists()]
    if len(ids) < len(m):
        print(f"Skipping {len(m) - len(ids)} images without a preprocessed file.")
    old_ids, old_X = [], None
    if out.exists() and not force:
        with np.load(out, allow_pickle=False) as d:      # closed again: Windows cannot replace
            old_ids, old_X = d["ids"].tolist(), d["X"]   # a file that is still open
    have = set(old_ids)
    todo = [i for i in ids if i not in have]
    if not todo:
        if not old_ids:
            raise RuntimeError("No preprocessed images to embed. Run `pstyle preprocess` first.")
        print(f"{out}: all {len(ids)} images already embedded; use --force to recompute.")
        return out
    if old_ids:
        print(f"{out}: {len(old_ids)} embeddings kept, {len(todo)} new images to embed.")
    dev = device()
    encode, preprocess = load_backbone(cfg["backbones"][backbone], dev)
    loader = DataLoader(ImageFiles([proc_path(cfg, i) for i in todo], preprocess, grayscale, center),
                        batch_size=batch_size, num_workers=0)
    feats = []
    for x in tqdm(loader, desc=f"embed {backbone}{variant_suffix(grayscale, center)}", unit="batch"):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            f = encode(x.to(dev))
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        feats.append(f.cpu().numpy().astype(np.float32))
    X = np.concatenate(feats)
    if old_X is not None and len(old_ids):
        if old_X.shape[1] != X.shape[1]:
            raise ValueError(f"{out} holds {old_X.shape[1]}-d embeddings but {backbone} gives "
                             f"{X.shape[1]}-d ones; rerun with --force.")
        X = np.concatenate([old_X.astype(np.float32), X])
    _save(out, old_ids + todo, X)
    print(f"Saved {len(old_ids) + len(todo)} embeddings to {out} ({len(todo)} new)")
    return out
