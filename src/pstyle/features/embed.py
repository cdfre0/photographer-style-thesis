"""Frozen image embeddings from CLIP, SigLIP (open_clip) or DINOv2 (Hugging Face).

Embeddings are computed once per backbone and cached as
    data/embeddings/<backbone>[_gray].npz   (ids, X: L2-normalised float32)
Every trained model and the deduplication step read these files.
"""
from __future__ import annotations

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
    def __init__(self, files: list[Path], preprocess, grayscale: bool):
        self.files, self.preprocess, self.gray = files, preprocess, grayscale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        if self.gray:
            img = img.convert("L").convert("RGB")
        return self.preprocess(img)


def emb_file(cfg: dict, backbone: str, grayscale: bool = False) -> Path:
    return path(cfg, "embeddings") / f"{backbone}{'_gray' if grayscale else ''}.npz"


def load_embeddings(cfg: dict, backbone: str, grayscale: bool = False) -> dict[str, np.ndarray]:
    f = emb_file(cfg, backbone, grayscale)
    if not f.exists():
        raise FileNotFoundError(f"{f} missing. Run `pstyle embed --backbone {backbone}` first.")
    d = np.load(f, allow_pickle=False)
    return dict(zip(d["ids"].tolist(), d["X"]))


@torch.no_grad()
def run(cfg: dict, backbone: str, grayscale: bool = False, batch_size: int = 64,
        force: bool = False) -> Path:
    out = emb_file(cfg, backbone, grayscale)
    if out.exists() and not force:
        print(f"{out} exists; use --force to recompute.")
        return out
    dev = device()
    encode, preprocess = load_backbone(cfg["backbones"][backbone], dev)
    m = read_manifest(cfg)
    ids = [i for i in m.image_id if proc_path(cfg, i).exists()]
    if len(ids) < len(m):
        print(f"Skipping {len(m) - len(ids)} images without a preprocessed file.")
    loader = DataLoader(ImageFiles([proc_path(cfg, i) for i in ids], preprocess, grayscale),
                        batch_size=batch_size, num_workers=0)
    feats = []
    for x in tqdm(loader, desc=f"embed {backbone}{' gray' if grayscale else ''}", unit="batch"):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            f = encode(x.to(dev))
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        feats.append(f.cpu().numpy().astype(np.float32))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(ids), X=np.concatenate(feats))
    print(f"Saved {len(ids)} embeddings to {out}")
    return out
