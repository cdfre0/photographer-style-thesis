"""Make one clean, resized JPEG per image, used by every model and every LLM call.

Archive scans get their borders trimmed, so a model cannot learn the scanner or the
film edge instead of the photographer.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from pstyle.data.manifest import proc_path, raw_path, read_manifest


def trim_borders(img: Image.Image, max_frac: float = 0.12, dark: int = 50, light: int = 215,
                 extreme_frac: float = 0.8, flat_std: float = 6.0, run: int = 3) -> Image.Image:
    """Remove scan borders, film rebate, sprocket holes and negative numbers at the edges.

    A row/column counts as border if it is flat, or if at least `extreme_frac` of its pixels
    are near-black (<= dark) or near-white (>= light): a black frame with a white handwritten
    negative number, a white scan margin and a sprocket strip all look like that, while
    picture content rarely does. From each edge the crop goes inward until `run` content
    lines follow each other, at most `max_frac` of the side. Checked visually on FSA/OWI scans
    (2026-12-21); text written on the picture itself cannot be removed this way.
    """
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = g.shape

    def is_border(line: np.ndarray) -> bool:
        return line.std() < flat_std or ((line <= dark) | (line >= light)).mean() >= extreme_frac

    def edge(lines: np.ndarray, limit: int) -> int:
        flags = [is_border(lines[i]) for i in range(min(limit + run, len(lines)))]
        for i in range(limit):
            if not any(flags[i:i + run]):
                return i
        return limit

    top = edge(g, int(h * max_frac))
    bottom = edge(g[::-1], int(h * max_frac))
    left = edge(g.T, int(w * max_frac))
    right = edge(g.T[::-1], int(w * max_frac))
    if top + bottom >= h - 16 or left + right >= w - 16:
        return img
    return img.crop((left, top, w - right, h - bottom))


def inset(img: Image.Image, frac: float) -> Image.Image:
    if frac <= 0:
        return img
    w, h = img.size
    dx, dy = int(w * frac), int(h * frac)
    return img.crop((dx, dy, w - dx, h - dy))


def process_one(src, dest, max_side: int, quality: int, crop: bool, inset_frac: float) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if crop:
            im = inset(trim_borders(im), inset_frac)
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest, "JPEG", quality=quality)


def run(cfg: dict, force: bool = False) -> None:
    pc = cfg["preprocess"]
    m = read_manifest(cfg)
    failed = []
    for _, row in tqdm(m.iterrows(), total=len(m), desc="preprocess", unit="img"):
        dest = proc_path(cfg, row.image_id)
        if dest.exists() and not force:
            continue
        try:
            process_one(raw_path(cfg, row), dest, pc["max_side"], pc["jpeg_quality"],
                        row.source in pc["crop_borders_sources"], pc["inset_crop"])
        except Exception as e:  # corrupt download, unsupported format
            failed.append((row.image_id, str(e)))
    if failed:
        print(f"{len(failed)} images failed, e.g. {failed[:3]}. They are skipped later.")
