"""Import your own photos (and consenting friends') from a folder tree.

    data/raw/own/<photographer>/<shoot>/<image>.jpg

Each shoot folder becomes one split group, so a shoot is never in both train and test.
Images placed directly under <photographer>/ go into one group per photographer and
trigger a warning, because that hides shoot boundaries.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from pstyle.config import relative, resolve
from pstyle.data.manifest import make_label, update_manifest

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _id(rel: str) -> str:
    return "own_" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]


def import_photos(cfg: dict) -> None:
    root_dir = resolve(cfg, cfg["own"]["root"])
    if not root_dir.exists():
        raise FileNotFoundError(f"Create {root_dir}/<photographer>/<shoot>/ and put photos there.")
    rows = []
    for person in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        loose = 0
        for f in sorted(person.rglob("*")):
            if f.suffix.lower() not in EXTS or not f.is_file():
                continue
            parts = f.relative_to(person).parts
            shoot = parts[0] if len(parts) > 1 else "_loose"
            loose += shoot == "_loose"
            rel = relative(cfg, f)
            rows.append({
                "image_id": _id(rel),
                "source": "own",
                "photographer": person.name,
                "label": make_label("own", person.name),
                "group": f"{person.name}|{shoot}",
                "path": rel,
                "title": f.stem,
            })
        n = sum(r["photographer"] == person.name for r in rows)
        shoots = len({r["group"] for r in rows if r["photographer"] == person.name})
        print(f"{person.name}: {n} photos in {shoots} shoots")
        if loose:
            print(f"  warning: {loose} photos are not inside a shoot folder")
    update_manifest(cfg, "own", rows)
    print(f"Own photos: {len(rows)} images in manifest.")
