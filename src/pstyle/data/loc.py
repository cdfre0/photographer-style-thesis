"""Library of Congress FSA/OWI black-and-white negatives (public domain).

Uses the loc.gov JSON API (https://www.loc.gov/apis/json-and-yaml/): any collection URL
returns JSON with `?fo=json`; `c` is results per page, `sp` the page, `fa` a facet filter.
No API key is needed, but rate limits are strict, so requests are spaced out.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from tqdm import tqdm

from pstyle.config import path, relative
from pstyle.data.download import download_file, get_json, session
from pstyle.data.manifest import make_label, update_manifest

API = "https://www.loc.gov/collections/{collection}/"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def best_image_url(urls: list[str]) -> str | None:
    """Pick the largest JPEG service image (LoC lists sizes as ...t.gif, ...r.jpg, ...v.jpg)."""
    jpgs = [u.split("#")[0] for u in urls if u.split("#")[0].lower().endswith(".jpg")]
    if not jpgs:
        return None
    for u in jpgs:
        if u.lower().endswith("v.jpg"):
            return u
    return jpgs[-1]


def item_id(item: dict) -> str | None:
    m = re.search(r"/item/([^/]+)/?$", item.get("id", "") or item.get("url", ""))
    return m.group(1) if m else None


def shoot_group(photographer: str, item: dict) -> str:
    """Proxy for an assignment: same photographer, same month, same place."""
    date = str(item.get("date", ""))[:7]
    loc = item.get("location") or [""]
    place = loc[0] if isinstance(loc, list) else str(loc)
    return f"{photographer}|{date}|{_norm(place)}"


def search_photographer(s, cfg: dict, name: str) -> list[dict]:
    lc = cfg["loc"]
    url = API.format(collection=lc["collection"])
    found, page = [], 1
    want = _norm(name)
    with tqdm(desc=f"search {name}", unit="item") as bar:
        while len(found) < lc["max_per_photographer"]:
            data = get_json(s, url, {"fo": "json", "c": 100, "sp": page, "fa": f"contributor:{name}"},
                            lc["request_delay_s"])
            results = data.get("results", [])
            for it in results:
                contributors = [_norm(c) for c in it.get("contributor", []) or []]
                if not any(want in c for c in contributors):
                    continue  # facet matched someone else, or a shared credit
                img = best_image_url(it.get("image_url", []) or [])
                iid = item_id(it)
                if img and iid:
                    found.append({**it, "_img": img, "_iid": iid})
                    bar.update(1)
            if not results or not (data.get("pagination") or {}).get("next"):
                break
            page += 1
            time.sleep(lc["request_delay_s"])
    return found[: lc["max_per_photographer"]]


def download(cfg: dict) -> None:
    s = session()
    lc = cfg["loc"]
    out = path(cfg, "raw_images") / "loc"
    rows = []
    for name in lc["photographers"]:
        items = search_photographer(s, cfg, name)
        print(f"{name}: {len(items)} items with images")
        for it in tqdm(items, desc=f"download {name}", unit="img"):
            dest = out / re.sub(r"[^a-z0-9]+", "_", name) / f"{it['_iid']}.jpg"
            existed = dest.exists()
            if not download_file(s, it["_img"], dest):
                continue
            if not existed:
                time.sleep(lc["download_delay_s"])
            title = it.get("title", "")
            rows.append({
                "image_id": f"loc_{it['_iid']}",
                "source": "loc",
                "photographer": name,
                "label": make_label("loc", name),
                "group": shoot_group(name, it),
                "path": relative(cfg, dest),
                "url": it.get("id", ""),
                "title": title if isinstance(title, str) else str(title),
                "date": str(it.get("date", "")),
            })
    # Records credited to two listed photographers would get two labels: drop them.
    counts = Counter(r["image_id"] for r in rows)
    shared = {i for i, n in counts.items() if n > 1}
    rows = [r for r in rows if r["image_id"] not in shared]
    if shared:
        print(f"Dropped {len(shared)} images credited to more than one listed photographer.")
    update_manifest(cfg, "loc", rows)
    print(f"Archive: {len(rows)} images in manifest.")
