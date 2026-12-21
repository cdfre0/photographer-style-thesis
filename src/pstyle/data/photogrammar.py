"""FSA/OWI photographs: metadata from Photogrammar, images from the Library of Congress.

Replaces the loc.gov JSON search (now behind a Cloudflare bot check). Metadata comes from
Photogrammar's public CARTO SQL API (https://photogrammar.org, table `photogrammar_photos`,
~176k FSA/OWI photos); images are the LoC service JPEGs on tile.loc.gov. Rows keep the
source name `loc`, so pools and splits work unchanged.

Columns used
    photographer_name   "Dorothea Lange" (matched to config's "lange, dorothea", see match_name)
    loc_item_link       "fsa1997023406/PP"; the part before "/" is the stable item id
    call_number         "LC-USF33-011600" (35 mm strip) or "LC-USF34-012345" (one negative)
    photograph_type     "M1".."M5" = frame on a 35 mm strip; otherwise a format letter (D, E, C...)
    img_large_path      path under tile.loc.gov/storage-services/service/pnp/, "NA" if no scan
    img_medium_path, img_thumb_img
    year, month, state, county, city, caption

Image variants (cfg["loc"]["image_variant"])
    medium  ".../8a23471r.jpg"    640 px long side, ~40-180 KB, 0.2-0.9 s a file   (default)
    large   ".../8a23471v.jpg"   1024 px long side, ~0.2-0.35 MB. Files that LoC has not
            cached trickle at ~4 KB/s (one 268 KB file took > 60 s), so a full run is too slow.
    thumb   ".../8a23471_150px.jpg"
    Each variant is saved under its own file name (see image_dest), so files of another
    variant already on disk are never reused, and a run never mixes two resolutions.

Group (shoot) rule
    group = "<photographer>|<YYYY>|<state>": one photographer, one state, one year.
    35 mm negatives are filed as strips of up to five frames sharing a call number
    (LC-USF33-011600 + photograph_type M1..M5). A strip is too small to be a shoot: the
    strips filed next to it are usually the same afternoon, so a split by strip would leak.
    The year in a state stands in for the assignment, and every frame of a strip gets the
    strip's most common group, so a strip never straddles two groups.
    Why not the month: trips cross month boundaries, and frames without a month
    ("1939-??|Oregon") can be from the same trip as dated ones ("1939-08|Oregon"), so
    month groups let one trip land in two splits. A year in a state is coarse; it can still
    cut a trip that crosses New Year or a state line.
    Missing state -> "?"; missing year -> "cn:<series>:<number // 100>" (negatives were
    numbered in filing order, so 100 consecutive numbers ~ one shoot).

Sampling
    Up to max_per_photographer per photographer, deterministic for a given cfg["seed"]:
    round-robin over the photographer's groups (in shuffled order), and inside a group
    round-robin over strips, so the sample covers as many shoots as possible and seldom
    takes two frames of one strip. Images are downloaded interleaved across photographers,
    so an interrupted run still gives balanced, spread-out classes.

Excluded: rows without a scan ("NA"), colour transparencies (fsac/), repeated image paths
or item ids, and images credited to two of the listed photographers.

Config keys (cfg["loc"])
    photographers         names, "last, first" (case and punctuation do not matter)
    max_per_photographer
    download_delay_s      seconds between image requests (floor 0.5; LoC allows ~150/min)
    request_delay_s       seconds between SQL pages (optional, default 1)
    image_variant         medium | large | thumb (optional, default medium)
    metadata_cache        optional, default data/raw/photogrammar/metadata.csv
    manifest_every        optional, write the manifest after this many new images (default 100)
"""
from __future__ import annotations

import random
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import get_close_matches
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from pstyle.config import path, relative, resolve
from pstyle.data.download import download_file, get_json, session
from pstyle.data.manifest import make_label, update_manifest

SQL_API = "https://digitalscholarshiplab.cartodb.com/api/v2/sql"
TABLE = "photogrammar_photos"
IMAGE_BASE = "https://tile.loc.gov/storage-services/service/pnp/"
ITEM_URL = "https://www.loc.gov/pictures/item/{}/"
DEFAULT_CACHE = "data/raw/photogrammar/metadata.csv"
VARIANTS = {"large": "img_large_path", "medium": "img_medium_path", "thumb": "img_thumb_img"}
DEFAULT_VARIANT = "medium"    # "large" is too slow for files LoC has not cached (module docstring)
FIELDS = ["cartodb_id", "loc_item_link", "call_number", "photograph_type", "img_large_path",
          "img_medium_path", "img_thumb_img", "photographer_name", "country", "state", "county",
          "city", "longitude", "latitude", "vanderbilt_level1", "vanderbilt_level2",
          "vanderbilt_level3", "year", "month", "caption"]
PAGE_SIZE = 5000
MIN_DOWNLOAD_DELAY = 0.5      # never more than 120 image requests a minute
FAILS_BEFORE_PAUSE = 5        # consecutive failed downloads that suggest a rate limit or block
MAX_PAUSES = 4                # pauses of 1, 2, 4, 8 minutes, then give up (rerun later)
STRIP_TYPE = re.compile(r"^M\d+$")


# ---------------------------------------------------------------- names

def _tokens(name: str) -> list[str]:
    """'Wolcott, Marion Post' and 'Marion Post Wolcott' -> ['marion', 'post', 'wolcott']."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    if "," in name:
        last, first = name.split(",", 1)
        name = f"{first} {last}"
    return re.findall(r"[a-z]+", name.lower())


def match_name(name: str, candidates) -> str:
    """The Photogrammar name for a config name; raises if none or several fit."""
    want = _tokens(name)
    if not want:
        raise ValueError(f"Empty photographer name: {name!r}")
    full = [t for t in want if len(t) > 1]
    rules = [
        lambda t: t == want,                                   # same words, same order
        lambda t: sorted(t) == sorted(want),                   # same words
        lambda t: [x for x in t if len(x) > 1] == full,        # ignoring initials ("arthur s siegel")
        lambda t: t[-1] == want[-1] and set(full) <= set(t),   # same surname, given names a subset
    ]
    cands = [(c, _tokens(c)) for c in candidates if c and _tokens(c)]
    for rule in rules:
        hits = sorted({c for c, t in cands if rule(t)})
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Photographer {name!r} is ambiguous in Photogrammar: {hits}")
    close = get_close_matches(" ".join(want), [" ".join(t) for _, t in cands], n=5, cutoff=0.6)
    raise LookupError(f"Photographer {name!r} not found in Photogrammar. Close: {close}")


# ---------------------------------------------------------------- metadata

def _str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _sql(s, query: str, delay: float) -> list[dict]:
    return get_json(s, SQL_API, {"q": query}, delay).get("rows", [])


def list_photographers(s, delay: float) -> dict[str, int]:
    rows = _sql(s, f"SELECT photographer_name, count(*) AS n FROM {TABLE} "
                   "GROUP BY photographer_name ORDER BY n DESC", delay)
    return {r["photographer_name"]: int(r["n"]) for r in rows if r.get("photographer_name")}


def fetch_photographer(s, pg_name: str, delay: float) -> list[dict]:
    esc = pg_name.replace("'", "''")
    rows, offset = [], 0
    while True:
        page = _sql(s, f"SELECT {', '.join(FIELDS)} FROM {TABLE} WHERE photographer_name = '{esc}' "
                       f"ORDER BY cartodb_id LIMIT {PAGE_SIZE} OFFSET {offset}", delay)
        rows += [{k: _str(r.get(k)) for k in FIELDS} for r in page]
        if len(page) < PAGE_SIZE:
            return rows
        offset += PAGE_SIZE
        time.sleep(delay)


def cache_path(cfg: dict) -> Path:
    return resolve(cfg, cfg["loc"].get("metadata_cache", DEFAULT_CACHE))


def load_metadata(s, cfg: dict) -> tuple[pd.DataFrame, dict[str, str]]:
    """Raw metadata for the configured photographers, and config name -> Photogrammar name.

    Photographers already in the cache are not queried again.
    """
    lc = cfg["loc"]
    delay = float(lc.get("request_delay_s", 1.0))
    p = cache_path(cfg)
    df = (pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists()
          else pd.DataFrame(columns=FIELDS))
    cached = sorted(set(df.photographer_name))
    mapping, missing = {}, []
    for name in lc["photographers"]:
        try:
            mapping[name] = match_name(name, cached)
        except (LookupError, ValueError):
            missing.append(name)
    if missing:
        available = list_photographers(s, delay)
        for name in missing:
            mapping[name] = match_name(name, available)
        new = []
        for name in missing:
            rows = fetch_photographer(s, mapping[name], delay)
            print(f"metadata {name} -> {mapping[name]}: {len(rows)} records")
            new.append(pd.DataFrame(rows, columns=FIELDS))
            time.sleep(delay)
        df = pd.concat([d for d in [df, *new] if len(d)] or [df], ignore_index=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
    taken = Counter(mapping.values())
    if clash := [n for n, pg in mapping.items() if taken[pg] > 1]:
        raise ValueError(f"Config names {clash} map to the same Photogrammar photographer")
    return df, mapping


# ---------------------------------------------------------------- groups and sampling

def _cn_block(call_number: str) -> str:
    nums = re.findall(r"\d{4,}", call_number)
    if not nums:
        return "cn:?"
    series = call_number[: call_number.rfind(nums[-1])].rstrip("-")
    return f"cn:{series}:{int(nums[-1]) // 100}"


def year_month(r: dict) -> str:
    y, m = r.get("year", ""), r.get("month", "")
    if not y:
        return ""
    return f"{int(float(y)):04d}-{int(float(m)):02d}" if m else f"{int(float(y)):04d}"


def trip_group(photographer: str, r: dict) -> str:
    """Shoot proxy before strip harmonisation: photographer|year|state (module docstring)."""
    if not r.get("year"):
        return f"{photographer}|{_cn_block(r.get('call_number', ''))}"
    return f"{photographer}|{int(float(r['year'])):04d}|{r.get('state') or '?'}"


def _harmonise_strips(items: list[dict]) -> None:
    """All frames of a 35 mm strip get the strip's most common group (ties: a complete one)."""
    strips = defaultdict(list)
    for it in items:
        if STRIP_TYPE.match(it.get("photograph_type", "")):
            strips[it["_strip"]].append(it)
    for frames in strips.values():
        counts = Counter(f["_group"] for f in frames)
        if len(counts) > 1:
            best = max(sorted(counts), key=lambda g: (counts[g], "?" not in g and "|cn:" not in g))
            for f in frames:
                f["_group"] = best


def candidates(df: pd.DataFrame, mapping: dict[str, str], variant: str) -> dict[str, list[dict]]:
    """Downloadable records per config name, with item id, image path, strip and group."""
    col = VARIANTS[variant]
    df = df[df.photographer_name.isin(set(mapping.values()))]
    ok = ~df[col].str.strip().str.upper().isin(["", "NA"]) & ~df[col].str.startswith("fsac/")
    df = df[ok]
    credits = df.groupby(col).photographer_name.nunique()
    shared = set(credits[credits > 1].index)
    if shared:
        print(f"Dropped {len(shared)} images credited to more than one listed photographer.")
    out = {}
    for name, pg in mapping.items():
        items, seen_paths, seen_ids = [], set(), set()
        for r in df[df.photographer_name == pg].sort_values("loc_item_link").to_dict("records"):
            img, iid = r[col].strip(), r["loc_item_link"].split("/")[0].strip()
            if not iid or img in shared or img in seen_paths or iid in seen_ids:
                continue
            seen_paths.add(img)
            seen_ids.add(iid)
            items.append({**r, "_name": name, "_iid": iid, "_img": img,
                          "_strip": r["call_number"] or iid, "_group": trip_group(name, r)})
        _harmonise_strips(items)
        out[name] = items
    return out


def _round_robin(lists: list[list]) -> list:
    out = []
    for i in range(max(map(len, lists), default=0)):
        out.extend(lst[i] for lst in lists if i < len(lst))
    return out


def sample_spread(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Up to k items, round-robin over groups, and over strips inside each group."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    for it in sorted(items, key=lambda it: it["_iid"]):
        groups[it["_group"]][it["_strip"]].append(it)
    queues = []
    for g in sorted(groups):
        strips = [groups[g][s] for s in sorted(groups[g])]
        for st in strips:
            rng.shuffle(st)
        rng.shuffle(strips)
        queues.append(_round_robin(strips))
    rng.shuffle(queues)
    return _round_robin(queues)[:k]


# ---------------------------------------------------------------- download

def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def image_dest(cfg: dict, it: dict, variant: str) -> Path:
    """<raw_images>/loc/<photographer>/<item id><suffix>.jpg, one file name per variant.

    large keeps the bare name of earlier runs ("fsa2000052143.jpg"); the others get
    "_medium" / "_thumb". A large file on disk therefore never counts as a medium image.
    """
    suffix = "" if variant == "large" else f"_{variant}"
    return path(cfg, "raw_images") / "loc" / _slug(it["_name"]) / f"{it['_iid']}{suffix}.jpg"


# Rights statement of the FSA/OWI Black-and-White Negatives collection (Library of Congress).
LOC_RIGHTS = "No known restrictions on publication (LoC FSA/OWI)"


def manifest_row(cfg: dict, it: dict, dest: Path) -> dict:
    return {
        "image_id": f"loc_{it['_iid']}",
        "source": "loc",
        "photographer": it["_name"],
        "label": make_label("loc", it["_name"]),
        "group": it["_group"],
        "path": relative(cfg, dest),
        "url": ITEM_URL.format(it["loc_item_link"].strip("/")),
        "title": (it.get("caption") or "")[:300],
        "date": year_month(it),
        "license": LOC_RIGHTS,
    }


class _Throttle:
    """At most one request start per `interval` seconds, shared by all download threads."""

    def __init__(self, interval: float):
        self.interval, self.last = interval, None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:          # held while sleeping: request starts are serialised
            if self.last is not None:
                left = self.interval - (time.monotonic() - self.last)
                if left > 0:
                    time.sleep(left)
            self.last = time.monotonic()

    def pause(self, seconds: float) -> None:
        """Delay the next request start by `seconds` (after repeated failures)."""
        with self._lock:
            self.last = time.monotonic() + seconds


def download(cfg: dict) -> None:
    lc = cfg["loc"]
    variant = lc.get("image_variant", DEFAULT_VARIANT)
    if variant not in VARIANTS:
        raise ValueError(f"image_variant must be one of {list(VARIANTS)}, not {variant!r}")
    s = session()
    df, mapping = load_metadata(s, cfg)
    pool = candidates(df, mapping, variant)

    samples = []
    for name, items in pool.items():
        rng = random.Random(f"{cfg.get('seed', 0)}|{name}")
        picked = sample_spread(items, int(lc["max_per_photographer"]), rng)
        print(f"{name} ({mapping[name]}): {len(items)} images in {len({i['_group'] for i in items})} "
              f"groups; sampled {len(picked)} from {len({i['_group'] for i in picked})} groups")
        samples.append(picked)
    queue = _round_robin(samples)

    dests = {it["_iid"]: image_dest(cfg, it, variant) for it in queue}
    present = {i for i, d in dests.items() if d.exists() and d.stat().st_size > 0}

    def write() -> None:
        rows = [manifest_row(cfg, it, dests[it["_iid"]]) for it in queue if it["_iid"] in present]
        update_manifest(cfg, "loc", rows)

    throttle = _Throttle(max(float(lc.get("download_delay_s", 1.0)), MIN_DOWNLOAD_DELAY))
    every = int(lc.get("manifest_every", 100))
    workers = max(1, int(lc.get("download_workers", 6)))
    todo = [it for it in queue if it["_iid"] not in present]
    print(f"{len(present)} of {len(queue)} images already on disk; {len(todo)} to download "
          f"with {workers} parallel connection(s).")
    # Parallel connections because LoC serves a few files very slowly (~60 s each); the
    # throttle still caps request starts, so the rate limit is respected.
    lock, stop = threading.Lock(), threading.Event()
    state = {"new": 0, "fails": 0, "pauses": 0}
    local = threading.local()

    def fetch(it) -> None:
        if stop.is_set():
            return
        if not hasattr(local, "s"):
            local.s = session()
        throttle.wait()
        if stop.is_set():
            return
        ok = download_file(local.s, IMAGE_BASE + it["_img"], dests[it["_iid"]])
        with lock:
            if ok:
                state["fails"] = 0
                present.add(it["_iid"])
                state["new"] += 1
                if state["new"] % every == 0:
                    write()
                return
            state["fails"] += 1
            if state["fails"] % FAILS_BEFORE_PAUSE == 0:
                state["pauses"] += 1
                if state["pauses"] > MAX_PAUSES:
                    tqdm.write("Too many failed downloads in a row: LoC may be blocking "
                               "(it blocks for an hour). Stopping; rerun later to resume.")
                    stop.set()
                    return
                minutes = 2 ** (state["pauses"] - 1)
                tqdm.write(f"{state['fails']} downloads failed in a row; pausing {minutes} min "
                           "(rate limit?)")
                throttle.pause(60 * minutes)

    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [ex.submit(fetch, it) for it in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="download", unit="img"):
            fut.result()
    finally:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)
        with lock:
            write()
    got = Counter(it["_name"] for it in queue if it["_iid"] in present)
    for name in pool:
        print(f"  {name}: {got[name]}")
    print(f"Archive: {sum(got.values())} of {len(queue)} sampled images in manifest.")
