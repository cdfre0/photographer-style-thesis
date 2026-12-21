"""Wikimedia Commons "Quality images by user" (contemporary photographers, CC licences).

Source
    https://commons.wikimedia.org/wiki/Category:Quality_images_by_user. Each subcategory
    ("Quality images by <user>", also spelt "Quality Images by User:<user>",
    "<user>'s quality images", ...) holds the Quality Images (QI) of one Commons user. QI must
    be the nominator's or uploader's own work, so the uploader is the photographer. This is
    checked, not assumed: see the selection rule.

API (https://commons.wikimedia.org/w/api.php, read-only, unauthenticated, serial requests)
    1. Subcategories and their file counts: generator=categorymembers&gcmtype=subcat
       &prop=categoryinfo, 500 per request (about 2 requests for about 650 subcategories).
    2. Files of a category, if it has at most `max_listed` files:
       generator=categorymembers&gcmtype=file&prop=imageinfo&iiprop=url|timestamp|user|
       extmetadata|size|mime&iiurlwidth=<thumb_width>, 50 files per request. The API scales
       at most 50 images per request. The thumbnail URL comes back with the metadata.
       Larger categories: list all members cheaply (list=categorymembers, 500 per request),
       draw a seeded uniform random sample of `max_listed` page ids, then fetch imageinfo
       for those ids, 50 per request. Title or upload order is never used for sampling,
       because file titles often start with a place name or a date.
    Every request carries maxlag=5. maxlag/ratelimited errors and HTTP 429/5xx are retried
    with exponential backoff. HTTP 429/5xx honour Retry-After (see download.get_json).

Rate limits (checked 2026-12)
    https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits: clients with "no identifying
    characteristics other than IP address" get 10 requests/min, and unauthenticated bots
    whose User-Agent carries contact information (an e-mail or a full URL) get 200/min. Our
    User-Agent deliberately carries no personal contact, so we plan for the 10/min tier:
    request_delay_s defaults to 7 s (at most about 8.5 API requests/min), strictly
    serial. Thumbnails come from upload.wikimedia.org, where the Robot policy
    (https://wikitech.wikimedia.org/wiki/Robot_policy) allows a concurrency of 2 and
    25 Mbps. We download one at a time with download_delay_s between files. The delay doubles
    after each failed download, and the run stops after 20 failures in a row. 960 px is one
    of the standard thumbnail steps. Non-standard widths are rate-limited.

Photographer selection (deterministic given cfg["seed"])
    1. Candidates: subcategories with >= min_images files (categoryinfo), minus `exclude`,
       minus names that look like bots, organisations or events. The pattern NON_PERSON
       matches the word "bot" ("Upload bot") or a "Bot" token at the end of a CamelCase
       name ("XyzBot"), words like museum, archive, project, wikimedia, or a year such as
       2016. Names that merely contain such letters ("Talbot", "Abbot", "Archivaldo") pass.
    2. Order: `include` entries first, in the given order. Then the remaining candidates,
       sorted by title and shuffled with the seed. No popularity or quality ranking is used.
       Subject diversity cannot be measured from metadata, so it is not part of the rule.
    3. Each candidate in turn is listed (all files, or the random sample above). It is
       accepted if:
       - one uploader made >= min_uploader_share (0.9) of the listed files. That uploader's
         account name becomes the photographer, and files by anyone else are dropped;
       - >= min_jpeg_share (0.8) of the listed files are image/jpeg, so the user mostly
         uploads photographs and not SVG or PNG diagrams, maps or renders;
       - >= min_images files are eligible (see image filters: a file without a capture
         date is not eligible, so it counts neither here nor below);
       - the eligible files have >= min_dates (3) distinct capture dates;
       - the account name is not excluded, does not look like a bot or organisation, and
         was not already selected through another of its categories.
    4. Stop after n_photographers acceptances. Every evaluated candidate and its counts is
       written to candidates.csv, and the accepted ones to selected.csv.

Image filters
    image/jpeg only. Long side >= min_long_side (800 px). Aspect ratio (long/short) <=
    max_aspect (3; wider is treated as a panorama). Must have a thumbnail URL. Must have a
    capture date to the day (see below). Files without one are dropped, not grouped by
    upload date: an undated frame would form a group of its own (its upload day) and could
    land in test while the rest of its shoot is in train.

Shoot groups and sampling
    group = "<user>|<capture date>". The capture date is DateTimeOriginal from extmetadata
    (EXIF, or the date on the file page), read as YYYY-MM-DD: also when written as
    "YYYY:MM:DD", inside a <time datetime=...> tag, or as "17 September 2012" /
    "September 17, 2012" ("Taken on ..."). A year or a month alone ("2013", "2012-08") is
    not a capture date. Up to max_per_photographer images are drawn round-robin over the
    groups: the groups are put in seeded random order, then one image is taken per group per
    pass. A photographer with 300+ shoot days therefore contributes at most one image per day.

Files (cache_dir, default data/raw/commons; reruns make no API requests)
    subcategories.json      subcategory titles, page ids, file counts
    members_<pageid>.json   full member list of a large category (ids, titles)
    files_<pageid>.json     compact imageinfo records of the listed files
    candidates.csv          every evaluated candidate: counts and accept/reject status
    selected.csv            the accepted photographers, with their counts
    images.csv              attribution for every downloaded image: Artist, licence,
                            licence URL, original URL, file page, sizes, dates

The images (CC BY / CC BY-SA, mostly) may be used for research. Publish file page URLs and
attribution, not the images themselves.
"""
from __future__ import annotations

import datetime
import html
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from pstyle.config import path, relative, resolve
from pstyle.data.download import download_file, get_json, session
from pstyle.data.manifest import make_label, update_manifest

API = "https://commons.wikimedia.org/w/api.php"
# Generic on purpose: no personal name or e-mail.
USER_AGENT = "pstyle-thesis-research/0.1 (academic research; https://commons.wikimedia.org)"
MAXLAG = 5
BATCH = 50                      # imageinfo with iiurlwidth: at most 50 scaled images per request
LIST_BATCH = 500                # list=categorymembers limit for unauthenticated clients
IIPROP = "url|timestamp|user|extmetadata|size|mime"
EXTMETA = "DateTimeOriginal|LicenseShortName|LicenseUrl|Artist|ObjectName"

DEFAULTS = {
    "parent_category": "Quality images by user",
    "n_photographers": 25,
    "min_images": 150,
    "max_per_photographer": 300,
    "thumb_width": 960,
    "request_delay_s": 7.0,
    "download_delay_s": 1.0,
    "exclude": [],
    "include": [],
    "max_listed": 1000,
    "min_jpeg_share": 0.8,
    "min_uploader_share": 0.9,
    "min_dates": 3,
    "min_long_side": 800,
    "max_aspect": 3.0,
    "manifest_every": 100,
    "cache_dir": "data/raw/commons",
}

# Bots, organisations and events. Whole words or clear endings only, so that personal names
# such as "Talbot", "Abbot" or "Archivaldo" are not caught.
NON_PERSON = re.compile(r"""
      (?<![^\W_])bot(?![a-z])               # the word bot: "Upload bot", "Some_bot", "bot-7"
    | (?-i:[a-z0-9]Bot)(?![a-z])            # CamelCase Bot token at a word end: "XyzBot", "XyzBot2"
    | \b(?:19|20)\d\d\b                     # a year: "Kellergassen 2016"
    | archiv(?:e|es|o|os|io|i)?(?![a-z])    # Archive(s), Archivo, Archivio, Bundesarchiv
    | museum | librar | bibliot | foundation | stiftung | agency | ministry | government
    | universit | institut | project | projekt | wiki\s?loves | wikimedia | association
    | verein | society | collection | kellergassen
""", re.I | re.X)
NAME_PATTERNS = [
    re.compile(r"(?i)^Category:(?:QI|Quality) images? (?:taken )?(?:by|from) (?:User:)?(.+)$"),
    re.compile(r"(?i)^Category:(?:User:)?(.+?)'s quality images$"),
    re.compile(r"(?i)^Category:(?:Photographs|Files) by (?:User:)?(.+?)/(?:Quality images|QI)$"),
    re.compile(r"(?i)^Category:(?:User:)?(.+?)\s*[-/]\s*(?:Quality images|Qualitätsbilder).*$"),
]
DATE_RE = re.compile(r"((?:18|19|20)\d\d)[-:./](\d\d)[-:./](\d\d)")
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
_MONTH = "(" + "|".join(MONTHS) + ")"
TEXT_DATE_RE = re.compile(rf"(?i)\b(\d{{1,2}})\s+{_MONTH}\s+((?:18|19|20)\d\d)\b"   # 17 September 2012
                          rf"|\b{_MONTH}\s+(\d{{1,2}}),?\s+((?:18|19|20)\d\d)\b")  # September 17, 2012
NO_DATE = "no capture date"
TIME_TAG_RE = re.compile(r'datetime="([^"]+)"')


def settings(cfg: dict) -> dict:
    c = {**DEFAULTS, **(cfg.get("commons") or {})}
    c["exclude"] = list(c.get("exclude") or [])
    c["include"] = list(c.get("include") or [])
    return c


# ---------------------------------------------------------------- HTTP

class Api:
    """Serial, throttled MediaWiki API client (one request per `delay` seconds)."""

    def __init__(self, s: requests.Session, delay: float, retries: int = 8):
        self.s, self.delay, self.retries = s, float(delay), retries
        self.calls = 0
        self._last = float("-inf")

    def query(self, params: dict) -> dict:
        p = {"action": "query", "format": "json", "formatversion": 2, "maxlag": MAXLAG, **params}
        for attempt in range(self.retries):
            wait = self._last + self.delay - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                data = get_json(self.s, API, p, max(self.delay, 5.0))
            except (requests.ConnectionError, requests.Timeout) as e:
                print(f"commons API: {e!r}; retrying")
                data = {"error": {"code": "network"}}
            finally:
                self._last = time.monotonic()
                self.calls += 1
            err = data.get("error") or {}
            if err.get("code") in ("maxlag", "ratelimited", "network"):
                time.sleep(min(300.0, max(5.0, self.delay) * 2 ** attempt))
                continue
            if err:
                raise RuntimeError(f"Commons API error {err.get('code')}: {err.get('info')}")
            return data
        raise RuntimeError("Commons API kept reporting lag or rate limiting; try again later.")


def query_pages(api: Api, params: dict) -> list[dict]:
    """All pages of a (generator) query, following continuation; sorted by page id."""
    pages: dict[int, dict] = {}
    cont: dict = {}
    while True:
        data = api.query({**params, **cont})
        for pg in (data.get("query") or {}).get("pages", []):
            if "pageid" not in pg:
                continue  # missing / invalid page
            old = pages.get(pg["pageid"], {})
            if old.get("imageinfo") and not pg.get("imageinfo"):
                continue  # a continuation batch that only repeats the page
            pages[pg["pageid"]] = {**old, **pg}
        if "continue" not in data:
            return [pages[k] for k in sorted(pages)]
        cont = data["continue"]


def list_members(api: Api, title: str) -> list[dict]:
    """All file members of a category, ids and titles only (500 per request)."""
    out: list[dict] = []
    cont: dict = {}
    params = {"list": "categorymembers", "cmtitle": title, "cmtype": "file",
              "cmlimit": LIST_BATCH, "cmprop": "ids|title"}
    while True:
        data = api.query({**params, **cont})
        out += [{"pageid": m["pageid"], "title": m["title"]}
                for m in (data.get("query") or {}).get("categorymembers", [])]
        if "continue" not in data:
            return sorted(out, key=lambda m: m["pageid"])
        cont = data["continue"]


def imageinfo_params(c: dict) -> dict:
    return {"prop": "imageinfo", "iiprop": IIPROP, "iiurlwidth": int(c["thumb_width"]),
            "iiextmetadatafilter": EXTMETA, "iiextmetadatalanguage": "en"}


# ---------------------------------------------------------------- cache

def _plain(html_text: str) -> str:
    import html
    return html.unescape(re.sub(r"<[^>]+>", " ", html_text or "")).strip()


def not_own_photographs(cfg: dict) -> dict[str, str]:
    """image_id -> reason, for downloaded files that are probably not the uploader's own
    photograph. Applied when splitting (the files stay on disk and in the manifest).

    - Artist field names someone else. A file is the uploader's own if its Artist (HTML
      removed) contains the username, "own work", or one of the uploader's *author names*:
      Artist values found on >= `author_share_min` of that uploader's files (their real name
      or alias, e.g. user Jakubhal = "Jakub Hałun"). "Quality images by <user>" categories can
      hold photos the user only nominated (seen: 14 of Wilfredor's 300).
    - Licence in `exclude_licences` ("Public domain"): on Commons this mostly marks
      reproductions of old paintings, maps and documents (PD-Art, PD-old), whose look is the
      original artist's, not the photographer's. A few self-released photos are lost with them.
    """
    c = cfg.get("commons") or {}
    f = resolve(cfg, c.get("cache_dir", "data/raw/commons")) / "images.csv"
    if not f.exists():
        return {}
    t = pd.read_csv(f, dtype=str, keep_default_na=False)
    t["artist_txt"] = t.artist.map(_plain)
    share_min = float(c.get("author_share_min", 0.05))
    bad_lic = set(c.get("exclude_licences", ["Public domain"]))
    out: dict[str, str] = {}
    for user, g in t.groupby("photographer"):
        shares = g.artist_txt.value_counts(normalize=True)
        names = [a.lower() for a, s in shares.items() if a and s >= share_min]
        keys = [user.lower(), user.replace("_", " ").lower(), "own work", *names]
        for iid, art, lic in zip(g.image_id, g.artist_txt.str.lower(), g.license):
            if lic in bad_lic:
                out[iid] = f"licence '{lic}': likely a reproduction or scan, not a photograph"
            elif not any(k in art for k in keys):
                out[iid] = f"Artist field names someone else ({art[:60] or 'empty'})"
    return out


def cache_dir(cfg: dict, c: dict) -> Path:
    d = resolve(cfg, c["cache_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _save(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=0), encoding="utf-8")
    tmp.replace(p)


def subcategories(api: Api, cfg: dict, c: dict) -> list[dict]:
    p = cache_dir(cfg, c) / "subcategories.json"
    cached = _load(p)
    if cached and cached.get("parent") == c["parent_category"]:
        return cached["subcategories"]
    pages = query_pages(api, {"generator": "categorymembers",
                              "gcmtitle": f"Category:{c['parent_category']}",
                              "gcmtype": "subcat", "gcmlimit": LIST_BATCH,
                              "prop": "categoryinfo"})
    subs = [{"title": pg["title"], "pageid": pg["pageid"],
             "files": int((pg.get("categoryinfo") or {}).get("files", 0))} for pg in pages]
    _save(p, {"parent": c["parent_category"], "fetched": time.strftime("%Y-%m-%d"),
              "subcategories": subs})
    return subs


def file_record(pg: dict) -> dict | None:
    """Compact record of one file page with imageinfo (None if there is no imageinfo)."""
    ii = (pg.get("imageinfo") or [None])[0]
    if not ii:
        return None
    em = ii.get("extmetadata") or {}

    def meta(k: str) -> str:
        return str((em.get(k) or {}).get("value", "") or "").strip()

    return {
        "pageid": int(pg["pageid"]), "title": pg.get("title", ""), "user": ii.get("user", ""),
        "timestamp": ii.get("timestamp", ""), "mime": ii.get("mime", ""),
        "width": int(ii.get("width") or 0), "height": int(ii.get("height") or 0),
        "size": int(ii.get("size") or 0), "url": ii.get("url", ""),
        "descriptionurl": ii.get("descriptionurl", ""), "thumburl": ii.get("thumburl", ""),
        "thumbwidth": int(ii.get("thumbwidth") or 0), "thumbheight": int(ii.get("thumbheight") or 0),
        "datetime_original": meta("DateTimeOriginal"), "license": meta("LicenseShortName"),
        "license_url": meta("LicenseUrl"), "artist": meta("Artist"), "object_name": meta("ObjectName"),
    }


def list_files(api: Api, cfg: dict, c: dict, cat: dict) -> list[dict]:
    """File records of one category: all files, or a seeded random sample of max_listed."""
    d = cache_dir(cfg, c)
    big = cat["files"] > c["max_listed"]
    sig = {"thumb_width": int(c["thumb_width"]), "extmeta": EXTMETA,
           "sample": [int(c["max_listed"]), cfg.get("seed")] if big else None}
    p = d / f"files_{cat['pageid']}.json"
    cached = _load(p)
    if cached and cached.get("params") == sig:
        return cached["files"]

    if not big:
        pages = query_pages(api, {"generator": "categorymembers", "gcmtitle": cat["title"],
                                  "gcmtype": "file", "gcmlimit": BATCH, **imageinfo_params(c)})
        sampled_from = len(pages)
    else:
        mp = d / f"members_{cat['pageid']}.json"
        members = _load(mp)
        if members is None:
            members = list_members(api, cat["title"])
            _save(mp, members)
        ids = sorted(m["pageid"] for m in members)
        rng = random.Random(f"{cfg.get('seed')}|{cat['title']}")
        ids = sorted(rng.sample(ids, min(len(ids), int(c["max_listed"]))))
        pages = []
        for i in range(0, len(ids), BATCH):
            pages += query_pages(api, {"pageids": "|".join(map(str, ids[i:i + BATCH])),
                                       **imageinfo_params(c)})
        sampled_from = len(members)
    files = [r for r in map(file_record, pages) if r]
    _save(p, {"category": cat["title"], "params": sig, "fetched": time.strftime("%Y-%m-%d"),
              "members": sampled_from, "files": files})
    return files


# ---------------------------------------------------------------- rules

def category_name(title: str) -> str:
    for pat in NAME_PATTERNS:
        if m := pat.match(title):
            return m.group(1).strip()
    return title.removeprefix("Category:").strip()


def _key(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip().casefold().removeprefix("user:")


def matches(entry: str, *names: str) -> bool:
    e = _key(entry.removeprefix("Category:"))
    return any(e == _key(n.removeprefix("Category:")) for n in names if n)


def looks_non_person(name: str) -> bool:
    return bool(NON_PERSON.search(name or ""))


def parse_date(s: str) -> str:
    """YYYY-MM-DD from an EXIF-ish, HTML or English text date, '' if there is none."""
    if not s:
        return ""
    if m := TIME_TAG_RE.search(s):
        s = m.group(1)
    if m := DATE_RE.search(s):
        y, mo, d = m.groups()
    elif m := TEXT_DATE_RE.search(plain(s)):
        d1, mon1, y1, mon2, d2, y2 = m.groups()
        y, d = y1 or y2, f"{int(d1 or d2):02d}"
        mo = f"{MONTHS.index((mon1 or mon2).lower()) + 1:02d}"
    else:
        return ""
    try:
        return datetime.date(int(y), int(mo), int(d)).isoformat()   # rejects 2012-00-00, Feb 31
    except ValueError:
        return ""


def capture_date(rec: dict) -> tuple[str, str]:
    """(date, source): DateTimeOriginal if parseable, else the upload date.

    The upload date is for reporting only: such files are not eligible (reject_reason).
    """
    d = parse_date(rec.get("datetime_original", ""))
    return (d, "exif") if d else (str(rec.get("timestamp", ""))[:10], "upload")


def shoot_group(user: str, rec: dict) -> str:
    """<user>|<capture date>. Never the upload date: see "Image filters" above."""
    date, source = capture_date(rec)
    if source != "exif":
        raise ValueError(f"{rec.get('title') or rec.get('pageid')} has no capture date, so no "
                         "shoot group; it should have been dropped by reject_reason")
    return f"{user}|{date}"


def reject_reason(rec: dict, c: dict, user: str | None = None) -> str:
    """Why a file is not eligible ('' = eligible)."""
    if user is not None and rec.get("user") != user:
        return "other uploader"
    if rec.get("mime") != "image/jpeg":
        return "not jpeg"
    w, h = int(rec.get("width") or 0), int(rec.get("height") or 0)
    if min(w, h) <= 0:
        return "no size"
    if max(w, h) < c["min_long_side"]:
        return "too small"
    if max(w, h) / min(w, h) > c["max_aspect"]:
        return "panorama"
    if not rec.get("thumburl"):
        return "no thumbnail"
    if not parse_date(rec.get("datetime_original", "")):
        return NO_DATE          # last, so exif_date_share can be computed among the rest
    return ""


def clean_url(u: str) -> str:
    """Drop the utm_* tracking parameters the API appends to file URLs."""
    base, _, query = (u or "").partition("?")
    keep = [q for q in query.split("&") if q and not q.startswith("utm_")]
    return base + ("?" + "&".join(keep) if keep else "")


def plain(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


# exif_date_share: among the uploader's files that pass every other filter, the share with a
# capture date (the others are dropped). eligible, n_dates, artist_match_share: eligible files.
STATS_COLUMNS = ["order", "category", "category_pageid", "name", "user", "category_files",
                 "listed", "uploader_share", "jpeg_share", "eligible", "n_dates",
                 "exif_date_share", "artist_match_share", "status"]


def evaluate(cat: dict, files: list[dict], c: dict, trusted: bool = False) -> tuple[dict, list[dict]]:
    """Apply the selection rule to one category. Returns (stats, eligible files).

    trusted: the category was named in `include`, so the bot/organisation name check is skipped.
    """
    name = category_name(cat["title"])
    st = {"order": -1, "category": cat["title"], "category_pageid": cat["pageid"], "name": name,
          "user": "", "category_files": cat["files"], "listed": len(files), "uploader_share": 0.0,
          "jpeg_share": 0.0, "eligible": 0, "n_dates": 0, "exif_date_share": 0.0,
          "artist_match_share": 0.0, "status": ""}
    if not files:
        st["status"] = "no files listed"
        return st, []
    user, n_user = Counter(f["user"] for f in files).most_common(1)[0]
    st["user"] = user
    st["uploader_share"] = round(n_user / len(files), 3)
    st["jpeg_share"] = round(sum(f["mime"] == "image/jpeg" for f in files) / len(files), 3)
    reasons = [reject_reason(f, c, user) for f in files]
    eligible = [f for f, r in zip(files, reasons) if not r]
    if usable := sum(r in ("", NO_DATE) for r in reasons):
        st["exif_date_share"] = round(len(eligible) / usable, 3)
    st["eligible"] = len(eligible)
    st["n_dates"] = len({capture_date(f)[0] for f in eligible})
    if eligible:
        keys = {_key(user), _key(name)}
        st["artist_match_share"] = round(
            sum(any(k in _key(plain(f["artist"])) for k in keys) for f in eligible) / len(eligible), 3)
    if any(matches(e, user) for e in c["exclude"]):
        st["status"] = "excluded"
    elif not trusted and looks_non_person(user):
        st["status"] = "uploader looks like a bot/organisation"
    elif st["uploader_share"] < c["min_uploader_share"]:
        st["status"] = f"uploader share < {c['min_uploader_share']}"
    elif st["jpeg_share"] < c["min_jpeg_share"]:
        st["status"] = f"jpeg share < {c['min_jpeg_share']}"
    elif st["eligible"] < c["min_images"]:
        st["status"] = f"eligible < {c['min_images']}"
    elif st["n_dates"] < c["min_dates"]:
        st["status"] = f"capture dates < {c['min_dates']}"
    else:
        st["status"] = "selected"
    return st, eligible


def candidates(subcats: list[dict], c: dict, seed) -> list[dict]:
    """Candidate categories in evaluation order: include first, then seeded shuffle."""
    pool = []
    for s in subcats:
        name = category_name(s["title"])
        if s["files"] < c["min_images"]:
            continue
        if any(matches(e, s["title"], name) for e in c["exclude"]):
            continue
        if looks_non_person(name):
            continue
        pool.append(s)
    pool.sort(key=lambda s: s["title"])
    first = []
    for e in c["include"]:
        hit = [s for s in subcats if matches(e, s["title"], category_name(s["title"]))]
        if not hit:
            print(f"commons: include entry {e!r} matches no subcategory of {c['parent_category']}")
        first += [s for s in hit if s not in first]
    rest = [s for s in pool if s not in first]
    random.Random(f"{seed}|commons-order").shuffle(rest)
    return first + rest


def select_photographers(api: Api, cfg: dict, c: dict) -> list[tuple[dict, list[dict]]]:
    """Evaluate candidates in order until n_photographers pass. Returns (stats, eligible)."""
    subs = subcategories(api, cfg, c)
    order = candidates(subs, c, cfg.get("seed"))
    print(f"commons: {len(subs)} subcategories, {len(order)} candidates with >= "
          f"{c['min_images']} files")
    chosen, evaluated, users = [], [], set()
    want = int(c["n_photographers"])
    for cat in order:
        if len(chosen) >= want:
            break
        trusted = any(matches(e, cat["title"], category_name(cat["title"])) for e in c["include"])
        st, eligible = evaluate(cat, list_files(api, cfg, c, cat), c, trusted)
        if st["status"] == "selected" and st["user"] in users:
            st["status"] = "duplicate user (another category already selected)"
        if st["status"] == "selected":
            users.add(st["user"])
            chosen.append((st, eligible))
        st["order"] = len(evaluated)
        evaluated.append(st)
        print(f"  [{len(chosen)}/{want}] {st['user'] or st['name']}: {st['listed']} listed, "
              f"{st['eligible']} eligible, {st['n_dates']} dates -> {st['status']} "
              f"({api.calls} API requests so far)")
    if len(chosen) < want:
        print(f"commons: only {len(chosen)} of {want} photographers qualify")
    d = cache_dir(cfg, c)
    table = pd.DataFrame(evaluated, columns=STATS_COLUMNS)
    table.to_csv(d / "candidates.csv", index=False)
    table[table.status == "selected"].to_csv(d / "selected.csv", index=False)
    return chosen


def sample_round_robin(recs: list[dict], user: str, k: int, seed) -> list[dict]:
    """Up to k files spread over shoot groups: seeded group order, one per group per pass."""
    rng = random.Random(f"{seed}|{user}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(recs, key=lambda r: r["pageid"]):
        groups[shoot_group(user, r)].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    out: list[dict] = []
    while len(out) < k and any(groups[key] for key in keys):
        for key in keys:
            if groups[key] and len(out) < k:
                out.append(groups[key].pop())
    return out


def safe_dir(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", name).strip("._") or "unnamed"


def title_of(rec: dict) -> str:
    return plain(rec.get("object_name", "")) or Path(rec["title"].removeprefix("File:")).stem


def manifest_row(cfg: dict, user: str, rec: dict, dest: Path) -> dict:
    date, _ = capture_date(rec)
    return {
        "image_id": f"com_{rec['pageid']}",
        "source": "commons",
        "photographer": user,
        "label": make_label("commons", user),
        "group": shoot_group(user, rec),
        "path": relative(cfg, dest),
        "url": rec["descriptionurl"],
        "title": title_of(rec),
        "date": date,
        "license": rec.get("license", ""),
    }


def attribution_row(row: dict, rec: dict) -> dict:
    date, src = capture_date(rec)
    return {
        "image_id": row["image_id"], "pageid": rec["pageid"], "file": rec["title"],
        "photographer": row["photographer"], "artist": plain(rec.get("artist", "")),
        "license": rec.get("license", ""), "license_url": rec.get("license_url", ""),
        "file_page_url": rec["descriptionurl"], "original_url": clean_url(rec["url"]),
        "thumb_url": clean_url(rec["thumburl"]), "width": rec["width"], "height": rec["height"],
        "capture_date": date, "date_source": src, "uploaded": rec["timestamp"],
        "group": row["group"], "path": row["path"],
    }


# ---------------------------------------------------------------- main

def download(cfg: dict) -> None:
    c = settings(cfg)
    s = session()
    s.headers["User-Agent"] = USER_AGENT
    api = Api(s, c["request_delay_s"])
    chosen = select_photographers(api, cfg, c)

    out = path(cfg, "raw_images") / "commons"
    plan = []                                    # (image_id, user, rec, dest), in final order
    for st, eligible in chosen:
        user = st["user"]
        for rec in sample_round_robin(eligible, user, int(c["max_per_photographer"]), cfg.get("seed")):
            dest = out / safe_dir(user) / f"{rec['pageid']}.jpg"
            plan.append((f"com_{rec['pageid']}", user, rec, dest))

    done: dict[str, tuple[dict, dict]] = {}
    for iid, user, rec, dest in plan:            # already on disk: no request needed
        if dest.exists() and dest.stat().st_size > 0:
            row = manifest_row(cfg, user, rec, dest)
            done[iid] = (row, attribution_row(row, rec))
    todo = [p for p in plan if p[0] not in done]
    print(f"commons: {len(plan)} images planned, {len(done)} already downloaded, {len(todo)} to go")

    def write() -> None:
        ordered = [done[iid] for iid, *_ in plan if iid in done]
        update_manifest(cfg, "commons", [r for r, _ in ordered])
        pd.DataFrame([a for _, a in ordered]).to_csv(cache_dir(cfg, c) / "images.csv", index=False)

    base = float(c["download_delay_s"])
    delay, fails_in_row, failed, since_write = base, 0, 0, 0
    try:
        for iid, user, rec, dest in tqdm(todo, desc="download commons", unit="img"):
            if download_file(s, rec["thumburl"], dest):
                row = manifest_row(cfg, user, rec, dest)
                done[iid] = (row, attribution_row(row, rec))
                fails_in_row, delay = 0, max(base, delay / 2)
                since_write += 1
                if since_write >= c["manifest_every"]:
                    write()
                    since_write = 0
            else:
                failed += 1
                fails_in_row += 1
                delay = min(60.0, max(1.0, delay * 2))
                if fails_in_row >= 20:
                    print("commons: 20 downloads failed in a row (rate limited or blocked?); "
                          "stopping. Rerun later to resume.")
                    break
            time.sleep(delay)
    finally:
        write()
    print(f"Commons: {len(done)} images from {len(chosen)} photographers in manifest "
          f"({failed} downloads failed; {api.calls} API requests this run).")
