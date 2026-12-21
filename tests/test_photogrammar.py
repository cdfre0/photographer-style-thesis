"""Photogrammar downloader, with the SQL API and tile.loc.gov mocked (no network)."""
import random
import re
from collections import Counter

import pandas as pd
import pytest

from pstyle.config import load_config, path, resolve
from pstyle.data import photogrammar as pg

NAMES = ["Dorothea Lange", "Russell Lee", "Arthur S. Siegel", "Marion Post Wolcott",
         "John Collier", "John Vachon", "Edwin Rosskam", "Louise Rosskam"]


def rec(i, name, cn, ptype, year, month, state, img=None, caption="A caption"):
    """img: the large path ("NA" = no scan); the medium and thumb paths follow it, as at LoC."""
    large = img or f"fsa/8a00000/8a{i:05d}v.jpg"
    medium, thumb = ("NA", "NA") if large == "NA" else (large.replace("v.jpg", "r.jpg"),
                                                         large.replace("v.jpg", "_150px.jpg"))
    return {"cartodb_id": i, "loc_item_link": f"fsa{1997000000 + i}/PP", "call_number": cn,
            "photograph_type": ptype, "img_large_path": large, "img_medium_path": medium,
            "img_thumb_img": thumb, "photographer_name": name,
            "country": "United States", "state": state, "county": "", "city": "",
            "longitude": -90.5, "latitude": 36.1, "vanderbilt_level1": "", "vanderbilt_level2": "",
            "vanderbilt_level3": "", "year": year, "month": month, "caption": caption}


def fake_db():
    rows, i = [], 0
    # Russell Lee: 35 mm, 6 trips (years 1936-1941) x 4 strips x 5 frames.
    for g in range(6):
        for strip in range(4):
            cn = f"LC-USF33-{11000 + g * 10 + strip:06d}"
            for f in range(1, 6):
                i += 1
                rows.append(rec(i, "Russell Lee", cn, f"M{f}", 1936.0 + g, float(g + 1), "Missouri"))
    i += 1
    rows.append(rec(i, "Russell Lee", "LC-USF33-019999", "M1", 1939, 1, "Texas", img="NA"))
    i += 1
    rows.append(rec(i, "Russell Lee", "LC-USF33-019998", "M1", 1939, 1, "Texas",
                    img=rows[0]["img_large_path"]))           # same image path as the first row
    # Dorothea Lange: single negatives, 3 places x 10, long captions.
    for g, state in enumerate(["California", "Oregon", "Texas"]):
        for k in range(10):
            i += 1
            rows.append(rec(i, "Dorothea Lange", f"LC-USF34-{20000 + g * 100 + k:06d}-E", "E",
                            1939, g + 3, state, caption="x" * 500))
    # Someone not in the config.
    i += 1
    rows.append(rec(i, "John Vachon", "LC-USF33-001330", "M2", 1938, 10, "Nebraska"))
    return rows


class FakeAPI:
    def __init__(self, rows):
        self.rows, self.queries = rows, []

    def __call__(self, s, url, params, delay, retries=5):
        q = params["q"]
        self.queries.append(q)
        if "GROUP BY photographer_name" in q:
            counts = Counter(r["photographer_name"] for r in self.rows)
            return {"rows": [{"photographer_name": n, "n": counts.get(n, 1)} for n in NAMES]}
        name = re.search(r"photographer_name = '((?:[^']|'')*)'", q).group(1).replace("''", "'")
        limit = int(re.search(r"LIMIT (\d+)", q).group(1))
        offset = int(re.search(r"OFFSET (\d+)", q).group(1))
        mine = [r for r in self.rows if r["photographer_name"] == name]
        return {"rows": mine[offset: offset + limit]}


class FakeDownloads:
    """Writes a fake JPEG; the calls numbered in `fail_calls` fail (as after 429s or a 404)."""

    def __init__(self, fail_calls=(), interrupt_after=None):
        self.urls, self.failed = [], []
        self.fail_calls, self.interrupt_after = set(fail_calls), interrupt_after

    def __call__(self, s, url, dest, retries=4):
        if self.interrupt_after is not None and len(self.urls) >= self.interrupt_after:
            raise KeyboardInterrupt
        self.urls.append(url)
        if len(self.urls) - 1 in self.fail_calls:
            self.failed.append(url)
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\xff\xd8 fake jpeg")
        return True


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["seed"] = 7
    c["loc"] = {"photographers": ["lange, dorothea", "lee, russell"], "max_per_photographer": 20,
                "download_delay_s": 0, "request_delay_s": 0}
    monkeypatch.setattr(pg.time, "sleep", lambda s: None)
    monkeypatch.setattr(pg, "MIN_DOWNLOAD_DELAY", 0)
    monkeypatch.setattr(pg, "PAGE_SIZE", 7)                  # forces several SQL pages
    return c


# ---------------------------------------------------------------- names

def test_match_name():
    assert pg.match_name("lange, dorothea", NAMES) == "Dorothea Lange"
    assert pg.match_name("WOLCOTT, Marion Post", NAMES) == "Marion Post Wolcott"
    assert pg.match_name("wolcott, marion", NAMES) == "Marion Post Wolcott"
    assert pg.match_name("siegel, arthur", NAMES) == "Arthur S. Siegel"
    assert pg.match_name("Siegel, Arthur S.", NAMES) == "Arthur S. Siegel"
    assert pg.match_name("collier, john", NAMES) == "John Collier"     # not John Vachon
    assert pg.match_name("rosskam, edwin", NAMES) == "Edwin Rosskam"
    with pytest.raises(ValueError, match="ambiguous"):
        pg.match_name("siegel, arthur", ["Arthur S. Siegel", "Arthur T. Siegel"])
    with pytest.raises(LookupError, match="not found"):
        pg.match_name("evans, walker", NAMES)


# ---------------------------------------------------------------- groups

def test_groups_from_call_numbers():
    who = "lee, russell"
    assert pg.trip_group(who, {"year": "1938", "month": "8", "state": "Missouri",
                               "call_number": "LC-USF33-011600"}) == "lee, russell|1938|Missouri"
    assert pg.trip_group(who, {"year": "1938.0", "month": "", "state": ""}) == "lee, russell|1938|?"
    assert pg.trip_group(who, {"year": "", "call_number": "LC-USF34-012345-D"}) \
        == "lee, russell|cn:LC-USF34:123"
    # One trip: a frame without a month and frames from two months share a group...
    trip = [{"year": "1939", "month": m, "state": "Oregon"} for m in ("", "7", "8")]
    assert {pg.trip_group(who, r) for r in trip} == {"lee, russell|1939|Oregon"}
    # ...but another state or another year is another group.
    assert pg.trip_group(who, {"year": "1939", "month": "8", "state": "Idaho"}) \
        == "lee, russell|1939|Idaho"
    assert pg.trip_group(who, {"year": "1940", "month": "8", "state": "Oregon"}) \
        == "lee, russell|1940|Oregon"
    assert pg.year_month({"year": "1939.0", "month": "8.0"}) == "1939-08"   # manifest date
    assert pg._cn_block("LC-USW3-031780") == "cn:LC-USW3:317"
    assert pg._cn_block("LC-USF33-T01-000129") == "cn:LC-USF33-T01:1"

    # A 35 mm strip (one call number, frames M1..M5) never straddles two groups.
    # Frame M3 has no state, M4 no year (-> call-number block): both join the strip's group.
    rows = [rec(i, "Russell Lee", "LC-USF33-011609", f"M{i}", y, 8, st)
            for i, y, st in zip(range(1, 6), [1938, 1938, 1938, "", 1938],
                                ["Missouri", "Missouri", "", "Missouri", "Missouri"])]
    rows.append(rec(6, "Russell Lee", "LC-USF34-030000-D", "D", "", "", "Missouri"))
    df = pd.DataFrame([{k: pg._str(v) for k, v in r.items()} for r in rows])
    items = pg.candidates(df, {who: "Russell Lee"}, "large")[who]
    groups = {it["call_number"] + it["photograph_type"]: it["_group"] for it in items}
    assert {g for k, g in groups.items() if k.startswith("LC-USF33")} == {"lee, russell|1938|Missouri"}
    assert groups["LC-USF34-030000-DD"] == "lee, russell|cn:LC-USF34:300"   # not a strip


# ---------------------------------------------------------------- sampling

def test_sampling_spreads_over_groups_and_strips_and_is_deterministic():
    items = [{"_iid": f"i{g}_{s}_{f}", "_group": f"g{g}", "_strip": f"g{g}s{s}"}
             for g in range(10) for s in range(10) for f in range(5)]
    a = pg.sample_spread(items, 30, random.Random("42|x"))
    b = pg.sample_spread(list(reversed(items)), 30, random.Random("42|x"))
    c = pg.sample_spread(items, 30, random.Random("43|x"))
    assert [i["_iid"] for i in a] == [i["_iid"] for i in b]          # input order does not matter
    assert [i["_iid"] for i in a] != [i["_iid"] for i in c]          # the seed does
    assert len({i["_iid"] for i in a}) == 30
    assert set(Counter(i["_group"] for i in a).values()) == {3}     # 3 from each of 10 groups
    assert max(Counter(i["_strip"] for i in a).values()) == 1       # never 2 frames of one strip
    assert len(pg.sample_spread(items, 10_000, random.Random(0))) == len(items)


# ---------------------------------------------------------------- end to end

def test_download_writes_manifest_and_resumes(cfg, monkeypatch):
    api, dl = FakeAPI(fake_db()), FakeDownloads(fail_calls={2})
    monkeypatch.setattr(pg, "get_json", api)
    monkeypatch.setattr(pg, "download_file", dl)
    # Another source already in the manifest must survive.
    path(cfg, "manifest").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"image_id": "own_1", "source": "own", "photographer": "me",
                   "label": "own:me"}]).to_csv(path(cfg, "manifest"), index=False)

    pg.download(cfg)

    m = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert "own_1" in set(m.image_id)
    loc = m[m.source == "loc"]
    assert len(dl.urls) == 40 and len(dl.failed) == 1 and len(loc) == 39
    assert all(u.endswith("r.jpg") for u in dl.urls)               # medium is the default
    assert loc.path.str.endswith("_medium.jpg").all()
    assert loc.image_id.str.match(r"^loc_fsa\d+$").all() and loc.image_id.is_unique
    assert set(loc.label) == {"loc:lange, dorothea", "loc:lee, russell"}
    assert all(resolve(cfg, p).exists() for p in loc.path)
    assert loc.path.str.startswith("data/images/raw/loc/").all()
    assert loc.url.str.startswith("https://www.loc.gov/pictures/item/fsa").all()
    assert loc.title.str.len().max() == 300
    lee = loc[loc.photographer == "lee, russell"]
    assert lee.group.nunique() == 6                               # 20 images spread over 6 trips
    assert lee.group.str.match(r"^lee, russell\|19(3[6-9]|4[01])\|Missouri$").all()
    assert loc[loc.photographer == "lange, dorothea"].date.isin(["1939-03", "1939-04", "1939-05"]).all()
    assert not any(u.endswith("/NA") for u in dl.urls)            # no scan -> not requested
    assert len(set(dl.urls)) == len(dl.urls)
    raw = pd.DataFrame([{k: pg._str(v) for k, v in r.items()} for r in fake_db()])
    pool = pg.candidates(raw, {"lee, russell": "Russell Lee"}, pg.DEFAULT_VARIANT)["lee, russell"]
    assert (raw.photographer_name == "Russell Lee").sum() == 122
    assert len(pool) == 120 and len({i["_img"] for i in pool}) == 120   # NA and repeat dropped
    assert sum(q.count("OFFSET") for q in api.queries) >= 6       # paged (page size 7)
    meta = pd.read_csv(resolve(cfg, pg.DEFAULT_CACHE), dtype=str, keep_default_na=False)
    assert set(meta.photographer_name) == {"Dorothea Lange", "Russell Lee"}
    assert (meta.img_large_path == "NA").sum() == 1 and meta.year.str.fullmatch(r"\d{4}").all()

    # Rerun: metadata from the cache (no SQL), only the failed image is requested again.
    def no_network(*a, **k):
        raise AssertionError("SQL API queried although the metadata is cached")

    monkeypatch.setattr(pg, "get_json", no_network)
    dl2 = FakeDownloads()
    monkeypatch.setattr(pg, "download_file", dl2)
    pg.download(cfg)
    assert dl2.urls == dl.failed
    m2 = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert (m2.source == "loc").sum() == 40


def test_interrupted_run_leaves_usable_manifest(cfg, monkeypatch):
    monkeypatch.setattr(pg, "get_json", FakeAPI(fake_db()))
    monkeypatch.setattr(pg, "download_file", FakeDownloads(interrupt_after=12))
    cfg["loc"]["manifest_every"] = 5
    with pytest.raises(KeyboardInterrupt):
        pg.download(cfg)
    m = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert len(m) == 12 and all(resolve(cfg, p).exists() for p in m.path)
    assert set(m.photographer) == {"lange, dorothea", "lee, russell"}   # interleaved, balanced


def test_unknown_photographer_fails_before_downloading(cfg, monkeypatch):
    monkeypatch.setattr(pg, "get_json", FakeAPI(fake_db()))
    dl = FakeDownloads()
    monkeypatch.setattr(pg, "download_file", dl)
    cfg["loc"]["photographers"] = ["lange, dorothea", "nobody, somebody"]
    with pytest.raises(LookupError):
        pg.download(cfg)
    assert dl.urls == []


def test_variants_never_share_a_file(cfg, monkeypatch):
    """A large file from an earlier run is not reused by a medium run, and vice versa."""
    it = {"_name": "lee, russell", "_iid": "fsa2000052143"}
    dests = {v: pg.image_dest(cfg, it, v) for v in pg.VARIANTS}
    assert len(set(dests.values())) == len(pg.VARIANTS)
    assert dests["large"].name == "fsa2000052143.jpg"                 # name used by earlier runs
    assert dests["medium"].name == "fsa2000052143_medium.jpg"

    raw = pd.DataFrame([{k: pg._str(v) for k, v in r.items()} for r in fake_db()])
    df, mapping = raw, {"lange, dorothea": "Dorothea Lange", "lee, russell": "Russell Lee"}
    monkeypatch.setattr(pg, "load_metadata", lambda s, cfg: (df, mapping))
    # Every candidate already on disk as a large file.
    for items in pg.candidates(df, mapping, "large").values():
        for x in items:
            d = pg.image_dest(cfg, x, "large")
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(b"\xff\xd8 large")
    dl = FakeDownloads()
    monkeypatch.setattr(pg, "download_file", dl)
    pg.download(cfg)                                                  # default variant: medium
    assert len(dl.urls) == 40 and all(u.endswith("r.jpg") for u in dl.urls)
    m = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert len(m) == 40 and m.path.str.endswith("_medium.jpg").all()

    cfg["loc"]["image_variant"] = "large"                             # back to large: all on disk
    dl2 = FakeDownloads()
    monkeypatch.setattr(pg, "download_file", dl2)
    pg.download(cfg)
    assert dl2.urls == []
    m = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert len(m) == 40 and not m.path.str.contains("_medium").any()
