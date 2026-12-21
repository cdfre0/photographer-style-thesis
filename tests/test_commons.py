"""Wikimedia Commons downloader, against a fake HTTP session (no network)."""
from collections import Counter
from itertools import count

import pandas as pd
import pytest
import requests

from pstyle.config import load_config, path
from pstyle.data import commons
from pstyle.data.manifest import COLUMNS

PARENT = "Category:Quality images by user"
_ids = count(1000)


# ---------------------------------------------------------------- fake HTTP

class Resp:
    def __init__(self, status=200, data=None, content=b"", ctype="application/json", headers=None):
        self.status_code = status
        self.headers = {"content-type": ctype, **(headers or {})}
        self._data, self.content = data, content

    # Streaming interface used by download.download_file.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size=1):
        yield self.content

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def fake_file(user, day, mime="image/jpeg", w=4000, h=3000, exif=True):
    pid = next(_ids)
    name = f"File:{user} {pid}.{'jpg' if mime == 'image/jpeg' else 'png'}"
    em = {"LicenseShortName": {"value": "CC BY-SA 4.0"},
          "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"},
          "Artist": {"value": f'<a href="//commons.wikimedia.org/wiki/User:{user}">{user}</a>'},
          "ObjectName": {"value": f"Photo {pid}"}}
    if exif:
        em["DateTimeOriginal"] = {"value": f"2020:03:{day:02d} 10:00:00"}
    return {"pageid": pid, "ns": 6, "title": name, "imageinfo": [{
        "user": user, "timestamp": f"2021-01-{day:02d}T12:00:00Z", "mime": mime,
        "width": w, "height": h, "size": 123456,
        "url": f"https://upload.wikimedia.org/x/{pid}.jpg?utm_source=commons.wikimedia.org",
        "descriptionurl": f"https://commons.wikimedia.org/wiki/{name.replace(' ', '_')}",
        "thumburl": f"https://thumb.wikimedia.org/x/960px-{pid}.jpg?utm_content=thumbnail",
        "thumbwidth": 960, "thumbheight": 720, "extmetadata": em}]}


def photos(user, n, days, **kw):
    return [fake_file(user, days[i % len(days)], **kw) for i in range(n)]


class FakeSession:
    """Answers the few MediaWiki queries commons.py makes, with continuation."""

    def __init__(self, cats: dict[str, list[dict]], counts: dict[str, int] | None = None,
                 script: list | None = None):
        self.cats, self.counts = cats, counts or {}
        self.script = list(script or [])     # canned responses returned first
        self.headers: dict = {}
        self.api_calls, self.file_calls = [], []

    def get(self, url, params=None, timeout=None, stream=False):
        if url != commons.API:
            self.file_calls.append(url)
            return Resp(content=b"\xff\xd8 fake jpeg", ctype="image/jpeg")
        self.api_calls.append(dict(params))
        if self.script:
            return self.script.pop(0)
        return Resp(data=self.answer(params))

    def _page(self, items, limit, offset, key, cont_key):
        out = {"query": {key: list(reversed(items[offset:offset + limit]))}}
        if offset + limit < len(items):
            out["continue"] = {cont_key: str(offset + limit), "continue": "-||"}
        return out

    def answer(self, p):
        if p.get("generator") == "categorymembers" and p["gcmtype"] == "subcat":
            assert p["gcmtitle"] == PARENT
            items = [{"pageid": i + 1, "ns": 14, "title": t,
                      "categoryinfo": {"files": self.counts.get(t, len(fs)), "subcats": 0}}
                     for i, (t, fs) in enumerate(self.cats.items())]
            return self._page(items, int(p["gcmlimit"]), int(p.get("gcmcontinue", 0)),
                              "pages", "gcmcontinue")
        if p.get("generator") == "categorymembers":
            assert p["gcmtype"] == "file" and p["prop"] == "imageinfo" and p["iiurlwidth"] == 960
            return self._page(self.cats[p["gcmtitle"]], int(p["gcmlimit"]),
                              int(p.get("gcmcontinue", 0)), "pages", "gcmcontinue")
        if p.get("list") == "categorymembers":
            items = [{"pageid": f["pageid"], "ns": 6, "title": f["title"]}
                     for f in self.cats[p["cmtitle"]]]
            return self._page(items, int(p["cmlimit"]), int(p.get("cmcontinue", 0)),
                              "categorymembers", "cmcontinue")
        if "pageids" in p:
            ids = {int(i) for i in p["pageids"].split("|")}
            assert len(ids) <= commons.BATCH
            pages = [f for fs in self.cats.values() for f in fs if f["pageid"] in ids]
            return {"query": {"pages": pages}}
        raise AssertionError(f"unexpected query {p}")


def world():
    d5 = [1, 2, 3, 4, 5]
    return {
        "Category:Quality images by user by country": [],
        "Category:Quality images by Alice": photos("Alice", 40, d5),
        "Category:Quality images by Bob": photos("Bob", 40, [6, 7, 8, 9]),
        "Category:Quality images by Carol": photos("Carol", 10, d5)
        + photos("Carol", 30, d5, mime="image/png"),                      # mostly diagrams
        "Category:Quality images by Dave": photos("Dave", 40, [3]),        # one shoot day
        "Category:Quality images by Erin": photos("Erin", 20, d5) + photos("Frank", 20, d5),
        "Category:Quality images by SomeBot": photos("SomeBot", 40, d5),
        "Category:Quality images by Kellergassen 2016": photos("Kg", 40, d5),
        "Category:Quality images by Tiny": photos("Tiny", 5, d5),
        "Category:Quality images by Gina": photos("Gina", 40, d5),
        "Category:Quality images by Hank": photos("Hank", 10, d5)
        + photos("Hank", 15, d5, w=9000, h=2000) + photos("Hank", 15, d5, w=700, h=500),
        "Category:Quality Images by User:Alice": photos("Alice", 30, d5),  # second Alice category
        "Category:Quality images by Kim": photos("Kim", 15, d5)            # mostly undated:
        + photos("Kim", 25, [6, 7, 8, 9], exif=False),                     # 15 eligible files
    }


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(commons.time, "sleep", lambda s: None)
    c = load_config()
    c["_root"] = str(tmp_path)
    c["commons"] = {"n_photographers": 10, "min_images": 20, "max_per_photographer": 15,
                    "thumb_width": 960, "request_delay_s": 0, "download_delay_s": 0,
                    "exclude": ["Gina"], "manifest_every": 7}
    return c


def use(monkeypatch, fake):
    monkeypatch.setattr(commons, "session", lambda: fake)
    return fake


# ---------------------------------------------------------------- unit rules

def test_capture_date_and_group():
    rec = {"timestamp": "2021-06-30T08:00:00Z", "datetime_original": "2019:05:04 12:33:01"}
    assert commons.capture_date(rec) == ("2019-05-04", "exif")
    rec["datetime_original"] = '<time class="dtstart" datetime="2018-07-01">1 July 2018</time>'
    assert commons.capture_date(rec) == ("2018-07-01", "exif")
    for text in ("Taken on\xa017 September 2012, 15:40:38", "September 17, 2012",
                 '17 September 2012, 15:40 (according to <span lang="en">Exif data</span>)'):
        rec["datetime_original"] = text
        assert commons.capture_date(rec) == ("2012-09-17", "exif")
    assert commons.shoot_group("Alice", rec) == "Alice|2012-09-17"
    for missing in ("", "unknown date", "0000:00:00 00:00:00", "2019", "2012-08", "31 February 2012",
                    'Summer 2013<div style="display: none;">date QS:P,+2013-00-00T00:00:00Z/9</div>'):
        rec["datetime_original"] = missing
        assert commons.capture_date(rec) == ("2021-06-30", "upload")
        # No group from the upload date: such a file would be a one-file "shoot" of its own.
        with pytest.raises(ValueError, match="no capture date"):
            commons.shoot_group("Alice", rec)


def test_panorama_size_and_mime_filters():
    c = commons.settings({})
    ok = {"user": "A", "mime": "image/jpeg", "width": 4000, "height": 3000, "thumburl": "t",
          "datetime_original": "2020:01:02 10:00:00", "timestamp": "2021-01-01T00:00:00Z"}
    assert commons.reject_reason(ok, c, "A") == ""
    assert commons.reject_reason({**ok, "width": 9000, "height": 2000}, c) == "panorama"
    assert commons.reject_reason({**ok, "width": 1000, "height": 3000}, c) == ""   # 3:1 is allowed
    assert commons.reject_reason({**ok, "width": 1000, "height": 3100}, c) == "panorama"
    assert commons.reject_reason({**ok, "width": 790, "height": 500}, c) == "too small"
    assert commons.reject_reason({**ok, "width": 500, "height": 800}, c) == ""
    assert commons.reject_reason({**ok, "mime": "image/png"}, c) == "not jpeg"
    assert commons.reject_reason({**ok, "mime": "image/svg+xml"}, c) == "not jpeg"
    assert commons.reject_reason(ok, c, "B") == "other uploader"
    assert commons.reject_reason({**ok, "thumburl": ""}, c) == "no thumbnail"
    assert commons.reject_reason({**ok, "datetime_original": ""}, c) == "no capture date"
    assert commons.reject_reason({**ok, "datetime_original": "2020"}, c) == "no capture date"
    assert commons.reject_reason({**ok, "datetime_original": "", "mime": "image/png"}, c) == "not jpeg"


def test_category_names_and_non_person_rule():
    n = commons.category_name
    assert n("Category:Quality images by User:Poco a poco") == "Poco a poco"
    assert n("Category:Quality Images by Lmbuga") == "Lmbuga"
    assert n("Category:Tournasol7's quality images") == "Tournasol7"
    assert n("Category:Photographs by Dietmar Rabich/Quality images") == "Dietmar Rabich"
    assert n("Category:Files by User:Pyb/QI") == "Pyb"
    assert n("Category:Quality images taken by D-Kuru") == "D-Kuru"
    assert n("Category:User:Böhringer - Quality images Gallery") == "Böhringer"
    assert commons.looks_non_person("Kellergassen Niederösterreich 2016")
    assert commons.looks_non_person("SomeBot") and commons.looks_non_person("Upload bot")
    for org in ("XyzBot", "XyzBot2", "Some_bot", "bot", "CommonsDelinker bot", "Bundesarchiv",
                "Stadtarchiv Wien", "Archives nationales", "Archivo General", "Landesmuseum",
                "Wiki Loves Monuments", "Smithsonian Institution"):
        assert commons.looks_non_person(org), org
    for person in ("Mike1979 Russia", "Livioandronico2013", "Archaeodontosaurus", "Moroder",
                   "Talbot", "Jean Talbot", "Talbot1979", "Abbot", "Abbott", "Archivaldo",
                   "Bothmer", "Botaurus"):
        assert not commons.looks_non_person(person), person


def test_round_robin_spreads_over_groups_and_is_deterministic():
    recs = ([{"pageid": i, "datetime_original": "2020-01-01", "timestamp": ""} for i in range(100)]
            + [{"pageid": 100 + i, "datetime_original": f"2020-02-0{d}", "timestamp": ""}
               for d in (1, 2, 3) for i in range(d * 10, d * 10 + 5)])
    a = commons.sample_round_robin(recs, "u", 20, 42)
    assert len(a) == 20 and len({r["pageid"] for r in a}) == 20
    per_group = Counter(commons.shoot_group("u", r) for r in a)
    assert sorted(per_group.values()) == [5, 5, 5, 5]   # the big shoot does not dominate
    assert [r["pageid"] for r in a] == [r["pageid"] for r in commons.sample_round_robin(recs, "u", 20, 42)]
    assert [r["pageid"] for r in a] != [r["pageid"] for r in commons.sample_round_robin(recs, "u", 20, 7)]
    assert len(commons.sample_round_robin(recs[:3], "u", 20, 42)) == 3


def test_files_without_capture_date_are_not_eligible(cfg):
    c = commons.settings(cfg)                                     # min_images 20, min_dates 3
    dated = [commons.file_record(p) for p in photos("Lena", 24, [1, 2, 3])]
    undated = [commons.file_record(p) for p in photos("Lena", 16, [4, 5, 6, 7], exif=False)]
    cat = {"title": "Category:Quality images by Lena", "pageid": 1, "files": 40}
    st, eligible = commons.evaluate(cat, dated + undated, c)
    assert st["status"] == "selected"
    assert (st["eligible"], st["n_dates"], st["exif_date_share"]) == (24, 3, 0.6)
    assert {r["pageid"] for r in eligible} == {r["pageid"] for r in dated}
    picked = commons.sample_round_robin(eligible, "Lena", 100, cfg["seed"])
    assert {commons.shoot_group("Lena", r) for r in picked} \
        == {"Lena|2020-03-01", "Lena|2020-03-02", "Lena|2020-03-03"}   # no upload-day groups
    # The rule counts eligible files only: 15 dated files are too few, and 4 upload days do
    # not make up for 1 capture date.
    st, _ = commons.evaluate(cat, dated[:15] + undated, c)
    assert (st["eligible"], st["status"]) == (15, "eligible < 20")
    one_day = [commons.file_record(p) for p in photos("Lena", 24, [1])]
    st, _ = commons.evaluate(cat, one_day + undated, c)
    assert (st["n_dates"], st["status"]) == (1, "capture dates < 3")


# ---------------------------------------------------------------- selection

def test_selection_rule(cfg, monkeypatch):
    fake = FakeSession(world())
    c = commons.settings(cfg)
    order = commons.candidates(commons.subcategories(commons.Api(fake, 0), cfg, c), c, cfg["seed"])
    titles = [s["title"] for s in order]
    # Too few files, excluded, bot/organisation-looking and meta categories are never listed.
    assert not any(k in t for t in titles for k in ("SomeBot", "Kellergassen", "Tiny", "Gina",
                                                    "by user by country"))
    assert titles == [s["title"] for s in commons.candidates(
        commons.subcategories(commons.Api(fake, 0), cfg, c), c, cfg["seed"])]

    chosen = commons.select_photographers(commons.Api(fake, 0), cfg, c)
    assert {st["user"] for st, _ in chosen} == {"Alice", "Bob"}
    cand = pd.read_csv(path(cfg, "manifest").parent / "raw/commons/candidates.csv")
    status = dict(zip(cand.category.str.removeprefix("Category:"), cand.status))
    assert status["Quality images by Carol"].startswith("jpeg share")
    assert status["Quality images by Dave"].startswith("capture dates")
    assert status["Quality images by Erin"].startswith("uploader share")
    assert status["Quality images by Hank"].startswith("eligible")
    assert status["Quality images by Kim"] == "eligible < 20"       # undated files do not count
    kim = cand.set_index("user").loc["Kim"]
    assert (kim.listed, kim.eligible, kim.n_dates, kim.exif_date_share) == (40, 15, 5, 0.375)
    alice = [s for k, s in status.items() if "Alice" in k]
    assert sorted(alice) == ["duplicate user (another category already selected)", "selected"]
    sel = pd.read_csv(path(cfg, "manifest").parent / "raw/commons/selected.csv")
    assert set(sel.user) == {"Alice", "Bob"}
    bob = sel.set_index("user").loc["Bob"]
    assert (bob.eligible, bob.n_dates, bob.jpeg_share, bob.uploader_share) == (40, 4, 1.0, 1.0)


def test_include_goes_first_and_n_photographers_caps(cfg):
    fake = FakeSession(world())
    cfg["commons"].update(include=["Bob"], n_photographers=1)
    c = commons.settings(cfg)
    chosen = commons.select_photographers(commons.Api(fake, 0), cfg, c)
    assert [st["user"] for st, _ in chosen] == ["Bob"]


def test_large_category_is_sampled_uniformly_and_deterministically(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(commons, "LIST_BATCH", 50)       # force member-list continuation
    cats = {"Category:Quality images by Ivan": photos("Ivan", 120, [1, 2, 3, 4])}
    cfg["commons"]["max_listed"] = 60
    c = commons.settings(cfg)
    cat = commons.subcategories(commons.Api(FakeSession(cats), 0), cfg, c)[0]

    def listing(root, seed):
        cfg2 = {**cfg, "_root": str(root), "seed": seed}
        fake = FakeSession(cats)
        files = commons.list_files(commons.Api(fake, 0), cfg2, c, cat)
        return [f["pageid"] for f in files], fake

    a, fake = listing(tmp_path / "a", 42)
    assert len(a) == 60 and len(set(a)) == 60
    assert set(a) <= {f["pageid"] for f in cats[cat["title"]]}
    assert sum("list" in p for p in fake.api_calls) == 3                 # 120 members / 50
    assert sum("pageids" in p for p in fake.api_calls) == 2              # 60 ids / 50
    assert listing(tmp_path / "b", 42)[0] == a
    assert listing(tmp_path / "c", 1)[0] != a


def test_api_retries_maxlag_and_429(monkeypatch):
    monkeypatch.setattr(commons.time, "sleep", lambda s: None)
    fake = FakeSession({}, script=[
        Resp(data={"error": {"code": "maxlag", "info": "Waiting for a database server"}}),
        Resp(status=429, headers={"Retry-After": "0"}),
        Resp(data={"batchcomplete": True, "query": {"pages": []}}),
    ])
    api = commons.Api(fake, 0)
    assert api.query({"titles": "X"}) == {"batchcomplete": True, "query": {"pages": []}}
    assert len(fake.api_calls) == 3
    assert all(p["maxlag"] == 5 and p["formatversion"] == 2 for p in fake.api_calls)
    with pytest.raises(RuntimeError, match="badvalue"):
        commons.Api(FakeSession({}, script=[Resp(data={"error": {"code": "badvalue"}})]), 0).query({})


def test_query_pages_merges_imageinfo_continuation():
    class Stub:
        calls = 0

        def query(self, p):
            self.calls += 1
            if "iicontinue" not in p:
                return {"continue": {"iicontinue": "x"}, "query": {"pages": [
                    {"pageid": 2, "title": "B", "imageinfo": [{"user": "u"}]},
                    {"pageid": 1, "title": "A"}]}}
            return {"query": {"pages": [{"pageid": 2, "title": "B"},
                                        {"pageid": 1, "title": "A", "imageinfo": [{"user": "v"}]}]}}

    pages = commons.query_pages(Stub(), {})
    assert [(p["pageid"], p["imageinfo"][0]["user"]) for p in pages] == [(1, "v"), (2, "u")]


# ---------------------------------------------------------------- end to end

def test_download_writes_manifest_attribution_and_is_free_on_rerun(cfg, monkeypatch):
    # An older manifest (no licence column) with another source must survive untouched.
    m = path(cfg, "manifest")
    m.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"image_id": "loc_1", "source": "loc", "photographer": "lange, dorothea",
                   "label": "loc:lange, dorothea", "group": "g", "path": "p", "url": "u",
                   "title": "t", "date": "1936"}]).to_csv(m, index=False)

    fake = use(monkeypatch, FakeSession(world()))
    commons.download(cfg)
    assert fake.headers["User-Agent"] == commons.USER_AGENT
    assert "@" not in commons.USER_AGENT
    out = pd.read_csv(m, dtype=str, keep_default_na=False)
    assert list(out.columns) == COLUMNS
    assert out.loc[out.source == "loc", "license"].tolist() == [""]
    com = out[out.source == "commons"]
    assert len(com) == 30 and com.image_id.is_unique
    assert set(com.label) == {"commons:Alice", "commons:Bob"}
    assert com.image_id.str.match(r"^com_\d+$").all()
    assert (com.license == "CC BY-SA 4.0").all()
    assert com.url.str.startswith("https://commons.wikimedia.org/wiki/File:").all()
    assert com.path.str.match(r"^data/images/raw/commons/(Alice|Bob)/\d+\.jpg$").all()
    assert all((path(cfg, "raw_images").parents[2] / p).exists() for p in com.path)
    alice = com[com.photographer == "Alice"]
    assert alice.group.str.match(r"^Alice\|2020-03-0[1-5]$").all()
    assert sorted(Counter(alice.group).values()) == [3, 3, 3, 3, 3]     # 15 over 5 shoot days
    assert set(com.date) <= {f"2020-03-{d:02d}" for d in range(1, 10)}

    att = pd.read_csv(m.parent / "raw/commons/images.csv", dtype=str, keep_default_na=False)
    assert set(att.image_id) == set(com.image_id)
    assert set(att.artist) == {"Alice", "Bob"}
    assert not att.original_url.str.contains("utm_").any()
    assert att.original_url.str.startswith("https://upload.wikimedia.org/").all()
    assert (att.date_source == "exif").all()
    for f in ("subcategories.json", "selected.csv", "candidates.csv"):
        assert (m.parent / "raw/commons" / f).exists()
    assert len(fake.file_calls) == 30

    again = use(monkeypatch, FakeSession(world()))
    commons.download(cfg)
    assert again.api_calls == [] and again.file_calls == []
    assert pd.read_csv(m, dtype=str, keep_default_na=False).equals(out)


def test_failed_downloads_are_skipped_and_retried_on_rerun(cfg, monkeypatch):
    class Flaky(FakeSession):
        def get(self, url, params=None, timeout=None, stream=False):
            if url != commons.API and len(self.file_calls) % 2 == 0:
                self.file_calls.append(url)
                return Resp(404, ctype="text/html")
            return super().get(url, params, timeout)

    use(monkeypatch, Flaky(world()))
    commons.download(cfg)
    first = pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)
    assert 0 < len(first) < 30
    use(monkeypatch, FakeSession(world()))
    commons.download(cfg)
    assert len(pd.read_csv(path(cfg, "manifest"), dtype=str, keep_default_na=False)) == 30


def test_not_own_photographs(tmp_path):
    """Other people's photos in a user's QI category and public-domain reproductions are flagged;
    the user's real name and 'own work' count as their own."""
    import pandas as pd
    from pstyle.data.commons import not_own_photographs
    rows = ([("Jakubhal", "Jakub Ha\u0142un", "CC BY-SA 4.0")] * 38   # 1 foreign file = 2.5%
            + [("Jakubhal", "Photo: Jakub Ha\u0142un ; Graffiti: Pieksa", "CC BY-SA 4.0"),
               ("Jakubhal", "<a href='x'>Someone Else</a>", "CC BY-SA 4.0"),
               ("Wilfredor", "<span>Own work</span>", "CC BY-SA 4.0"),
               ("Wilfredor", "Wilfredor", "CC0"),
               ("Wilfredor", "Wilfredor", "Public domain")])
    t = pd.DataFrame([{"image_id": f"com_{i}", "photographer": u, "artist": a, "license": l}
                      for i, (u, a, l) in enumerate(rows)])
    d = tmp_path / "commons"
    d.mkdir()
    t.to_csv(d / "images.csv", index=False)
    cfg = {"_root": str(tmp_path), "commons": {"cache_dir": "commons", "author_share_min": 0.05,
                                               "exclude_licences": ["Public domain"]}}
    out = not_own_photographs(cfg)
    assert set(out) == {"com_39", "com_42"}
    assert "someone else" in out["com_39"] and "licence" in out["com_42"]
