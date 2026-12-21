"""Dataset statistics table and example grid on a tiny synthetic manifest."""
import pandas as pd
import pytest
from PIL import Image

from pstyle.config import load_config, path
from pstyle.data.manifest import COLUMNS, proc_path
from pstyle.eval import datastats


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    return c


def test_dataset_stats(cfg):
    rows, splits = [], []
    for p in range(3):
        for s in range(4):
            for k in range(3):
                iid = f"loc_{p}_{s}_{k}"
                rows.append({"image_id": iid, "source": "loc", "photographer": f"p{p}",
                             "label": f"loc:p{p}", "group": f"p{p}|{s}", "path": "", "url": "",
                             "title": "", "date": f"19{36 + s}-05", "license": "public domain"})
                split = "dup" if k == 2 and s == 0 else ["train", "train", "val", "test"][s]
                splits.append({"image_id": iid, "split": split, "reason": ""})
    m = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in m:
            m[c] = ""
    path(cfg, "manifest").parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(path(cfg, "manifest"), index=False)
    pd.DataFrame(splits).to_csv(path(cfg, "splits"), index=False)
    for iid in m.image_id:
        f = proc_path(cfg, iid)
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30), (100, 100, 100)).save(f)

    datastats.run(cfg)
    tab = pd.read_csv(path(cfg, "reports") / "dataset__archive.csv")
    assert len(tab) == 3
    r = tab.iloc[0]
    assert r.images == 11 and r.near_duplicates_removed == 1 and r.groups == 4
    assert (r.train, r.val, r.test) == (5, 3, 3)
    assert r.years == "1936-1939" and r.licence == "public domain"
    assert (path(cfg, "reports") / "examples__archive.png").exists()
    assert "3 photographers" in (path(cfg, "reports") / "dataset_summary.md").read_text()
