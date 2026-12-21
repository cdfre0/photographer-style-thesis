"""End-to-end check on synthetic data: no downloads, no GPU, no API calls."""
import json

import numpy as np
import pandas as pd
import pytest

from pstyle.config import load_config, path
from pstyle.data.manifest import COLUMNS
from pstyle.data.splits import assign_groups, find_duplicates
from pstyle.eval import compare, metrics, report
from pstyle.eval.predictions import load, pred_file
from pstyle.llm.run import display_name, make_episodes


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["eval"]["bootstrap"] = 200
    c["metric"].update(steps=300, eval_every=50)
    return c


def synthetic(cfg, n_photographers=6, shoots=6, per_shoot=15, dim=32, seed=0):
    """Photographers = Gaussian clusters; each shoot shifts the cluster a little."""
    rng = np.random.default_rng(seed)
    rows, ids, X = [], [], []
    for p in range(n_photographers):
        centre = rng.normal(size=dim) * 2
        for s in range(shoots):
            shoot_centre = centre + rng.normal(size=dim) * 0.5
            for k in range(per_shoot):
                iid = f"loc_{p}_{s}_{k}"
                rows.append({"image_id": iid, "source": "loc", "photographer": f"p{p}",
                             "label": f"loc:p{p}", "group": f"p{p}|s{s}", "path": "", "url": "",
                             "title": "", "date": ""})
                v = shoot_centre + rng.normal(size=dim)
                ids.append(iid)
                X.append(v / np.linalg.norm(v))
    m = pd.DataFrame(rows).reindex(columns=COLUMNS, fill_value="")
    path(cfg, "manifest").parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(path(cfg, "manifest"), index=False)
    emb = path(cfg, "embeddings")
    emb.mkdir(parents=True, exist_ok=True)
    np.savez(emb / "clip_b16.npz", ids=np.array(ids), X=np.array(X, dtype=np.float32))
    return m


def test_assign_groups_never_splits_a_group_and_fills_all_splits():
    rng = np.random.default_rng(0)
    sizes = {f"g{i}": int(s) for i, s in enumerate(rng.integers(5, 40, size=12))}
    out = assign_groups(sizes, {"train": 0.7, "val": 0.15, "test": 0.15}, rng)
    assert set(out) == set(sizes)
    assert set(out.values()) == {"train", "val", "test"}
    train_share = sum(sizes[g] for g, s in out.items() if s == "train") / sum(sizes.values())
    assert 0.5 < train_share < 0.85


def test_find_duplicates():
    X = np.array([[1, 0], [0.999, 0.0447], [0, 1]], dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    assert find_duplicates(["a", "b", "c"], X, 0.95) == {"b": "a"}


def test_metrics_basics():
    conf = np.array([0.9, 0.9, 0.1, 0.1])
    hit = np.array([1.0, 1.0, 0.0, 0.0])
    assert metrics.ece(conf, hit, 10) == pytest.approx(0.1)
    lo, hi = metrics.bootstrap_ci(np.array([1.0] * 50 + [0.0] * 50), 2000)
    assert lo < 0.5 < hi


def test_restrict_to_candidates():
    df = pd.DataFrame({"image_id": ["x"], "label": ["b"], "pred": ["a"], "confidence": [0.6],
                       "scores": [json.dumps({"a": 0.6, "b": 0.3, "c": 0.1})], "split": ["test"]})
    r = metrics.restrict_to_candidates(df, {"x": ["b", "c"]})
    assert r.pred.iloc[0] == "b"


def test_llm_helpers():
    assert display_name("loc:wolcott, marion post") == "Marion Post Wolcott"
    eps = make_episodes([f"c{i}" for i in range(20)], 8, np.random.default_rng(0))
    assert sum(len(e) for e in eps) == 20 and all(5 <= len(e) <= 10 for e in eps)


def test_end_to_end_probe_metric_report(cfg):
    from pstyle.data import splits
    from pstyle.models import metric, probe

    synthetic(cfg)
    cfg["pools"] = {"archive": ["loc"]}
    s = splits.run(cfg)
    assert (s.split == "unseen").any() and (s.split == "test").any()

    # No shoot may appear in two splits.
    m = pd.read_csv(path(cfg, "manifest"), dtype=str).merge(s)
    seen = m[m.split.isin(["train", "val", "test"])]
    assert (seen.groupby("group").split.nunique() == 1).all()

    probe.run(cfg, "archive", "clip_b16")
    metric.run(cfg, "archive", "clip_b16")
    p = load(pred_file(cfg, "probe_clip_b16", "archive"))
    summary = metrics.summarize(p, 200)
    assert summary["top1"] > 0.8, summary          # clusters are easy to separate
    assert summary["open_auroc"] == summary["open_auroc"]  # not NaN: unseen photographers exist

    # A fake LLM run on 3-way candidate sets, to exercise the fair comparison.
    te = p[p.split == "test"].copy()
    rng = np.random.default_rng(1)
    classes = sorted(te.label.unique())
    te["candidates"] = [json.dumps(sorted({lab, *rng.choice(classes, 2)})) for lab in te.label]
    te["pred"] = [lab if rng.random() < 0.6 else "__refused__" for lab in te.label]
    te["scores"] = ""
    te.to_csv(pred_file(cfg, "llm_fake_fewshot_k3", "archive"), index=False)

    out = report.run(cfg)
    assert {"probe_clip_b16", "metric_clip_b16", "llm_fake_fewshot_k3"} <= set(out.method)
    pairs = compare.compare_pool(cfg, "archive")
    assert len(pairs) == 3 and pairs.p_holm.between(0, 1).all()


def test_random_resplit_ignores_groups():
    from pstyle.models.common import PoolData
    rows = [{"image_id": f"i{p}_{k}", "label": f"loc:p{p}", "group": f"g{p}_{k // 10}",
             "split": "unseen" if p == 2 else ["train", "val", "test"][(k // 10) % 3]}
            for p in range(3) for k in range(100)]
    d = PoolData(pd.DataFrame(rows), np.zeros((300, 2)), ["loc:p0", "loc:p1"])
    r = d.random_resplit({"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    seen = r.table[r.table.label != "loc:p2"]
    assert seen.split.value_counts().to_dict() == {"train": 140, "val": 30, "test": 30}
    assert (r.table.split[r.table.label == "loc:p2"] == "unseen").all()
    # Shoots now straddle splits (that is the point of the control).
    assert (seen.groupby("group").split.nunique() > 1).any()
    assert (d.table.split == pd.DataFrame(rows).split).all()        # original untouched
