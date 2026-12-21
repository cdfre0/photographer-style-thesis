"""Incremental embedding, with a tiny fake encoder instead of model weights."""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from pstyle.config import load_config, path
from pstyle.data.manifest import COLUMNS, proc_path
from pstyle.features import embed

COLOURS = {"a": (200, 10, 10), "b": (10, 200, 10), "c": (10, 10, 200), "d": (120, 120, 0),
           "e": (0, 90, 180), "f": (50, 50, 50)}


class FakeBackbone:
    """encode(x) = 3 * x on the mean colour (+1): not unit length, so run must normalise."""

    def __init__(self):
        self.loads, self.images = 0, 0

    def __call__(self, spec, dev):
        self.loads += 1

        def preprocess(img):
            self.images += 1
            rgb = torch.tensor(np.asarray(img, dtype=np.float32).mean(axis=(0, 1)) / 255)
            return torch.cat([rgb, torch.ones(1)])

        return (lambda x: 3 * x), preprocess


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["backbones"] = {"fake": {"kind": "fake"}}
    monkeypatch.setattr(embed, "device", lambda: "cpu")
    return c


def add_images(cfg, names, with_file=True):
    """Append manifest rows (and preprocessed files) for the given image names."""
    m = path(cfg, "manifest")
    old = pd.read_csv(m, dtype=str, keep_default_na=False) if m.exists() else pd.DataFrame()
    rows = [{c: "" for c in COLUMNS} | {"image_id": f"own_{n}", "source": "own"} for n in names]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(m, index=False)
    if with_file:
        for n in names:
            p = proc_path(cfg, f"own_{n}")
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), COLOURS[n]).save(p)


def read(cfg):
    with np.load(embed.emb_file(cfg, "fake"), allow_pickle=False) as d:
        return d["ids"].tolist(), d["X"]


def test_embed_is_incremental(cfg, monkeypatch):
    fake = FakeBackbone()
    monkeypatch.setattr(embed, "load_backbone", fake)
    path(cfg, "manifest").parent.mkdir(parents=True, exist_ok=True)
    add_images(cfg, "abc")
    embed.run(cfg, "fake", batch_size=2)
    ids1, X1 = read(cfg)
    assert ids1 == ["own_a", "own_b", "own_c"] and fake.images == 3

    # New images: only they are embedded and appended; old rows stay as they were.
    add_images(cfg, "de")
    add_images(cfg, "f", with_file=False)              # not preprocessed yet: skipped
    embed.run(cfg, "fake", batch_size=2)
    ids2, X2 = read(cfg)
    assert ids2 == ["own_a", "own_b", "own_c", "own_d", "own_e"] and fake.images == 3 + 2
    assert X2.dtype == np.float32 and X2.shape == (5, 4)
    np.testing.assert_array_equal(X2[:3], X1)
    np.testing.assert_allclose(np.linalg.norm(X2, axis=1), 1, rtol=1e-6)

    # Nothing new: the backbone is not even loaded.
    loads = fake.loads
    embed.run(cfg, "fake")
    assert fake.loads == loads and read(cfg)[0] == ids2

    # --force recomputes everything and gives the same rows (ids and X stay aligned).
    embed.run(cfg, "fake", force=True)
    ids3, X3 = read(cfg)
    assert ids3 == ids2 and fake.images == 5 + 5
    np.testing.assert_allclose(X3, X2, atol=1e-6)
    emb = embed.load_embeddings(cfg, "fake")
    expected = np.array([*np.array(COLOURS["d"]) / 255, 1.0], dtype=np.float32)
    np.testing.assert_allclose(emb["own_d"], expected / np.linalg.norm(expected), atol=1e-6)
    assert not list(embed.emb_file(cfg, "fake").parent.glob("*.tmp"))   # no temp file left


def test_embed_refuses_to_mix_dimensions(cfg, monkeypatch):
    path(cfg, "manifest").parent.mkdir(parents=True, exist_ok=True)
    add_images(cfg, "ab")
    monkeypatch.setattr(embed, "load_backbone", FakeBackbone())
    embed.run(cfg, "fake")
    add_images(cfg, "c")

    def wider(spec, dev):
        _, pre = FakeBackbone()(spec, dev)
        return (lambda x: torch.cat([x, x], dim=1)), pre

    monkeypatch.setattr(embed, "load_backbone", wider)
    with pytest.raises(ValueError, match="--force"):
        embed.run(cfg, "fake")
    embed.run(cfg, "fake", force=True)
    assert read(cfg)[1].shape == (3, 8)


def test_center_crop_variant(cfg, monkeypatch):
    """--center embeds only the middle of each image into its own file."""
    monkeypatch.setattr(embed, "load_backbone", FakeBackbone())
    path(cfg, "manifest").parent.mkdir(parents=True, exist_ok=True)
    add_images(cfg, ["a"])
    # A red picture with a 2-px blue frame: the centre crop must not see the frame.
    p = proc_path(cfg, "own_a")
    a = np.zeros((20, 20, 3), np.uint8)
    a[:, :] = (0, 0, 255)
    a[2:18, 2:18] = (255, 0, 0)
    Image.fromarray(a).save(p, quality=100)
    embed.run(cfg, "fake", center=0.7)
    f = embed.emb_file(cfg, "fake", center=0.7)
    assert f.name == "fake_c70.npz" and not embed.emb_file(cfg, "fake").exists()
    X = np.load(f)["X"][0]
    assert X[0] > 5 * X[2]                      # red dominates: the blue frame was cropped
    assert embed.center_crop(Image.new("RGB", (100, 50)), 0.7).size == (70, 36)
