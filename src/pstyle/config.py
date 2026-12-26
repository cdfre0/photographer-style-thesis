"""Config loading and shared path helpers."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(path.resolve().parent)
    return cfg


def root(cfg: dict) -> Path:
    return Path(cfg["_root"])


def load_env_file(cfg: dict) -> None:
    """Read KEY=VALUE lines from <project>/.env into the environment (variables already set
    win). Keeps API keys out of the code, the shell history and git (.env is gitignored)."""
    import os
    f = root(cfg) / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and v:
            os.environ.setdefault(k, v)


def path(cfg: dict, key: str) -> Path:
    """Absolute path for an entry of `paths:` in the config."""
    return root(cfg) / cfg["paths"][key]


def resolve(cfg: dict, rel: str | Path) -> Path:
    """Absolute path for a path stored relative to the project root."""
    p = Path(rel)
    return p if p.is_absolute() else root(cfg) / p


def relative(cfg: dict, p: Path) -> str:
    """Store paths relative to the project root, with forward slashes."""
    try:
        return Path(p).resolve().relative_to(root(cfg)).as_posix()
    except ValueError:
        return Path(p).resolve().as_posix()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
