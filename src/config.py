"""Config loading: configs/default.yaml, optionally overridden by configs/local.yaml (git-ignored)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    local = REPO_ROOT / "configs" / "local.yaml"
    if local.exists():
        cfg = _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")))
    # resolve relative paths against the repo root
    for k, v in cfg.get("paths", {}).items():
        p = Path(v)
        cfg["paths"][k] = str(p if p.is_absolute() else REPO_ROOT / p)
    return cfg
