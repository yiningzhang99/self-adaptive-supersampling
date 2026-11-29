"""Config loading.

    cfg = load_config()                      # configs/default.yaml (+ configs/local.yaml)
    cfg = load_config("configs/qrisp.yaml")  # default.yaml, then qrisp.yaml on top (+ local.yaml)

A config file passed explicitly only needs the keys it changes: it is merged over default.yaml
(nested dicts merge key by key, everything else is replaced). configs/local.yaml (git-ignored,
per machine) is merged last.
"""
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
    """Merged config dict with absolute paths. path: optional override file (see module docstring)."""
    default = REPO_ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(default.read_text(encoding="utf-8"))
    if path:
        path = Path(path)
        if not path.is_absolute() and not path.exists():
            path = REPO_ROOT / path
        if path.resolve() != default.resolve():
            cfg = _merge(cfg, yaml.safe_load(path.read_text(encoding="utf-8")))
    local = REPO_ROOT / "configs" / "local.yaml"
    if local.exists():
        cfg = _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")))
    # resolve relative paths against the repo root
    for k, v in cfg.get("paths", {}).items():
        p = Path(v)
        cfg["paths"][k] = str(p if p.is_absolute() else REPO_ROOT / p)
    return cfg
