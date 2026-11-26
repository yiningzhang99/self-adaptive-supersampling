"""Frame sources: the ONLY code that knows the on-disk layout of a dataset.

A FrameSource returns frames in the canonical format (src/data/conventions.py,
docs/interface.md). Everything downstream (datasets, model, checks, eval) is source-agnostic.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch

from .conventions import Conventions, MOCK, QRISP


class FrameSource(ABC):
    conventions: Conventions

    @abstractmethod
    def scenes(self) -> list[str]:
        """All scene names available on disk."""

    @abstractmethod
    def segments(self, scene: str) -> list[tuple[int, int]]:
        """Contiguous frame ranges [start, end) with valid temporal continuity.

        Clips must never cross a segment boundary (e.g. QRISP 30-frame training clips,
        300-frame test segments)."""

    @abstractmethod
    def load_frame(self, scene: str, idx: int, with_hr: bool = True) -> dict:
        """Return one canonical frame: dict(color, depth, mv, jitter[, hr]) as torch.float32."""

    def stationary_segments(self, scene: str) -> list[tuple[int, int]]:
        """Frame ranges [start, end) where the camera is static (for the static signal check)."""
        return []

    def lr_size(self, scene: str) -> tuple[int, int]:
        f = self.load_frame(scene, self.segments(scene)[0][0], with_hr=False)
        return tuple(f["color"].shape[-2:])


class MockSource(FrameSource):
    """Reads data written by scripts/make_mock_data.py.

    Layout: <root>/<scene>/{meta.json, color.npy, depth.npy, mv.npy, hr.npy}
    Arrays are (T, C, h, w); jitter (T, 2) lives in meta.json.
    """
    conventions = MOCK

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"{self.root} not found. Run: python scripts/make_mock_data.py")
        self._meta, self._arrays = {}, {}

    def _scene(self, scene: str):
        if scene not in self._meta:
            d = self.root / scene
            self._meta[scene] = json.loads((d / "meta.json").read_text())
            self._arrays[scene] = {k: np.load(d / f"{k}.npy", mmap_mode="r")
                                   for k in ("color", "depth", "mv", "hr")}
        return self._meta[scene], self._arrays[scene]

    def scenes(self):
        return sorted(p.name for p in self.root.iterdir() if (p / "meta.json").exists())

    def segments(self, scene):
        return [tuple(s) for s in self._scene(scene)[0]["segments"]]

    def stationary_segments(self, scene):
        return [tuple(s) for s in self._scene(scene)[0]["stationary_segments"]]

    def load_frame(self, scene, idx, with_hr=True):
        meta, arr = self._scene(scene)
        out = {k: torch.from_numpy(np.array(arr[k][idx], dtype=np.float32))
               for k in ("color", "depth", "mv")}
        out["jitter"] = torch.tensor(meta["jitter"][idx], dtype=torch.float32)
        if with_hr:
            out["hr"] = torch.from_numpy(np.array(arr["hr"][idx], dtype=np.float32))
        return out


class QrispSource(FrameSource):
    """TODO (A): implement once the QRISP layout is known.

    Read raw files, then convert with conventions.to_canonical_{color,depth,mv,jitter}
    using the QRISP Conventions (fill those in first; unverified fields raise).
    """
    conventions = QRISP

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def scenes(self):
        raise NotImplementedError("A: QRISP loader")

    def segments(self, scene):
        raise NotImplementedError("A: QRISP loader")

    def load_frame(self, scene, idx, with_hr=True):
        raise NotImplementedError("A: QRISP loader")


def make_source(cfg: dict) -> FrameSource:
    name = cfg["dataset"]["name"]
    if name == "mock":
        return MockSource(cfg["paths"]["mock_root"])
    if name == "qrisp":
        return QrispSource(cfg["paths"]["qrisp_root"])
    raise ValueError(f"unknown dataset {name}")
