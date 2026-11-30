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

from .conventions import (MOCK, QRISP, Conventions, to_canonical_color, to_canonical_depth,
                          to_canonical_jitter, to_canonical_mv)
from .qrisp_io import frame_path, list_segments, read_exr_rgba, read_json, read_png_rgba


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
    """QRISP frames in the canonical format (layout and conventions: docs/data_conventions.md).

    Scenes: every folder with a `540p/` subfolder directly under the root or under
    `<root>/TestSet/`, named by its folder name (e.g. 'ScifiFacility', 'SeaPort').

    Global frame index (one scheme for every scene): the scene's segments are numbered back to
    back in folder order. Segment k with n_k frames covers indices
    [offset_k, offset_k + n_k), offset_k = n_0 + ... + n_{k-1}; index offset_k + f is file
    `<seg k>/<f:04d>.*`. Training scenes: segment k = indices 30k .. 30k+29; test scenes:
    300-frame segments.

    Per frame: color = 540p/MipBiasMinus1Jittered, depth = 540p/DepthMipBiasMinus1Jittered,
    mv = 540p/MotionVectorsMipBiasMinus1Jittered, hr = 1080p/Enhanced; jitter, near/far and
    camera poses from the segment file CameraData/<seg>.json. All conversion goes through
    conventions.to_canonical_* with conventions.QRISP.

    The first frame of a segment has no previous frame in the dataset, so its jitter
    difference cannot be removed: its mv is all zeros (clips never use history across a
    segment start anyway).
    """
    conventions = QRISP
    COLOR = "MipBiasMinus1Jittered"
    DEPTH = "DepthMipBiasMinus1Jittered"
    MV = "MotionVectorsMipBiasMinus1Jittered"
    HR = "Enhanced"

    def __init__(self, root: str | Path, min_stationary_len: int = 4):
        """root: folder holding the scenes (data/qrisp). min_stationary_len: shortest
        static-camera run (frames) returned by stationary_segments."""
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"{self.root} not found (see docs/data_conventions.md)")
        self.min_stationary_len = min_stationary_len
        dirs = [p.parent for p in sorted(self.root.glob("*/540p")) + sorted(self.root.glob("TestSet/*/540p"))]
        self._dirs = {d.name: d for d in dirs}
        self._segs: dict[str, list[tuple[int, int, int]]] = {}   # scene -> [(seg, offset, n)]
        self._cams: dict[tuple[str, int], dict] = {}

    # ----------------------------------------------------------------- index helpers
    def _scene_dir(self, scene: str) -> Path:
        if scene not in self._dirs:
            raise KeyError(f"unknown QRISP scene {scene!r}; available: {sorted(self._dirs)}")
        return self._dirs[scene]

    def _segment_table(self, scene: str) -> list[tuple[int, int, int]]:
        """[(segment number, global offset, number of frames), ...] for one scene."""
        if scene not in self._segs:
            table, offset = [], 0
            for seg, n in list_segments(self._scene_dir(scene)):
                table.append((seg, offset, n))
                offset += n
            self._segs[scene] = table
        return self._segs[scene]

    def locate(self, scene: str, idx: int) -> tuple[int, int]:
        """Global frame index -> (segment number, frame number inside the segment)."""
        for seg, offset, n in self._segment_table(scene):
            if offset <= idx < offset + n:
                return seg, idx - offset
        raise IndexError(f"{scene}: frame {idx} out of range")

    def _camera(self, scene: str, seg: int) -> dict:
        """Segment camera file CameraData/<seg>.json (near/far, per-frame jitter and pose)."""
        key = (scene, seg)
        if key not in self._cams:
            self._cams[key] = read_json(self._scene_dir(scene) / "CameraData" / f"{seg:04d}.json")
        return self._cams[key]

    def _jitter(self, cam: dict, f: int) -> np.ndarray:
        j = cam["jitterOffset"][f]
        return to_canonical_jitter(np.array([j["x"], j["y"]], np.float32), self.conventions)

    def is_test_scene(self, scene: str) -> bool:
        """True for the official test scenes (stored under <root>/TestSet/)."""
        return self._scene_dir(scene).parent.name == "TestSet"

    # ----------------------------------------------------------------- FrameSource API
    def scenes(self):
        return sorted(self._dirs)

    def segments(self, scene):
        return [(offset, offset + n) for _, offset, n in self._segment_table(scene)]

    def stationary_segments(self, scene):
        """Global [start, end) ranges where the camera pose (position + rotation) is exactly the
        same on every frame, at least min_stationary_len frames long."""
        out = []
        for seg, offset, n in self._segment_table(scene):
            cam = self._camera(scene, seg)
            poses = [tuple(cam["position"][f][k] for k in "xyz") + tuple(cam["rotation"][f][k] for k in "xyz")
                     for f in range(n)]
            f = 0
            while f < n:
                e = f + 1
                while e < n and poses[e] == poses[f]:
                    e += 1
                if e - f >= self.min_stationary_len:
                    out.append((offset + f, offset + e))
                f = e
        return out

    def load_frame(self, scene, idx, with_hr=True):
        """Canonical frame: color (3,540,960), depth (1,540,960), mv (2,540,960), jitter (2,),
        hr (3,1080,1920) if with_hr; all torch.float32."""
        conv = self.conventions
        sd = self._scene_dir(scene)
        seg, f = self.locate(scene, idx)
        cam = self._camera(scene, seg)
        jitter = self._jitter(cam, f)
        color = to_canonical_color(read_png_rgba(frame_path(sd, "540p", self.COLOR, seg, f, "png")), conv)
        depth = to_canonical_depth(read_png_rgba(frame_path(sd, "540p", self.DEPTH, seg, f, "png")), conv,
                                   near=cam["nearClip"], far=cam["farClip"])
        if f == 0:
            mv = np.zeros((2,) + color.shape[1:], np.float32)
        else:
            raw = read_exr_rgba(frame_path(sd, "540p", self.MV, seg, f, "exr"))[:2]
            mv = to_canonical_mv(raw, conv, jitter_cur=jitter, jitter_prev=self._jitter(cam, f - 1))
        out = {"color": color, "depth": depth, "mv": mv, "jitter": jitter}
        if with_hr:
            out["hr"] = to_canonical_color(read_png_rgba(frame_path(sd, "1080p", self.HR, seg, f, "png")), conv)
        return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in out.items()}


def make_source(cfg: dict) -> FrameSource:
    name = cfg["dataset"]["name"]
    if name == "mock":
        return MockSource(cfg["paths"]["mock_root"])
    if name == "qrisp":
        return QrispSource(cfg["paths"]["qrisp_root"])
    if name == "qrisp_cache":                     # pre-decoded frames (scripts/build_cache.py)
        from .cache import CachedSource
        return CachedSource(cache_root(cfg))
    raise ValueError(f"unknown dataset {name}")


def cache_root(cfg: dict) -> Path:
    """Folder of the QRISP frame cache: paths.cache_root, default <data_root>/cache/qrisp."""
    p = cfg["paths"].get("cache_root")
    return Path(p) if p else Path(cfg["paths"]["data_root"]) / "cache" / "qrisp"
