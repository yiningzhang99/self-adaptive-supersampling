"""Frame cache (A6): canonical frames pre-decoded into memory-mappable .npy arrays.

Decoding QRISP PNG/EXR files costs ~0.2 s per frame, which would make data loading the
training bottleneck. `build_cache` decodes every frame of the chosen scenes once through the
source's own load_frame (so conventions are applied exactly as in QrispSource), and
`CachedSource` serves the same FrameSource interface from the arrays.

Layout: <cache_root>/<scene>/meta.json and, per segment k, <cache_root>/<scene>/<k:04d>/
    color.npy (T, 3, h, w)  float16      hr.npy    (T, 3, H, W)  float16
    depth.npy (T, 1, h, w)  float32      mv.npy    (T, 2, h, w)  float32
meta.json: conventions name, segments and stationary_segments (global [start, end) ranges,
same frame indices as the original source), per-frame jitter, lr/hr sizes.
Color is stored as float16 (linear [0, 1]: relative error <= 5e-4); depth and MVs keep float32.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .conventions import get_conventions
from .sources import FrameSource

DTYPES = {"color": np.float16, "hr": np.float16, "depth": np.float32, "mv": np.float32}


def build_cache(source: FrameSource, scenes: list[str], cache_root: str | Path, overwrite: bool = False,
                log_every: int = 100) -> None:
    """Decode every frame of `scenes` from `source` into `cache_root`.

    Inputs: source (any FrameSource, e.g. QrispSource); scenes: names to cache; cache_root:
    output folder; overwrite: rebuild scenes that are already complete.
    A scene is complete when its meta.json exists (written last), so an interrupted build is
    simply restarted for that scene.
    """
    root = Path(cache_root)
    for scene in scenes:
        sd = root / scene
        if (sd / "meta.json").exists() and not overwrite:
            print(f"{scene}: already cached, skipping")
            continue
        segs = source.segments(scene)
        jitter, t0, done = {}, time.time(), 0
        total = sum(e - s for s, e in segs)
        lr_hw = hr_hw = None
        for k, (s, e) in enumerate(segs):
            arrays = {}
            for i, idx in enumerate(range(s, e)):
                f = source.load_frame(scene, idx, with_hr=True)
                if not arrays:
                    d = sd / f"{k:04d}"
                    d.mkdir(parents=True, exist_ok=True)
                    arrays = {key: np.lib.format.open_memmap(d / f"{key}.npy", mode="w+", dtype=DTYPES[key],
                                                             shape=(e - s,) + tuple(f[key].shape))
                              for key in DTYPES}
                    lr_hw, hr_hw = list(f["color"].shape[-2:]), list(f["hr"].shape[-2:])
                for key in DTYPES:
                    arrays[key][i] = f[key].numpy().astype(DTYPES[key])
                jitter[idx] = f["jitter"].tolist()
                done += 1
                if done % log_every == 0:
                    rate = done / (time.time() - t0)
                    print(f"  {scene}: {done}/{total} frames, {rate:.1f} frames/s, "
                          f"~{(total - done) / rate / 60:.1f} min left", flush=True)
            for a in arrays.values():
                a.flush()
            del arrays
        meta = {"conventions": source.conventions.name, "segments": [list(x) for x in segs],
                "stationary_segments": [list(x) for x in source.stationary_segments(scene)],
                "jitter": [jitter[i] for i in sorted(jitter)], "first_index": min(jitter),
                "lr_size": lr_hw, "hr_size": hr_hw}
        (sd / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"{scene}: {total} frames cached in {(time.time() - t0) / 60:.1f} min")


class CachedSource(FrameSource):
    """FrameSource over a cache written by build_cache (same scenes, segments, frame indices
    and canonical frames as the source it was built from). Arrays are memory-mapped."""

    def __init__(self, cache_root: str | Path):
        """cache_root: folder written by build_cache (one subfolder per scene)."""
        self.root = Path(cache_root)
        if not self.root.exists():
            raise FileNotFoundError(f"{self.root} not found. Run: python scripts/build_cache.py")
        self._meta = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
                      for p in sorted(self.root.glob("*/meta.json"))}
        if not self._meta:
            raise FileNotFoundError(f"no cached scene in {self.root}")
        names = {m["conventions"] for m in self._meta.values()}
        if len(names) != 1:
            raise ValueError(f"cache mixes datasets with different conventions: {names}")
        self.conventions = get_conventions(names.pop())
        self._arrays: dict[tuple[str, int], dict] = {}

    def __getstate__(self):
        # DataLoader workers get a pickled copy: drop open memory maps (pickling one would copy
        # the whole array); each worker re-opens them lazily.
        state = self.__dict__.copy()
        state["_arrays"] = {}
        return state

    def _meta_of(self, scene: str) -> dict:
        if scene not in self._meta:
            raise KeyError(f"scene {scene!r} is not cached; cached: {sorted(self._meta)}")
        return self._meta[scene]

    def _segment(self, scene: str, idx: int) -> tuple[dict, int]:
        """(memory-mapped arrays of the segment containing idx, position of idx inside it)."""
        for k, (s, e) in enumerate(self._meta_of(scene)["segments"]):
            if s <= idx < e:
                key = (scene, k)
                if key not in self._arrays:
                    d = self.root / scene / f"{k:04d}"
                    self._arrays[key] = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in DTYPES}
                return self._arrays[key], idx - s
        raise IndexError(f"{scene}: frame {idx} out of range")

    def scenes(self):
        return sorted(self._meta)

    def segments(self, scene):
        return [tuple(x) for x in self._meta_of(scene)["segments"]]

    def stationary_segments(self, scene):
        return [tuple(x) for x in self._meta_of(scene)["stationary_segments"]]

    def lr_size(self, scene):
        return tuple(self._meta_of(scene)["lr_size"])

    def load_frame(self, scene, idx, with_hr=True):
        """Canonical frame dict (torch.float32), identical in shape to the original source."""
        return self.load_crop(scene, idx, with_hr=with_hr)

    def load_crop(self, scene, idx, y0: int = 0, x0: int = 0, size: int | None = None, with_hr=True):
        """Canonical frame restricted to an LR window, reading only that window from disk.

        Inputs: y0, x0: LR top-left corner; size: LR window side (None = full frame);
        HR is cropped to the same area (scale * window). Output: like load_frame, with
        color (3,size,size), depth (1,..), mv (2,..), hr (3, scale*size, scale*size), jitter (2,).
        Same result as cropping load_frame's output (jitter and MVs are relative quantities).
        """
        arrays, i = self._segment(scene, idx)
        meta = self._meta_of(scene)
        s = self.conventions.scale
        lr = np.s_[:, y0:y0 + size, x0:x0 + size] if size else np.s_[:]
        hr = np.s_[:, s * y0:s * (y0 + size), s * x0:s * (x0 + size)] if size else np.s_[:]
        out = {k: torch.from_numpy(np.array(arrays[k][i][lr], dtype=np.float32)) for k in ("color", "depth", "mv")}
        if with_hr:
            out["hr"] = torch.from_numpy(np.array(arrays["hr"][i][hr], dtype=np.float32))
        out["jitter"] = torch.tensor(meta["jitter"][idx - meta["first_index"]], dtype=torch.float32)
        return out
