"""Clip datasets on top of any FrameSource.

A clip is `clip_len` consecutive frames from one segment, stacked on a leading T axis:
    color (T,3,h,w)  depth (T,1,h,w)  mv (T,2,h,w)  jitter (T,2)  hr (T,3,H,W)
DataLoader adds the batch axis: (B,T,...).

Crops: the HR crop origin is a multiple of `scale`, so LR and HR crops cover exactly the
same area and jitter / motion vectors (both relative quantities) stay valid unchanged.
If the source has `load_crop` (CachedSource), only the crop window is read from disk;
otherwise full frames are loaded and cropped. Both paths give identical clips.
No flips/rotations: they would require flipping MV and jitter signs (add later if needed).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .sources import FrameSource


@dataclass(frozen=True)
class Window:
    scene: str
    start: int
    end: int      # exclusive


def make_windows(source: FrameSource, scenes: list[str], window_len: int | None = None) -> list[Window]:
    """Split every segment into non-overlapping windows (whole segment if window_len is None)."""
    out = []
    for sc in scenes:
        for s, e in source.segments(sc):
            if window_len is None:
                out.append(Window(sc, s, e))
            else:
                for a in range(s, e - window_len + 1, window_len):
                    out.append(Window(sc, a, a + window_len))
    return out


def split_windows(windows: list[Window], val_fraction: float, seed: int = 0):
    w = list(windows)
    random.Random(seed).shuffle(w)
    n_val = max(1, int(round(len(w) * val_fraction))) if val_fraction > 0 else 0
    return w[n_val:], w[:n_val]


class ClipDataset(Dataset):
    def __init__(self, source: FrameSource, windows: list[Window], clip_len: int,
                 crop_hr: int | None = None, with_hr: bool = True, random_crop: bool = True,
                 samples_per_epoch: int | None = None, seed: int = 0):
        self.source = source
        self.scale = source.conventions.scale
        self.clip_len = clip_len
        self.crop_hr = crop_hr
        self.with_hr = with_hr
        self.random_crop = random_crop
        if crop_hr is not None and crop_hr % self.scale:
            raise ValueError("crop_hr must be a multiple of scale")
        # all valid clip starts
        self.starts = [(w.scene, s) for w in windows for s in range(w.start, w.end - clip_len + 1)]
        if not self.starts:
            raise ValueError("no clip fits in the given windows; reduce clip_len")
        self.samples_per_epoch = samples_per_epoch
        self.rng = random.Random(seed)
        self._sizes: dict[str, tuple[int, int]] = {}     # scene -> LR (h, w)

    def __len__(self):
        return self.samples_per_epoch or len(self.starts)

    def __getitem__(self, i):
        if self.samples_per_epoch:
            scene, s = self.starts[self.rng.randrange(len(self.starts))]
        else:
            scene, s = self.starts[i]
        idxs = range(s, s + self.clip_len)
        if self.crop_hr is None:
            frames = [self.source.load_frame(scene, i, with_hr=self.with_hr) for i in idxs]
        else:
            y0, x0, ch = self._crop_window(scene)
            if hasattr(self.source, "load_crop"):          # read only the window (frame cache)
                frames = [self.source.load_crop(scene, i, y0, x0, ch, with_hr=self.with_hr) for i in idxs]
            else:
                frames = [self._crop(self.source.load_frame(scene, i, with_hr=self.with_hr), y0, x0, ch)
                          for i in idxs]
        clip = {k: torch.stack([f[k] for f in frames]) for k in frames[0]}
        clip["scene"] = scene
        clip["start"] = s
        return clip

    def _lr_size(self, scene: str) -> tuple[int, int]:
        """LR frame size of a scene (cached; FrameSource.lr_size may load a frame)."""
        if scene not in self._sizes:
            self._sizes[scene] = tuple(self.source.lr_size(scene))
        return self._sizes[scene]

    def _crop_window(self, scene: str) -> tuple[int, int, int]:
        """LR crop window (y0, x0, size): random or centered."""
        h, w = self._lr_size(scene)
        ch = self.crop_hr // self.scale
        if ch > min(h, w):
            raise ValueError(f"crop {self.crop_hr} larger than frame")
        if self.random_crop:
            return self.rng.randint(0, h - ch), self.rng.randint(0, w - ch), ch
        return (h - ch) // 2, (w - ch) // 2, ch

    def _crop(self, frame: dict, y0: int, x0: int, ch: int) -> dict:
        """Crop one full frame to the LR window (and the matching HR window)."""
        out = dict(frame)
        for k in ("color", "depth", "mv"):
            out[k] = frame[k][..., y0:y0 + ch, x0:x0 + ch]
        if "hr" in frame:
            s_ = self.scale
            out["hr"] = frame["hr"][..., y0 * s_:(y0 + ch) * s_, x0 * s_:(x0 + ch) * s_]
        return out
