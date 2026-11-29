"""Shared helpers for visualization (B6): display conversion, method specs, collecting outputs.

Images are shown in the metric space (sRGB, src/eval/metrics.to_metric_space), i.e. exactly as
they are scored; canonical frames are linear and would look too dark otherwise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.sources import FrameSource
from ..eval.metrics import to_metric_space
from ..eval.runner import INPUT_KEYS, BicubicMethod, Method, NSSMethod


def to_display(img: torch.Tensor) -> np.ndarray:
    """Canonical image (3,H,W) or (1,3,H,W) -> uint8 (H,W,3) in the metric space (sRGB)."""
    x = img.detach().float().cpu()
    if x.dim() == 4:
        x = x[0]
    return (to_metric_space(x).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)


def nearest_up(color_lr: torch.Tensor, scale: int) -> torch.Tensor:
    """LR image (..., 3, h, w) -> nearest-neighbour upsampled (..., 3, H, W) (shows raw LR input)."""
    return color_lr.repeat_interleave(scale, -1).repeat_interleave(scale, -2)


def parse_method(spec: str, cfg: dict, device: str = "cpu") -> Method:
    """'bicubic' | '<label>=bicubic' | '<path.pt>' | '<label>=<path.pt>' -> Method with .name set.

    NSS checkpoints may contain '{scene}' (per-scene adapted / oracle models). Default label of a
    checkpoint is its run directory name.
    """
    label, _, target = spec.rpartition("=")
    if target == "bicubic":
        m = BicubicMethod(cfg["dataset"]["scale"])
        m.name = label or "bicubic"
        return m
    return NSSMethod(target, cfg, device, name=label or Path(target).parent.name)


def segment_of(source: FrameSource, scene: str, idx: int) -> tuple[int, int]:
    """The segment [start, end) of `scene` that contains frame idx."""
    for s, e in source.segments(scene):
        if s <= idx < e:
            return s, e
    raise IndexError(f"{scene}: frame {idx} is in no segment")


@torch.no_grad()
def collect(methods: list[Method], source: FrameSource, scene: str, start: int, end: int,
            keep, device: str = "cpu", with_hr: bool = True):
    """Run all methods in lockstep over frames [start, end) and keep outputs of frames in `keep`.

    Every method is reset at `start` (run it from the segment start for recurrent methods).
    Args:
        methods: Methods (names must be unique). keep: frame indices to keep (or None = all;
        only sensible for short ranges). with_hr: also keep the HR reference of kept frames.
    Yields:
        (idx, frame dict (canonical, no batch axis, incl. 'hr' if with_hr), {name: out (3,H,W)},
         {name: aux dict}) for every kept frame, in order.
    """
    names = [m.name for m in methods]
    if len(set(names)) != len(names):
        raise ValueError(f"method names must be unique, got {names}")
    for m in methods:
        m.reset(scene)
    keep = None if keep is None else set(keep)
    for idx in range(start, end):
        wanted = keep is None or idx in keep
        if not wanted and not any(m.recurrent for m in methods):
            continue
        f = source.load_frame(scene, idx, with_hr=with_hr and wanted)
        frame = {k: f[k].unsqueeze(0).to(device) for k in INPUT_KEYS}
        outs, auxs = {}, {}
        for m in methods:
            if m.recurrent or wanted:
                outs[m.name] = m.step(frame)[0].cpu()
                auxs[m.name] = {k: v[0].cpu() for k, v in m.aux().items()}
        if wanted:
            yield idx, f, outs, auxs
