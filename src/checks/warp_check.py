"""Warp check (A5): model-free test that motion vectors are decoded correctly.

For a frame t: upsample its canonical MVs to HR, compute which HR pixels have valid history
(depth test + inside the frame), warp the HR reference of frame t-1 to t, and measure PSNR
against the HR reference of t on the valid pixels. The same is done with negated and zero
MVs. With correct conventions:
    moving camera: correct >> negated and correct >> zero;
    static camera: correct is near-lossless (only animated objects differ).
All three variants are scored on the SAME valid mask (the one from the correct MVs).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..data.sources import FrameSource
from ..geometry import backward_warp, history_validity, upsample_mv

PSNR_CAP = 100.0      # dB reported for a perfect match (MSE = 0)
UNCHANGED_TOL = 1.0 / 255   # per-pixel max-channel error counted as "unchanged"


def masked_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    """PSNR (peak 1) over the pixels where mask = 1.

    Inputs: pred, target (B, C, H, W) in [0, 1]; mask (B, 1, H, W) in {0, 1}.
    Output: PSNR in dB (float), capped at PSNR_CAP; NaN if the mask is empty.
    """
    n = float(mask.sum()) * pred.shape[1]
    if n == 0:
        return float("nan")
    mse = float((((pred - target) ** 2) * mask).sum()) / n
    return PSNR_CAP if mse <= 10 ** (-PSNR_CAP / 10) else float(10 * np.log10(1.0 / mse))


@dataclass
class WarpCheckRow:
    scene: str
    frame: int
    kind: str              # 'moving' | 'static'
    correct: float         # PSNR (dB) of warped hr_{t-1} vs hr_t, correct MVs
    negated: float         # same with -mv
    zero: float            # same with mv = 0 (no warp)
    valid_frac: float      # fraction of HR pixels with valid history
    unchanged_frac: float  # fraction of valid pixels reproduced within UNCHANGED_TOL (correct MVs)
    mv_mean_px: float      # mean |mv| in HR pixels


def warp_check_frame(prev: dict, cur: dict, scale: int, rel_threshold: float = 0.05) -> dict:
    """Score one frame pair.

    Inputs: prev, cur: canonical frames (FrameSource.load_frame with HR) of frames t-1 and t:
    color (3,h,w), depth (1,h,w), mv (2,h,w), hr (3,H,W); scale: HR / LR factor;
    rel_threshold: depth tolerance of history_validity.
    Output: dict(correct, negated, zero, valid_frac, unchanged_frac, mv_mean_px).
    unchanged_frac is robust to small animated regions without MVs (flames, swinging lamps),
    which dominate the mean PSNR of static-camera frames.
    """
    b = lambda x: x[None].float()  # noqa: E731
    mv_hr = upsample_mv(b(cur["mv"]), scale)
    valid = history_validity(b(cur["depth"]), b(prev["depth"]), mv_hr, scale, rel_threshold)
    out = {}
    for name, mv in (("correct", mv_hr), ("negated", -mv_hr), ("zero", torch.zeros_like(mv_hr))):
        warped, _ = backward_warp(b(prev["hr"]), mv)
        out[name] = masked_psnr(warped, b(cur["hr"]), valid)
        if name == "correct":
            ok = ((warped - b(cur["hr"])).abs().amax(dim=1, keepdim=True) < UNCHANGED_TOL).float()
            out["unchanged_frac"] = float((ok * valid).sum() / valid.sum().clamp(min=1))
    out["valid_frac"] = float(valid.mean())
    out["mv_mean_px"] = float(mv_hr.norm(dim=1).mean())
    return out


def select_frames(source: FrameSource, scene: str, n_moving: int, n_static: int) -> list[tuple[int, str]]:
    """Frames t (with t-1 in the same segment) to check, spread evenly over the scene.

    'static': t and t-1 both inside one stationary_segments range; 'moving': all other frames.
    Inputs: source, scene, number of frames of each kind wanted.
    Output: [(t, kind), ...] sorted by t (fewer than requested if the scene has fewer).
    """
    static = {t for s, e in source.stationary_segments(scene) for t in range(s + 1, e)}
    cands = {"moving": [], "static": []}
    for s, e in source.segments(scene):
        for t in range(s + 1, e):
            cands["static" if t in static else "moving"].append(t)
    out = []
    for kind, n in (("moving", n_moving), ("static", n_static)):
        c = cands[kind]
        if n > 0 and c:
            idx = np.unique(np.linspace(0, len(c) - 1, min(n, len(c))).round().astype(int))
            out += [(c[i], kind) for i in idx]
    return sorted(out)


def run_warp_check(source: FrameSource, scenes: list[str], n_moving: int = 8, n_static: int = 8,
                   rel_threshold: float = 0.05) -> list[WarpCheckRow]:
    """Run the warp check on selected frames of every scene -> one WarpCheckRow per frame."""
    scale = source.conventions.scale
    rows = []
    for scene in scenes:
        for t, kind in select_frames(source, scene, n_moving, n_static):
            r = warp_check_frame(source.load_frame(scene, t - 1), source.load_frame(scene, t), scale, rel_threshold)
            rows.append(WarpCheckRow(scene, t, kind, **r))
    return rows


def summarize(rows: list[WarpCheckRow]) -> list[dict]:
    """Mean of every score per (scene, kind) -> [dict(scene, kind, n, correct, negated, zero,
    valid_frac, unchanged_frac, mv_mean_px), ...]."""
    groups: dict[tuple[str, str], list[WarpCheckRow]] = {}
    for r in rows:
        groups.setdefault((r.scene, r.kind), []).append(r)
    out = []
    for (scene, kind), rs in groups.items():
        d = {"scene": scene, "kind": kind, "n": len(rs)}
        for k in ("correct", "negated", "zero", "valid_frac", "unchanged_frac", "mv_mean_px"):
            d[k] = float(np.nanmean([asdict(r)[k] for r in rs]))
        out.append(d)
    return out
