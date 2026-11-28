"""Dynamic signal check: do future samples, traced back to frame t, average to the reference?  [Ours]

The Stage 2 premise in motion (the static check, B5, is the special case with zero motion):
trace the LR samples of frames t+1 .. t+N back to frame t (geometry.trace_to_past), drop the
ones whose path fails the occlusion test, put each remaining sample into the HR pixel it lands
in, and average per HR pixel. If MVs, jitter and depth are decoded correctly, the average is
close to the HR reference of frame t. No model is involved.

Controls (variants): the same with negated MVs, zero MVs, MV y flipped, jitter y flipped.
The correct convention must win by a wide margin, as in the warp check (A5).

Owner: B (maintains and runs it); geometry by C.
"""
from __future__ import annotations

import torch

from ..data.sources import FrameSource
from ..geometry import accumulate_to_hr, lr_sample_positions, trace_to_past

VARIANTS = ("correct", "negated_mv", "zero_mv", "flip_mv_y", "flip_jitter_y")


def load_clip(source: FrameSource, scene: str, start: int, length: int, hr_at: int | None = None) -> dict:
    """Load `length` consecutive full frames as a batch of one clip.

    Args:
        source: any FrameSource; scene: scene name; start: first frame index.
        length: number of frames T.
        hr_at: if given, also return the HR reference of frame `start + hr_at` as "hr" (1,3,H,W).
    Returns:
        clip dict: color (1,T,3,h,w), depth (1,T,1,h,w), mv (1,T,2,h,w), jitter (1,T,2) [, hr].
    """
    frames = [source.load_frame(scene, start + i, with_hr=False) for i in range(length)]
    clip = {key: torch.stack([f[key] for f in frames]).unsqueeze(0) for key in frames[0]}
    if hr_at is not None:
        clip["hr"] = source.load_frame(scene, start + hr_at)["hr"].unsqueeze(0)
    return clip


def apply_variant(clip: dict, variant: str) -> dict:
    """Return a copy of the clip with deliberately wrong conventions (control experiments).

    Args:
        clip: dict from load_clip.
        variant: one of VARIANTS.
    Returns:
        clip dict with mv / jitter modified ("correct" returns it unchanged).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}; choose from {VARIANTS}")
    out = dict(clip)
    if variant == "negated_mv":
        out["mv"] = -clip["mv"]
    elif variant == "zero_mv":
        out["mv"] = torch.zeros_like(clip["mv"])
    elif variant == "flip_mv_y":
        out["mv"] = clip["mv"] * torch.tensor([1.0, -1.0]).view(1, 1, 2, 1, 1)
    elif variant == "flip_jitter_y":
        out["jitter"] = clip["jitter"] * torch.tensor([1.0, -1.0])
    return out


def accumulate_future(clip: dict, t: int, ks, scale: int, rel_threshold: float = 0.05,
                      reject_edges: bool = False):
    """Average the samples of frames `ks` (all > t), traced back to frame t, per HR pixel of frame t.

    Args:
        clip: dict with color, mv, depth, jitter (batch axis first, T axis second).
        t: target frame index in the clip; ks: iterable of future frame indices (> t).
        scale: HR / LR factor.
        rel_threshold, reject_edges: passed to geometry.trace_to_past.
    Returns:
        avg    (B, 3, H, W): mean of the traced samples (0 where no sample landed).
        counts (B, 1, H, W): number of valid samples per HR pixel.
        valid_frac: float, fraction of traced samples that passed the validity test.
    """
    h, w = clip["color"].shape[-2:]
    H, W = h * scale, w * scale
    sums = counts = 0
    n_valid = n_total = 0.0
    for k in ks:
        pos_k = lr_sample_positions(clip["jitter"][:, k], h, w)
        pos_t, valid = trace_to_past(pos_k, k, t, clip["mv"], clip["depth"], rel_threshold, reject_edges)
        s, c = accumulate_to_hr(clip["color"][:, k], pos_t, scale, H, W, weight=valid)
        sums, counts = sums + s, counts + c
        n_valid += float(valid.sum())
        n_total += valid.numel()
    return sums / counts.clamp(min=1), counts, n_valid / max(n_total, 1)


def dynamic_signal(source: FrameSource, scene: str, t: int, num_future: int, variant: str = "correct",
                   rel_threshold: float = 0.05, reject_edges: bool = False) -> dict:
    """Run the check for one target frame.

    Args:
        source, scene: data. t: target frame index (its HR is the reference).
        num_future: use frames t+1 .. t+num_future (must lie in the same segment as t).
        variant: one of VARIANTS. rel_threshold, reject_edges: see trace_to_past.
    Returns:
        dict: psnr (dB, on covered HR pixels), coverage (fraction of HR pixels with >= 1 sample),
              spp (mean valid samples per covered pixel), valid_frac (fraction of samples kept).
    """
    scale = source.conventions.scale
    clip = apply_variant(load_clip(source, scene, t, num_future + 1, hr_at=0), variant)
    avg, counts, valid_frac = accumulate_future(clip, 0, range(1, num_future + 1), scale,
                                                rel_threshold, reject_edges)
    covered = (counts > 0).float()
    mse = (((avg - clip["hr"]) ** 2) * covered).sum() / (covered.sum() * 3).clamp(min=1)
    return dict(psnr=float(10 * torch.log10(1 / mse.clamp(min=1e-12))),
                coverage=float(covered.mean()),
                spp=float(counts.sum() / covered.sum().clamp(min=1)),
                valid_frac=valid_frac)
