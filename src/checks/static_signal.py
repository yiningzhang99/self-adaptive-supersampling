"""Static signal check: do jittered LR samples, averaged per HR pixel, reproduce the reference?  [B5]

The method's premise with a static camera: over a stationary segment [s, e) every frame
samples the same image at a different sub-pixel jitter. Put each sample of frames s..e-1 into
the HR pixel that contains it (geometry.accumulate_to_hr), average per HR pixel and compare with
the HR reference of frame s. No model and no motion vectors are involved; this is the
zero-motion special case of the dynamic check (src/checks/dynamic_signal.py).

Controls (variants): jitter x flipped, jitter y flipped, zero jitter. The correct convention must
win by a wide margin (mock: correct 36-38 dB, controls 19-26 dB).

Reported per segment: PSNR on covered HR pixels (linear RGB, like the other model-free checks),
coverage (fraction of HR pixels with >= 1 sample), spp (mean samples per covered pixel).
QRISP stops are ~10 frames, fewer than one 16-frame Halton cycle, so coverage < 1 is expected
there; characters can also move during a stop (no MVs used here), which lowers the PSNR.

Owner: B.
"""
from __future__ import annotations

import torch

from ..data.sources import FrameSource
from ..geometry import accumulate_to_hr, lr_sample_positions

VARIANTS = ("correct", "flip_jitter_x", "flip_jitter_y", "zero_jitter")
_SIGNS = {"correct": (1.0, 1.0), "flip_jitter_x": (-1.0, 1.0), "flip_jitter_y": (1.0, -1.0),
          "zero_jitter": (0.0, 0.0)}


def variant_jitter(jitter: torch.Tensor, variant: str) -> torch.Tensor:
    """Apply a control variant to canonical jitter.

    Args:
        jitter (..., 2): (jx, jy). variant: one of VARIANTS.
    Returns:
        (..., 2) modified jitter ('correct' returns it unchanged).
    """
    if variant not in _SIGNS:
        raise ValueError(f"unknown variant {variant}; choose from {VARIANTS}")
    return jitter * torch.tensor(_SIGNS[variant], dtype=jitter.dtype, device=jitter.device)


def accumulate_static(colors: torch.Tensor, jitters: torch.Tensor, scale: int):
    """Average the jittered samples of several frames of a static view per HR pixel.

    Args:
        colors (N, 3, h, w): LR colour of N frames. jitters (N, 2): their (jx, jy).
        scale: HR / LR factor.
    Returns:
        avg    (1, 3, H, W): mean sample per HR pixel (0 where none landed).
        counts (1, 1, H, W): number of samples per HR pixel.
    """
    n, _, h, w = colors.shape
    H, W = h * scale, w * scale
    sums, counts = accumulate_to_hr(colors, lr_sample_positions(jitters, h, w), scale, H, W)
    sums, counts = sums.sum(0, keepdim=True), counts.sum(0, keepdim=True)
    return sums / counts.clamp(min=1), counts


def score_accumulation(avg: torch.Tensor, counts: torch.Tensor, hr: torch.Tensor) -> dict:
    """PSNR on covered pixels, coverage and samples per covered pixel.

    Args:
        avg (1,3,H,W), counts (1,1,H,W) from accumulate_static; hr (1,3,H,W) reference.
    Returns:
        dict(psnr [dB, linear RGB, covered pixels only], coverage, spp).
    """
    covered = (counts > 0).float()
    mse = (((avg - hr) ** 2) * covered).sum() / (covered.sum() * hr.shape[1]).clamp(min=1)
    return dict(psnr=float(10 * torch.log10(1 / mse.clamp(min=1e-12))),
                coverage=float(covered.mean()),
                spp=float(counts.sum() / covered.sum().clamp(min=1)))


def static_signal(source: FrameSource, scene: str, start: int, end: int,
                  variants=VARIANTS) -> dict:
    """Run the check on one stationary segment [start, end) for every variant.

    Args:
        source, scene: data. start, end: a range from source.stationary_segments(scene).
        variants: subset of VARIANTS.
    Returns:
        {variant: dict(psnr, coverage, spp)}, plus 'n_frames'. Reference = HR of frame `start`.
    """
    scale = source.conventions.scale
    frames = [source.load_frame(scene, i, with_hr=False) for i in range(start, end)]
    colors = torch.stack([f["color"] for f in frames])
    jitters = torch.stack([f["jitter"] for f in frames])
    hr = source.load_frame(scene, start)["hr"].unsqueeze(0)
    out = {"n_frames": end - start}
    for v in variants:
        avg, counts = accumulate_static(colors, variant_jitter(jitters, v), scale)
        out[v] = score_accumulation(avg, counts, hr)
    return out


def run_static_check(source: FrameSource, scenes: list[str], min_frames: int = 2,
                     variants=VARIANTS) -> list[dict]:
    """static_signal over every stationary segment of the given scenes.

    Returns: one flat row per segment: scene, start, end, n_frames, psnr_<variant>,
    coverage / spp (correct variant), coverage_<variant>.
    """
    rows = []
    for scene in scenes:
        for s, e in source.stationary_segments(scene):
            if e - s < min_frames:
                continue
            r = static_signal(source, scene, s, e, variants)
            row = {"scene": scene, "start": s, "end": e, "n_frames": r["n_frames"]}
            row.update({f"psnr_{v}": r[v]["psnr"] for v in variants})
            row.update(coverage=r["correct"]["coverage"], spp=r["correct"]["spp"])
            row.update({f"coverage_{v}": r[v]["coverage"] for v in variants if v != "correct"})
            rows.append(row)
    return rows
