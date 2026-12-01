"""Bicubic baseline sweep (B3): PSNR of simple upsamplers under several settings. Owner: B.

Why: our bicubic baseline (scripts/evaluate.py) gives 26.46 dB on the QRISP test set, the paper
reports 29.51 dB. This sweep recomputes PSNR straight from the PNG files (not through
QrispSource.load_frame) for every combination of
  - LR input folder:         Native | MipBiasMinus1 | MipBiasMinus1Jittered (ours)
  - upsampler:               bicubic | bilinear
  - interpolation space:     srgb (stored values) | linear (ours)
  - metric space:            srgb (ours, src/eval/metrics.py) | linear
plus `1080p/Native` vs the reference (an upper bound, not an upsampler), so the team can see
which setting the paper's number corresponds to. Reference = 1080p/Enhanced.

This is a diagnostic of the baseline only: it reads test-scene references, as final scoring does,
and must not be used to tune anything of our method.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from src.data.conventions import to_canonical_color
from src.data.qrisp_io import frame_path, read_png_rgba
from src.eval.metrics import linear_to_srgb, srgb_to_linear

INPUTS = ("Native", "MipBiasMinus1", "MipBiasMinus1Jittered")
MODES = ("bicubic", "bilinear")
SPACES = ("srgb", "linear")
OURS = "MipBiasMinus1Jittered|bicubic|interp-linear|metric-srgb"     # = scripts/evaluate.py bicubic


def setting_name(inp: str, mode: str, interp: str, metric: str) -> str:
    return f"{inp}|{mode}|interp-{interp}|metric-{metric}"


def psnr_in(pred_lin: torch.Tensor, ref_lin: torch.Tensor, space: str) -> float:
    """PSNR (dB, peak 1) of one image pair, computed in `space`.

    Args:
        pred_lin, ref_lin (1, 3, H, W): linear RGB; pred is clamped to [0, 1].
        space: 'srgb' (encode both first) or 'linear'.
    """
    p, r = pred_lin.clamp(0, 1), ref_lin.clamp(0, 1)
    if space == "srgb":
        p, r = linear_to_srgb(p), linear_to_srgb(r)
    elif space != "linear":
        raise ValueError(f"unknown space {space}")
    mse = float(((p - r) ** 2).mean())
    return 10.0 * np.log10(1.0 / max(mse, 1e-10))


def upsample(lr_lin: torch.Tensor, scale: int, mode: str, space: str) -> torch.Tensor:
    """Upsample a linear LR image, interpolating in `space`; returns linear RGB.

    Args:
        lr_lin (1, 3, h, w): linear RGB.
        mode: 'bicubic' | 'bilinear' (align_corners=False, as src/eval/baselines.py).
        space: 'linear' (interpolate linear values) or 'srgb' (interpolate stored sRGB values).
    Returns:
        (1, 3, scale*h, scale*w) linear RGB (sRGB results are decoded back, after clamping).
    """
    x = linear_to_srgb(lr_lin.clamp(0, 1)) if space == "srgb" else lr_lin
    y = F.interpolate(x, scale_factor=scale, mode=mode, align_corners=False)
    return srgb_to_linear(y.clamp(0, 1)) if space == "srgb" else y


def sweep_frame(lrs: dict, ref: torch.Tensor, scale: int = 2, hr_native: torch.Tensor | None = None) -> dict:
    """All settings for one frame.

    Args:
        lrs: {input folder name: (1, 3, h, w) linear RGB}.
        ref (1, 3, H, W): linear reference. hr_native (1, 3, H, W) or None: native HR render.
    Returns:
        {setting_name: PSNR in dB}, plus 'hr_native|metric-<space>' if hr_native is given.
    """
    out = {}
    for inp, lr in lrs.items():
        for mode in MODES:
            for interp in SPACES:
                up = upsample(lr, scale, mode, interp)
                for metric in SPACES:
                    out[setting_name(inp, mode, interp, metric)] = psnr_in(up, ref, metric)
    if hr_native is not None:
        for metric in SPACES:
            out[f"hr_native|metric-{metric}"] = psnr_in(hr_native, ref, metric)
    return out


def _read_lin(path, conv, device) -> torch.Tensor:
    return torch.from_numpy(to_canonical_color(read_png_rgba(path), conv))[None].to(device)


def sweep(source, scenes, every: int = 1, inputs=INPUTS, device: str = "cpu", workers: int = 8) -> list[dict]:
    """Run sweep_frame on every `every`-th frame of each scene (QrispSource only).

    Returns rows {scene, segment, frame (local), local_fraction, <setting>: PSNR, ...}.
    """
    conv = source.conventions
    jobs = []
    for scene in scenes:
        sd = source._scene_dir(scene)                       # folder of the scene (QrispSource)
        for s, e in source.segments(scene):
            seg, _ = source.locate(scene, s)
            jobs += [(scene, sd, seg, f, e - s) for f in range(0, e - s, every)]

    def load(job):
        scene, sd, seg, f, n = job
        lrs = {inp: _read_lin(frame_path(sd, "540p", inp, seg, f, "png"), conv, device) for inp in inputs}
        ref = _read_lin(frame_path(sd, "1080p", "Enhanced", seg, f, "png"), conv, device)
        nat = _read_lin(frame_path(sd, "1080p", "Native", seg, f, "png"), conv, device)
        return job, lrs, ref, nat

    rows, chunk = [], 2 * workers
    with ThreadPoolExecutor(workers) as ex:                 # PNG decoding dominates
        for i in range(0, len(jobs), chunk):                # bounded prefetch: memory stays O(chunk)
            for (scene, _, seg, f, n), lrs, ref, nat in ex.map(load, jobs[i:i + chunk]):
                row = {"scene": scene, "segment": seg, "frame": f, "local_fraction": f / n}
                row.update(sweep_frame(lrs, ref, hr_native=nat))
                rows.append(row)
    return rows


def summarize(rows: list[dict], adapt_fraction: float = 0.5) -> dict:
    """{setting: {'full': mean PSNR over frames, 'second_half': same on frames with
    local_fraction >= adapt_fraction}}."""
    keys = [k for k in rows[0] if "|" in k]
    half = [r for r in rows if r["local_fraction"] >= adapt_fraction]
    return {k: {"full": float(np.mean([r[k] for r in rows])),
                "second_half": float(np.mean([r[k] for r in half])) if half else float("nan")} for k in keys}
