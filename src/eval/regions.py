"""Where do the errors come from? Error split by image region (B14). Owner: B.

Every pixel of a scored frame t (whose previous frame t-1 is also scored) is in exactly one region,
tested in this order. Regions use only the inputs and the reference, never a method's output,
so they are the same for every method:
    no_history   the model cannot reuse its history: warped position outside the frame, or depth test
                 failed (geometry.history_validity, the test the model itself uses). Includes true
                 disocclusions and near surfaces rejected because the camera moved towards them
                 (scripts/diagnostics/depth_test_rejection.py)
    changed      valid history, but the reference changed along the motion at low frequency:
                 |box_LIGHT_BOX(hr_t - W(hr_{t-1}))| > LIGHT_THR (sRGB, mean over channels): lighting,
                 reflections, and effects the MVs do not describe, such as particles
                 (box filter: single-pixel aliasing differences of thin structures cancel)
    detail       gradient magnitude of the reference luma > DETAIL_THR (edges, thin structures)
    smooth       everything else
A second partition splits no_history by the reason (NO_HISTORY_SPLIT, history_split):
    history      = not no_history
    recoverable  inside the frame, failed the depth test, but passes it once the previous depth is
                 shifted by the frame's median depth change dz (camera moving forward / backward)
    lost         outside the frame or failed even after the shift (true disocclusions)
Squared errors are pooled over all pixels of a region over all scored frames, in the metric space
(sRGB). Reads HR of scored frames only, so the evaluation protocol is unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..geometry import backward_warp, history_validity, upsample_mv
from ..geometry.occlusion import depth_consistent
from .metrics import to_metric_space

REGIONS = ("no_history", "changed", "detail", "smooth")
NO_HISTORY_SPLIT = ("history", "recoverable", "lost")
LIGHT_BOX, LIGHT_THR, DETAIL_THR = 17, 0.03, 0.10
LUMA = (0.2126, 0.7152, 0.0722)


def _cpu_if_mps(*ts):
    return [t.cpu() if t.device.type == "mps" else t for t in ts]     # MPS grid_sample: no border padding


def region_masks(hr_prev: torch.Tensor, hr_cur: torch.Tensor, mv_lr: torch.Tensor, depth_prev: torch.Tensor,
                 depth_cur: torch.Tensor, scale: int, rel_threshold: float = 0.05) -> dict[str, torch.Tensor]:
    """Region masks of one frame.

    Args:
        hr_prev, hr_cur (1,3,H,W): canonical linear references of t-1 and t.
        mv_lr (1,2,h,w), depth_prev / depth_cur (1,1,h,w): canonical LR buffers.
        scale: HR / LR factor; rel_threshold: depth tolerance of history_validity.
    Returns:
        {region: (1,1,H,W) bool}, a partition of the frame.
    """
    hr_prev, hr_cur, mv_lr, depth_prev, depth_cur = _cpu_if_mps(hr_prev, hr_cur, mv_lr, depth_prev, depth_cur)
    mv_hr = upsample_mv(mv_lr.float(), scale)
    valid = history_validity(depth_cur.float(), depth_prev.float(), mv_hr, scale, rel_threshold) > 0.5
    cur, prev = to_metric_space(hr_cur.float()), to_metric_space(hr_prev.float())
    diff = (cur - backward_warp(prev, mv_hr)[0]) * valid
    # mean of the change over the valid pixels of the box
    weight = F.avg_pool2d(valid.float(), LIGHT_BOX, 1, LIGHT_BOX // 2)
    low = F.avg_pool2d(diff, LIGHT_BOX, 1, LIGHT_BOX // 2) / weight.clamp(min=1e-6)
    light = valid & (low.abs().mean(1, keepdim=True) > LIGHT_THR)
    y = (cur * cur.new_tensor(LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)
    gx = F.pad(y[..., :, 1:] - y[..., :, :-1], (0, 1))
    gy = F.pad(y[..., 1:, :] - y[..., :-1, :], (0, 0, 0, 1))
    detail = valid & ~light & ((gx ** 2 + gy ** 2).sqrt() > DETAIL_THR)
    return {"no_history": ~valid, "changed": light, "detail": detail, "smooth": valid & ~light & ~detail}


def rejection_masks(depth_cur, depth_prev, mv_hr, scale: int, thr: float = 0.05) -> tuple[dict, float]:
    """Why history is rejected. depth_cur / depth_prev (1,1,h,w) canonical LR depth, mv_hr (1,2,H,W).

    Returns ({accepted, outside, recoverable, rejected: (1,1,H,W) bool}, dz): a partition of the frame;
    accepted = geometry.history_validity; recoverable = inside, fails the test, passes it after shifting
    the warped previous depth by dz (median of cur - prev over the inside pixels).
    """
    depth_cur, depth_prev, mv_hr = _cpu_if_mps(depth_cur, depth_prev, mv_hr)
    up = lambda d: F.interpolate(d.float(), scale_factor=scale, mode="nearest")  # noqa: E731
    cur = up(depth_cur)
    prev, inside = backward_warp(up(depth_prev), mv_hr.float(), mode="nearest")
    inside = inside > 0.5
    ok = depth_consistent(cur, prev, thr) > 0.5
    dz = float((cur - prev)[inside].median()) if inside.any() else 0.0
    ok_dz = depth_consistent(cur, prev + dz, thr) > 0.5
    return {"accepted": inside & ok, "outside": ~inside, "recoverable": inside & ~ok & ok_dz,
            "rejected": inside & ~ok & ~ok_dz}, dz


def history_split(mv_lr, depth_prev, depth_cur, scale: int, rel_threshold: float = 0.05) -> dict[str, torch.Tensor]:
    """{history, recoverable, lost: (1,1,H,W) bool}, a partition of the frame (NO_HISTORY_SPLIT).
    Inputs as region_masks; recoverable + lost = region_masks(...)["no_history"]."""
    mv_hr = upsample_mv(_cpu_if_mps(mv_lr)[0].float(), scale)
    m, _ = rejection_masks(depth_cur, depth_prev, mv_hr, scale, rel_threshold)
    return {"history": m["accepted"], "recoverable": m["recoverable"], "lost": m["outside"] | m["rejected"]}


def squared_error(out: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    """(1,3,H,W) x2, canonical linear -> (1,1,H,W) squared error in the metric space, mean over RGB."""
    out, hr = _cpu_if_mps(out, hr)
    return (to_metric_space(out.float().clamp(0, 1)) - to_metric_space(hr.float())).pow(2).mean(1, keepdim=True)


class RegionAccumulator:
    """Pools squared error and pixel counts per method and region (regions: names of a partition)."""

    def __init__(self, regions: tuple[str, ...] = REGIONS):
        self.regions = tuple(regions)
        self.n = dict.fromkeys(self.regions, 0)
        self.se: dict[str, dict[str, float]] = {}

    def add(self, masks: dict[str, torch.Tensor], errors: dict[str, torch.Tensor]):
        """One frame: masks from region_masks, errors {method: squared_error map}."""
        for r in self.regions:
            self.n[r] += int(masks[r].sum())
        for m, e in errors.items():
            d = self.se.setdefault(m, dict.fromkeys(self.regions, 0.0))
            for r in self.regions:
                d[r] += float(e[masks[r]].double().sum())

    def summary(self) -> dict:
        """{"pixel_share": {region}, "methods": {method: {region: {psnr, mse, error_share}}}}.
        psnr is from the pooled MSE of the region (not a mean of per-frame PSNRs)."""
        total = max(sum(self.n.values()), 1)
        out = {"pixel_share": {r: self.n[r] / total for r in self.regions}, "methods": {}}
        for m, d in self.se.items():
            s = sum(d.values())
            out["methods"][m] = {}
            for r in self.regions:
                mse = d[r] / self.n[r] if self.n[r] else math.nan
                out["methods"][m][r] = {"mse": mse, "psnr": -10 * math.log10(mse) if mse > 0 else math.nan,
                                        "error_share": d[r] / s if s > 0 else math.nan}
        return out


def format_regions(results: dict[str, dict]) -> str:
    """Markdown, one table per scene from {scene: RegionAccumulator.summary()}."""
    lines = []
    for scene, s in results.items():
        ms = list(s["methods"])
        lines += [f"**{scene}** (PSNR in dB of the pooled region error; in brackets: share of the method's total error)\n",
                  "| Region | pixels | " + " | ".join(ms) + " |", "|---|---|" + "---|" * len(ms)]
        for r in s["pixel_share"]:
            cells = []
            for m in ms:
                v = s["methods"][m][r]
                cells.append("–" if math.isnan(v["psnr"]) else f"{v['psnr']:.2f} ({100 * v['error_share']:.0f}%)")
            lines.append(f"| {r} | {100 * s['pixel_share'][r]:.1f}% | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def region_deltas(s: dict, base: str, method: str) -> dict:
    """How the change of the total MSE of `method` vs `base` splits over the regions of one summary.

    Returns {"total": {"d_psnr", "d_mse"}, region: {"d_psnr", "contribution"}}, where contribution is
    the region's share of the total MSE change (pixel_share * d_mse of the region / total d_mse;
    the contributions sum to 1, a region can be > 1 or < 0 when others go the other way).
    """
    a, b = s["methods"][base], s["methods"][method]
    tot = lambda d: sum(s["pixel_share"][r] * d[r]["mse"] for r in s["pixel_share"] if not math.isnan(d[r]["mse"]))  # noqa: E731
    d_tot = tot(b) - tot(a)
    out = {"total": {"d_mse": d_tot, "d_psnr": -10 * math.log10(tot(b) / tot(a)) if tot(a) > 0 else math.nan}}
    for r in s["pixel_share"]:
        if math.isnan(a[r]["mse"]):
            out[r] = {"d_psnr": math.nan, "contribution": math.nan}
            continue
        dm = s["pixel_share"][r] * (b[r]["mse"] - a[r]["mse"])
        out[r] = {"d_psnr": b[r]["psnr"] - a[r]["psnr"], "contribution": dm / d_tot if d_tot else math.nan}
    return out


def format_region_deltas(rows: dict[str, dict], base: str, method: str) -> str:
    """Markdown table, one row per {label: summary}: total dPSNR, then per region dPSNR [contribution]."""
    if not rows:
        return ""
    regions = list(next(iter(rows.values()))["pixel_share"])
    lines = [f"{method} vs {base}: change of PSNR in dB per region; in brackets the region's share of the "
             "change of the total squared error\n",
             "| | total | " + " | ".join(regions) + " |", "|---|---|" + "---|" * len(regions)]
    for label, s in rows.items():
        d = region_deltas(s, base, method)
        cells = ["–" if math.isnan(d[r]["d_psnr"]) else f"{d[r]['d_psnr']:+.2f} [{100 * d[r]['contribution']:.0f}%]"
                 for r in regions]
        lines.append(f"| {label} | {d['total']['d_psnr']:+.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
