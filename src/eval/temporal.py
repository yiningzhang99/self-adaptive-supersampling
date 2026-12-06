"""Temporal stability metric (B13). Owner: B.

Success criterion of the project: adaptation must not add temporal artifacts (flicker,
shimmering). Per scored frame t whose previous frame t-1 is also scored (same segment):

    D_out(p) = out_t(p) - W(out_{t-1})(p)      W = backward warp with the canonical MVs of frame t
    D_ref(p) = hr_t(p)  - W(hr_{t-1})(p)

on the pixels where the warped history is valid (geometry.history_validity: inside the frame and
depth-consistent, i.e. not disoccluded). Images are compared in the metric space (sRGB). Metrics
(all lower is better, mean over valid pixels and colour channels):

    twarp     = mean D_out^2   warping error of the output (how much it changes along motion)
    twarp_ref = mean D_ref^2   the same for the reference: lighting changes, animated textures,
                               MV errors; what a perfect method would get
    tdiff     = mean (D_out - D_ref)^2
                               temporal change of the output that the reference does not have:
                               0 when the output changes exactly like the reference. Main number.

Only uses HR of scored frames (t and t-1 both scored), so the evaluation protocol is unchanged.
The first scored frame of each segment has no scored predecessor and gets NaN (skipped in means).
"""
from __future__ import annotations

import math

import torch

from ..geometry import backward_warp, history_validity, upsample_mv
from .metrics import to_metric_space

TEMPORAL = "temporal"                                # name accepted by evaluate(metrics=...)
TEMPORAL_METRICS = ("tdiff", "twarp", "twarp_ref")


def temporal_errors(out_prev: torch.Tensor, out_cur: torch.Tensor, hr_prev: torch.Tensor,
                    hr_cur: torch.Tensor, mv_lr: torch.Tensor, depth_prev: torch.Tensor,
                    depth_cur: torch.Tensor, scale: int, rel_threshold: float = 0.05) -> dict:
    """Temporal errors of one frame pair.

    Args:
        out_prev, out_cur, hr_prev, hr_cur (1, 3, H, W): canonical linear RGB.
        mv_lr (1, 2, h, w): canonical MVs of the current frame (LR pixels, current -> previous).
        depth_prev, depth_cur (1, 1, h, w): canonical LR depth.
        scale: HR / LR factor. rel_threshold: depth tolerance of history_validity.
    Returns:
        dict(tdiff, twarp, twarp_ref, valid_frac); errors are NaN if no pixel is valid.
    """
    if out_cur.device.type == "mps":                 # MPS grid_sample has no border padding
        out_prev, out_cur, hr_prev, hr_cur, mv_lr, depth_prev, depth_cur = (
            t.cpu() for t in (out_prev, out_cur, hr_prev, hr_cur, mv_lr, depth_prev, depth_cur))
    mv_hr = upsample_mv(mv_lr.float(), scale)
    valid = history_validity(depth_cur.float(), depth_prev.float(), mv_hr, scale, rel_threshold)
    m = lambda x: to_metric_space(x.float().clamp(0, 1))  # noqa: E731
    w_out, _ = backward_warp(m(out_prev), mv_hr)
    w_ref, _ = backward_warp(m(hr_prev), mv_hr)
    d_out, d_ref = m(out_cur) - w_out, m(hr_cur) - w_ref
    n = valid.sum() * d_out.shape[1]
    res = {"valid_frac": float(valid.mean())}
    for k, d in (("tdiff", d_out - d_ref), ("twarp", d_out), ("twarp_ref", d_ref)):
        res[k] = float((d.pow(2) * valid).sum() / n) if n > 0 else math.nan
    return res


class TemporalTracker:
    """Keeps the previous scored frame of a segment and scores consecutive pairs.

    Call reset() at every segment start, then update() for every scored frame in order.
    """

    def __init__(self, scale: int, rel_threshold: float = 0.05):
        self.scale, self.rel_threshold = scale, rel_threshold
        self.reset()

    def reset(self):
        self.prev = None                                     # (idx, out, hr, depth)

    def update(self, idx: int, out: torch.Tensor, hr: torch.Tensor, frame: dict) -> dict:
        """Score frame idx against the previous scored frame; returns TEMPORAL_METRICS (NaN when
        idx - 1 was not scored in this segment)."""
        res = {k: math.nan for k in TEMPORAL_METRICS}
        if self.prev is not None and self.prev[0] == idx - 1:
            _, out_p, hr_p, depth_p = self.prev
            r = temporal_errors(out_p, out, hr_p, hr, frame["mv"], depth_p, frame["depth"],
                                self.scale, self.rel_threshold)
            res = {k: r[k] for k in TEMPORAL_METRICS}
        self.prev = (idx, out.detach(), hr, frame["depth"])
        return res
