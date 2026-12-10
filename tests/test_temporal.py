"""Tests for the temporal stability metric (src/eval/temporal.py) and its runner integration."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sources import MockSource  # noqa: E402
from src.eval.runner import BicubicMethod, Method, evaluate, format_table  # noqa: E402
from src.eval.temporal import TEMPORAL_METRICS, TemporalTracker, temporal_errors  # noqa: E402

H, W, S = 8, 12, 2                                                     # LR size, scale


def pattern(shift: int = 0) -> torch.Tensor:
    """HR image (1, 3, 2H, 2W) with a horizontal ramp moved right by `shift` HR pixels."""
    x = (torch.arange(S * W, dtype=torch.float32) - shift) / (S * W)
    return x.clamp(0, 1).view(1, 1, 1, -1).expand(1, 3, S * H, S * W).contiguous()


def static_inputs():
    return torch.zeros(1, 2, H, W), torch.ones(1, 1, H, W), torch.ones(1, 1, H, W)


def test_identical_static_frames_have_zero_error():
    mv, dp, dc = static_inputs()
    img = pattern()
    r = temporal_errors(img, img, img, img, mv, dp, dc, S)
    assert r["valid_frac"] == 1.0
    assert all(r[k] == pytest.approx(0.0, abs=1e-12) for k in TEMPORAL_METRICS)


def test_flicker_is_caught_and_reference_change_is_not_penalized():
    mv, dp, dc = static_inputs()
    hr = pattern()
    flicker = (hr + 0.1).clamp(0, 1)                                   # output jumps, reference doesn't
    r = temporal_errors(hr, flicker, hr, hr, mv, dp, dc, S)
    assert r["twarp_ref"] == pytest.approx(0.0, abs=1e-12)
    assert r["tdiff"] > 1e-3 and r["tdiff"] == pytest.approx(r["twarp"])
    # lighting change present in the reference too: output that follows it has tdiff = 0
    hr2 = (hr * 0.5)
    r2 = temporal_errors(hr, hr2, hr, hr2, mv, dp, dc, S)
    assert r2["twarp"] > 1e-3 and r2["tdiff"] == pytest.approx(0.0, abs=1e-12)


def test_motion_is_compensated():
    # content moves right by 2 HR px = 1 LR px; canonical MV points current -> previous: -1 LR px
    prev, cur = pattern(0), pattern(2)
    mv = torch.zeros(1, 2, H, W)
    mv[:, 0] = -1.0
    _, dp, dc = static_inputs()
    r = temporal_errors(prev, cur, prev, cur, mv, dp, dc, S)
    assert r["valid_frac"] < 1.0                                       # left column comes from outside
    assert r["twarp"] < 1e-10                                          # perfectly compensated
    r0 = temporal_errors(prev, cur, prev, cur, torch.zeros_like(mv), dp, dc, S)
    assert r0["twarp"] > 1e-4                                          # without MVs it is not


def test_disoccluded_pixels_are_ignored():
    mv, dp, dc = static_inputs()
    dc = dc.clone()
    dc[..., : H // 2, :] = 5.0                                         # top half: depth jump
    hr = pattern()
    out = hr.clone()
    out[..., : S * H // 2, :] += 0.5                                   # error only there
    r = temporal_errors(hr, out.clamp(0, 1), hr, hr, mv, dp, dc, S)
    assert r["valid_frac"] == pytest.approx(0.5)
    assert r["tdiff"] == pytest.approx(0.0, abs=1e-12)


def test_tracker_needs_consecutive_scored_frames():
    mv, dp, dc = static_inputs()
    frame = {"mv": mv, "depth": dc}
    tr = TemporalTracker(S)
    img = pattern()
    assert all(math.isnan(v) for v in tr.update(10, img, img, frame).values())   # no predecessor
    assert tr.update(11, img, img, frame)["tdiff"] == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(tr.update(13, img, img, frame)["tdiff"])                   # gap
    tr.reset()
    assert math.isnan(tr.update(14, img, img, frame)["tdiff"])                   # new segment


class FlickerMethod(Method):
    """Bicubic plus a +/- 0.05 offset that alternates every frame (artificial flicker)."""
    recurrent = True
    name = "flicker"

    def reset(self, scene):
        self.k = 0

    def step(self, frame):
        self.k += 1
        out = BicubicMethod().step(frame)
        return out + (0.05 if self.k % 2 else -0.05)


def test_runner_temporal_metric(tiny_root):
    src = MockSource(tiny_root)
    kw = dict(frames="second_half", adapt_fraction=0.5, device="cpu", verbose=False)
    base = evaluate(BicubicMethod(), src, ["tiny"], metrics=("psnr", "temporal"), **kw)
    assert base["metrics"] == ["psnr", *TEMPORAL_METRICS]
    rows = base["per_frame"]
    assert math.isnan(rows[0]["tdiff"]) and not math.isnan(rows[1]["tdiff"])   # first scored frame
    flick = evaluate(FlickerMethod(), src, ["tiny"], metrics=("psnr", "temporal"), **kw)
    assert flick["mean"]["tdiff"] > base["mean"]["tdiff"] + 3e-3          # +/-0.05 linear jump each frame
    assert flick["mean"]["twarp_ref"] == pytest.approx(base["mean"]["twarp_ref"])  # method-independent
    assert "tdiff" in format_table(flick)
    plain = evaluate(BicubicMethod(), src, ["tiny"], metrics=("psnr",), **kw)
    assert "tdiff" not in plain["per_frame"][0]                         # optional: off by default
    with pytest.raises(ValueError):
        evaluate(BicubicMethod(), src, ["tiny"], metrics=("flow",), **kw)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_temporal_errors_on_mps_match_cpu():
    # MPS grid_sample has no border padding: temporal_errors falls back to the CPU
    mv, dp, dc = static_inputs()
    prev, cur = pattern(0), (pattern(2) + 0.05).clamp(0, 1)
    ref = temporal_errors(prev, cur, prev, prev, mv, dp, dc, S)
    r = temporal_errors(*(t.to("mps") for t in (prev, cur, prev, prev, mv, dp, dc)), S)
    assert all(r[k] == pytest.approx(ref[k], rel=1e-5, abs=1e-9) for k in TEMPORAL_METRICS)


def test_check_range_rejects_impossible_scores():
    from src.eval.runner import check_range
    check_range({"scene": "s", "frame": 0, "ssim": 0.9, "lpips": 0.1})
    with pytest.raises(RuntimeError, match="impossible"):
        check_range({"scene": "s", "frame": 0, "ssim": 1.69})
    with pytest.raises(RuntimeError):
        check_range({"scene": "s", "frame": 0, "lpips": -0.2})
