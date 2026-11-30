"""Tests for the model-free checks (src/checks/). Run: pytest -q"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.warp_check import (PSNR_CAP, masked_psnr, run_warp_check, select_frames,  # noqa: E402
                                   summarize, warp_check_frame)
from src.data.sources import MockSource  # noqa: E402


def test_masked_psnr():
    a = torch.zeros(1, 3, 4, 4)
    b = a.clone()
    b[..., :2] = 0.1                                       # error only in the left half
    m = torch.zeros(1, 1, 4, 4)
    m[..., 2:] = 1
    assert masked_psnr(a, b, m) == PSNR_CAP                # masked-out error is ignored
    assert math.isclose(masked_psnr(a, b, 1 - m), 20.0, abs_tol=1e-4)    # mse 0.01 -> 20 dB
    assert math.isnan(masked_psnr(a, b, torch.zeros_like(m)))


def test_select_frames_kinds(tiny_root):
    src = MockSource(tiny_root)                            # frames 0-15 static, 16-23 moving
    sel = select_frames(src, "tiny", n_moving=3, n_static=4)
    static = [t for t, k in sel if k == "static"]
    moving = [t for t, k in sel if k == "moving"]
    assert len(static) == 4 and all(1 <= t <= 15 for t in static)
    assert len(moving) == 3 and all(t >= 16 for t in moving)
    assert all(t >= 1 for t, _ in sel)                     # t-1 must exist in the same segment


def test_warp_check_frame_on_mock(tiny_root):
    src = MockSource(tiny_root)
    r = warp_check_frame(src.load_frame("tiny", 19), src.load_frame("tiny", 20), scale=2)
    assert r["correct"] > 30 and r["correct"] > r["negated"] + 8 and r["correct"] > r["zero"] + 8, r
    assert 0.8 < r["valid_frac"] <= 1 and 0 <= r["unchanged_frac"] <= 1 and r["mv_mean_px"] > 0


def test_run_warp_check_summary(tiny_root):
    src = MockSource(tiny_root)
    rows = run_warp_check(src, ["tiny"], n_moving=2, n_static=2)
    summary = {s["kind"]: s for s in summarize(rows)}
    assert len(rows) == 4 and summary["moving"]["n"] == 2 and summary["static"]["n"] == 2
    assert summary["static"]["correct"] >= 40              # static mock frames are identical
    assert summary["moving"]["correct"] > summary["moving"]["negated"] + 8
