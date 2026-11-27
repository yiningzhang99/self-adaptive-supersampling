"""Tests for src/geometry: exact unit cases + checks against mock ground truth."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sources import MockSource  # noqa: E402
from src.geometry import (accumulate_to_hr, backward_warp, gather_containing,  # noqa: E402
                          history_validity, lr_sample_positions, place_samples, upsample_mv)


def _b(x):
    return x.unsqueeze(0)


def _masked_psnr(a, b, m):
    e = ((a - b) ** 2 * m).sum() / (m.sum() * a.shape[1])
    return float(10 * torch.log10(1 / e))


# --------------------------------------------------------------------------- sampling
def test_place_samples_exact_positions():
    """jitter (+0.3, -0.2) at 2x: x = 2j+1.6 -> col 2j+1 ; y = 2i+0.6 -> row 2i."""
    color = torch.rand(1, 3, 4, 5)
    placed, mask = place_samples(color, torch.tensor([[0.3, -0.2]]), scale=2)
    assert placed.shape == (1, 3, 8, 10) and mask.shape == (1, 1, 8, 10)
    assert torch.equal(placed[:, :, 0::2, 1::2], color)
    assert mask[:, :, 0::2, 1::2].all() and mask.sum() == 20
    assert placed[:, :, 1::2].abs().sum() == 0 and placed[:, :, :, 0::2].abs().sum() == 0


def test_gather_is_inverse_of_place():
    color = torch.rand(2, 3, 6, 7)
    jitter = torch.tensor([[-0.4, 0.1], [0.25, 0.45]])
    placed, _ = place_samples(color, jitter, 2)
    back, inside = gather_containing(placed, lr_sample_positions(jitter, 6, 7), 2)
    assert inside.all() and torch.allclose(back, color)


def test_accumulate_matches_numpy_reference(tiny_root):
    """Static accumulation via geometry == independent numpy implementation (test_data.py)."""
    from test_data import _static_accumulate
    src = MockSource(tiny_root)
    s0, s1 = src.stationary_segments("tiny")[0]
    hr = _b(src.load_frame("tiny", s0)["hr"])
    sums = counts = 0
    for t in range(s0, s1):
        f = src.load_frame("tiny", t, with_hr=False)
        s, c = accumulate_to_hr(_b(f["color"]), lr_sample_positions(_b(f["jitter"]), 24, 40), 2, 48, 80)
        sums, counts = sums + s, counts + c
    avg = sums / counts.clamp(min=1)
    psnr_geom = float(10 * torch.log10(1 / ((avg - hr) ** 2).mean()))
    psnr_np, _ = _static_accumulate(src, "tiny")
    assert abs(psnr_geom - psnr_np) < 1e-3, (psnr_geom, psnr_np)


# --------------------------------------------------------------------------- warp
def test_backward_warp_integer_shift_sign():
    """Canonical MV: out(p) = prev(p + mv). With mv = (+3, -2): out[y, x] = prev[y-2, x+3]."""
    prev = torch.rand(1, 3, 16, 20)
    mv = torch.zeros(1, 2, 16, 20)
    mv[:, 0], mv[:, 1] = 3.0, -2.0
    out, inside = backward_warp(prev, mv)
    assert torch.allclose(out[:, :, 2:, :-3], prev[:, :, :-2, 3:], atol=1e-5)
    assert inside[:, :, 2:, :-3].all() and not inside[:, :, :2].any() and not inside[:, :, :, -3:].any()


def test_upsample_mv_units():
    mv = torch.tensor([1.25, -0.5]).view(1, 2, 1, 1).expand(1, 2, 3, 4)
    up = upsample_mv(mv, 2)
    assert up.shape == (1, 2, 6, 8) and torch.allclose(up[:, 0], torch.tensor(2.5)) and torch.allclose(up[:, 1], torch.tensor(-1.0))


def test_warp_check_on_mock(tiny_root):
    """Warp HR_{t-1} -> t with the scene's MVs: much closer to HR_t than with negated / no MVs."""
    src = MockSource(tiny_root)
    t = 20                                                     # moving segment
    f0, f1 = src.load_frame("tiny", t - 1), src.load_frame("tiny", t)
    mv_hr = upsample_mv(_b(f1["mv"]), 2)
    valid = history_validity(_b(f1["depth"]), _b(f0["depth"]), mv_hr, 2)
    score = {}
    for name, mv in (("correct", mv_hr), ("negated", -mv_hr), ("zero", 0 * mv_hr)):
        warped, _ = backward_warp(_b(f0["hr"]), mv)
        score[name] = _masked_psnr(warped, _b(f1["hr"]), valid)
    assert score["correct"] > 30, score
    assert score["correct"] > score["negated"] + 8 and score["correct"] > score["zero"] + 8, score


# --------------------------------------------------------------------------- occlusion
def test_history_validity_flags_disocclusion(tiny_root):
    """Moving frame: some pixels invalid (disocclusion / out of frame), but most valid.
    Every invalid pixel inside the frame must be a real surface change (bg <-> disc)."""
    src = MockSource(tiny_root)
    t = 20
    f0, f1 = src.load_frame("tiny", t - 1), src.load_frame("tiny", t)
    mv_hr = upsample_mv(_b(f1["mv"]), 2)
    valid = history_validity(_b(f1["depth"]), _b(f0["depth"]), mv_hr, 2)
    frac = float(valid.mean())
    assert 0.8 < frac < 1.0, frac

    # Independent check: warp previous depth and compare surfaces directly.
    d_prev = torch.nn.functional.interpolate(_b(f0["depth"]), scale_factor=2, mode="nearest")
    d_cur = torch.nn.functional.interpolate(_b(f1["depth"]), scale_factor=2, mode="nearest")
    d_warp, inside = backward_warp(d_prev, mv_hr, mode="nearest")
    changed = (d_warp != d_cur) & (inside > 0)
    assert torch.equal((valid == 0) & (inside > 0), changed)


def test_history_validity_static_frames(tiny_root):
    """Static camera and disc: only edge pixels (where jitter flips bg/disc) may be invalid."""
    src = MockSource(tiny_root)
    f0, f1 = src.load_frame("tiny", 5), src.load_frame("tiny", 6)
    valid = history_validity(_b(f1["depth"]), _b(f0["depth"]), upsample_mv(_b(f1["mv"]), 2), 2)
    assert float(valid.mean()) > 0.97
