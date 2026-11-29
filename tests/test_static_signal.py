"""Tests for src/checks/static_signal.py (B5)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.static_signal import (VARIANTS, accumulate_static, run_static_check,  # noqa: E402
                                      score_accumulation, static_signal, variant_jitter)
from src.data.sources import MockSource  # noqa: E402


def test_variant_jitter():
    j = torch.tensor([[0.25, -0.125]])
    assert torch.equal(variant_jitter(j, "correct"), j)
    assert torch.equal(variant_jitter(j, "flip_jitter_x"), torch.tensor([[-0.25, -0.125]]))
    assert torch.equal(variant_jitter(j, "flip_jitter_y"), torch.tensor([[0.25, 0.125]]))
    assert torch.equal(variant_jitter(j, "zero_jitter"), torch.zeros(1, 2))
    with pytest.raises(ValueError):
        variant_jitter(j, "negated")


def test_accumulate_static_exact():
    """Four frames whose jitters hit the four HR sub-pixels of each LR pixel rebuild the HR image."""
    hr = torch.rand(1, 3, 8, 10)
    jit = torch.tensor([[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]])
    # LR sample of frame n at pixel (i, j) = HR pixel (2i + dy, 2j + dx)
    colors = torch.stack([hr[0, :, dy::2, dx::2] for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))])
    avg, counts = accumulate_static(colors, jit, 2)
    assert torch.allclose(avg, hr) and torch.all(counts == 1)
    s = score_accumulation(avg, counts, hr)
    assert s["coverage"] == 1.0 and s["spp"] == 1.0 and s["psnr"] > 100


def test_static_signal_on_mock(tiny_root):
    """Correct jitter reproduces the box-filtered reference; every control loses clearly."""
    res = static_signal(MockSource(tiny_root), "tiny", 0, 16)
    c = res["correct"]
    assert res["n_frames"] == 16 and c["coverage"] == 1.0 and abs(c["spp"] - 4.0) < 1e-6
    assert c["psnr"] > 30
    for v in VARIANTS[1:]:
        assert c["psnr"] > res[v]["psnr"] + 8, (v, res)
    assert res["zero_jitter"]["coverage"] == 0.25          # one HR sub-pixel per LR pixel


def test_matches_numpy_reference(tiny_root):
    """Same number as the independent numpy accumulation in tests/test_data.py."""
    from test_data import _static_accumulate
    src = MockSource(tiny_root)
    ours = static_signal(src, "tiny", 0, 16, variants=("correct", "flip_jitter_y"))
    ref_good, _ = _static_accumulate(src, "tiny")
    ref_bad, _ = _static_accumulate(src, "tiny", sign=(1, -1))
    assert abs(ours["correct"]["psnr"] - ref_good) < 1e-3
    # flipped y leaves some HR pixels empty; ours scores covered pixels only, so >= numpy's
    assert ours["flip_jitter_y"]["psnr"] >= ref_bad - 1e-3


def test_run_static_check_rows(tiny_root):
    rows = run_static_check(MockSource(tiny_root), ["tiny"])
    assert len(rows) == 1 and rows[0]["start"] == 0 and rows[0]["end"] == 16
    assert {f"psnr_{v}" for v in VARIANTS} <= set(rows[0]) and "coverage" in rows[0]
