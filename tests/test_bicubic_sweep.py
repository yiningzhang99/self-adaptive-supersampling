"""Tests for the bicubic baseline sweep (src/checks/bicubic_sweep.py) and srgb_to_linear."""
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.checks.bicubic_sweep import (INPUTS, MODES, OURS, SPACES, psnr_in, summarize,  # noqa: E402
                                      sweep, sweep_frame, upsample)
from src.data.sources import QrispSource  # noqa: E402
from src.eval.baselines import bicubic_upsample  # noqa: E402
from src.eval.metrics import linear_to_srgb, psnr, srgb_to_linear  # noqa: E402
from test_qrisp_source import SEG_LEN, _write_scene  # noqa: E402


def test_srgb_to_linear_inverts_encoding():
    x = torch.linspace(0, 1, 1001)
    assert torch.allclose(srgb_to_linear(linear_to_srgb(x)), x, atol=1e-5)


def test_psnr_in_spaces():
    ref = torch.rand(1, 3, 16, 16) * 0.5
    assert psnr_in(ref, ref, "srgb") == pytest.approx(100.0)
    noisy = (ref + 0.02).clamp(0, 1)
    lin, srgb = psnr_in(noisy, ref, "linear"), psnr_in(noisy, ref, "srgb")
    assert lin != pytest.approx(srgb, abs=0.1)              # the two spaces give different numbers
    with pytest.raises(ValueError):
        psnr_in(ref, ref, "xyz")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("space", SPACES)
def test_upsample_keeps_constant_image(mode, space):
    lr = torch.full((1, 3, 4, 6), 0.3)
    up = upsample(lr, 2, mode, space)
    assert up.shape == (1, 3, 8, 12)
    assert torch.allclose(up, torch.full_like(up, 0.3), atol=1e-5)


def test_sweep_frame_settings_and_ours_matches_evaluation():
    torch.manual_seed(0)
    lrs = {inp: torch.rand(1, 3, 8, 12) for inp in INPUTS}
    ref = torch.rand(1, 3, 16, 24)
    out = sweep_frame(lrs, ref, hr_native=ref)
    assert len(out) == len(INPUTS) * len(MODES) * len(SPACES) ** 2 + 2
    assert out["hr_native|metric-srgb"] == pytest.approx(100.0)
    # our setting = the bicubic baseline scored by src/eval/metrics.psnr
    expected = psnr(bicubic_upsample(lrs["MipBiasMinus1Jittered"][0], 2)[None], ref).item()
    assert out[OURS] == pytest.approx(expected, abs=1e-3)


def test_sweep_on_tiny_qrisp(tmp_path):
    sd = tmp_path / "qrisp" / "TestSet" / "Tiny"
    _write_scene(sd, n_seg=2, static_seg=None)
    for seg in ("0000", "0001"):                            # folders the A4 fixture does not write
        shutil.copytree(sd / "540p" / "Native" / seg, sd / "540p" / "MipBiasMinus1" / seg)
        shutil.copytree(sd / "1080p" / "Enhanced" / seg, sd / "1080p" / "Native" / seg)
    rows = sweep(QrispSource(tmp_path / "qrisp"), ["Tiny"], workers=2)
    assert len(rows) == 2 * SEG_LEN
    assert {r["segment"] for r in rows} == {0, 1}
    # constant frames: every upsampler reproduces the (constant, same-valued) reference
    assert all(r[OURS] > 60 for r in rows)
    summ = summarize(rows)
    assert set(summ[OURS]) == {"full", "second_half"}
    assert len(rows[::2]) == len(sweep(QrispSource(tmp_path / "qrisp"), ["Tiny"], every=2, workers=2))
