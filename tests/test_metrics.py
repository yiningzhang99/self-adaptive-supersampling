"""Tests for src/eval/metrics.py (PSNR, SSIM, LPIPS, metric space)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.conventions import MOCK, to_canonical_color  # noqa: E402
from src.eval import metrics  # noqa: E402
from src.eval.metrics import lpips, psnr, psnr_linear, ssim, to_metric_space  # noqa: E402


def _smooth_image(b=2, h=48, w=64, seed=0):
    """Natural-ish test images: smooth random fields in [0, 1], (b, 3, h, w)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(b, 3, h // 8, w // 8, generator=g)
    return torch.nn.functional.interpolate(x, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)


def _noisy(x, sigma, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (x + sigma * torch.randn(x.shape, generator=g)).clamp(0, 1)


@pytest.fixture(scope="module")
def lpips_available():
    try:
        metrics.get_lpips_net("cpu")
    except (OSError, RuntimeError) as e:            # no network for the AlexNet weights
        pytest.skip(f"LPIPS weights unavailable: {e}")


# --------------------------------------------------------------------------- metric space
def test_metric_space_inverts_loader_decoding():
    """sRGB PNG -> loader (linearize) -> to_metric_space gives back the stored code values."""
    raw = np.arange(256, dtype=np.uint8).reshape(1, 16, 16).repeat(3, 0)
    lin = to_canonical_color(raw, replace(MOCK, color_space="srgb", color_max=255.0))
    back = to_metric_space(torch.from_numpy(lin)).numpy()
    assert np.abs(back * 255 - raw).max() < 1e-3


def test_metric_space_clamps_and_keeps_shape():
    x = torch.tensor([-0.5, 0.0, 0.5, 1.0, 2.0]).view(1, 5, 1, 1).expand(2, 5, 3, 4)
    y = to_metric_space(x)
    assert y.shape == x.shape and float(y.min()) == 0 and abs(float(y.max()) - 1) < 1e-6
    assert torch.all(y[:, 1:].diff(dim=1) >= 0)                       # monotonic


# --------------------------------------------------------------------------- identical / noise
def test_identical_images(lpips_available):
    x = _smooth_image()
    assert float(psnr(x, x)) >= 99.0
    assert abs(float(ssim(x, x)) - 1.0) < 1e-5
    assert abs(float(lpips(x, x))) < 1e-4


def test_noise_lowers_all_metrics(lpips_available):
    x = _smooth_image()
    small, large = _noisy(x, 0.02), _noisy(x, 0.1)
    assert float(psnr(small, x)) > float(psnr(large, x)) > 10
    assert 1.0 > float(ssim(small, x)) > float(ssim(large, x))
    assert 0.0 < float(lpips(small, x)) < float(lpips(large, x))


def test_predictions_are_clamped():
    """Out-of-range predictions are scored as their clamped values."""
    x = _smooth_image()
    over = x + 0.3 * (torch.rand_like(x) - 0.5)
    assert torch.allclose(psnr(over, x), psnr(over.clamp(0, 1), x))
    assert torch.allclose(ssim(over, x), ssim(over.clamp(0, 1), x))


# --------------------------------------------------------------------------- shapes
def test_reduce_shapes(lpips_available):
    """(B, T, 3, H, W) -> per-image (B, T); reduce=True -> mean of those."""
    x = _smooth_image(b=6).view(2, 3, 3, 48, 64)
    y = _noisy(x, 0.05)
    for fn in (psnr, ssim, lpips):
        per = fn(y, x, reduce=False)
        assert per.shape == (2, 3), fn.__name__
        assert torch.allclose(fn(y, x), per.mean(), atol=1e-5), fn.__name__


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 9))


# --------------------------------------------------------------------------- references
def test_ssim_matches_skimage():
    from skimage.metrics import structural_similarity
    x = _smooth_image(b=1)
    y = _noisy(x, 0.05)
    ours = float(ssim(y, x))
    a, b = (to_metric_space(v)[0].permute(1, 2, 0).numpy().astype(np.float64) for v in (y, x))
    ref = structural_similarity(a, b, channel_axis=2, data_range=1.0, gaussian_weights=True,
                                sigma=1.5, use_sample_covariance=False)
    assert abs(ours - ref) < 1e-4, (ours, ref)


def test_psnr_matches_numpy_in_metric_space():
    x = _smooth_image(b=1)
    y = _noisy(x, 0.05)
    a, b = to_metric_space(y).numpy(), to_metric_space(x).numpy()
    ref = 10 * np.log10(1 / ((a - b) ** 2).mean())
    assert abs(float(psnr(y, x)) - ref) < 1e-3


def test_psnr_linear_ignores_metric_space():
    x = _smooth_image(b=2)
    y = _noisy(x, 0.05)
    a, b = y.clamp(0, 1).numpy(), x.numpy()
    ref = [10 * np.log10(1 / ((a[i] - b[i]) ** 2).mean()) for i in range(2)]
    got = psnr_linear(y, x, reduce=False)
    assert got.shape == (2,) and np.allclose(got.numpy(), ref, atol=1e-3)
    assert float(psnr_linear(x, x)) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        psnr_linear(x, x[..., :-1])


def test_lpips_net_is_cached(lpips_available):
    assert metrics.get_lpips_net("cpu") is metrics.get_lpips_net("cpu")
