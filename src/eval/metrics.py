"""Image quality metrics: PSNR, SSIM, LPIPS. Owner: B.

Inputs: canonical images, i.e. linear RGB in [0, 1], shape (..., 3, H, W) (any leading axes).
Every metric first maps both images to ONE fixed metric space with `to_metric_space`
(predictions are clamped to [0, 1] there), so all methods are scored in the same space and no
caller can forget the conversion.

Metric space = sRGB (gamma-encoded). Reason: QRISP colour and references are stored as 8-bit
sRGB PNGs (docs/data_conventions.md, A2); the loader linearizes them, and `to_metric_space`
encodes them back, so the reference is scored exactly as stored (and as the paper's numbers,
e.g. bicubic 29.51 dB, were presumably computed; B3 checks this). LPIPS is also trained on
sRGB images. Mock data is linear by construction and goes through the same function.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

METRIC_SPACE = "srgb"          # 'srgb' | 'linear'; change only here (and say so in the report)


# ----------------------------------------------------------------------------- metric space
def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    """IEC 61966-2-1 sRGB encoding; inverse of the decoding in conventions.to_canonical_color.

    Args:
        x (...): linear values in [0, 1].
    Returns:
        (...) sRGB-encoded values in [0, 1].
    """
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """IEC 61966-2-1 sRGB decoding (torch version of the one in conventions.to_canonical_color).

    Args:
        x (...): sRGB-encoded values in [0, 1].
    Returns:
        (...) linear values in [0, 1].
    """
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)


def to_metric_space(img: torch.Tensor) -> torch.Tensor:
    """Map a canonical image to the space all metrics are computed in.

    Args:
        img (..., 3, H, W): linear RGB; values outside [0, 1] are clamped.
    Returns:
        (..., 3, H, W) float32 in [0, 1], in METRIC_SPACE.
    """
    x = img.float().clamp(0.0, 1.0)
    if METRIC_SPACE == "srgb":
        return linear_to_srgb(x)
    if METRIC_SPACE == "linear":
        return x
    raise ValueError(f"unknown METRIC_SPACE {METRIC_SPACE}")


def _flatten(pred: torch.Tensor, target: torch.Tensor):
    """Check shapes, convert both to metric space, fold leading axes: -> (N,3,H,W) x2, lead."""
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    if pred.dim() < 3:
        raise ValueError(f"expected (..., C, H, W), got {tuple(pred.shape)}")
    lead = pred.shape[:-3]
    p = to_metric_space(pred).reshape(-1, *pred.shape[-3:])
    t = to_metric_space(target).reshape(-1, *target.shape[-3:])
    return p, t, lead


def _reduce(per_image: torch.Tensor, lead, reduce: bool) -> torch.Tensor:
    return per_image.mean() if reduce else per_image.reshape(lead)


# ----------------------------------------------------------------------------- PSNR
def psnr(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """PSNR in dB with peak 1.0, in the metric space.

    Args:
        pred, target (..., C, H, W): canonical images (linear RGB, [0, 1]).
        reduce: True -> mean of per-image PSNR (scalar); False -> per-image PSNR (...,).
    Returns:
        scalar, or (...,) tensor. Identical images give 100 dB (MSE floor 1e-10).
    """
    p, t, lead = _flatten(pred, target)
    mse = ((p - t) ** 2).mean(dim=(-3, -2, -1))
    return _reduce(10.0 * torch.log10(1.0 / mse.clamp(min=1e-10)), lead, reduce)


def psnr_linear(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """PSNR in dB in **linear RGB**, independent of METRIC_SPACE (B8).

    Only for comparing with the paper's table, which most likely scored linear RGB averaged
    over scenes (results/qrisp/README.md, B3). Our main numbers use `psnr` (sRGB).

    Args:
        pred, target (..., C, H, W): canonical images (linear RGB); pred is clamped to [0, 1].
        reduce: True -> mean of per-image PSNR (scalar); False -> per-image PSNR (...,).
    Returns:
        scalar, or (...,) tensor; 100 dB for identical images.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    lead = pred.shape[:-3]
    p = pred.float().clamp(0.0, 1.0).reshape(-1, *pred.shape[-3:])
    t = target.float().clamp(0.0, 1.0).reshape(-1, *target.shape[-3:])
    mse = ((p - t) ** 2).mean(dim=(-3, -2, -1))
    return _reduce(10.0 * torch.log10(1.0 / mse.clamp(min=1e-10)), lead, reduce)


# ----------------------------------------------------------------------------- SSIM
def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    g = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] * g[None, :]                                    # (size, size)


def ssim(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True,
         win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """SSIM (Wang et al. 2004), in the metric space.

    Gaussian window 11x11, sigma 1.5, K1 = 0.01, K2 = 0.03, data range 1; computed per channel
    on the valid region (no padding: pixels within win_size // 2 of the border are not centres)
    and averaged over channels and pixels. Matches skimage.metrics.structural_similarity with
    gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.

    Args:
        pred, target (..., C, H, W): canonical images; H, W >= win_size.
        reduce: True -> mean over images (scalar); False -> per-image SSIM (...,).
    Returns:
        scalar, or (...,) tensor; 1 for identical images.
    """
    p, t, lead = _flatten(pred, target)
    n, c, h, w = p.shape
    if min(h, w) < win_size:
        raise ValueError(f"image {h}x{w} smaller than SSIM window {win_size}")
    win = _gaussian_window(win_size, sigma, p.device, p.dtype).expand(c, 1, win_size, win_size)
    blur = lambda x: F.conv2d(x, win, groups=c)                       # noqa: E731
    mu_p, mu_t = blur(p), blur(t)
    var_p = blur(p * p) - mu_p ** 2
    var_t = blur(t * t) - mu_t ** 2
    cov = blur(p * t) - mu_p * mu_t
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2))
    return _reduce(s.mean(dim=(-3, -2, -1)), lead, reduce)


# ----------------------------------------------------------------------------- LPIPS
_LPIPS_CACHE: dict = {}


def get_lpips_net(device: torch.device | str = "cpu"):
    """LPIPS network (AlexNet backbone), built once per device and cached.

    The first call downloads the torchvision AlexNet weights (~230 MB, cached by torch hub).
    """
    key = str(torch.device(device))
    if key not in _LPIPS_CACHE:
        import lpips                                                  # heavy import: only when needed
        net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        _LPIPS_CACHE[key] = net
    return _LPIPS_CACHE[key]


@torch.no_grad()
def lpips(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True, chunk: int = 4) -> torch.Tensor:
    """LPIPS distance (AlexNet), in the metric space. Lower is better.

    Args:
        pred, target (..., 3, H, W): canonical images.
        reduce: True -> mean over images (scalar); False -> per-image LPIPS (...,).
        chunk: images per forward pass (bounds memory at 1080p).
    Returns:
        scalar, or (...,) tensor; 0 for identical images.
    """
    p, t, lead = _flatten(pred, target)
    net = get_lpips_net(p.device)
    # normalize=True: the network expects [-1, 1]; this maps our [0, 1] inputs.
    d = torch.cat([net(p[i:i + chunk], t[i:i + chunk], normalize=True).flatten()
                   for i in range(0, p.shape[0], chunk)])
    return _reduce(d.float(), lead, reduce)
