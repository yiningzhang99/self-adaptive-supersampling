"""Scene statistics for choosing the dev scene (B4). Owner: B.

Why: the dev scene is held out of Stage 1 pretraining and used to develop Stage 2. It should be
the training scene that is most visually distinct from the other 9, so the pretrained model shows
a generalization gap there, as it will on the unseen test scenes. QRISP has families of near
duplicates (e.g. SunTemple / SunTempleLamps / SunTempleBush); a scene whose sibling stays in the
source set would show almost no gap.

Per scene we sample one frame per segment (the middle one) and compute, on the LR input in sRGB:
  - deep features: AlexNet activations of the LPIPS network (5 layers), unit-normalized per
    pixel as LPIPS does, then averaged over space;
  - a 4x4x4 joint sRGB color histogram;
  - the mean luminance gradient (amount of fine texture);
and, against the 1080p reference, the bicubic PSNR in the metric space (how hard the scene is).
Scene descriptors are means over the sampled frames. Two distances between scenes:
  - deep: cosine distance per AlexNet layer, averaged over the 5 layers;
  - color: Hellinger distance between the mean histograms (0 = identical, 1 = disjoint).
A scene's distinctness is the distance to its nearest neighbour (low = it has a near duplicate).

Training scenes only: test scenes are refused, so no test reference is ever read here.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.sources import FrameSource
from src.eval.baselines import bicubic_upsample
from src.eval.metrics import linear_to_srgb, psnr

HIST_BINS = 4                      # per channel -> 64-bin joint histogram


def sample_frames(source: FrameSource, scene: str, max_frames: int = 40) -> list[int]:
    """Global indices of the middle frame of each segment, at most max_frames, evenly spread."""
    mids = [(s + e) // 2 for s, e in source.segments(scene)]
    if len(mids) > max_frames:
        keep = np.linspace(0, len(mids) - 1, max_frames).round().astype(int)
        mids = [mids[k] for k in keep]
    return mids


def color_histogram(img_srgb: torch.Tensor, bins: int = HIST_BINS) -> np.ndarray:
    """Normalized joint RGB histogram of an sRGB image (3, H, W) in [0, 1] -> (bins**3,)."""
    q = (img_srgb.clamp(0, 1) * bins).long().clamp(max=bins - 1)
    code = (q[0] * bins + q[1]) * bins + q[2]
    h = torch.bincount(code.flatten(), minlength=bins ** 3).double()
    return (h / h.sum()).cpu().numpy()


def mean_gradient(img_srgb: torch.Tensor) -> float:
    """Mean absolute finite-difference gradient of the luminance of an sRGB image (3, H, W)."""
    y = 0.2126 * img_srgb[0] + 0.7152 * img_srgb[1] + 0.0722 * img_srgb[2]
    gx, gy = (y[:, 1:] - y[:, :-1]).abs(), (y[1:] - y[:-1]).abs()
    return float((gx.mean() + gy.mean()) / 2)


@torch.no_grad()
def deep_features(img_srgb: torch.Tensor, net) -> list[np.ndarray]:
    """Per-layer AlexNet descriptors of an sRGB image (3, H, W) in [0, 1].

    net: an lpips.LPIPS(net='alex') module (src.eval.metrics.get_lpips_net). Returns 5 vectors
    (64, 192, 384, 256, 256): per-pixel unit-normalized activations averaged over space.
    """
    x = img_srgb.unsqueeze(0).to(next(net.parameters()).device) * 2 - 1
    feats = net.net(net.scaling_layer(x))
    out = []
    for f in feats:
        f = f / (f.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
        out.append(f.mean((2, 3))[0].cpu().double().numpy())
    return out


def frame_stats(frame: dict, net=None, scale: int = 2) -> dict:
    """Statistics of one canonical frame (QrispSource.load_frame output, with 'hr').

    Returns {'hist': (64,), 'grad': float, 'bicubic_psnr': float, 'deep': [5 arrays] or None}.
    """
    color = frame["color"]
    srgb = linear_to_srgb(color.clamp(0, 1))
    up = bicubic_upsample(color.unsqueeze(0), scale)
    return {
        "hist": color_histogram(srgb),
        "grad": mean_gradient(srgb),
        "bicubic_psnr": float(psnr(up, frame["hr"].unsqueeze(0))),
        "deep": deep_features(srgb, net) if net is not None else None,
    }


def scene_descriptor(source: FrameSource, scene: str, net=None, max_frames: int = 40) -> dict:
    """Mean statistics of a training scene over sample_frames(...).

    Raises ValueError for a test scene (no test reference may be read outside final scoring).
    """
    if getattr(source, "is_test_scene", lambda s: False)(scene):
        raise ValueError(f"{scene} is a test scene; scene statistics use training scenes only")
    idx = sample_frames(source, scene, max_frames)
    stats = [frame_stats(source.load_frame(scene, i, with_hr=True), net) for i in idx]
    desc = {
        "frames": len(idx),
        "hist": np.mean([s["hist"] for s in stats], axis=0),
        "grad": float(np.mean([s["grad"] for s in stats])),
        "bicubic_psnr": float(np.mean([s["bicubic_psnr"] for s in stats])),
        "deep": None,
    }
    if net is not None:
        desc["deep"] = [np.mean([s["deep"][k] for s in stats], axis=0) for k in range(len(stats[0]["deep"]))]
    return desc


def deep_distance(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    """Cosine distance between two per-layer descriptors, averaged over layers."""
    d = [1.0 - float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)) for x, y in zip(a, b)]
    return float(np.mean(d))


def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    """Hellinger distance between two normalized histograms, in [0, 1]."""
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))


def distance_matrix(desc: dict[str, dict], kind: str) -> tuple[list[str], np.ndarray]:
    """Pairwise scene distances. kind: 'deep' or 'color'. Returns (scene names, (n, n) matrix)."""
    names = sorted(desc)
    n = len(names)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = desc[names[i]], desc[names[j]]
            if kind == "deep":
                d = deep_distance(a["deep"], b["deep"])
            elif kind == "color":
                d = hellinger(a["hist"], b["hist"])
            else:
                raise ValueError(f"unknown distance {kind}")
            m[i, j] = m[j, i] = d
    return names, m


def distinctness(names: list[str], m: np.ndarray) -> list[dict]:
    """Per scene: nearest neighbour, its distance, and the mean distance to the others.

    Sorted by nearest-neighbour distance, most distinct first.
    """
    rows = []
    for i, s in enumerate(names):
        others = [j for j in range(len(names)) if j != i]
        j = min(others, key=lambda k: m[i, k])
        rows.append({"scene": s, "nearest": names[j], "nn_dist": float(m[i, j]),
                     "mean_dist": float(np.mean(m[i, others]))})
    return sorted(rows, key=lambda r: -r["nn_dist"])
