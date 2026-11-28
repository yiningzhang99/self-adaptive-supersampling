"""Single source of truth for data conventions (CLAUDE.md hard rule 6).

Every loader converts raw files into ONE canonical internal format (see docs/interface.md).
Model, geometry, checks and eval only ever see the canonical format.

Canonical format (per frame, torch float32, channels-first):
    color  (3, h, w)  LR color, linear RGB in [0, 1]
    depth  (1, h, w)  LR linear view depth, larger = farther
    mv     (2, h, w)  LR motion vectors (dx, dy) in LR pixels, x right / y down,
                      pointing CURRENT -> PREVIOUS:  prev_pos = cur_pos + mv(cur_pos).
                      Jitter is NOT included.
    jitter (2,)       (jx, jy) offset of this frame's sample from the LR pixel center,
                      in LR pixels, x right / y down, in [-0.5, 0.5).
    hr     (3, H, W)  HR reference, linear RGB in [0, 1]  (H = scale*h, W = scale*w)

Pixel coordinates: continuous, pixel (i, j) covers [j, j+1) x [i, i+1); its center is
(j + 0.5, i + 0.5). LR sample position of pixel (i, j) = (j + 0.5 + jx, i + 0.5 + jy).
HR coordinates = scale * LR coordinates.

A dataset's `Conventions` describes how ITS raw data differs from canonical; the
`to_canonical_*` functions apply the conversion. Fields set to None are UNVERIFIED and
raise if used. A fills in QRISP after inspecting the data (docs/data_conventions.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


class UnverifiedConventionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Conventions:
    name: str
    scale: int = 2
    # --- color ---
    color_space: Optional[str] = None      # 'linear' | 'srgb'  (srgb is linearized)
    color_max: Optional[float] = None      # raw value that maps to 1.0 (1.0, 255, 65535)
    color_has_alpha: bool = False          # raw color has a 4th (alpha) channel to drop
    # --- motion vectors ---
    mv_units: Optional[str] = None         # 'lr_pixels' | 'hr_pixels' | 'uv' (fraction of image) | 'ndc' ([-1,1])
    mv_cur_to_prev: Optional[bool] = None  # True: prev = cur + mv ; False: prev = cur - mv
    mv_y_down: Optional[bool] = None       # True if +y in raw MV points down the image
    mv_includes_jitter: Optional[bool] = None
    mv_channel_order: str = "xy"           # 'xy': raw channel 0 = horizontal, 1 = vertical; 'yx': swapped
    # --- depth ---
    depth_encoding: Optional[str] = None   # 'linear' (float array) | 'packed_rgba' (uint8 (4,h,w),
                                           #   d = R/255 + G/255^2 + B/255^3 + A/255^4)
    depth_range: Optional[str] = None      # 'view': value is already view depth
                                           # 'linear01': view depth = near + d * (far - near)
    # --- jitter ---
    jitter_source: Optional[str] = None    # 'stored' | 'halton'
    jitter_y_down: Optional[bool] = None   # True if +y in raw jitter points down the image
    jitter_units: Optional[str] = None     # 'lr_pixels' | 'ndc' ...
    halton_cycle: int = 16
    halton_index_offset: int = 1           # halton index = frame_idx % cycle + offset


def _need(conv: Conventions, field: str):
    v = getattr(conv, field)
    if v is None:
        raise UnverifiedConventionError(
            f"Convention '{field}' for dataset '{conv.name}' is not verified yet. "
            f"Confirm it on the real data, record evidence in docs/data_conventions.md, "
            f"then set it in src/data/conventions.py.")
    return v


# ---------------------------------------------------------------------------
# Halton jitter
# ---------------------------------------------------------------------------
def halton(index: int, base: int) -> float:
    f, r = 1.0, 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def halton_jitter(frame_idx: int, conv: Conventions) -> np.ndarray:
    """Canonical jitter (jx, jy) in LR pixels, y down, in [-0.5, 0.5), from Halton(2,3).

    NOTE: whether the renderer's +y is up or down is a convention to verify; this function
    returns the *raw* Halton offsets and `to_canonical_jitter` applies the sign.
    """
    i = frame_idx % conv.halton_cycle + conv.halton_index_offset
    return np.array([halton(i, 2) - 0.5, halton(i, 3) - 0.5], dtype=np.float32)


# ---------------------------------------------------------------------------
# Raw -> canonical converters. Inputs are numpy arrays, channels-first.
# ---------------------------------------------------------------------------
def to_canonical_color(raw: np.ndarray, conv: Conventions) -> np.ndarray:
    """Raw color -> canonical linear RGB in [0, 1].

    Inputs: raw (3, h, w), or (4, h, w) if conv.color_has_alpha (alpha is dropped).
    Output: float32 (3, h, w).
    """
    if conv.color_has_alpha:
        if raw.shape[0] != 4:
            raise ValueError(f"expected RGBA color (4, h, w), got {raw.shape}")
        raw = raw[:3]
    x = raw.astype(np.float32) / float(_need(conv, "color_max"))
    space = _need(conv, "color_space")
    if space == "srgb":
        x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    elif space != "linear":
        raise ValueError(f"unknown color_space {space}")
    return np.clip(x, 0.0, None).astype(np.float32)


def decode_packed_rgba(raw: np.ndarray) -> np.ndarray:
    """Unpack a float in [0, 1) stored in 4 bytes, R most significant.

    Input: raw uint8 (4, h, w) in R, G, B, A order.
    Output: float64 (1, h, w), d = R/255 + G/255^2 + B/255^3 + A/255^4.
    """
    if raw.shape[0] != 4:
        raise ValueError(f"packed depth needs 4 channels, got {raw.shape}")
    r = raw.astype(np.float64)
    return (r[0] / 255 + r[1] / 255 ** 2 + r[2] / 255 ** 3 + r[3] / 255 ** 4)[None]


def to_canonical_depth(raw: np.ndarray, conv: Conventions, near: float | None = None,
                       far: float | None = None) -> np.ndarray:
    """Raw depth -> canonical linear view depth (larger = farther).

    Inputs: raw (1, h, w) float for 'linear', (4, h, w) uint8 for 'packed_rgba';
    near, far: camera clip planes (needed for depth_range 'linear01'; QRISP: camera JSON).
    Output: float32 (1, h, w).
    """
    enc = _need(conv, "depth_encoding")
    if enc == "linear":
        d = raw.astype(np.float64)
    elif enc == "packed_rgba":
        d = decode_packed_rgba(raw)
    else:
        raise ValueError(f"unknown depth_encoding {enc}")
    rng = _need(conv, "depth_range")
    if rng == "linear01":
        if near is None or far is None:
            raise ValueError("depth_range 'linear01' needs near and far")
        d = near + d * (far - near)
    elif rng != "view":
        raise ValueError(f"unknown depth_range {rng}")
    return d.astype(np.float32)


def to_canonical_mv(raw: np.ndarray, conv: Conventions, jitter_cur: np.ndarray | None = None,
                    jitter_prev: np.ndarray | None = None) -> np.ndarray:
    """Raw motion vectors -> canonical LR pixels, x right / y down, cur->prev, no jitter.

    Inputs: raw (2, h, w) at LR resolution, channels in conv.mv_channel_order;
    jitter_cur, jitter_prev (2,): CANONICAL jitter of this and the previous frame
    (only needed if conv.mv_includes_jitter).
    Output: float32 (2, h, w).
    """
    order = conv.mv_channel_order
    if order == "yx":
        raw = raw[::-1]
    elif order != "xy":
        raise ValueError(f"unknown mv_channel_order {order}")
    mv = raw.astype(np.float32).copy()
    _, h, w = mv.shape
    units = _need(conv, "mv_units")
    if units == "lr_pixels":
        pass
    elif units == "hr_pixels":
        mv /= conv.scale
    elif units == "uv":
        mv[0] *= w
        mv[1] *= h
    elif units == "ndc":
        mv[0] *= w / 2.0
        mv[1] *= h / 2.0
    else:
        raise ValueError(f"unknown mv_units {units}")
    if not _need(conv, "mv_y_down"):
        mv[1] = -mv[1]
    if not _need(conv, "mv_cur_to_prev"):
        mv = -mv
    if _need(conv, "mv_includes_jitter"):
        # A jittered frame shows the scene shifted by its jitter, so motion between two jittered
        # frames = scene motion + (j_cur - j_prev) (canonical units, measured on QRISP).
        if jitter_cur is None or jitter_prev is None:
            raise ValueError("MVs include jitter: pass canonical jitter_cur and jitter_prev")
        dj = np.asarray(jitter_cur, np.float32) - np.asarray(jitter_prev, np.float32)
        mv = mv - dj[:, None, None]
    return mv


def to_canonical_jitter(raw: np.ndarray, conv: Conventions) -> np.ndarray:
    """Raw jitter (x, y) -> canonical (jx, jy) in LR pixels, y down. Shapes (2,) -> (2,)."""
    j = np.asarray(raw, dtype=np.float32).copy()
    units = _need(conv, "jitter_units")
    if units != "lr_pixels":
        raise ValueError(f"jitter units '{units}' not implemented (add once verified)")
    if not _need(conv, "jitter_y_down"):
        j[1] = -j[1]
    return j


# ---------------------------------------------------------------------------
# Known datasets
# ---------------------------------------------------------------------------
# Mock data is generated directly in canonical format.
MOCK = Conventions(
    name="mock",
    color_space="linear", color_max=1.0,
    mv_units="lr_pixels", mv_cur_to_prev=True, mv_y_down=True, mv_includes_jitter=False,
    depth_encoding="linear", depth_range="view",
    jitter_source="stored", jitter_y_down=True, jitter_units="lr_pixels",
)

# QRISP, verified on the real files with scripts/inspect_qrisp.py (evidence in
# docs/data_conventions.md). Describes the 540p "...MipBiasMinus1Jittered" folders (color,
# depth, MVs) and the 1080p "Enhanced" reference; jitter and near/far come from the segment
# camera file CameraData/<seg>.json.
QRISP = Conventions(
    name="qrisp",
    color_space="srgb", color_max=255.0, color_has_alpha=True,      # 8-bit RGBA PNG, alpha unused
    mv_units="uv", mv_channel_order="xy",                           # EXR R = x, G = y, fraction of image
    mv_y_down=False, mv_cur_to_prev=False,                          # y up; prev = cur - mv
    mv_includes_jitter=True,                                        # true for the Jittered MV folder
    depth_encoding="packed_rgba", depth_range="linear01",           # z = near + d * (far - near)
    jitter_source="stored", jitter_units="lr_pixels", jitter_y_down=False,  # JSON jitter_offset, y up
)

REGISTRY = {"mock": MOCK, "qrisp": QRISP}


def get_conventions(name: str) -> Conventions:
    return REGISTRY[name]
