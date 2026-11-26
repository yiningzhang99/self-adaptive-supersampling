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
    # --- motion vectors ---
    mv_units: Optional[str] = None         # 'lr_pixels' | 'hr_pixels' | 'uv' (fraction of image) | 'ndc' ([-1,1])
    mv_cur_to_prev: Optional[bool] = None  # True: prev = cur + mv ; False: prev = cur - mv
    mv_y_down: Optional[bool] = None       # True if +y in raw MV points down the image
    mv_includes_jitter: Optional[bool] = None
    # --- depth ---
    depth_encoding: Optional[str] = None   # 'linear' | (add others once known, e.g. 'reversed_z')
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
    x = raw.astype(np.float32) / float(_need(conv, "color_max"))
    space = _need(conv, "color_space")
    if space == "srgb":
        x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    elif space != "linear":
        raise ValueError(f"unknown color_space {space}")
    return np.clip(x, 0.0, None).astype(np.float32)


def to_canonical_depth(raw: np.ndarray, conv: Conventions) -> np.ndarray:
    enc = _need(conv, "depth_encoding")
    if enc == "linear":
        return raw.astype(np.float32)
    raise ValueError(f"depth encoding '{enc}' not implemented (add it once verified)")


def to_canonical_mv(raw: np.ndarray, conv: Conventions) -> np.ndarray:
    """raw: (2, h, w) at LR resolution -> canonical LR pixels, y down, cur->prev, no jitter."""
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
        raise UnverifiedConventionError(
            "MVs include jitter: subtract the jitter difference here once its form is known.")
    return mv


def to_canonical_jitter(raw: np.ndarray, conv: Conventions) -> np.ndarray:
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
    depth_encoding="linear",
    jitter_source="stored", jitter_y_down=True, jitter_units="lr_pixels",
)

# QRISP: everything unverified until A inspects the files. Fill in with evidence.
QRISP = Conventions(name="qrisp")

REGISTRY = {"mock": MOCK, "qrisp": QRISP}


def get_conventions(name: str) -> Conventions:
    return REGISTRY[name]
