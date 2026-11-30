"""Raw QRISP file readers (no conventions applied).

These functions only decode files into numpy arrays in their stored channel order. Every
interpretation (units, signs, depth encoding, color space) lives in src/data/conventions.py.
Layout: see docs/data_conventions.md ("Directory layout").
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402  (must come after the env var)


def read_png_rgba(path: str | Path) -> np.ndarray:
    """Read an 8-bit PNG as stored.

    Input: path of a 4-channel PNG (color or packed depth).
    Output: uint8 array (4, h, w) in R, G, B, A order (cv2's BGRA is reordered).
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"{path}: expected 4 channels, got shape {img.shape}")
    return np.ascontiguousarray(img[..., [2, 1, 0, 3]].transpose(2, 0, 1))


def read_exr_rgba(path: str | Path) -> np.ndarray:
    """Read a 4-channel half-float EXR (QRISP motion vectors) as stored.

    Input: path of the EXR file (channels A, B, G, R).
    Output: float32 array (4, h, w) in R, G, B, A order.
    """
    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except cv2.error as e:
        if "OpenEXR codec is disabled" in str(e):
            raise RuntimeError(
                "OpenCV's EXR reader is off: cv2 was imported before OPENCV_IO_ENABLE_OPENEXR was set. "
                "Import src (any src.* module) before cv2, or set OPENCV_IO_ENABLE_OPENEXR=1 in the "
                "environment.") from e
        raise
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"{path}: expected 4 channels, got shape {img.shape}")
    return np.ascontiguousarray(img[..., [2, 1, 0, 3]].transpose(2, 0, 1).astype(np.float32))


def read_json(path: str | Path) -> dict:
    """Read a camera JSON file (per frame or per segment) -> dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def frame_path(scene_dir: str | Path, res: str, modality: str, seg: int, frame: int, ext: str) -> Path:
    """Path of one frame file.

    Inputs: scene_dir (e.g. data/qrisp/TestSet/SeaPort), res ('540p' / '1080p'),
    modality (folder name, e.g. 'MipBiasMinus1Jittered'), seg and frame numbers
    (frame restarts at 0 in each segment), ext ('png' / 'exr' / 'json').
    Output: <scene_dir>/<res>/<modality>/<seg:04d>/<frame:04d>.<ext>
    """
    return Path(scene_dir) / res / modality / f"{seg:04d}" / f"{frame:04d}.{ext}"


def list_segments(scene_dir: str | Path) -> list[tuple[int, int]]:
    """Segments of a scene with their frame counts.

    Input: scene_dir. Output: [(seg, num_frames), ...] sorted by seg, counted from 540p/Native.
    """
    root = Path(scene_dir) / "540p" / "Native"
    out = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name.isdigit():
            out.append((int(d.name), sum(1 for f in d.iterdir() if f.suffix == ".png" and f.stem.isdigit())))
    return out
