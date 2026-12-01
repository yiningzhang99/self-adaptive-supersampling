"""Side-by-side videos of two or more methods over a segment (B6), mp4 (imageio-ffmpeg) or GIF.

    side_by_side_video([bicubic, nss], source, "mock_scene_3", 0, 64, "outputs/viz/x.mp4")
"""
from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from ..data.sources import FrameSource
from ..eval.metrics import psnr
from ..eval.runner import Method
from .common import collect, to_display

MAX_WIDTH = 3840          # wider mp4s are not playable everywhere; panels are downscaled to fit


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """Draw a text label with a dark box in the top-left corner (uint8 HxWx3, copy)."""
    img = img.copy()
    scale = max(0.4, img.shape[0] / 600)
    th = max(1, int(round(scale * 1.5)))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    cv2.rectangle(img, (0, 0), (w + 8, h + base + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (4, h + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)
    return img


def side_by_side_video(methods: list[Method], source: FrameSource, scene: str, start: int, end: int,
                       path: str | Path, fps: int = 15, reference: bool = True, show_psnr: bool = True,
                       downscale: int | None = None, device: str = "cpu") -> Path:
    """Write a video with one panel per method (+ HR reference) for frames [start, end).

    Methods are run from `start` (use a segment start for recurrent methods), one frame at a time,
    so memory does not grow with the segment length.
    Args:
        methods: Methods with unique names. path: '.mp4' or '.gif'.
        reference: add the HR reference panel (and PSNR in labels if show_psnr).
        downscale: integer panel downscale; None = smallest factor that keeps the width <= MAX_WIDTH.
    Returns:
        the path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_panels = len(methods) + int(reference)
    writer = None
    try:
        for idx, f, outs, _ in collect(methods, source, scene, start, end, None, device, with_hr=reference):
            panels = []
            for name, o in outs.items():
                text = f"{name}  {float(psnr(o, f['hr'])):.2f} dB" if reference and show_psnr else name
                panels.append((text, to_display(o)))
            if reference:
                panels.append(("reference", to_display(f["hr"])))
            if downscale is None:
                W = panels[0][1].shape[1]
                downscale = max(1, -(-W * n_panels // MAX_WIDTH))
            if downscale > 1:
                h, w = panels[0][1].shape[:2]
                size = (w // downscale // 2 * 2, h // downscale // 2 * 2)
                panels = [(t, cv2.resize(p, size, interpolation=cv2.INTER_AREA)) for t, p in panels]
            row = np.concatenate([_label(p, t) for t, p in panels], axis=1)
            if writer is None:
                if path.suffix.lower() == ".gif":
                    writer = imageio.get_writer(path, mode="I", duration=1000 / fps, loop=0)
                else:
                    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8,
                                                macro_block_size=1, pixelformat="yuv420p")
            writer.append_data(row)
    finally:
        if writer is not None:
            writer.close()
    return path
