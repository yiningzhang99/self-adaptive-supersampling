"""Zoomed-crop comparison grids (B6): bicubic | pretrained | adapted | reference.

    save_crops(methods, source, scene, frame=40, box=(60, 90, 64), path="outputs/viz/crops.png")
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from ..data.sources import FrameSource  # noqa: E402
from ..eval.metrics import psnr  # noqa: E402
from ..eval.runner import Method  # noqa: E402
from .common import collect, nearest_up, segment_of, to_display  # noqa: E402


def crop_grid(panels: list[tuple[str, torch.Tensor]], box: tuple[int, int, int], path: str | Path,
              title: str = "") -> Path:
    """Save a 2-row figure: full frames with the box drawn, then the nearest-neighbour-zoomed crop.

    Args:
        panels: [(label, image (3,H,W) canonical), ...], shown left to right.
        box: (y0, x0, size) in HR pixels.
        path: output PNG. title: figure title.
    Returns:
        the path written.
    """
    y0, x0, s = box
    n = len(panels)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.4), gridspec_kw={"height_ratios": [1, 1.4]})
    ax = ax.reshape(2, n)
    for c, (label, img) in enumerate(panels):
        disp = to_display(img)
        ax[0, c].imshow(disp)
        ax[0, c].add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False, ec="r", lw=1.2))
        ax[0, c].set_title(label, fontsize=10)
        ax[1, c].imshow(disp[y0:y0 + s, x0:x0 + s], interpolation="nearest")
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_crops(methods: list[Method], source: FrameSource, scene: str, frame: int,
               box: tuple[int, int, int], path: str | Path, include_lr: bool = False,
               device: str = "cpu") -> dict:
    """Run the methods from the start of `frame`'s segment up to `frame` and save a crop grid.

    Panels: [LR input (nearest)], each method (label with PSNR vs HR), HR reference.
    Returns: {method name: PSNR (dB) at that frame}.
    """
    s, _ = segment_of(source, scene, frame)
    idx, f, outs, _ = next(collect(methods, source, scene, s, frame + 1, [frame], device))
    hr = f["hr"]
    scores = {name: float(psnr(o, hr)) for name, o in outs.items()}
    panels = [("LR input (nearest)", nearest_up(f["color"], source.conventions.scale))] if include_lr else []
    panels += [(f"{name}  {scores[name]:.2f} dB", o) for name, o in outs.items()]
    panels.append(("reference", hr))
    crop_grid(panels, box, path, title=f"{scene}, frame {idx}")
    return scores
