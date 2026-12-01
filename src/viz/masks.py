"""Mask views of the NSS model (B6): alpha, history validity, placement mask, error maps.

alpha / valid / placed_mask come from model.step (the aux dict, same as model(clip, return_aux=True)).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ..data.sources import FrameSource  # noqa: E402
from ..eval.metrics import to_metric_space  # noqa: E402
from ..eval.runner import Method  # noqa: E402
from .common import collect, segment_of, to_display  # noqa: E402


def error_map(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Mean absolute error over channels in the metric space: (3,H,W) x2 -> (H,W) float."""
    return (to_metric_space(pred) - to_metric_space(target)).abs().mean(0).cpu().numpy()


def mask_figure(out: torch.Tensor, hr: torch.Tensor, aux: dict, path: str | Path, title: str = "",
                err_max: float = 0.2) -> Path:
    """Save output | |output - HR| | alpha | history valid | placed samples.

    Args:
        out, hr (3,H,W): model output and reference. aux: dict with alpha, valid, placed_mask
        (each (1,H,W)), from NSSMethod.aux(). path: output PNG.
    """
    panels = [("output", to_display(out), {}),
              ("|output - HR|", error_map(out, hr), dict(cmap="magma", vmin=0, vmax=err_max)),
              ("alpha (1 = use current frame)", aux["alpha"][0].numpy(), dict(cmap="gray", vmin=0, vmax=1)),
              ("history valid (depth test)", aux["valid"][0].numpy(), dict(cmap="gray", vmin=0, vmax=1)),
              ("placed samples", aux["placed_mask"][0].numpy(), dict(cmap="gray", vmin=0, vmax=1))]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.4))
    for a, (label, img, kw) in zip(ax, panels):
        a.imshow(img, interpolation="nearest", **kw)
        a.set_title(label, fontsize=10)
        a.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_masks(method: Method, source: FrameSource, scene: str, frames: list[int], out_dir: str | Path,
               device: str = "cpu") -> list[Path]:
    """Run a recurrent method (NSS) from the segment start and save mask_figure for each frame.

    All frames must lie in one segment. Returns the written paths.
    """
    if not method.recurrent:
        raise ValueError("mask views need an NSS model (alpha / valid)")
    s, e = segment_of(source, scene, min(frames))
    if max(frames) >= e:
        raise ValueError("all frames must be in the same segment")
    paths = []
    for idx, f, outs, auxs in collect([method], source, scene, s, max(frames) + 1, frames, device):
        p = Path(out_dir) / f"masks_{method.name}_{scene}_t{idx}.png"
        paths.append(mask_figure(outs[method.name], f["hr"], auxs[method.name], p,
                                 title=f"{method.name}: {scene}, frame {idx}"))
    return paths
