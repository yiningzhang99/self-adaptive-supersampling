"""Generalization gap (B9). Owner: B.

Question: how much worse is the pretrained NSS on an unseen scene (dev) than on held-out clips
of the scenes it was trained on (source val)? A tiny gap would leave Stage 2 nothing to gain.

Both sides use the same protocol: every frame of 30-frame clips, sRGB metrics, runner
`evaluate(frames='full')`. Source val = exactly the windows Stage 1 held out
(src/train/stage1.py: make_windows + split_windows with the run's seed and val fraction), wrapped
in `WindowSource` so the runner sees each window as one segment.
"""
from __future__ import annotations

from ..data.dataset import Window, make_windows, split_windows
from ..data.sources import FrameSource

SOURCE_VAL = "source_val"            # pseudo split name accepted by scripts/evaluate.py


def source_val_windows(cfg: dict, source: FrameSource) -> list[Window]:
    """The Stage 1 validation windows, as src/train/stage1.py builds them."""
    windows = make_windows(source, cfg["splits"]["source_train"], cfg["dataset"].get("window_len"))
    _, val = split_windows(windows, float(cfg["splits"]["source_val_fraction"]), int(cfg["train"]["seed"]))
    return val


class WindowSource:
    """A FrameSource view whose segments are the given windows (everything else delegated)."""

    def __init__(self, source: FrameSource, windows: list[Window]):
        self.source = source
        self.windows = windows

    def scenes(self) -> list[str]:
        return list(dict.fromkeys(w.scene for w in self.windows))

    def segments(self, scene: str) -> list[tuple[int, int]]:
        return sorted((w.start, w.end) for w in self.windows if w.scene == scene)

    def __getattr__(self, name):
        return getattr(self.source, name)


def gap_summary(results: dict[str, dict], metrics=("psnr", "ssim", "lpips")) -> dict:
    """NSS minus bicubic on source val and on dev.

    Args:
        results: {"source_val": {"bicubic": r, "nss": r}, "dev": {...}}, runner results.
    Returns:
        {where: {metric: {"bicubic", "nss", "gain"}}, "gain_drop_psnr": source gain - dev gain (dB)}
        where `gain` is nss - bicubic (positive = NSS better for psnr / ssim, negative for lpips).
    """
    out = {}
    for where, r in results.items():
        out[where] = {m: {"bicubic": r["bicubic"]["mean"][m], "nss": r["nss"]["mean"][m],
                          "gain": r["nss"]["mean"][m] - r["bicubic"]["mean"][m]} for m in metrics}
    if {"source_val", "dev"} <= set(out):
        out["gain_drop_psnr"] = out["source_val"]["psnr"]["gain"] - out["dev"]["psnr"]["gain"]
    return out
