"""Temporal plots from evaluation results (B6): per-frame PSNR of several methods.

Input: result dicts / JSON files written by scripts/evaluate.py (src/eval/runner.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.sources import FrameSource  # noqa: E402


def load_result(r) -> dict:
    """A result dict, or the path of a runner JSON."""
    return r if isinstance(r, dict) else json.loads(Path(r).read_text(encoding="utf-8"))


def plot_per_frame(results: list, path: str | Path, metric: str = "psnr", labels: list[str] | None = None,
                   source: FrameSource | None = None) -> Path:
    """One subplot per scene: `metric` against the global frame index, one line per method.

    Args:
        results: runner result dicts or JSON paths (same split). labels: legend names
        (default: each result's 'method' / file name). source: if given, shade stationary
        segments in gray.
    Returns:
        the PNG written.
    """
    res = [load_result(r) for r in results]
    if labels is None:
        labels = [r.get("method", f"method {i}") if isinstance(src, dict) else Path(src).stem
                  for i, (r, src) in enumerate(zip(res, results))]
    scenes = list(dict.fromkeys(row["scene"] for r in res for row in r["per_frame"]))
    fig, ax = plt.subplots(len(scenes), 1, figsize=(10, 3.2 * len(scenes)), squeeze=False)
    for a, scene in zip(ax[:, 0], scenes):
        for r, label in zip(res, labels):
            rows = [row for row in r["per_frame"] if row["scene"] == scene]
            for seg in dict.fromkeys(row["segment"] for row in rows):     # no line across segments
                pts = [(row["frame"], row[metric]) for row in rows if row["segment"] == seg]
                a.plot(*zip(*pts), label=label if seg == rows[0]["segment"] else None,
                       color=a.lines[-1].get_color() if seg != rows[0]["segment"] else None)
        if source is not None:
            for s, e in source.stationary_segments(scene):
                a.axvspan(s, e, color="gray", alpha=0.15, lw=0)
        a.set_title(scene + ("  (gray = static camera)" if source is not None else ""))
        a.set_xlabel("frame")
        a.set_ylabel(metric.upper() + (" (dB)" if metric == "psnr" else ""))
        a.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
