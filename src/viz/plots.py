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


def segment_gains(pretrained, runs: list, metric: str) -> dict[tuple[str, int], float]:
    """{(scene, segment): mean over seeds of (run - pretrained) in `metric`, positive = better}.

    pretrained: runner result (dict or JSON path); runs: results of the same frames, one per seed.
    """
    def by_segment(r):
        acc = {}
        for row in load_result(r)["per_frame"]:
            acc.setdefault((row["scene"], row["segment"]), []).append(row[metric])
        return {k: (sum(v) / len(v), len(v)) for k, v in acc.items()}
    sign = -1.0 if metric in ("lpips", "tdiff") else 1.0
    pre, seeds = by_segment(pretrained), [by_segment(r) for r in runs]
    for s in seeds:
        if {k: v[1] for k, v in s.items()} != {k: v[1] for k, v in pre.items()}:
            raise ValueError("runs and pretrained do not score the same segments / frames")
    return {k: sign * (sum(s[k][0] for s in seeds) / len(seeds) - pre[k][0]) for k in pre}


def plot_segment_gains(groups: dict[str, dict], path: str | Path) -> Path:
    """Gain over the pretrained model per segment: adapted and oracle, PSNR (left) and LPIPS (right).

    Args:
        groups: {row title: {"pretrained": result, "adapted": [results], "oracle": [results]}}
        (results = runner dicts or JSON paths, one per seed). Segments are sorted by oracle PSNR gain.
    """
    colors = {"adapted": "#2a78d6", "oracle": "#eb6834"}
    metrics = (("psnr", "PSNR gain (dB)"), ("lpips", "LPIPS reduction"))
    fig, ax = plt.subplots(len(groups), 2, figsize=(10, 2.9 * len(groups)), squeeze=False)
    for row, (title, g) in zip(ax, groups.items()):
        gains = {m: {w: segment_gains(g["pretrained"], g[w], m) for w in colors} for m, _ in metrics}
        order = sorted(gains["psnr"]["oracle"], key=gains["psnr"]["oracle"].get)
        several = len({s for s, _ in order}) > 1
        for a, (m, label) in zip(row, metrics):
            lo, hi = ([gains[m][w][k] for k in order] for w in colors)
            a.vlines(range(len(order)), lo, hi, color="#c8c8c8", lw=1, zorder=1)
            for w, c in colors.items():
                a.scatter(range(len(order)), [gains[m][w][k] for k in order], s=34, color=c, edgecolor="white",
                          linewidth=0.8, label="adapted (no reference)" if w == "adapted" else "oracle", zorder=3)
            a.axhline(0, color="#555555", lw=0.8, zorder=2)
            a.set_xticks(range(len(order)), [f"{s} #{i + 1}" if several else str(i) for s, i in order], fontsize=8,
                         rotation=30 if several else 0, ha="right" if several else "center")
            a.set_ylabel(label)
            a.set_title(title, fontsize=10)
            a.set_xlabel("" if several else "segment (sorted by oracle PSNR gain)")
            a.grid(axis="y", color="#e6e6e6", lw=0.6)
            a.set_axisbelow(True)
            a.spines[["top", "right"]].set_visible(False)
    handles, names = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.14 / len(groups)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
