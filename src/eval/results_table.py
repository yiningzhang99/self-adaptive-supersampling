"""Final results table (B12): evaluation JSONs -> per-scene + mean table. Owner: B.

Input: one result of `src/eval/runner.evaluate` (the JSON written by scripts/evaluate.py) per
method, all on the same split and frames (normally test, second halves):
    bicubic, pretrained (Stage 1 NSS), adapted (Stage 2, ours), oracle (reference fine-tuning).
Any method may be missing (its cells read "TBD"), so the table can be built as results come in.

Output table, per scene and for the mean over scenes (each scene weighs the same, as in the
runner):
  - every metric of every method (PSNR / SSIM / LPIPS, plus any extra metric the JSONs carry,
    e.g. the temporal metric of B13);
  - Gap Closed = (adapted - pretrained) / (oracle - pretrained) on sRGB PSNR
    (src/adapt/tune.gap_closed: undefined when the oracle gain is < 0.1 dB), always together
    with the raw gains adapted - pretrained and oracle - pretrained in dB;
  - the paper-comparison row: linear-RGB PSNR, mean over scenes (runner field `paper`).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from ..adapt.tune import gap_closed

METHODS = ("bicubic", "pretrained", "adapted", "oracle")
METRIC_ORDER = ("psnr", "ssim", "lpips")
LOWER_IS_BETTER = {"lpips", "tdiff", "twarp", "twarp_ref"}
MEAN = "mean"


def load_result(path: str | Path) -> dict:
    """Read one evaluation JSON (scripts/evaluate.py output)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_compatible(results: dict[str, dict]) -> tuple[list[str], str]:
    """All results must score the same scenes, frames and metric space.

    Returns (scene names, frames). Raises ValueError otherwise.
    """
    if not results:
        raise ValueError("no results given")
    ref_name, ref = next(iter(results.items()))
    scenes = list(ref["scenes"])
    for name, r in results.items():
        for key in ("frames", "metric_space"):
            if r.get(key) != ref.get(key):
                raise ValueError(f"{name}: {key}={r.get(key)!r} differs from {ref_name}: {ref.get(key)!r}")
        if list(r["scenes"]) != scenes:
            raise ValueError(f"{name}: scenes {list(r['scenes'])} differ from {ref_name}: {scenes}")
        for s in scenes:
            if r["scenes"][s]["n_frames"] != ref["scenes"][s]["n_frames"]:
                raise ValueError(f"{name}: {s} has {r['scenes'][s]['n_frames']} scored frames, "
                                 f"{ref_name} has {ref['scenes'][s]['n_frames']}")
    return scenes, ref["frames"]


def table_metrics(results: dict[str, dict]) -> list[str]:
    """Metrics present in any result: PSNR, SSIM, LPIPS first, then extras in first-seen order."""
    seen = []
    for r in results.values():
        for m in r["metrics"]:
            if m not in seen:
                seen.append(m)
    return [m for m in METRIC_ORDER if m in seen] + [m for m in seen if m not in METRIC_ORDER]


def _get(result: dict | None, scene: str, metric: str) -> float | None:
    if result is None:
        return None
    block = result["mean"] if scene == MEAN else result["scenes"][scene]
    v = block.get(metric)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def build_table(results: dict[str, dict]) -> dict:
    """Build the table.

    Args:
        results: {method: evaluation result}, methods from METHODS (missing ones allowed).
    Returns:
        dict(frames, scenes, metrics, methods,
             rows = [{scene, n_frames, values: {method: {metric: float | None}},
                      adapted_gain, oracle_gain (dB or None), gap_closed (fraction or None)}],
                    one per scene, then the mean over scenes (scene = 'mean'),
             paper = {method: linear-RGB PSNR mean over scenes or None})
    """
    unknown = set(results) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods {unknown}; use {METHODS}")
    scenes, frames = check_compatible(results)
    metrics = table_metrics(results)
    any_r = next(iter(results.values()))
    rows = []
    for s in scenes + [MEAN]:
        n = (sum(v["n_frames"] for v in any_r["scenes"].values()) if s == MEAN
             else any_r["scenes"][s]["n_frames"])
        values = {m: {k: _get(results.get(m), s, k) for k in metrics} for m in METHODS}
        pre, ada, ora = (values[m]["psnr"] for m in ("pretrained", "adapted", "oracle"))
        row = {"scene": s, "n_frames": n, "values": values,
               "adapted_gain": None if pre is None or ada is None else ada - pre,
               "oracle_gain": None if pre is None or ora is None else ora - pre,
               "gap_closed": None}
        if None not in (pre, ada, ora):
            row["gap_closed"] = gap_closed(ada, pre, ora)
        rows.append(row)
    paper = {}
    for m in METHODS:
        r = results.get(m)
        paper[m] = float(r["paper"]["psnr_linear"]) if r is not None and "paper" in r else None
    return {"frames": frames, "scenes": scenes, "metrics": metrics, "methods": list(METHODS),
            "rows": rows, "paper": paper}


# ----------------------------------------------------------------------------- formatting
def _fmt(v: float | None, metric: str) -> str:
    if v is None:
        return "TBD"
    return f"{v:.2f}" if metric.startswith("psnr") else f"{v:.2e}" if 0 < abs(v) < 0.01 else f"{v:.3f}"


def _gap_text(row: dict) -> str:
    g, a, o = row["gap_closed"], row["adapted_gain"], row["oracle_gain"]
    if a is None or o is None:
        return "TBD"
    raw = f"{a:+.2f} / {o:+.2f} dB"
    return f"{100 * g:.0f}% ({raw})" if g is not None else f"n/a, oracle gain < 0.1 dB ({raw})"


def format_markdown(table: dict) -> str:
    """Markdown: one table per metric (rows = scenes + mean, columns = methods, Gap Closed after
    PSNR), then the paper-comparison line."""
    out = []
    names = {"bicubic": "Bicubic", "pretrained": "Pretrained", "adapted": "Adapted (ours)", "oracle": "Oracle"}
    for k in table["metrics"]:
        arrow = " ↓" if k in LOWER_IS_BETTER else " ↑"
        head = ["Scene", "frames"] + [names[m] for m in table["methods"]]
        if k == "psnr":
            head.append("Gap Closed (adapted / oracle gain)")
        out.append(f"**{k.upper()}{arrow}** ({table['frames']} frames)\n")
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "---|" * len(head))
        for row in table["rows"]:
            name = "**mean over scenes**" if row["scene"] == MEAN else row["scene"]
            cells = [name, str(row["n_frames"])] + [_fmt(row["values"][m][k], k) for m in table["methods"]]
            if k == "psnr":
                cells.append(_gap_text(row))
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    paper = " · ".join(f"{names[m]} {_fmt(v, 'psnr')}" for m, v in table["paper"].items())
    out.append(f"Paper comparison only, linear-RGB PSNR mean over scenes: {paper} (paper bicubic: 29.51 dB, "
               "test set, full segments).")
    return "\n".join(out)


def write_csv(table: dict, path: str | Path) -> Path:
    """Long format: one row per (scene, method, metric), plus gap rows (method 'gap')."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "n_frames", "method", "metric", "value"])
        for row in table["rows"]:
            for m in table["methods"]:
                for k in table["metrics"]:
                    w.writerow([row["scene"], row["n_frames"], m, k, row["values"][m][k]])
            for k in ("adapted_gain", "oracle_gain", "gap_closed"):
                w.writerow([row["scene"], row["n_frames"], "gap", k, row[k]])
        for m, v in table["paper"].items():
            w.writerow([MEAN, "", m, "psnr_linear_paper", v])
    return path
