"""Final results table (B12): evaluation JSONs -> per-scene + mean table. Owner: B.

Input: results of `src/eval/runner.evaluate` (the JSONs written by scripts/evaluate.py), all on
the same split and frames (normally test or dev, second halves):
    bicubic, pretrained (Stage 1 NSS), adapted (Stage 2, ours), oracle (reference fine-tuning),
    and an optional `reference` column (e.g. A10 next to the narrow model of Direction 1).
Each method is one result or a list of results (one per seed); with seeds the table shows
mean ± std (sample std over seeds). Any method may be missing (its cells read "TBD"), so the
table can be built as results come in.

Output, per scene and for the mean over scenes (each scene weighs the same, as in the runner):
  - every metric of every method (PSNR / SSIM / LPIPS, plus extras such as the B13 temporal
    metrics);
  - Gap Closed on sRGB PSNR = (adapted - pretrained) / (oracle - pretrained)
    (src/adapt/tune.gap_closed: undefined when the oracle gain is < 0.1 dB), and with the same
    weight Gap Closed on LPIPS = (pretrained - adapted) / (pretrained - oracle) (undefined when the
    oracle improves LPIPS by < LPIPS_MIN_GAIN). Always with the raw gains. With seeds: Gap Closed
    of the seed means, and mean ± std of the per-seed values (each adapted seed against the
    oracle mean);
  - a summary table (mean over scenes: PSNR and LPIPS side by side with both Gap Closed values);
  - the paper-comparison row: linear-RGB PSNR, mean over scenes (runner field `paper`).
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from ..adapt.tune import gap_closed

METHODS = ("bicubic", "pretrained", "adapted", "oracle")
OPTIONAL = ("reference",)
ALL_METHODS = METHODS + OPTIONAL
NAMES = {"bicubic": "Bicubic", "pretrained": "Pretrained", "adapted": "Adapted (ours)", "oracle": "Oracle",
         "reference": "Reference"}
METRIC_ORDER = ("psnr", "ssim", "lpips")
LOWER_IS_BETTER = {"lpips", "tdiff", "twarp", "twarp_ref"}
LPIPS_MIN_GAIN = 1e-3            # oracle LPIPS improvement below this -> LPIPS Gap Closed undefined
MEAN = "mean"


def load_result(path: str | Path) -> dict:
    """Read one evaluation JSON (scripts/evaluate.py output)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def as_runs(results: dict[str, dict | list[dict]]) -> dict[str, list[dict]]:
    """{method: result or [results]} -> {method: [results]} (empty lists dropped)."""
    out = {}
    for m, r in results.items():
        rs = list(r) if isinstance(r, (list, tuple)) else [r]
        if rs:
            out[m] = rs
    return out


def check_compatible(results: dict[str, dict | list[dict]]) -> tuple[list[str], str]:
    """All results must score the same scenes, frames and metric space.

    Returns (scene names, frames). Raises ValueError otherwise.
    """
    flat = [(f"{m}[{i}]" if len(rs) > 1 else m, r) for m, rs in as_runs(results).items() for i, r in enumerate(rs)]
    if not flat:
        raise ValueError("no results given")
    ref_name, ref = flat[0]
    scenes = list(ref["scenes"])
    for name, r in flat:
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


def table_metrics(results: dict[str, dict | list[dict]]) -> list[str]:
    """Metrics present in any result: PSNR, SSIM, LPIPS first, then extras in first-seen order."""
    seen = []
    for rs in as_runs(results).values():
        for r in rs:
            for m in r["metrics"]:
                if m not in seen:
                    seen.append(m)
    return [m for m in METRIC_ORDER if m in seen] + [m for m in seen if m not in METRIC_ORDER]


def _get(result: dict, scene: str, metric: str) -> float | None:
    block = result["mean"] if scene == MEAN else result["scenes"][scene]
    v = block.get(metric)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _mean_std(xs: list[float | None]) -> tuple[float | None, float | None]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else None)


def lpips_gap_closed(adapted: float, pretrained: float, oracle: float) -> float | None:
    """(pretrained - adapted) / (pretrained - oracle) on LPIPS; None if the oracle improves LPIPS
    by less than LPIPS_MIN_GAIN."""
    gain = pretrained - oracle
    return (pretrained - adapted) / gain if gain >= LPIPS_MIN_GAIN else None


GAPS = {"psnr": (gap_closed, 1.0), "lpips": (lpips_gap_closed, -1.0)}   # metric -> (fn, sign of a gain)


def _gap_block(metric: str, pre: float | None, ada: list[float | None], ora: float | None, ada_mean) -> dict:
    fn, sign = GAPS[metric]
    blk = {"adapted_gain": None, "oracle_gain": None, "gap_closed": None, "gap_closed_seeds": [],
           "gap_closed_std": None}
    if pre is None:
        return blk
    if ada_mean is not None:
        blk["adapted_gain"] = sign * (ada_mean - pre)
    if ora is not None:
        blk["oracle_gain"] = sign * (ora - pre)
    if ada_mean is not None and ora is not None:
        blk["gap_closed"] = fn(ada_mean, pre, ora)
        seeds = [fn(a, pre, ora) for a in ada if a is not None]
        if None not in seeds:
            blk["gap_closed_seeds"] = seeds
            blk["gap_closed_std"] = statistics.stdev(seeds) if len(seeds) > 1 else None
    return blk


def build_table(results: dict[str, dict | list[dict]]) -> dict:
    """Build the table.

    Args:
        results: {method: evaluation result or list of results (seeds)}, methods from ALL_METHODS
            (missing ones allowed).
    Returns:
        dict(frames, scenes, metrics, methods (the columns), n_seeds {method: int},
             rows = [{scene, n_frames, values: {method: {metric: mean or None}},
                      std: {method: {metric: std over seeds or None}},
                      gaps: {"psnr" | "lpips": {adapted_gain, oracle_gain (raw, positive = better),
                             gap_closed (of the seed means), gap_closed_seeds, gap_closed_std}},
                      adapted_gain, oracle_gain, gap_closed (= gaps["psnr"], for convenience)}],
                    one per scene, then the mean over scenes (scene = 'mean'),
             paper = {method: linear-RGB PSNR mean over scenes (mean over seeds) or None})
    """
    runs = as_runs(results)
    unknown = set(runs) - set(ALL_METHODS)
    if unknown:
        raise ValueError(f"unknown methods {unknown}; use {ALL_METHODS}")
    scenes, frames = check_compatible(runs)
    metrics = table_metrics(runs)
    methods = list(METHODS) + [m for m in OPTIONAL if m in runs]
    any_r = next(iter(runs.values()))[0]
    rows = []
    for s in scenes + [MEAN]:
        n = (sum(v["n_frames"] for v in any_r["scenes"].values()) if s == MEAN
             else any_r["scenes"][s]["n_frames"])
        values, std, per_seed = {}, {}, {}
        for m in methods:
            values[m], std[m], per_seed[m] = {}, {}, {}
            for k in metrics:
                xs = [_get(r, s, k) for r in runs.get(m, [])]
                per_seed[m][k] = xs
                values[m][k], std[m][k] = _mean_std(xs)
        gaps = {}
        for k in GAPS:
            if k in metrics:
                gaps[k] = _gap_block(k, values["pretrained"][k], per_seed["adapted"][k],
                                     values["oracle"][k], values["adapted"][k])
        p = gaps.get("psnr", {})
        rows.append({"scene": s, "n_frames": n, "values": values, "std": std, "gaps": gaps,
                     "adapted_gain": p.get("adapted_gain"), "oracle_gain": p.get("oracle_gain"),
                     "gap_closed": p.get("gap_closed")})
    paper = {}
    for m in methods:
        xs = [float(r["paper"]["psnr_linear"]) for r in runs.get(m, []) if "paper" in r]
        paper[m] = statistics.fmean(xs) if xs else None
    return {"frames": frames, "scenes": scenes, "metrics": metrics, "methods": methods,
            "n_seeds": {m: len(runs.get(m, [])) for m in methods}, "rows": rows, "paper": paper}


# ----------------------------------------------------------------------------- formatting
def _fmt(v: float | None, metric: str) -> str:
    if v is None:
        return "TBD"
    if metric.startswith("psnr"):
        return f"{v:.2f}"
    if metric == "lpips":
        return f"{v:.4f}"
    return f"{v:.2e}" if 0 < abs(v) < 0.01 else f"{v:.3f}"


def _cell(row: dict, m: str, k: str) -> str:
    v, sd = row["values"][m][k], row["std"][m][k]
    return _fmt(v, k) if sd is None else f"{_fmt(v, k)} ± {_fmt(sd, k)}"


def _gap_text(row: dict, metric: str = "psnr") -> str:
    blk = row["gaps"].get(metric)
    if blk is None or blk["adapted_gain"] is None or blk["oracle_gain"] is None:
        return "TBD"
    g, a, o = blk["gap_closed"], blk["adapted_gain"], blk["oracle_gain"]
    raw = f"{a:+.2f} / {o:+.2f} dB" if metric == "psnr" else f"{a:+.4f} / {o:+.4f}"
    if g is None:
        lim = "0.1 dB" if metric == "psnr" else f"{LPIPS_MIN_GAIN:g}"
        return f"n/a, oracle gain < {lim} ({raw})"
    seeds = f" (seeds {100 * statistics.fmean(blk['gap_closed_seeds']):.0f} ± {100 * blk['gap_closed_std']:.0f}%)" \
        if blk["gap_closed_std"] is not None else ""
    return f"{100 * g:.0f}%{seeds} ({raw})"


def _label(table: dict, m: str, names: dict) -> str:
    n = table["n_seeds"][m]
    return names[m] + (f" ({n} seeds)" if n > 1 else "")


def format_markdown(table: dict, names: dict | None = None) -> str:
    """Markdown: a summary (mean over scenes, PSNR and LPIPS with Gap Closed each), then one table
    per metric (rows = scenes + mean, columns = methods, Gap Closed after PSNR and LPIPS), then
    the paper-comparison line. names: optional column labels, e.g. {"reference": "A10"}."""
    names = {**NAMES, **(names or {})}
    out = []
    mean = table["rows"][-1]
    if {"psnr", "lpips"} <= set(table["metrics"]):
        out.append(f"**Summary** (mean over scenes, {table['frames']} frames)\n")
        out.append("| Method | PSNR ↑ | LPIPS ↓ |")
        out.append("|---|---|---|")
        for m in table["methods"]:
            out.append(f"| {_label(table, m, names)} | {_cell(mean, m, 'psnr')} | {_cell(mean, m, 'lpips')} |")
        out.append(f"| Gap Closed (adapted / oracle gain) | {_gap_text(mean, 'psnr')} | {_gap_text(mean, 'lpips')} |")
        out.append("")
    for k in table["metrics"]:
        arrow = " ↓" if k in LOWER_IS_BETTER else " ↑"
        head = ["Scene", "frames"] + [_label(table, m, names) for m in table["methods"]]
        if k in GAPS:
            head.append("Gap Closed (adapted / oracle gain)")
        out.append(f"**{k.upper()}{arrow}** ({table['frames']} frames)\n")
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "---|" * len(head))
        for row in table["rows"]:
            name = "**mean over scenes**" if row["scene"] == MEAN else row["scene"]
            cells = [name, str(row["n_frames"])] + [_cell(row, m, k) for m in table["methods"]]
            if k in GAPS:
                cells.append(_gap_text(row, k))
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    paper = " · ".join(f"{names[m]} {_fmt(v, 'psnr')}" for m, v in table["paper"].items())
    out.append(f"Paper comparison only, linear-RGB PSNR mean over scenes: {paper} (paper bicubic: 29.51 dB, "
               "test set, full segments).")
    return "\n".join(out)


def write_csv(table: dict, path: str | Path) -> Path:
    """Long format: one row per (scene, method, metric) with mean, std and number of seeds, plus
    gap rows (method 'gap', metric e.g. 'gap_closed' for PSNR and 'lpips_gap_closed')."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "n_frames", "method", "metric", "value", "std", "n_seeds"])
        for row in table["rows"]:
            for m in table["methods"]:
                for k in table["metrics"]:
                    w.writerow([row["scene"], row["n_frames"], m, k, row["values"][m][k], row["std"][m][k],
                                table["n_seeds"][m]])
            for metric, blk in row["gaps"].items():
                prefix = "" if metric == "psnr" else f"{metric}_"
                for k in ("adapted_gain", "oracle_gain", "gap_closed", "gap_closed_std"):
                    w.writerow([row["scene"], row["n_frames"], "gap", prefix + k, blk[k], "", ""])
        for m, v in table["paper"].items():
            w.writerow([MEAN, "", m, "psnr_linear_paper", v, "", table["n_seeds"][m]])
    return path
