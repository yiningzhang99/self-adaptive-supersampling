"""Direction 2, Q1 / Q2 analysis (B16): does the held-out sample loss Q track true quality?

See docs/stage2_next_directions.md §2. A Stage 2 run folder of one scene
(`runs/adapt/<run>/<scene>/` or `runs/tune/<sweep>/<setting>/<scene>/`) holds:
    step_<N>.pt   checkpoints every adapt.eval_every steps (C7), plus last.pt and best_q.pt
    log.jsonl     training log; C7 adds the held-out sample loss Q (key `q_key`, default "Q")
For every checkpoint we score the evaluation halves with the standard runner (never anything
else: Q itself is computed by the trainer without HR) and relate the scores to Q:
    Q1: Spearman rank correlation of Q against sRGB PSNR, linear PSNR and LPIPS, per run and pooled
        (Q is a loss: a good quality signal has rho < 0 against PSNR and rho > 0 against LPIPS);
    Q2: checkpoint chosen by a fixed number of steps vs by the lowest Q vs by the best sRGB PSNR
        (the last one uses HR: an upper bound for any stopping rule, never a method).
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from ..data.sources import FrameSource
from .runner import NSSMethod, evaluate

STEP_RE = re.compile(r"^step_(\d+)\.pt$")
FIELDS = ["run", "step", "checkpoint", "Q", "psnr", "psnr_linear", "lpips", "ssim"]


def find_checkpoints(scene_dir: str | Path) -> list[tuple[int, Path]]:
    """[(step, path)] of the step_<N>.pt checkpoints in a run folder, sorted by step."""
    out = []
    for p in Path(scene_dir).glob("step_*.pt"):
        m = STEP_RE.match(p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def read_q(log_path: str | Path, q_key: str = "Q") -> dict[int, float]:
    """{step: Q} from a log.jsonl (records without `q_key` are skipped; later records win)."""
    q = {}
    p = Path(log_path)
    if not p.exists():
        return q
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if q_key in rec and "step" in rec and rec[q_key] is not None:
                q[int(rec["step"])] = float(rec[q_key])
    return q


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1                   # average rank for ties
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation on the pairs where both values are finite (NaN if < 3 pairs or
    one side is constant)."""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None
             and not math.isnan(a) and not math.isnan(b)]
    if len(pairs) < 3:
        return math.nan
    rx, ry = _ranks([a for a, _ in pairs]), _ranks([b for _, b in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx, vy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else math.nan


def score_checkpoint(checkpoint: str | Path, cfg: dict, source: FrameSource, scene: str,
                     frames: str = "second_half", device: str = "cpu") -> dict:
    """Standard runner scores of one checkpoint on one scene: psnr (sRGB), psnr_linear, lpips, ssim."""
    r = evaluate(NSSMethod(checkpoint, cfg, device), source, [scene], frames,
                 float(cfg["splits"]["test_adapt_fraction"]), ("psnr", "ssim", "lpips"), device, verbose=False)
    s = r["scenes"][scene]
    return {"psnr": s["psnr"], "psnr_linear": r["paper"]["scenes"][scene], "lpips": s["lpips"], "ssim": s["ssim"]}


def load_rows(csv_path: str | Path) -> list[dict]:
    """Rows of an existing q_vs_quality.csv (numbers parsed; empty -> NaN)."""
    p = Path(csv_path)
    if not p.exists():
        return []
    rows = []
    with p.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {"run": r["run"], "step": int(r["step"]), "checkpoint": r["checkpoint"]}
            row.update({k: float(r[k]) if r[k] not in ("", "nan") else math.nan for k in FIELDS[3:]})
            rows.append(row)
    return rows


def write_rows(rows: list[dict], csv_path: str | Path) -> Path:
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["run"], r["step"])):
            w.writerow({k: r.get(k, math.nan) for k in FIELDS})
    return p


def correlations(rows: list[dict], metrics=("psnr", "psnr_linear", "lpips")) -> dict:
    """{run | 'pooled': {metric: Spearman rho of Q vs metric, 'n': pairs with a finite Q}}."""
    out = {}
    groups = {r["run"] for r in rows}
    for g in sorted(groups) + ["pooled"]:
        rs = rows if g == "pooled" else [r for r in rows if r["run"] == g]
        out[g] = {m: spearman([r["Q"] for r in rs], [r[m] for r in rs]) for m in metrics}
        out[g]["n"] = sum(1 for r in rs if not math.isnan(r["Q"]))
    return out


def q2_selection(rows: list[dict], fixed_step: int | None = None) -> dict:
    """Per run: the checkpoint at `fixed_step` (default: the last step), the lowest-Q one and the
    best-sRGB-PSNR one (HR; upper bound only). Step 0 (the pretrained model, if scored) is excluded
    from the choices and reported as `pretrained`."""
    out = {}
    for run in sorted({r["run"] for r in rows}):
        rs = [r for r in rows if r["run"] == run]
        cand = [r for r in rs if r["step"] > 0]
        if not cand:
            continue
        fixed = [r for r in cand if r["step"] == fixed_step] if fixed_step is not None else []
        fixed = fixed[0] if fixed else max(cand, key=lambda r: r["step"])
        withq = [r for r in cand if not math.isnan(r["Q"])]
        pre = [r for r in rs if r["step"] == 0]
        out[run] = {"pretrained": pre[0] if pre else None, "fixed": fixed,
                    "q_selected": min(withq, key=lambda r: r["Q"]) if withq else None,
                    "hr_selected": max(cand, key=lambda r: r["psnr"])}
    return out


def format_report(rows: list[dict], fixed_step: int | None = None) -> str:
    """Markdown: Q1 correlations and the Q2 selection table."""
    def f(v, nd=3):
        return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.{nd}f}"
    out = ["**Q1: Spearman rho of Q against true quality** (Q is a loss: expect rho < 0 vs PSNR, > 0 vs LPIPS)\n",
           "| Run | checkpoints with Q | rho(Q, sRGB PSNR) | rho(Q, linear PSNR) | rho(Q, LPIPS) |",
           "|---|---|---|---|---|"]
    for g, c in correlations(rows).items():
        out.append(f"| {g} | {c['n']} | {f(c['psnr'], 2)} | {f(c['psnr_linear'], 2)} | {f(c['lpips'], 2)} |")
    out += ["", "**Q2: which checkpoint** (sRGB PSNR dB / LPIPS; HR-selected is an upper bound, not a method)\n",
            "| Run | pretrained | fixed steps | lowest Q | best by HR |", "|---|---|---|---|---|"]

    def cell(r):
        return "n/a" if r is None else f"{r['psnr']:.3f} / {r['lpips']:.4f} (step {r['step']})"
    for run, s in q2_selection(rows, fixed_step).items():
        out.append(f"| {run} | {cell(s['pretrained'])} | {cell(s['fixed'])} | {cell(s['q_selected'])} | "
                   f"{cell(s['hr_selected'])} |")
    return "\n".join(out)


def plot_q_vs_steps(rows: list[dict], path: str | Path) -> Path:
    """One row per run: Q (left panel) and sRGB PSNR (right panel) against steps, with the lowest-Q
    step marked in both."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = sorted({r["run"] for r in rows})
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.8 * len(runs)), squeeze=False)
    for ax, run in zip(axes, runs):
        rs = sorted((r for r in rows if r["run"] == run), key=lambda r: r["step"])
        withq = [r for r in rs if r["step"] > 0 and not math.isnan(r["Q"])]
        for a, k, label in zip(ax, ("Q", "psnr"), ("Q (held-out sample loss)", "sRGB PSNR (dB)")):
            a.plot([r["step"] for r in rs], [r[k] for r in rs], "o-", color="#2a78d6", lw=1.5, ms=4)
            if withq:
                best = min(withq, key=lambda r: r["Q"])
                a.axvline(best["step"], color="#777777", lw=1, ls="--", label=f"lowest Q (step {best['step']})")
                a.legend(frameon=False, fontsize=8)
            a.set_title(run, fontsize=10)
            a.set_xlabel("adaptation step")
            a.set_ylabel(label)
            a.grid(axis="y", color="#e6e6e6", lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
