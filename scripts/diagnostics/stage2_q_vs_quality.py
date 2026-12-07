"""B16, Direction 2 Q1 / Q2 (docs/stage2_next_directions.md §2.2-2.3): Q vs true quality.

    python scripts/diagnostics/stage2_q_vs_quality.py --config configs/qrisp.yaml \
        --run lr1e-5=runs/adapt/q1_lr1e-5/ScifiFacility --run lr3e-5=runs/adapt/q1_lr3e-5/ScifiFacility \
        --pretrained results/qrisp/a10/best.pt [--every 2] [--fixed-step 2000] [--device cuda]

For each run folder: every step_<N>.pt (C7) is scored on the evaluation halves of its scene with
the standard runner; Q comes from the run's log.jsonl (key --q-key). The pretrained checkpoint, if
given, is scored once as step 0 of every run (its Q is taken from the log at step 0, if logged).
Already scored (run, step) pairs in the CSV are reused, so the script can be rerun as runs finish.
Writes results/qrisp/stage2_dev/q_vs_quality.csv (+ .md with Q1 correlations and the Q2 table) and
outputs/stage2_next/q_vs_steps.png. Scoring needs NSS on cuda or cpu (about 10 min per checkpoint
on dev with a Mac CPU, ~1 min on a GPU).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import REPO_ROOT, load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.q_quality import (find_checkpoints, format_report, load_rows, plot_q_vs_steps,  # noqa: E402
                                read_q, score_checkpoint, write_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                    help="run folder of one scene (holds step_*.pt and log.jsonl); repeatable")
    ap.add_argument("--scene", default=None, help="default: the run folder's name")
    ap.add_argument("--pretrained", default=None, help="Stage 1 checkpoint, scored as step 0")
    ap.add_argument("--q-key", default="Q", help="key of Q in log.jsonl")
    ap.add_argument("--every", type=int, default=1, help="score every k-th checkpoint only")
    ap.add_argument("--fixed-step", type=int, default=None, help="Q2 'fixed steps' checkpoint (default: last)")
    ap.add_argument("--frames", default="second_half")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--csv", default=str(REPO_ROOT / "results" / "qrisp" / "stage2_dev" / "q_vs_quality.csv"))
    ap.add_argument("--plot", default=str(REPO_ROOT / "outputs" / "stage2_next" / "q_vs_steps.png"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = make_source(cfg)
    rows = load_rows(args.csv)
    done = {(r["run"], r["step"]) for r in rows}
    pre_scores = {}
    for spec in args.run:
        label, _, d = spec.partition("=")
        d = Path(d or label)
        scene = args.scene or d.name
        q = read_q(d / "log.jsonl", args.q_key)
        ckpts = find_checkpoints(d)[:: args.every]
        if not ckpts:
            print(f"warning: no step_*.pt in {d}")
        if not q:
            print(f"warning: no '{args.q_key}' in {d / 'log.jsonl'} (Q column empty until C7)")
        todo = ([(0, Path(args.pretrained))] if args.pretrained else []) + ckpts
        for step, ck in todo:
            if (label, step) in done:
                continue
            if step == 0 and scene in pre_scores:
                s = pre_scores[scene]
            else:
                s = score_checkpoint(ck, cfg, source, scene, args.frames, args.device)
                if step == 0:
                    pre_scores[scene] = s
            rows.append({"run": label, "step": step, "checkpoint": str(ck), "Q": q.get(step, math.nan), **s})
            write_rows(rows, args.csv)                         # save as we go
            print(f"{label} step {step}: Q {q.get(step, math.nan):.6g}  psnr {s['psnr']:.3f}  "
                  f"lin {s['psnr_linear']:.3f}  lpips {s['lpips']:.4f}", flush=True)
        for r in rows:                                         # Q may have been logged after scoring
            if r["run"] == label and r["step"] in q:
                r["Q"] = q[r["step"]]
    write_rows(rows, args.csv)
    report = format_report(rows, args.fixed_step)
    Path(args.csv).with_suffix(".md").write_text(report + "\n", encoding="utf-8")
    print(report)
    print("->", args.csv, "|", plot_q_vs_steps(rows, args.plot))


if __name__ == "__main__":
    main()
