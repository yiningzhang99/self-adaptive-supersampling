"""Warp check (A5): are the motion vectors decoded correctly? (src/checks/warp_check.py)

    python scripts/run_warp_check.py                         # dataset from the config (qrisp / mock)
    python scripts/run_warp_check.py --dataset qrisp --scenes SeaPort ScifiFacility --moving 12 --static 12

Prints one table per scene (mean PSNR of the warped previous HR frame vs the current one, on
valid pixels, for correct / negated / zero MVs) and writes runs/checks/warp_check_<dataset>.csv
(per frame) and warp_check_<dataset>_summary.csv. Pass criteria per scene:
    moving: correct >= negated + MARGIN and correct >= zero + MARGIN
    static: correct >= STATIC_MIN dB, or >= STATIC_UNCHANGED of the valid pixels reproduced
            within 1/255 (robust to small animated regions without MVs, e.g. SeaPort's lamps)
The exit code is 1 if any scene fails.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.warp_check import run_warp_check, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402

MARGIN = 5.0        # dB that correct MVs must beat negated / zero MVs by on moving frames
STATIC_MIN = 40.0   # dB: "near-lossless" on static-camera frames
STATIC_UNCHANGED = 0.95   # ... or this fraction of valid pixels unchanged


def verdict(s: dict) -> str:
    if s["kind"] == "moving":
        ok = s["correct"] >= s["negated"] + MARGIN and s["correct"] >= s["zero"] + MARGIN
    else:
        ok = s["correct"] >= STATIC_MIN or s["unchanged_frac"] >= STATIC_UNCHANGED
    return "PASS" if ok else "FAIL"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", choices=["mock", "qrisp"], default=None, help="override dataset.name")
    ap.add_argument("--scenes", nargs="*", default=None, help="default: every scene of the source")
    ap.add_argument("--moving", type=int, default=8, help="moving-camera frames per scene")
    ap.add_argument("--static", type=int, default=8, help="static-camera frames per scene")
    ap.add_argument("--out", default=None, help="default: <run_dir>/checks")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    source = make_source(cfg)
    scenes = args.scenes or source.scenes()
    rel = cfg["model"].get("depth_rel_threshold", 0.05)

    rows = run_warp_check(source, scenes, args.moving, args.static, rel)
    summary = summarize(rows)
    for s in summary:
        s["verdict"] = verdict(s)

    name = cfg["dataset"]["name"]
    out = Path(args.out or Path(cfg["paths"]["run_dir"]) / "checks")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"warp_check_{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
    with open(out / f"warp_check_{name}_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print(f"Warp check on {name}: PSNR (dB) of warped hr[t-1] vs hr[t] on valid pixels "
          f"(pass: moving correct >= negated/zero + {MARGIN:g}; static correct >= {STATIC_MIN:g} "
          f"or unchanged >= {STATIC_UNCHANGED:g})")
    for scene in scenes:
        print(f"\n{scene}")
        print(f"  {'kind':7s} {'n':>3s} {'correct':>8s} {'negated':>8s} {'zero':>8s} {'valid':>6s} {'unchgd':>6s} {'|mv| px':>8s}")
        for s in (s for s in summary if s["scene"] == scene):
            print(f"  {s['kind']:7s} {s['n']:3d} {s['correct']:8.2f} {s['negated']:8.2f} {s['zero']:8.2f} "
                  f"{s['valid_frac']:6.3f} {s['unchanged_frac']:6.3f} {s['mv_mean_px']:8.2f}  {s['verdict']}")
    print(f"\nper-frame CSV: {out / f'warp_check_{name}.csv'}\nsummary CSV:   {out / f'warp_check_{name}_summary.csv'}")
    failed = [f"{s['scene']}/{s['kind']}" for s in summary if s["verdict"] == "FAIL"]
    print("ALL PASS" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
