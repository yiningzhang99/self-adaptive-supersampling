"""Static signal check over all stationary-camera segments (model-free; src/checks/static_signal.py).

    python scripts/run_static_check.py [--split source_train] [--scenes A B ...] [--min-frames 2]

Prints one row per segment (PSNR of every variant, coverage, samples per pixel) and a per-scene
mean, and writes runs/checks/static_<split>.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.static_signal import VARIANTS, run_static_check  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="source_train", help="key of cfg['splits'] with a scene list")
    ap.add_argument("--scenes", nargs="+", default=None, help="override the split's scene list")
    ap.add_argument("--min-frames", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = make_source(cfg)
    scenes = args.scenes or cfg["splits"][args.split]
    head = f"{'scene':<26}{'range':>12}{'n':>4}  " + "".join(f"{v:>15}" for v in VARIANTS) + f"{'cov':>7}{'spp':>6}"
    print(head)
    rows = []
    for scene in scenes:
        for r in run_static_check(source, [scene], args.min_frames):
            print(f"{r['scene']:<26}{str(r['start']) + '-' + str(r['end']):>12}{r['n_frames']:>4}  "
                  + "".join(f"{r['psnr_' + v]:>15.2f}" for v in VARIANTS)
                  + f"{r['coverage']:>7.2f}{r['spp']:>6.1f}", flush=True)
            rows.append(r)
    if not rows:
        print("no stationary segments found")
        return
    print("\nper-scene mean")
    print(head)
    for scene in dict.fromkeys(r["scene"] for r in rows):
        rs = [r for r in rows if r["scene"] == scene]
        m = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
        print(f"{scene:<26}{len(rs):>9} seg{m('n_frames'):>4.0f}  " + "".join(f"{m('psnr_' + v):>15.2f}" for v in VARIANTS)
              + f"{m('coverage'):>7.2f}{m('spp'):>6.1f}")
    out = Path(cfg["paths"]["run_dir"]) / "checks" / f"static_{args.split if not args.scenes else 'custom'}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
