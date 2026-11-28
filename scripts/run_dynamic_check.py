"""Dynamic signal check over moving frames (model-free; see src/checks/dynamic_signal.py).

    python scripts/run_dynamic_check.py [--split source_train] [--num-future 16] [--every 8] [--reject-edges]

For each scene of the split and every `--every`-th frame t outside the stationary segments
(with t + num_future still in the same segment), runs all variants. Prints a table and writes
runs/checks/dynamic_<split>.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.dynamic_signal import VARIANTS, dynamic_signal  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402


def target_frames(source, scene: str, num_future: int, every: int) -> list[int]:
    """Frames t whose window t..t+num_future lies in one segment and has no stationary frame."""
    still = [range(s, e) for s, e in source.stationary_segments(scene)]
    out = []
    for s, e in source.segments(scene):
        for t in range(s, e - num_future, every):
            if not any(f in r for r in still for f in range(t, t + num_future + 1)):
                out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="source_train", help="key of cfg['splits'] with a scene list")
    ap.add_argument("--num-future", type=int, default=16)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--reject-edges", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = make_source(cfg)
    rows = []
    print(f"{'scene':<16}{'t':>5}  " + "".join(f"{v:>15}" for v in VARIANTS) + f"{'cov':>7}{'spp':>6}{'kept':>6}")
    for scene in cfg["splits"][args.split]:
        for t in target_frames(source, scene, args.num_future, args.every):
            res = {v: dynamic_signal(source, scene, t, args.num_future, v, reject_edges=args.reject_edges)
                   for v in VARIANTS}
            c = res["correct"]
            print(f"{scene:<16}{t:>5}  " + "".join(f"{res[v]['psnr']:>15.2f}" for v in VARIANTS)
                  + f"{c['coverage']:>7.2f}{c['spp']:>6.1f}{c['valid_frac']:>6.2f}", flush=True)
            rows.append({"scene": scene, "t": t, **{f"psnr_{v}": res[v]["psnr"] for v in VARIANTS},
                         "coverage": c["coverage"], "spp": c["spp"], "valid_frac": c["valid_frac"]})
    if not rows:
        print("no target frames found (segments too short for --num-future?)")
        return
    out = Path(cfg["paths"]["run_dir"]) / "checks" / f"dynamic_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
