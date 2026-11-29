"""Dynamic signal check over moving frames (model-free; see src/checks/dynamic_signal.py).

    python scripts/run_dynamic_check.py [--config configs/qrisp.yaml] [--split source_train]
                                        [--num-future N] [--every 8] [--allow-static] [--reject-edges]

For each scene of the split and every `--every`-th frame t (with t + num_future still in the
same segment), runs all variants. Prints a table and writes runs/checks/dynamic_<split>.csv.

By default the window t..t+N must not contain a stationary-camera frame, so the check measures
moving content only. QRISP training segments are 30 frames with a ~10-frame stop, so few windows
qualify: the default N is 8 on QRISP (16 on mock), and --allow-static admits windows that overlap
a stop (the `static_frac` column then reports how much of the window is static).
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


DEFAULT_NUM_FUTURE = {"mock": 16}      # every other dataset (QRISP: 30-frame segments): 8


def static_fraction(source, scene: str, t: int, num_future: int) -> float:
    """Fraction of the frames t..t+num_future that lie in a stationary-camera segment."""
    still = [range(s, e) for s, e in source.stationary_segments(scene)]
    window = range(t, t + num_future + 1)
    return sum(any(f in r for r in still) for f in window) / len(window)


def target_frames(source, scene: str, num_future: int, every: int, allow_static: bool = False) -> list[int]:
    """Frames t whose window t..t+num_future lies in one segment (and, unless allow_static,
    contains no stationary-camera frame)."""
    out = []
    for s, e in source.segments(scene):
        for t in range(s, e - num_future, every):
            if allow_static or static_fraction(source, scene, t, num_future) == 0:
                out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="source_train", help="key of cfg['splits'] with a scene list")
    ap.add_argument("--num-future", type=int, default=None, help="default: 16 on mock, 8 otherwise")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--allow-static", action="store_true", help="admit windows overlapping a stop")
    ap.add_argument("--reject-edges", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = make_source(cfg)
    n = args.num_future or DEFAULT_NUM_FUTURE.get(cfg["dataset"]["name"], 8)
    print(f"dataset {cfg['dataset']['name']}, N = {n}, allow_static = {args.allow_static}")
    rows = []
    print(f"{'scene':<24}{'t':>5}  " + "".join(f"{v:>15}" for v in VARIANTS)
          + f"{'cov':>7}{'spp':>6}{'kept':>6}{'static':>8}")
    for scene in cfg["splits"][args.split]:
        for t in target_frames(source, scene, n, args.every, args.allow_static):
            res = {v: dynamic_signal(source, scene, t, n, v, reject_edges=args.reject_edges) for v in VARIANTS}
            c = res["correct"]
            sf = static_fraction(source, scene, t, n)
            print(f"{scene:<24}{t:>5}  " + "".join(f"{res[v]['psnr']:>15.2f}" for v in VARIANTS)
                  + f"{c['coverage']:>7.2f}{c['spp']:>6.1f}{c['valid_frac']:>6.2f}{sf:>8.2f}", flush=True)
            rows.append({"scene": scene, "t": t, "num_future": n, **{f"psnr_{v}": res[v]["psnr"] for v in VARIANTS},
                         "coverage": c["coverage"], "spp": c["spp"], "valid_frac": c["valid_frac"],
                         "static_frac": sf})
    if not rows:
        print("no target frames found: lower --num-future or pass --allow-static")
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
