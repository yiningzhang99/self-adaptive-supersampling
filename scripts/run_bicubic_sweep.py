"""B3 diagnostic: PSNR of simple upsamplers on QRISP under several settings (src/checks/bicubic_sweep.py).

    python scripts/run_bicubic_sweep.py [--split test] [--every 1] [--device mps|cpu|cuda]

Reads the PNGs directly. Writes runs/checks/bicubic_sweep_<split>.csv (per frame) and prints
mean PSNR over frames for every setting, full segments and second halves. Our evaluation
setting (= scripts/evaluate.py --method bicubic) is marked with '<- ours'.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.bicubic_sweep import OURS, summarize, sweep  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import QrispSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--every", type=int, default=1, help="use every k-th frame of each segment")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = QrispSource(cfg["paths"]["qrisp_root"])
    scenes = cfg["splits"][args.split]
    rows = sweep(source, scenes, every=args.every, device=args.device)

    out = Path(cfg["paths"]["run_dir"]) / "checks" / f"bicubic_sweep_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = summarize(rows, cfg["splits"].get("test_adapt_fraction", 0.5))
    print(f"{len(rows)} frames of {scenes}; mean PSNR over frames (dB), reference = 1080p/Enhanced")
    print(f"{'setting':58s} {'full':>7s} {'2nd half':>9s}")
    for k, v in sorted(summ.items(), key=lambda kv: -kv[1]["full"]):
        print(f"{k:58s} {v['full']:7.2f} {v['second_half']:9.2f}" + ("   <- ours" if k == OURS else ""))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
