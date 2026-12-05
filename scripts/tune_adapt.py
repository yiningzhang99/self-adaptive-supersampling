"""Stage 2 hyperparameter sweep on the dev scene (adapt_dev only).

    python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint runs/a10_final/best.pt \
        --set lr 1e-5 3e-5 1e-4 --set steps 200 500 --set freeze_prefix "[]" "[recon.head]" \
        [--oracle] [--name NAME] [--metrics psnr ssim lpips]

Each --set names a key of cfg['adapt'] followed by its values (parsed as YAML; plain numbers such
as 1e-5 are read as floats). Every combination is adapted, scored on the dev second halves with
the evaluation runner, and compared with the pretrained model. --oracle also runs the oracle per
setting and reports Gap Closed (twice the time). Output: runs/tune/<name>/summary.csv plus the
per-setting checkpoints and evaluation JSONs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adapt.tune import tune  # noqa: E402
from src.config import load_config  # noqa: E402


def parse_value(token: str):
    """YAML value, with '1e-5'-style numbers (YAML strings) converted to float."""
    v = yaml.safe_load(token)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", required=True, help="pretrained Stage 1 checkpoint")
    ap.add_argument("--set", nargs="+", action="append", default=[], metavar=("KEY", "VALUE"),
                    help="adapt key followed by one or more values; repeat for more keys")
    ap.add_argument("--oracle", action="store_true", help="also run the oracle per setting (Gap Closed)")
    ap.add_argument("--metrics", nargs="+", default=["psnr", "ssim", "lpips"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    grid = {}
    for item in args.set:
        if len(item) < 2:
            ap.error(f"--set {item[0]} needs at least one value")
        grid[item[0]] = [parse_value(v) for v in item[1:]]
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["run_dir"]) / "tune" / (args.name or time.strftime("tune_%Y%m%d_%H%M%S"))
    print(f"sweep on adapt_dev {cfg['splits']['adapt_dev']}: {grid or 'current settings only'} -> {out}")
    rows = tune(cfg, args.checkpoint, grid, out, args.oracle, args.metrics, args.device)
    best = max(rows, key=lambda r: r["psnr"])
    print(f"done: {len(rows)} settings -> {out / 'summary.csv'}\nbest dev PSNR: {best}")


if __name__ == "__main__":
    main()
