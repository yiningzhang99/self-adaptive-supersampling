"""Stage 1 supervised pretraining.

    python scripts/train.py [--config configs/default.yaml] [--max-steps N] [--run-name NAME]

Logs and checkpoints go to runs/<run-name>/ (git-ignored): log.jsonl, best.pt, last.pt, config.yaml.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.train.stage1 import build_stage1  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="override train.max_steps")
    ap.add_argument("--val-every", type=int, default=None, help="override train.val_every")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.val_every:
        cfg["train"]["val_every"] = args.val_every
    run_dir = Path(cfg["paths"]["run_dir"]) / (args.run_name or time.strftime("stage1_%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    trainer = build_stage1(cfg, run_dir)
    best = trainer.run(args.max_steps or int(cfg["train"]["max_steps"]))
    print(f"done. best val PSNR {best:.2f} dB -> {run_dir}")


if __name__ == "__main__":
    main()
