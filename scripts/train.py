"""Stage 1 supervised pretraining.

    python scripts/train.py [--config configs/default.yaml] [--max-steps N] [--run-name NAME]
    python scripts/train.py --config ... --max-steps N --run-name NAME --resume   # continue from last.pt

Logs and checkpoints go to runs/<run-name>/ (git-ignored): log.jsonl, best.pt, last.pt, config.yaml.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.train.stage1 import build_stage1  # noqa: E402


def resume(trainer, run_dir: Path, seed: int) -> None:
    """Load last.pt into `trainer` and prepare run_dir for continuing.

    Log records after the checkpoint step (written before the run stopped) are dropped, so
    log.jsonl has no duplicate steps; the full old log is kept as log.before_resume_<step>.jsonl.
    The training sampler is reseeded with seed + step, so the resumed run does not replay the
    clip sequence of the first steps.
    """
    trainer.load_checkpoint(run_dir / "last.pt")
    log = run_dir / "log.jsonl"
    if log.exists():
        lines = log.read_text(encoding="utf-8").splitlines()
        (run_dir / f"log.before_resume_{trainer.step}.jsonl").write_text(
            "".join(ln + "\n" for ln in lines), encoding="utf-8")
        keep = [ln for ln in lines if ln.strip() and json.loads(ln)["step"] <= trainer.step]
        log.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
    trainer.train_loader.dataset.rng.seed(seed + trainer.step)
    print(f"resumed from {run_dir / 'last.pt'} at step {trainer.step} (best val {trainer.best_val:.2f} dB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="override train.max_steps")
    ap.add_argument("--val-every", type=int, default=None, help="override train.val_every")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue runs/<run-name>/ from last.pt (model, optimizer, step, best val)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.val_every:
        cfg["train"]["val_every"] = args.val_every
    run_dir = Path(cfg["paths"]["run_dir"]) / (args.run_name or time.strftime("stage1_%Y%m%d_%H%M%S"))
    if args.resume and not (run_dir / "last.pt").exists():
        raise SystemExit(f"--resume: {run_dir / 'last.pt'} not found (pass the same --run-name)")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:                    # a resumed run keeps the config it was started with
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    trainer = build_stage1(cfg, run_dir)
    if args.resume:
        resume(trainer, run_dir, int(cfg["train"]["seed"]))
    best = trainer.run(args.max_steps or int(cfg["train"]["max_steps"]))
    print(f"done. best val PSNR {best:.2f} dB -> {run_dir}")


if __name__ == "__main__":
    main()
