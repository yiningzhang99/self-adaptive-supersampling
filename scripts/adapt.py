"""Stage 2: adapt a pretrained NSS model to each scene of a split, one model per scene.

    python scripts/adapt.py --checkpoint runs/<stage1>/best.pt [--config configs/qrisp.yaml]
                            [--split adapt_dev|test] [--oracle] [--steps N] [--seed S] [--run-name NAME]

Self-adaptation (default) never loads HR. --oracle fine-tunes against the HR of the adaptation
frames (first halves) with identical settings: the upper bound used for Gap Closed.
Output: runs/adapt/<run-name>/<scene>/{last.pt, log.jsonl, config.yaml, adapt.yaml}, plus best_q.pt when
adapt.probe is set (the lowest-Q checkpoint, chosen without HR). Score with the command printed at the end:
    python scripts/evaluate.py --method nss --checkpoint runs/adapt/<run-name>/{scene}/<ckpt> --split <split>
where <ckpt> is best_q.pt for self-adaptation with adapt.probe set, else last.pt (always for --oracle).
Tune hyperparameters on adapt_dev only (hard rule 2).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adapt.adapt import build_adapt  # noqa: E402
from src.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", required=True, help="pretrained Stage 1 checkpoint")
    ap.add_argument("--split", default="adapt_dev", help="adapt_dev | test")
    ap.add_argument("--oracle", action="store_true", help="reference fine-tuning (upper bound)")
    ap.add_argument("--steps", type=int, default=None, help="override adapt.steps")
    ap.add_argument("--seed", type=int, default=None, help="override adapt.seed (crops and their order)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.steps:
        cfg["adapt"]["steps"] = args.steps
    if args.seed is not None:
        cfg["adapt"]["seed"] = args.seed
    name = args.run_name or time.strftime(("oracle" if args.oracle else "adapt") + "_%Y%m%d_%H%M%S")
    root = Path(cfg["paths"]["run_dir"]) / "adapt" / name
    for scene in cfg["splits"][args.split]:
        trainer = build_adapt(cfg, scene, args.checkpoint, root / scene, args.oracle, args.device)
        trainer.run(int(cfg["adapt"]["steps"]))
    # self-adaptation: lowest-Q checkpoint (no HR); the oracle (upper bound) is scored at its last step
    ckpt = "best_q.pt" if cfg["adapt"].get("probe") and not args.oracle else "last.pt"
    print(f"done -> {root}\nscore: python scripts/evaluate.py --method nss --checkpoint "
          f"{root.as_posix()}/{{scene}}/{ckpt} --split {args.split} --name {name}"
          + (f" --config {args.config}" if args.config else ""))


if __name__ == "__main__":
    main()
