"""Score a method on a split exactly as the protocol requires (src/eval/runner.py).

    python scripts/evaluate.py --method bicubic --split test --frames second_half
    python scripts/evaluate.py --method nss --checkpoint runs/X/best.pt --split test --frames second_half
    python scripts/evaluate.py --method bicubic --split test --frames full      # sanity check vs 29.51 dB

--checkpoint may contain '{scene}' for per-scene (adapted / oracle) checkpoints.
Prints per-scene and mean PSNR / SSIM / LPIPS and writes runs/eval/<name>.json
(including per-frame scores for temporal plots).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.gap import SOURCE_VAL, WindowSource, source_val_windows  # noqa: E402
from src.eval.runner import FRAME_SETS, METRIC_CHOICES, METRICS, evaluate, format_table, make_method, save_result  # noqa: E402


def default_name(args) -> str:
    if args.method == "nss":
        ck = Path(args.checkpoint)
        tag = f"nss_{ck.parent.name}_{ck.stem}".replace("{scene}", "scene")
    else:
        tag = args.method
    return f"{tag}_{args.split}_{args.frames}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--method", required=True, choices=["bicubic", "nss"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test", help="key of cfg['splits']: source_train | adapt_dev | test, or 'source_val' "
                    "(the Stage 1 held-out clips, use with --frames full; B9)")
    ap.add_argument("--frames", default="second_half", choices=FRAME_SETS)
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRIC_CHOICES),
                    help="add 'temporal' for the temporal stability metrics (B13)")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--name", default=None, help="output name (default: method_split_frames)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = make_source(cfg)
    if args.split == SOURCE_VAL:
        source = WindowSource(source, source_val_windows(cfg, source))
        scenes = source.scenes()
    else:
        scenes = cfg["splits"][args.split]
    method = make_method(args.method, cfg, args.checkpoint, args.device)
    print(f"{args.method} on {args.split} {scenes}, frames={args.frames}")
    result = evaluate(method, source, scenes, args.frames, float(cfg["splits"]["test_adapt_fraction"]),
                      args.metrics, args.device)
    result.update(split=args.split, checkpoint=args.checkpoint, dataset=cfg["dataset"]["name"])
    print(format_table(result))
    out = save_result(result, Path(cfg["paths"]["run_dir"]) / "eval" / f"{args.name or default_name(args)}.json")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
