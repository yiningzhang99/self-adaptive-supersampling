"""Dry run of the probe split and Q at step 0 on any split (LR only, no training, no HR).

Checks that the adaptation frames of each scene can be split into training windows and probe items
with the given probe setting, and that Q of the pretrained model is finite. Used before H3 to make
sure the test-scene runs (A14) will not fail at the probe step. Reads LR frames only: probe_loss
loads with with_hr=False and raises if HR appears.

    python scripts/diagnostics/probe_dry_run.py --config configs/qrisp.yaml \
        --checkpoint results/qrisp/a10/best.pt --split test --probe "{frames: 20}" [--device cpu]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.adapt.adapt import adaptation_windows, load_blur_kernel  # noqa: E402
from src.adapt.probe import probe_loss, split_probe  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.runner import NSSMethod  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--probe", default="{frames: 20}", help="YAML dict, as cfg['adapt']['probe']")
    ap.add_argument("--target-blur", default="results/qrisp/stage2_dev/blur_kernel_dev_3x3.json")
    ap.add_argument("--dataset", default=None, help="override dataset.name, e.g. qrisp (raw files) when the cache lacks the scene")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    ac = cfg["adapt"]
    probe = yaml.safe_load(args.probe)
    offsets = ac.get("future_offsets", (1, 2))
    source = make_source(cfg)
    model = NSSMethod(args.checkpoint, cfg, device=args.device).model.eval()
    kernel = load_blur_kernel(args.target_blur)
    for scene in cfg["splits"][args.split]:
        windows = adaptation_windows(source, scene, float(cfg["splits"]["test_adapt_fraction"]))
        train, items = split_probe(windows, probe, offsets, int(ac.get("warmup_frames", 1)), int(ac["clip_len"]))
        t0 = time.time()
        q = probe_loss(model, source, items, offsets, source.conventions.scale, float(ac.get("rel_threshold", 0.05)),
                       bool(ac.get("reject_edges", False)), kernel, args.device)
        print(f"{scene}: adaptation windows {[(w.start, w.end) for w in windows]}")
        print(f"  training windows {[(w.start, w.end) for w in train]}")
        print(f"  probe items {[(it.window.start, it.window.end, it.q_from) for it in items]}")
        print(f"  Q0 {q['Q']:.6f}  q_valid {q['q_valid']:.3g}  q_frames {q['q_frames']}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
