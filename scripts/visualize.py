"""Figures and videos for the report (src/viz/). Outputs go to outputs/viz/ (git-ignored).

Methods: -m bicubic | -m <label>=bicubic | -m <path.pt> | -m <label>=<path.pt>  (repeatable;
checkpoints may contain '{scene}').

    python scripts/visualize.py crops --scene mock_scene_3 --frame 40 --box 60 90 64 \
        -m bicubic -m pretrained=runs/mock_3k/best.pt [--lr]
    python scripts/visualize.py video --scene mock_scene_3 -m bicubic -m nss=runs/mock_3k/best.pt \
        [--segment 0] [--start S --end E] [--fps 15] [--gif]
    python scripts/visualize.py masks --scene mock_scene_3 --frames 8 40 -m nss=runs/mock_3k/best.pt
    python scripts/visualize.py psnr-plot runs/eval/a.json runs/eval/b.json [--labels A B] [--metric psnr]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import REPO_ROOT, load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.runner import default_device  # noqa: E402
from src.viz.common import parse_method  # noqa: E402
from src.viz.crops import save_crops  # noqa: E402
from src.viz.masks import save_masks  # noqa: E402
from src.viz.plots import plot_per_frame  # noqa: E402
from src.viz.video import side_by_side_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "viz"))
    ap.add_argument("--device", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_methods(p):
        p.add_argument("--scene", required=True)
        p.add_argument("-m", "--method", action="append", required=True, dest="methods")

    p = sub.add_parser("crops")
    with_methods(p)
    p.add_argument("--frame", type=int, required=True)
    p.add_argument("--box", nargs=3, type=int, required=True, metavar=("Y0", "X0", "SIZE"), help="HR pixels")
    p.add_argument("--lr", action="store_true", help="also show the LR input (nearest)")

    p = sub.add_parser("video")
    with_methods(p)
    p.add_argument("--segment", type=int, default=0, help="segment number of the scene")
    p.add_argument("--start", type=int, default=None, help="default: segment start")
    p.add_argument("--end", type=int, default=None, help="default: segment end")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--no-reference", action="store_true")

    p = sub.add_parser("masks")
    with_methods(p)
    p.add_argument("--frames", nargs="+", type=int, required=True)

    p = sub.add_parser("psnr-plot")
    p.add_argument("results", nargs="+", help="runs/eval/*.json")
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--metric", default="psnr")
    p.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    device = args.device or default_device()

    if args.cmd == "psnr-plot":
        try:
            source = make_source(cfg)
        except FileNotFoundError:
            source = None
        name = args.name or "_vs_".join(Path(r).stem for r in args.results)
        print("->", plot_per_frame(args.results, out / f"{args.metric}_{name}.png", args.metric, args.labels, source))
        return

    source = make_source(cfg)
    methods = [parse_method(s, cfg, device) for s in args.methods]
    tag = "_".join(m.name for m in methods)
    if args.cmd == "crops":
        path = out / f"crops_{args.scene}_t{args.frame}_{tag}.png"
        scores = save_crops(methods, source, args.scene, args.frame, tuple(args.box), path, args.lr, device)
        print(" ".join(f"{k} {v:.2f} dB" for k, v in scores.items()), "->", path)
    elif args.cmd == "video":
        s, e = source.segments(args.scene)[args.segment]
        start = s if args.start is None else args.start
        end = e if args.end is None else args.end
        path = out / f"video_{args.scene}_{start}-{end}_{tag}.{'gif' if args.gif else 'mp4'}"
        print("->", side_by_side_video(methods, source, args.scene, start, end, path, args.fps,
                                       not args.no_reference, device=device))
    elif args.cmd == "masks":
        for m in methods:
            for p_ in save_masks(m, source, args.scene, args.frames, out, device):
                print("->", p_)


if __name__ == "__main__":
    main()
