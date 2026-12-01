"""B4: statistics of the QRISP training scenes for choosing the dev scene (src/checks/scene_stats.py).

    python scripts/run_scene_stats.py [--max-frames 40] [--device mps|cpu|cuda] [--no-deep] [--grid]

Uses every training scene on disk (test scenes are never read). Writes
runs/checks/scene_stats.json (per-scene stats, both distance matrices, distinctness tables) and
prints the tables. --grid also writes a contact sheet (3 LR frames per scene) to
outputs/b4/scene_grid.png for looking at the scenes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.scene_stats import (distance_matrix, distinctness, sample_frames,  # noqa: E402
                                    scene_descriptor)
from src.config import load_config  # noqa: E402
from src.data.sources import QrispSource  # noqa: E402
from src.eval.metrics import get_lpips_net, linear_to_srgb  # noqa: E402


def contact_sheet(source, scenes, out: Path, per_scene: int = 3, tile=(320, 180)):
    """One row per scene: per_scene LR frames (sRGB), spread over the scene, with the name."""
    from PIL import Image, ImageDraw
    w, h = tile
    sheet = Image.new("RGB", (w * per_scene, h * len(scenes)), "black")
    draw = ImageDraw.Draw(sheet)
    for r, s in enumerate(scenes):
        idx = sample_frames(source, s, max_frames=per_scene)
        for c, i in enumerate(idx):
            img = linear_to_srgb(source.load_frame(s, i, with_hr=False)["color"].clamp(0, 1))
            arr = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            sheet.paste(Image.fromarray(arr).resize(tile), (c * w, r * h))
        draw.text((6, r * h + 4), s, fill="yellow")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--scenes", nargs="*", default=None, help="default: every training scene on disk")
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-deep", action="store_true", help="skip the AlexNet features")
    ap.add_argument("--grid", action="store_true", help="also write outputs/b4/scene_grid.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = QrispSource(cfg["paths"]["qrisp_root"])
    scenes = args.scenes or [s for s in source.scenes() if not source.is_test_scene(s)]
    net = None if args.no_deep else get_lpips_net(args.device)

    desc = {}
    for s in scenes:
        desc[s] = scene_descriptor(source, s, net, args.max_frames)
        print(f"  {s:26s} frames {desc[s]['frames']:3d}  grad {desc[s]['grad']:.4f}  "
              f"bicubic {desc[s]['bicubic_psnr']:.2f} dB", flush=True)

    result = {"scenes": {s: {k: desc[s][k] for k in ("frames", "grad", "bicubic_psnr")} for s in scenes},
              "max_frames": args.max_frames}
    for kind in (["deep"] if net is not None else []) + ["color"]:
        names, m = distance_matrix(desc, kind)
        rows = distinctness(names, m)
        result[kind] = {"names": names, "matrix": m.round(5).tolist(), "distinctness": rows}
        print(f"\n{kind} distance: nearest neighbour (most distinct first)")
        print(f"{'scene':26s} {'nearest':26s} {'nn dist':>8s} {'mean dist':>10s}")
        for r in rows:
            print(f"{r['scene']:26s} {r['nearest']:26s} {r['nn_dist']:8.4f} {r['mean_dist']:10.4f}")

    out = Path(cfg["paths"]["run_dir"]) / "checks" / "scene_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"-> {out}")
    if args.grid:
        contact_sheet(source, scenes, Path("outputs") / "b4" / "scene_grid.png")


if __name__ == "__main__":
    main()
