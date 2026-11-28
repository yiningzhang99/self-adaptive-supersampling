"""Quick visual comparison: LR input | bicubic | NSS output | HR reference.

    python scripts/compare_frames.py [--run runs/mock_5k] [--scene mock_scene_3] [--frames 8 40]

Writes to outputs/compare/ (git-ignored):
  compare_<scene>_t<t>.png  full frames, zoomed crops, error maps, alpha and history-valid masks
  psnr_<scene>.png          per-frame PSNR of bicubic vs NSS
  video_<scene>.gif         bicubic | NSS | HR side by side
Temporary helper until B6 (src/viz/) exists; runs on mock data (MockSource).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.dynamic_signal import load_clip  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import MockSource  # noqa: E402
from src.eval.baselines import bicubic_upsample  # noqa: E402
from src.eval.metrics import psnr  # noqa: E402
from src.models.nss import NSSModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/mock_5k", help="run dir with config.yaml and best.pt")
    ap.add_argument("--scene", default="mock_scene_3")
    ap.add_argument("--frames", nargs="+", type=int, default=[8, 40])
    ap.add_argument("--box", nargs=3, type=int, default=[60, 90, 64], help="zoom box y0 x0 size (HR px)")
    ap.add_argument("--out", default="outputs/compare")
    args = ap.parse_args()

    cfg = load_config()
    run = Path(args.run)
    model = NSSModel.from_config(yaml.safe_load((run / "config.yaml").read_text()))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu")["model"])
    model.eval()
    src = MockSource(cfg["paths"]["mock_root"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    s0, s1 = src.segments(args.scene)[0]
    T = s1 - s0
    clip = load_clip(src, args.scene, s0, T)
    hr = torch.stack([src.load_frame(args.scene, s0 + i)["hr"] for i in range(T)]).unsqueeze(0)
    with torch.no_grad():
        out, _, aux = model(clip, return_aux=True)
    out = out.clamp(0, 1)
    bic = bicubic_upsample(clip["color"])
    lr_near = clip["color"].repeat_interleave(2, -1).repeat_interleave(2, -2)
    per_frame = np.array([(float(psnr(bic[0, i], hr[0, i])), float(psnr(out[0, i], hr[0, i]))) for i in range(T)])
    print("mean PSNR (frames 1..): bicubic %.2f  NSS %.2f" % tuple(per_frame[1:].mean(0)))

    img = lambda x: x.permute(1, 2, 0).numpy()                          # noqa: E731
    still = [range(a, b) for a, b in src.stationary_segments(args.scene)]
    y0, x0, s = args.box
    for t in args.frames:
        panels = [("LR input (nearest x2)", lr_near), ("bicubic %.1f dB" % per_frame[t, 0], bic),
                  ("NSS %.1f dB" % per_frame[t, 1], out), ("HR reference", hr)]
        fig, ax = plt.subplots(3, 4, figsize=(16, 11))
        for c, (name, x) in enumerate(panels):
            ax[0, c].imshow(img(x[0, t]))
            ax[0, c].set_title(name)
            ax[0, c].add_patch(plt.Rectangle((x0, y0), s, s, fill=False, ec="r"))
            ax[1, c].imshow(img(x[0, t])[y0:y0 + s, x0:x0 + s], interpolation="nearest")
            ax[1, c].set_title("zoom")
        err = lambda x: np.abs(img(x[0, t]) - img(hr[0, t])).mean(-1)  # noqa: E731
        ax[2, 0].imshow(err(bic), vmin=0, vmax=0.2, cmap="magma")
        ax[2, 0].set_title("|bicubic - HR|")
        ax[2, 1].imshow(err(out), vmin=0, vmax=0.2, cmap="magma")
        ax[2, 1].set_title("|NSS - HR|")
        ax[2, 2].imshow(aux[t]["alpha"][0, 0], vmin=0, vmax=1, cmap="gray")
        ax[2, 2].set_title("alpha (1 = trust current frame)")
        ax[2, 3].imshow(aux[t]["valid"][0, 0], vmin=0, vmax=1, cmap="gray")
        ax[2, 3].set_title("history valid (depth test)")
        for a in ax.flat:
            a.axis("off")
        kind = "static camera" if any(s0 + t in r for r in still) else "moving"
        fig.suptitle(f"{args.scene}, frame {t} ({kind})")
        fig.tight_layout()
        fig.savefig(out_dir / f"compare_{args.scene}_t{t}.png", dpi=80)
        plt.close(fig)

    plt.figure(figsize=(10, 3.5))
    plt.plot(per_frame[:, 0], label="bicubic")
    plt.plot(per_frame[:, 1], label="NSS")
    for r in still:
        plt.axvspan(r.start - s0, r.stop - s0, color="gray", alpha=0.15)
    plt.xlabel("frame (gray = static camera)")
    plt.ylabel("PSNR (dB)")
    plt.legend()
    plt.title(f"{args.scene}: per-frame PSNR")
    plt.tight_layout()
    plt.savefig(out_dir / f"psnr_{args.scene}.png", dpi=80)

    frames = [(np.concatenate([img(bic[0, i]), img(out[0, i]), img(hr[0, i])], 1) * 255).astype(np.uint8)
              for i in range(T)]
    imageio.mimsave(out_dir / f"video_{args.scene}.gif", frames, duration=125, loop=0)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
