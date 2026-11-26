"""Generate the synthetic mock dataset (canonical format) under data/mock/.

    python scripts/make_mock_data.py [--frames 64] [--supersample 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.mock import MockScene, default_scene_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="default: paths.mock_root from config")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--supersample", type=int, default=8, help="n x n box-filter samples per HR pixel")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_root = Path(args.out or cfg["paths"]["mock_root"])
    out_root.mkdir(parents=True, exist_ok=True)

    for params in default_scene_params():
        params = replace(params, num_frames=args.frames)
        t0 = time.time()
        scene = MockScene(params)
        frames = [scene.render_frame(t, args.supersample) for t in range(params.num_frames)]
        d = out_root / params.name
        d.mkdir(exist_ok=True)
        for k, dtype in (("color", np.float16), ("hr", np.float16), ("depth", np.float32), ("mv", np.float32)):
            np.save(d / f"{k}.npy", np.stack([f[k] for f in frames]).astype(dtype))
        meta = dict(
            scene=params.name,
            num_frames=params.num_frames,
            scale=params.scale,
            lr_size=[params.lr_h, params.lr_w],
            hr_size=[params.lr_h * params.scale, params.lr_w * params.scale],
            segments=[[0, params.num_frames]],
            stationary_segments=[list(params.stationary)],
            jitter=[f["jitter"].tolist() for f in frames],
            conventions="mock",
        )
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{params.name}: {params.num_frames} frames -> {d}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
