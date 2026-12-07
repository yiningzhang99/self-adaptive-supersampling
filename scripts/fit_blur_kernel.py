"""Fit the blur kernel K of the degradation-aware Stage 2 loss on scenes whose HR may be used.  [Ours]

    python scripts/fit_blur_kernel.py --config configs/qrisp.yaml \
        [--scenes CBApocalypse ...] [--size 3] [--out results/qrisp/calibration/blur_kernel.json]

Why: the renderer's LR samples are not unbiased point samples of the HR reference: they behave like
a slightly blurred reference (texture filtering of the LR render vs 8x MSAA of the HR render,
docs/stage2_dev_findings.md §8). Stage 2 therefore compares P_{k->t}(K * H_t) with I_k
(cfg['adapt']['target_blur'] = the JSON written here), which makes the sharp image the optimum.

What (per frame t of every segment, k = t+1, t+2 as in the Stage 2 loss):
    avg(p)  = mean of the future LR samples traced back into HR pixel p   (src/checks/dynamic_signal)
    avg(p) ~ sum_j K_j * HR(p + d_j)      one n x n K shared by the colour channels,
weighted least squares (weights = sample counts per pixel), i.e. a single linear conv layer
trained with L2 in closed form. Even frames t fit K, odd frames are held out: the script reports
the MSE of the targets against HR and against K * HR on the held-out frames, per scene and pooled.

Scenes: default cfg['splits']['source_train']. Test scenes are refused (hard rule 2). The dev
scene is allowed (its HR may be used for tuning) but only its first halves are read, so the
scored halves stay untouched.

Output JSON: {"kernel": pooled K, "size", "fit_on", "per_scene": {scene: K}, "heldout_mse": {...},
"n_frames", "note"}; src/adapt/adapt.load_blur_kernel reads "kernel". The per-scene kernels show
whether one K transfers across scenes (if they disagree a lot, a single K is not a renderer
property).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checks.dynamic_signal import accumulate_future, load_clip  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402

OFFSETS = (1, 2)


def hr_patches(hr: torch.Tensor, n: int) -> torch.Tensor:
    """n x n neighbourhoods of every HR pixel.

    Args: hr (3, H, W); n odd.
    Returns: (3, H*W, n*n), replicate padding (as blur_hr).
    """
    x = F.pad(hr[:, None], (n // 2,) * 4, mode="replicate")
    return F.unfold(x, n).transpose(1, 2)


def frame_ranges(source, scene: str, dev: bool):
    """(segment start, number of frames to load, local target frames t) per segment.

    t runs over [1, L - 1 - max(OFFSETS)] so every future frame k = t + o is inside the loaded
    frames; for the dev scene only the first half [s, s + L//2) is loaded.
    """
    for s, e in source.segments(scene):
        length = (e - s) // 2 if dev else e - s
        ts = list(range(1, length - max(OFFSETS)))
        if ts:
            yield s, length, ts


class NormalEquations:
    """Running sums of the weighted least squares fit (float64): A = sum w x x^T, b = sum w x y,
    yy = sum w y^2, count = 3 * sum w. They also give the exact weighted MSE of any kernel
    (mse), so held-out frames need no stored pixels."""

    def __init__(self, n: int, device):
        self.n = n
        self.A = torch.zeros(n * n, n * n, dtype=torch.float64, device=device)
        self.b = torch.zeros(n * n, dtype=torch.float64, device=device)
        self.yy, self.count = 0.0, 0.0

    def add(self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor):
        """X (3, M, n*n), y (3, M), w (M,) sample counts."""
        Xw = X * w[None, :, None]
        self.A += torch.einsum("cmi,cmj->ij", Xw, X)
        self.b += torch.einsum("cmi,cm->i", Xw, y)
        self.yy += float((y ** 2 * w[None]).sum())
        self.count += 3 * float(w.sum())

    def __iadd__(self, other):
        self.A += other.A
        self.b += other.b
        self.yy += other.yy
        self.count += other.count
        return self

    def solve(self) -> torch.Tensor:
        """Least squares K (n, n)."""
        return torch.linalg.solve(self.A, self.b).float().view(self.n, self.n)

    def mse(self, kernel: torch.Tensor | None) -> float:
        """Weighted MSE of the targets against K * HR; kernel None = identity (HR itself)."""
        if kernel is None:
            kernel = torch.zeros(self.n, self.n)
            kernel[self.n // 2, self.n // 2] = 1.0
        k = kernel.flatten().to(self.A)
        return (self.yy - 2 * float(k @ self.b) + float(k @ self.A @ k)) / max(self.count, 1.0)


def scan_scene(source, scene: str, cfg: dict, n: int, pixel_frac: float, dev: bool, device, gen):
    """One pass over a scene: normal equations from even t, held-out (target, HR) pairs from odd t.

    Returns: (fit NormalEquations, held-out NormalEquations, number of target frames used).
    """
    ac = cfg["adapt"]
    scale = source.conventions.scale
    eq, held, n_frames = NormalEquations(n, device), NormalEquations(n, device), 0
    with torch.no_grad():
        for s, length, ts in frame_ranges(source, scene, dev):
            clip = {k: v.to(device) if torch.is_tensor(v) else v for k, v in load_clip(source, scene, s, length).items()}
            for t in ts:
                avg, counts, _ = accumulate_future(clip, t, [t + o for o in OFFSETS], scale,
                                                   float(ac["rel_threshold"]), bool(ac["reject_edges"]))
                cnt = counts[0, 0].flatten()
                keep = (cnt > 0) & (torch.rand(cnt.numel(), device=device, generator=gen) < pixel_frac)
                hr = source.load_frame(scene, s + t)["hr"].to(device)
                X = hr_patches(hr, n)[:, keep].double()
                y = avg[0].flatten(1)[:, keep].double()
                w = cnt[keep].double()
                (eq if t % 2 == 0 else held).add(X, y, w)
                n_frames += 1
    return eq, held, n_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--scenes", nargs="+", default=None, help="default: cfg splits.source_train")
    ap.add_argument("--size", type=int, default=3, help="kernel size n (odd)")
    ap.add_argument("--pixel-frac", type=float, default=0.25, help="random fraction of covered pixels used")
    ap.add_argument("--out", default="results/qrisp/calibration/blur_kernel.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.size < 1 or args.size % 2 == 0:
        ap.error("--size must be odd")

    cfg = load_config(args.config)
    scenes = args.scenes or list(cfg["splits"]["source_train"])
    forbidden = set(scenes) & set(cfg["splits"]["test"])
    if forbidden:
        raise SystemExit(f"refusing test scenes {sorted(forbidden)}: their HR is for final scoring only (hard rule 2)")
    source = make_source(cfg)
    n, gen = args.size, torch.Generator(device=args.device).manual_seed(args.seed)

    total = NormalEquations(n, args.device)
    per_scene, held_all, mse, n_frames = {}, {}, {}, {}
    for scene in scenes:
        dev = scene in cfg["splits"]["adapt_dev"]
        eq, held, nf = scan_scene(source, scene, cfg, n, args.pixel_frac, dev, args.device, gen)
        total += eq
        per_scene[scene] = eq.solve()
        held_all[scene], n_frames[scene] = held, nf
        print(f"{scene}: {nf} frames{' (first halves, dev)' if dev else ''}, K sum "
              f"{float(per_scene[scene].sum()):.4f}, centre {float(per_scene[scene][n // 2, n // 2]):.4f}")
    K = total.solve()

    print(f"\npooled K {n}x{n} (sum {float(K.sum()):.4f}):")
    print("\n".join("  " + " ".join(f"{v:+.4f}" for v in row) for row in K.tolist()))
    print(f"\nheld-out MSE of the targets (odd frames) {'scene':>24s} {'vs HR':>10s} {'vs K*HR':>10s} "
          f"{'vs K_scene*HR':>14s} {'|K_scene-K|':>12s}")
    for scene in scenes:
        held = held_all[scene]
        mse[scene] = {"hr": held.mse(None), "pooled_k": held.mse(K), "own_k": held.mse(per_scene[scene])}
        dist = float((per_scene[scene] - K).abs().sum())
        print(f"{'':37s}{scene:>24s} {mse[scene]['hr']:10.6f} {mse[scene]['pooled_k']:10.6f} "
              f"{mse[scene]['own_k']:14.6f} {dist:12.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"kernel": K.tolist(), "size": n, "fit_on": scenes,
               "per_scene": {s: k.tolist() for s, k in per_scene.items()},
               "heldout_mse": mse, "n_frames": n_frames,
               "note": "K of the degradation-aware Stage 2 loss: future LR samples ~ K * HR "
                       "(scripts/fit_blur_kernel.py; even frames fit, odd frames held out)"},
              open(out, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {out}  (use: adapt.target_blur: {out.as_posix()})")


if __name__ == "__main__":
    main()
