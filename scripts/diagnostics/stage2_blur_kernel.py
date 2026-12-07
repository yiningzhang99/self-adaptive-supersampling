"""K check (dev scene, no training): is the target bias explained by a fixed blur K of the reference?

See docs/stage2_dev_findings.md §8.2. Run from the repo root.

1. Fit: on the adaptation halves (first halves) of ScifiFacility, the traced future samples
   (k = t+1, t+2, as in the Stage 2 loss) averaged per HR pixel are regressed on the HR reference
   around that pixel: avg(p) ~ sum_j K_j HR(p + d_j), one K (3x3 or 5x5) shared by all channels,
   weighted least squares with the sample counts as weights.
2. Test: on the scored halves (other frames), the D1 bias table (luminance x structure) of
   target - HR next to target - K*HR, plus the MSE of the targets against HR and against K*HR.

If K is right, the structure-following bias (local max -, local min +) disappears with K*HR and
the MSE drops: the blur can then be put into the Stage 2 forward model, P(K * H_t) vs I_k.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.checks.dynamic_signal import accumulate_future, load_clip  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage2_bias_by_structure import LUM_EDGES, LUM_NAMES, lum, structure  # noqa: E402

S = "ScifiFacility"
SIZES = (3, 5)


def frames(src, half):
    """(segment start, segment length, local t) over every segment; first or second half."""
    for s, e in src.segments(S):
        L = e - s
        ts = range(1, L // 2 - 2) if half == "first" else range(L // 2, L - 2)
        yield s, L, list(ts)


def targets(clip, t, cfg):
    avg, counts, _ = accumulate_future(clip, t, [t + 1, t + 2], 2, float(cfg["adapt"]["rel_threshold"]),
                                       bool(cfg["adapt"]["reject_edges"]))
    return avg[0], counts[0, 0]


def patches(hr, n):
    """hr (3, H, W) -> (3, H*W, n*n) neighbourhoods (replicate padding)."""
    x = F.pad(hr[:, None], (n // 2,) * 4, mode="replicate")
    return F.unfold(x, n).transpose(1, 2)


def main():
    cfg = load_config("configs/qrisp.yaml")
    src = make_source(cfg)
    # ---- 1. fit on first halves (every 2nd t to save time)
    A = {n: torch.zeros(n * n, n * n, dtype=torch.float64, device="cuda") for n in SIZES}
    b = {n: torch.zeros(n * n, dtype=torch.float64, device="cuda") for n in SIZES}
    with torch.no_grad():
        for s, L, ts in frames(src, "first"):
            clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in load_clip(src, S, s, L // 2).items()}
            for t in ts[::2]:
                avg, cnt = targets(clip, t, cfg)
                hr = src.load_frame(S, s + t)["hr"].cuda()
                m = (cnt.flatten() > 0) & (torch.rand(cnt.numel(), device="cuda") < 0.25)   # 1/4 of pixels (memory)
                w = cnt.flatten()[m].double()
                for n in SIZES:
                    X = patches(hr, n)[:, m].double()                    # (3, M, n*n)
                    y = avg.flatten(1)[:, m].double()                    # (3, M)
                    Xw = X * w[None, :, None]
                    A[n] += torch.einsum("cmi,cmj->ij", Xw, X)
                    b[n] += torch.einsum("cmi,cm->i", Xw, y)
    K = {n: torch.linalg.solve(A[n], b[n]).float().view(n, n) for n in SIZES}
    for n in SIZES:
        print(f"K {n}x{n}: sum {float(K[n].sum()):.4f}, centre {float(K[n][n // 2, n // 2]):.4f}")
        print("\n".join("  " + " ".join(f"{v:+.4f}" for v in row) for row in K[n].tolist()))
    out = Path("runs/diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    json.dump({f"{n}x{n}": K[n].tolist() for n in SIZES}, open(out / "blur_kernel_dev.json", "w"), indent=1)

    # ---- 2. test on scored halves (every 2nd segment)
    refs = ["HR"] + [f"K{n}*HR" for n in SIZES]
    nl, nc = len(LUM_NAMES), 3
    sums = {r: torch.zeros(nl * nc, dtype=torch.float64) for r in refs}
    cnts = torch.zeros(nl * nc, dtype=torch.float64)
    sq = {r: 0.0 for r in refs}
    nsq = 0.0
    edges = torch.tensor(LUM_EDGES, device="cuda")
    with torch.no_grad():
        for i, (s, L, ts) in enumerate(frames(src, "second")):
            if i % 2:
                continue
            clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in load_clip(src, S, s, L).items()}
            for t in ts:
                avg, cnt = targets(clip, t, cfg)
                hr = src.load_frame(S, s + t)["hr"].cuda()
                ref = {"HR": hr}
                for n in SIZES:
                    ref[f"K{n}*HR"] = F.conv2d(F.pad(hr[:, None], (n // 2,) * 4, mode="replicate"),
                                               K[n][None, None])[:, 0]
                cls = structure(lum(hr))
                lb = (torch.bucketize(lum(hr), edges, right=True) - 1).clamp(0, nl - 1)
                m = (cnt > 0) & (cls >= 0)
                idx = (lb * nc + cls.clamp(min=0))[m]
                cnts += torch.bincount(idx, minlength=nl * nc).double().cpu()
                cov = cnt > 0
                for r, v in ref.items():
                    sums[r] += torch.bincount(idx, weights=(lum(avg) - lum(v))[m].double(), minlength=nl * nc).cpu()
                    sq[r] += float(((avg - v) ** 2)[:, cov].sum())
                nsq += float(cov.sum()) * 3
    print("\nheld-out (scored halves): MSE of the traced targets against each reference")
    for r in refs:
        print(f"  {r:8s} {sq[r] / nsq:.6f}")
    print("\nsigned bias (target - reference), linear luminance:")
    print(f"{'lum':11s}{'class':10s}{'n':>9s}" + "".join(f"{r:>12s}" for r in refs))
    for li, ln in enumerate(LUM_NAMES):
        for ci, cn in enumerate(["flat", "local_max", "local_min"]):
            j = li * nc + ci
            if cnts[j] == 0:
                continue
            print(f"{ln:11s}{cn:10s}{int(cnts[j]):9d}" + "".join(f"{float(sums[r][j] / cnts[j]):+12.5f}" for r in refs))


if __name__ == "__main__":
    main()
