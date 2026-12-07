"""D1 (traced part, dev scene): where does the bias of the Stage 2 targets come from?

See docs/stage2_bias_diagnostics.md. Run from the repo root; needs the dev sweeps of
docs/stage2_dev_findings.md §7 (adapted / oracle checkpoints). No training.

For every scored-half frame t of ScifiFacility (every 2nd segment) and every HR pixel covered by
traced future samples, the signed bias (value - HR) of the HR luminance (linear) is accumulated by
  luminance bin  x  structure class  x  motion bin
for the traced targets of k = t+1 and k = t+2 separately, and for the pretrained, adapted and oracle
outputs on the same pixels.

Structure classes from the HR luminance L (5x5 window): flat = local std in the lowest 30 % of
the frame; textured pixels (std in the top 50 %) split into local max (L above its 5x5 mean) and
local min (below). Motion bin: |MV| of frame t+1 at the pixel, in LR pixels per frame
(still < 0.25 <= moving).

Reading (predictions):
  H-blur (misregistration): target bias follows the structure (local max -, local min +), larger
          for k = t+2 and for moving pixels, ~0 on still pixels.
  H-mip  (texture prefiltering in the LR render): structure-following too, but also on still pixels
          and equal for k = t+1 / t+2.
  H-tone (curve applied after averaging): sign follows the luminance (dark +, bright -) inside BOTH
          local max and local min classes.
  Model rows: compare adapted with oracle (binning by HR makes any estimator look shrunk).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.checks.dynamic_signal import accumulate_future, load_clip  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.runner import NSSMethod  # noqa: E402

S = "ScifiFacility"
T = "runs/tune/dev_sweep_lowlr/"
MODELS = {"pretrained": "results/qrisp/a10/best.pt",
          "adapted": T + "lr=3e-05_steps=1000/ScifiFacility/last.pt",
          "oracle": T + "lr=3e-05_steps=1000_oracle/ScifiFacility/last.pt"}
LUM_EDGES = [0, 0.002, 0.02, 0.1, 0.5, 1.01]
LUM_NAMES = ["<0.002", "0.002-0.02", "0.02-0.1", "0.1-0.5", ">=0.5"]
CLASSES = ["flat", "local_max", "local_min"]
MOTION = ["still", "moving"]
SOURCES = ["target_k1", "target_k2"] + list(MODELS)


def lum(x):                                   # (..., 3, H, W) -> (..., H, W)
    return 0.2126 * x[..., 0, :, :] + 0.7152 * x[..., 1, :, :] + 0.0722 * x[..., 2, :, :]


def structure(L):
    """L (H, W) -> class map (H, W) long: 0 flat, 1 local max, 2 local min, -1 other."""
    m = F.avg_pool2d(L[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    sd = (F.avg_pool2d((L ** 2)[None, None], 5, 1, 2, count_include_pad=False)[0, 0] - m ** 2).clamp(min=0).sqrt()
    q30, q50 = torch.quantile(sd.flatten()[::97], torch.tensor([0.3, 0.5], device=L.device))
    cls = torch.full_like(L, -1, dtype=torch.long)
    cls[sd <= q30] = 0
    tex = sd >= q50
    cls[tex & (L > m)] = 1
    cls[tex & (L <= m)] = 2
    return cls


def main():
    cfg = load_config("configs/qrisp.yaml")
    src = make_source(cfg)
    models = {k: NSSMethod(v, cfg, device="cpu").model.cuda().eval() for k, v in MODELS.items()}
    nl, nc, nm = len(LUM_NAMES), len(CLASSES), len(MOTION)
    sums = {s: torch.zeros(nl * nc * nm, dtype=torch.float64) for s in SOURCES}
    cnt = {s: torch.zeros(nl * nc * nm, dtype=torch.float64) for s in SOURCES}
    edges = torch.tensor(LUM_EDGES, device="cuda")
    for s, e in src.segments(S)[::2]:
        L_ = e - s
        clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in load_clip(src, S, s, L_).items()}
        with torch.no_grad():
            outs = {k: m(clip)[0][0].float() for k, m in models.items()}
            for t in range(L_ // 2, L_ - 2):
                hr = src.load_frame(S, s + t)["hr"].cuda()
                Lh = lum(hr)
                cls = structure(Lh)
                mv = clip["mv"][0, t + 1]                                   # (2, h, w), LR px
                mot = (mv.norm(dim=0) >= 0.25).long()
                mot = mot.repeat_interleave(2, 0).repeat_interleave(2, 1)
                lb = (torch.bucketize(Lh, edges, right=True) - 1).clamp(0, nl - 1)
                vals = {}
                cover = None
                for name, k in (("target_k1", t + 1), ("target_k2", t + 2)):
                    avg, counts, _ = accumulate_future(clip, t, [k], 2, float(cfg["adapt"]["rel_threshold"]),
                                                       bool(cfg["adapt"]["reject_edges"]))
                    vals[name] = (lum(avg[0]), counts[0, 0] > 0)
                    cover = vals[name][1] if cover is None else cover | vals[name][1]
                for name, o in outs.items():
                    vals[name] = (lum(o[t]), cover)
                for name, (v, m) in vals.items():
                    ok = m & (cls >= 0)
                    idx = (lb * nc + cls.clamp(min=0)) * nm + mot
                    sums[name] += torch.bincount(idx[ok], weights=(v - Lh)[ok].double(), minlength=nl * nc * nm).cpu()
                    cnt[name] += torch.bincount(idx[ok], minlength=nl * nc * nm).double().cpu()
    out = Path("runs/diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for li, ln in enumerate(LUM_NAMES):
        for ci, cn in enumerate(CLASSES):
            for mi, mn in enumerate(MOTION):
                i = (li * nc + ci) * nm + mi
                row = {"lum": ln, "class": cn, "motion": mn, "n_pixels": int(cnt["target_k1"][i])}
                for sname in SOURCES:
                    row[sname] = float(sums[sname][i] / cnt[sname][i]) if cnt[sname][i] else float("nan")
                rows.append(row)
    with open(out / "bias_by_structure.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'lum':11s}{'class':10s}{'motion':7s}{'n':>9s} " + "".join(f"{s:>12s}" for s in SOURCES))
    for r in rows:
        print(f"{r['lum']:11s}{r['class']:10s}{r['motion']:7s}{r['n_pixels']:9d} "
              + "".join(f"{r[s]:+12.5f}" for s in SOURCES))
    # collapsed over motion, to read structure vs luminance at a glance
    print("\ncollapsed over motion (target = mean of k1, k2 weighted by pixels):")
    for li, ln in enumerate(LUM_NAMES):
        for ci, cn in enumerate(CLASSES):
            ii = [(li * nc + ci) * nm + mi for mi in range(nm)]
            def mean(sname):
                c = sum(cnt[sname][i] for i in ii)
                return float(sum(sums[sname][i] for i in ii) / c) if c else float("nan")
            n = int(sum(cnt["target_k1"][i] for i in ii))
            print(f"{ln:11s}{cn:10s}{n:9d} " + "".join(f"{mean(s):+12.5f}" for s in SOURCES))


if __name__ == "__main__":
    main()
