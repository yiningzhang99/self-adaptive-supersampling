"""Why does the history depth test reject so many pixels? (B14 diagnostic, Dec 14)

    python scripts/diagnostics/depth_test_rejection.py --config configs/qrisp.yaml --out results/qrisp/depth_test_rejection

geometry.history_validity compares the depth of a surface now with its depth in the previous frame
(relative tolerance 5 %) and calls a larger difference a disocclusion. When the camera moves forward
or backward, the view depth of every static surface changes by the same amount dz per frame, so
near surfaces fail the test although their history is fine.

Per segment (scored frames only, every --step-th): dz = median over in-frame pixels of
(current depth - warped previous depth); "recoverable" = rejected pixels that pass the same 5 % test
after adding dz to the warped previous depth (pure forward motion; rotation makes it approximate).
Check with the reference: RMS of hr_t - W(hr_{t-1}) (sRGB) on accepted, recoverable and other
rejected pixels. A true disocclusion has a large residual; recoverable pixels should look like
accepted ones. Diagnostic only: nothing in the model, Stage 2 or the evaluation uses it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.metrics import to_metric_space  # noqa: E402
from src.eval.runner import scored_range  # noqa: E402
from src.geometry import backward_warp, upsample_mv  # noqa: E402
from src.geometry.occlusion import depth_consistent  # noqa: E402


def rejection_masks(depth_cur, depth_prev, mv_hr, scale: int, thr: float = 0.05) -> tuple[dict, float]:
    """({accepted, outside, recoverable, rejected: (1,1,H,W) bool}, dz). Depths (1,1,h,w), mv_hr (1,2,H,W).
    The four masks partition the frame; accepted = geometry.history_validity."""
    up = lambda d: F.interpolate(d.float(), scale_factor=scale, mode="nearest")  # noqa: E731
    cur = up(depth_cur)
    prev, inside = backward_warp(up(depth_prev), mv_hr, mode="nearest")
    inside = inside > 0.5
    ok = depth_consistent(cur, prev, thr) > 0.5
    dz = float((cur - prev)[inside].median()) if inside.any() else 0.0
    ok_dz = depth_consistent(cur, prev + dz, thr) > 0.5
    return {"accepted": inside & ok, "outside": ~inside, "recoverable": inside & ~ok & ok_dz,
            "rejected": inside & ~ok & ~ok_dz}, dz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", nargs="+", default=["test", "adapt_dev"])
    ap.add_argument("--step", type=int, default=10, help="use every n-th scored frame")
    ap.add_argument("--out", required=True, help="output prefix (.json, .md)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    src = make_source(cfg)
    keys = ("accepted", "outside", "recoverable", "rejected")
    rows = []
    for split in args.splits:
        for scene in cfg["splits"][split]:
            for g, (s, e) in enumerate(src.segments(scene)):
                first, _ = scored_range(s, e, "second_half", float(cfg["splits"]["test_adapt_fraction"]))
                n, se, rel = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0.0), []
                frames = list(range(first + 1, e, args.step if e - first > 50 else max(args.step // 2, 1)))
                for t in frames:
                    a, b = src.load_frame(scene, t - 1), src.load_frame(scene, t)
                    scale = b["hr"].shape[-1] // b["color"].shape[-1]
                    mv = upsample_mv(b["mv"][None], scale)
                    m, dz = rejection_masks(b["depth"][None], a["depth"][None], mv, scale)
                    r = (to_metric_space(b["hr"][None]) - backward_warp(to_metric_space(a["hr"][None]), mv)[0])
                    r = r.pow(2).mean(1, keepdim=True)
                    for k in keys:
                        n[k] += int(m[k].sum())
                        se[k] += float(r[m[k]].double().sum())
                    rel.append(dz / float(b["depth"].median()))
                tot = sum(n.values())
                rows.append({"scene": scene, "segment": g, "frames": len(frames),
                             "dz_over_median_depth": sum(rel) / len(rel),
                             **{f"share_{k}": n[k] / tot for k in keys},
                             **{f"rms_{k}": math.sqrt(se[k] / n[k]) if n[k] else None for k in keys}})
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
    md = ["| Scene | seg | dz / median depth | accepted | outside | rejected, recoverable with dz | rejected, other | "
          "RMS residual of the reference: accepted / recoverable / other |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['scene']} | {r['segment']} | {100 * r['dz_over_median_depth']:+.1f}% | "
                  + " | ".join(f"{100 * r['share_' + k]:.1f}%" for k in keys)
                  + f" | {f(r['rms_accepted'])} / {f(r['rms_recoverable'])} / {f(r['rms_rejected'])} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
