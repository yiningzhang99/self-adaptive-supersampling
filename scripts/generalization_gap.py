"""Generalization gap table (B9): pretrained NSS vs bicubic on source val and on dev.

    python scripts/evaluate.py --config configs/qrisp.yaml --method bicubic --split source_val --frames full --name b9_bicubic_source_val_full
    python scripts/evaluate.py --config configs/qrisp.yaml --method nss --checkpoint results/qrisp/a10/best.pt --split source_val --frames full --name b9_pretrained_source_val_full
    (same with --split adapt_dev, names b9_*_adapt_dev_full)
    python scripts/generalization_gap.py --eval-dir runs/eval --out results/qrisp/b9_generalization_gap

Writes <out>.md and <out>.json (src/eval/gap.gap_summary).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.gap import gap_summary  # noqa: E402
from src.eval.results_table import load_result  # noqa: E402

SPLITS = {"source_val": "source_val", "dev": "adapt_dev"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="runs/eval")
    ap.add_argument("--prefix", default="b9", help="JSON names: <prefix>_<bicubic|pretrained>_<split>_full.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = Path(args.eval_dir)
    res = {w: {"bicubic": load_result(d / f"{args.prefix}_bicubic_{s}_full.json"),
               "nss": load_result(d / f"{args.prefix}_pretrained_{s}_full.json")} for w, s in SPLITS.items()}
    s = gap_summary(res)
    n = {w: sum(v["n_frames"] for v in r["nss"]["scenes"].values()) for w, r in res.items()}
    lines = ["| Split | frames | PSNR bicubic | PSNR NSS | gain (dB) | SSIM bicubic → NSS | LPIPS bicubic → NSS |",
             "|---|---|---|---|---|---|---|"]
    for w in SPLITS:
        p, ss, lp = (s[w][m] for m in ("psnr", "ssim", "lpips"))
        lines.append(f"| {w} | {n[w]} | {p['bicubic']:.2f} | {p['nss']:.2f} | {p['gain']:+.2f} | "
                     f"{ss['bicubic']:.3f} → {ss['nss']:.3f} | {lp['bicubic']:.3f} → {lp['nss']:.3f} |")
    lines.append(f"\nPSNR gain on source val minus gain on dev: {s['gain_drop_psnr']:+.2f} dB "
                 "(means over scenes, sRGB, every frame of 30-frame clips).")
    sv = res["source_val"]
    lines += ["", "Per source scene (val clips), PSNR:", "", "| Scene | frames | bicubic | NSS | gain |", "|---|---|---|---|---|"]
    for sc, v in sv["nss"]["scenes"].items():
        b = sv["bicubic"]["scenes"][sc]["psnr"]
        lines.append(f"| {sc} | {v['n_frames']} | {b:.2f} | {v['psnr']:.2f} | {v['psnr'] - b:+.2f} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"summary": s, "n_frames": n}, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
