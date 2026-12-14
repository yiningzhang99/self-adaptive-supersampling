"""B14: errors by region (no_history / changed / detail / smooth) and failure-case figures.

    python scripts/failure_cases.py --config configs/qrisp.yaml --split test -m bicubic \
        -m pretrained=results/qrisp/a10/best.pt -m "adapted=runs/adapt/h3_adapt_test_s0/{scene}/best_q.pt" \
        -m "oracle=runs/adapt/h3_oracle_test_s0/{scene}/last.pt" --subject adapted --out results/qrisp/regions_test

Scores the second halves only (src/eval/regions.py). Writes <out>.json and <out>.md, and the worst
crop of each region of --subject to outputs/b14/. NSS on a Mac CPU: ~1 s per frame and model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import REPO_ROOT, load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.regions import format_regions  # noqa: E402
from src.eval.runner import default_device  # noqa: E402
from src.viz.common import parse_method  # noqa: E402
from src.viz.failures import analyze_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", help="adapt_dev | test")
    ap.add_argument("--scenes", nargs="+", default=None, help="subset of the split")
    ap.add_argument("-m", "--method", action="append", required=True, dest="methods",
                    help="bicubic | LABEL=path.pt (may contain {scene})")
    ap.add_argument("--subject", required=True, help="label of the method whose worst crops are shown")
    ap.add_argument("--out", required=True, help="output prefix (.json, .md)")
    ap.add_argument("--fig-dir", default=str(REPO_ROOT / "outputs" / "b14"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    source, device = make_source(cfg), args.device or default_device()
    methods = [parse_method(s, cfg, device) for s in args.methods]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for scene in args.scenes or cfg["splits"][args.split]:
        results[scene], paths = analyze_scene(methods, source, scene, args.subject, args.fig_dir,
                                              float(cfg["splits"]["test_adapt_fraction"]), device)
        for p in paths:
            print("->", p)
        out.with_suffix(".json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        out.with_suffix(".md").write_text(format_regions(results), encoding="utf-8")
    print(format_regions(results))


if __name__ == "__main__":
    main()
