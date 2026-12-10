"""B12: build a results table from evaluation JSONs (src/eval/results_table.py).

Final test table (3 seeds for adapted and oracle, H3 JSONs):
    python scripts/results_table.py --bicubic results/qrisp/eval/b11_bicubic_test_second_half.json \
        --pretrained results/qrisp/eval/b11_pretrained_test_second_half.json \
        --adapted results/qrisp/h3/h3_adapt_test_s*.json --oracle results/qrisp/h3/h3_oracle_test_s*.json \
        --out results/qrisp/table_test

Direction 1 table (narrow model on ScifiFacility, A10 as the reference column):
    python scripts/results_table.py --bicubic results/qrisp/eval/b11_bicubic_adapt_dev_second_half.json \
        --pretrained <a_narrow pretrained>.json \
        --adapted <a_narrow adapted s0..s2>.json --oracle <a_narrow oracle s0..s2>.json \
        --reference results/qrisp/eval/b11_pretrained_adapt_dev_second_half.json --reference-label "A10 (9 scenes)" \
        --out results/qrisp/table_direction1

Every method is optional (missing -> "TBD") and takes one JSON or several (one per seed ->
mean ± std). All JSONs must score the same scenes and frames.
Prints the Markdown table and writes <out>.md, <out>.csv (long format) and <out>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.results_table import ALL_METHODS, build_table, format_markdown, load_result, write_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for m in ALL_METHODS:
        ap.add_argument(f"--{m}", nargs="+", default=None, help=f"evaluation JSON(s) of {m} (several = seeds)")
    ap.add_argument("--reference-label", default="Reference", help="column label of --reference")
    ap.add_argument("--out", default=None, help="output prefix (writes .md, .csv, .json)")
    args = ap.parse_args()

    results = {m: [load_result(p) for p in getattr(args, m)] for m in ALL_METHODS if getattr(args, m)}
    table = build_table(results)
    table["sources"] = {m: getattr(args, m) for m in ALL_METHODS if getattr(args, m)}
    md = format_markdown(table, {"reference": args.reference_label})
    print(md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
        write_csv(table, out.with_suffix(".csv"))
        out.with_suffix(".json").write_text(json.dumps(table, indent=1), encoding="utf-8")
        print(f"-> {out}.md / .csv / .json")


if __name__ == "__main__":
    main()
