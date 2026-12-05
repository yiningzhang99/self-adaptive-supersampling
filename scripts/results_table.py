"""B12: build the final results table from evaluation JSONs (src/eval/results_table.py).

    python scripts/results_table.py --bicubic runs/eval/bicubic_test_second_half.json \
        --pretrained runs/eval/<pretrained>.json --adapted runs/eval/<adapted>.json \
        --oracle runs/eval/<oracle>.json --out results/qrisp/table_test

Every method is optional (missing -> "TBD"). All JSONs must score the same scenes and frames.
Prints the Markdown table and writes <out>.md, <out>.csv (long format) and <out>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.results_table import METHODS, build_table, format_markdown, load_result, write_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for m in METHODS:
        ap.add_argument(f"--{m}", default=None, help=f"evaluation JSON of {m}")
    ap.add_argument("--out", default=None, help="output prefix (writes .md, .csv, .json)")
    args = ap.parse_args()

    results = {m: load_result(getattr(args, m)) for m in METHODS if getattr(args, m)}
    table = build_table(results)
    md = format_markdown(table)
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
