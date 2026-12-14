"""Where does adaptation help? Gain over the pretrained model per segment, adapted vs oracle (seed means).

    python scripts/plot_segment_gains.py \
        --group "A10 on ScifiFacility" results/qrisp/h2_dev/a10_pretrained.json "results/qrisp/h2_dev/a10_adapted_s?.json" "results/qrisp/h2_dev/a10_oracle_s?.json" \
        --group "a_narrow on ScifiFacility" results/qrisp/c9/a_narrow_pretrained.json "results/qrisp/c9/a_narrow_adapted_s?.json" "results/qrisp/c9/a_narrow_oracle_s?.json" \
        --out outputs/b10/dev_segment_gains.png

Needs only evaluation JSONs (no checkpoints, no data). Quote the globs. Also prints, per metric,
how many segments improve.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.viz.plots import plot_segment_gains, segment_gains  # noqa: E402


def files(pattern: str) -> list[str]:
    out = sorted(glob.glob(pattern))
    if not out:
        raise FileNotFoundError(pattern)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs=4, action="append", required=True,
                    metavar=("TITLE", "PRETRAINED", "ADAPTED", "ORACLE"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    groups = {t: {"pretrained": files(p)[0], "adapted": files(a), "oracle": files(o)} for t, p, a, o in args.group}
    for t, g in groups.items():
        for metric in ("psnr", "ssim", "lpips"):
            for who in ("adapted", "oracle"):
                v = list(segment_gains(g["pretrained"], g[who], metric).values())
                print(f"{t}: {who} {metric}: better in {sum(x > 0 for x in v)}/{len(v)} segments, "
                      f"gain {min(v):+.4f} .. {max(v):+.4f}")
    print("->", plot_segment_gains(groups, args.out))


if __name__ == "__main__":
    main()
