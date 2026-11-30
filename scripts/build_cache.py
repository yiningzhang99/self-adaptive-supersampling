"""Build the QRISP frame cache (src/data/cache.py) so training does not decode PNG/EXR files.

    python scripts/build_cache.py                       # every training scene on disk (no TestSet)
    python scripts/build_cache.py --scenes ScifiFacility SunTempleBush
    python scripts/build_cache.py --all                 # test scenes too

Writes to paths.cache_root (default data/cache/qrisp, git-ignored); ~20 MB per frame.
Then train on it with `dataset.name: qrisp_cache` (e.g. in configs/local.yaml).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.cache import build_cache  # noqa: E402
from src.data.sources import QrispSource, cache_root  # noqa: E402

MB_PER_FRAME = 20.5     # color f16 3.1 + hr f16 12.4 + depth f32 2.1 + mv f32 4.1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--all", action="store_true", help="also cache the test scenes")
    ap.add_argument("--overwrite", action="store_true", help="rebuild scenes that are already cached")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = QrispSource(cfg["paths"]["qrisp_root"])
    scenes = args.scenes or [s for s in source.scenes() if args.all or not source.is_test_scene(s)]
    out = cache_root(cfg)
    out.mkdir(parents=True, exist_ok=True)
    frames = sum(e - s for sc in scenes for s, e in source.segments(sc))
    need, free = frames * MB_PER_FRAME / 1024, shutil.disk_usage(out).free / 2**30
    print(f"caching {len(scenes)} scenes ({frames} frames, ~{need:.0f} GB) into {out}; {free:.0f} GB free")
    if need > free:
        raise SystemExit("not enough disk space")
    build_cache(source, scenes, out, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
