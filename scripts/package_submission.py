"""A12: build the code submission zip.

    python scripts/package_submission.py [--out outputs/submission.zip] [--prefix self-adaptive-supersampling]

Takes the files tracked by git (so data/, runs/, outputs/, configs/local.yaml, CLAUDE.md and caches,
which are git-ignored, are never included) and drops what must not be submitted: checkpoints
(*.pt, *.pth, *.ckpt), arrays, images and videos. Exception (team decision, Dec 15): the small
checkpoints that are tracked in git on purpose go in, so that the README's evaluation commands run
for a grader who has QRISP: the A10 pretrained model (results/qrisp/a10/best.pt) and the seed-0
test checkpoints (results/qrisp/h3/checkpoints_s0/), about 4 MB. Everything else goes in: code,
configs, docs, tests and the small results/ files (JSON / CSV / Markdown / logs). The zip unpacks
into one folder, <prefix>/.

Check the zip with A11: unzip it, create the env from its README, run `pytest -q`.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

# Never submitted, even if tracked. Paths are repo-relative POSIX paths.
EXCLUDE_DIRS = ("data/", "runs/", "outputs/", "checkpoints/", "cache/", ".claude/")
EXCLUDE_NAMES = ("CLAUDE.md", "local.yaml")
EXCLUDE_SUFFIXES = (".pt", ".pth", ".ckpt", ".npy", ".npz", ".exr", ".zip",
                    ".mp4", ".gif", ".png", ".jpg", ".jpeg", ".pyc")
# Checkpoints that are submitted anyway (tracked in git on purpose, ~0.5 MB each).
INCLUDE_CHECKPOINTS = ("results/qrisp/a10/best.pt", "results/qrisp/h3/checkpoints_s0/")


def keep(path: str) -> bool:
    """True if the repo-relative POSIX path `path` belongs in the submission zip."""
    p = PurePosixPath(path)
    if any(path.startswith(d) for d in EXCLUDE_DIRS):
        return False
    if p.name in EXCLUDE_NAMES or "__pycache__" in p.parts:
        return False
    if p.suffix.lower() == ".pt" and any(path == c or (c.endswith("/") and path.startswith(c))
                                         for c in INCLUDE_CHECKPOINTS):
        return True
    return p.suffix.lower() not in EXCLUDE_SUFFIXES


def tracked_files(root: Path = ROOT) -> list[str]:
    """Files tracked by git in `root`, as repo-relative POSIX paths."""
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def build_zip(files: list[str], out: Path, root: Path = ROOT,
              prefix: str = "self-adaptive-supersampling") -> list[str]:
    """Write the kept files of `files` (read from `root`) to the zip `out` under `prefix`/.
    Returns the list of files written."""
    kept = sorted(f for f in files if keep(f) and (root / f).is_file())
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in kept:
            z.write(root / f, f"{prefix}/{f}")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "submission.zip"))
    ap.add_argument("--prefix", default="self-adaptive-supersampling")
    args = ap.parse_args()
    files = tracked_files()
    kept = build_zip(files, Path(args.out), prefix=args.prefix)
    dropped = sorted(set(files) - set(kept))
    size = Path(args.out).stat().st_size / 1e6
    print(f"{len(kept)} files -> {args.out} ({size:.1f} MB)")
    print(f"left out ({len(dropped)}): " + (", ".join(dropped) if dropped else "none"))
    if not any(f == "README.md" for f in kept):
        sys.exit("README.md missing from the zip")


if __name__ == "__main__":
    main()
