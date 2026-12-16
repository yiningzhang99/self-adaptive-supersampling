"""A12: the submission zip keeps code, configs, docs and small results; no data, and no checkpoints
except the ones tracked in git on purpose (A10 best.pt, H3 seed-0 test checkpoints)."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("package_submission", ROOT / "scripts" / "package_submission.py")
pkg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pkg)


def test_keep_rules():
    for path in ("README.md", "src/models/nss.py", "configs/qrisp.yaml", "results/qrisp/a10/log.jsonl",
                 "results/qrisp/eval/x.json", "results/mock/checks/a.csv", "docs/tasks.md",
                 "scripts/extract_qrisp.sh", "environment.yml", ".gitignore", "results/qrisp/a10/best.pt",
                 "results/qrisp/h3/checkpoints_s0/h3_adapt_test_s0/SeaPort/best_q.pt"):
        assert pkg.keep(path), path
    for path in ("results/qrisp/a10/last.pt", "results/qrisp/h3/other/x.pt", "runs/a10_final/last.pt", "data/qrisp/x/1.exr",
                 "outputs/viz/a.mp4", "CLAUDE.md", "configs/local.yaml", "src/__pycache__/a.cpython-310.pyc",
                 "results/x/figure.png", "checkpoints/a.ckpt", "data/mock/s/color.npy"):
        assert not pkg.keep(path), path


def test_build_zip(tmp_path):
    root = tmp_path / "repo"
    files = ["README.md", "src/a.py", "results/qrisp/a10/best.pt", "results/qrisp/a10/config.yaml",
             "runs/x/last.pt", "gone.py"]
    for f in files[:-1]:                      # gone.py is listed but missing on disk: skipped
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("x", encoding="utf-8")
    out = tmp_path / "sub.zip"
    kept = pkg.build_zip(files, out, root=root, prefix="proj")
    assert kept == ["README.md", "results/qrisp/a10/best.pt", "results/qrisp/a10/config.yaml", "src/a.py"]
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["proj/README.md", "proj/results/qrisp/a10/best.pt",
                                        "proj/results/qrisp/a10/config.yaml", "proj/src/a.py"]


@pytest.mark.skipif(not (ROOT / ".git").exists(),
                    reason="needs a git checkout (the unzipped submission has no .git)")
def test_repo_zip_checkpoints_are_the_agreed_ones():
    files = pkg.tracked_files()
    packed = [f for f in files if f.endswith(".pt") and pkg.keep(f)]
    assert "results/qrisp/a10/best.pt" in packed
    assert all(f == "results/qrisp/a10/best.pt" or f.startswith("results/qrisp/h3/checkpoints_s0/") for f in packed)
    assert pkg.keep("README.md") and "README.md" in files
