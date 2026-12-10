"""Tests for the generalization-gap helpers (src/eval/gap.py, B9)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import Window, make_windows, split_windows  # noqa: E402
from src.data.sources import MockSource  # noqa: E402
from src.eval.gap import WindowSource, gap_summary, source_val_windows  # noqa: E402
from src.eval.runner import BicubicMethod, evaluate  # noqa: E402


def test_source_val_windows_match_stage1(tiny_root):
    src = MockSource(tiny_root)
    cfg = {"splits": {"source_train": ["tiny"], "source_val_fraction": 0.5},
           "dataset": {"window_len": 4}, "train": {"seed": 3}}
    w = make_windows(src, ["tiny"], 4)
    assert source_val_windows(cfg, src) == split_windows(w, 0.5, 3)[1]


def test_window_source_scores_only_the_windows(tiny_root):
    src = MockSource(tiny_root)
    ws = WindowSource(src, [Window("tiny", 4, 8), Window("tiny", 0, 2)])
    assert ws.scenes() == ["tiny"] and ws.segments("tiny") == [(0, 2), (4, 8)]
    r = evaluate(BicubicMethod(), ws, ["tiny"], frames="full", metrics=("psnr",), device="cpu", verbose=False)
    assert [row["frame"] for row in r["per_frame"]] == [0, 1, 4, 5, 6, 7]
    assert ws.conventions is src.conventions                         # delegated


def test_gap_summary():
    def r(p, l):
        return {"mean": {"psnr": p, "ssim": 0.9, "lpips": l}}
    s = gap_summary({"source_val": {"bicubic": r(25, 0.2), "nss": r(28, 0.1)},
                     "dev": {"bicubic": r(23, 0.3), "nss": r(24, 0.25)}})
    assert s["source_val"]["psnr"]["gain"] == 3 and s["dev"]["lpips"]["gain"] == pytest.approx(-0.05)
    assert s["gain_drop_psnr"] == 2


def test_gap_script_end_to_end(tmp_path):
    import json
    import subprocess

    def r(p):
        return {"scenes": {"S": {"n_frames": 30, "psnr": p, "ssim": 0.8, "lpips": 0.2}},
                "mean": {"psnr": p, "ssim": 0.8, "lpips": 0.2}}
    for name, p in {"bicubic_source_val": 25, "pretrained_source_val": 28,
                    "bicubic_adapt_dev": 23, "pretrained_adapt_dev": 25}.items():
        (tmp_path / f"b9_{name}_full.json").write_text(json.dumps(r(p)))
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts" / "generalization_gap.py"), "--eval-dir", str(tmp_path),
                    "--out", str(tmp_path / "gap")], check=True, capture_output=True)
    assert json.loads((tmp_path / "gap.json").read_text(encoding="utf-8"))["summary"]["gain_drop_psnr"] == 1
    assert "+3.00" in (tmp_path / "gap.md").read_text(encoding="utf-8")
