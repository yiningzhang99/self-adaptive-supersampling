"""Tests for the final results table (src/eval/results_table.py)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.results_table import (MEAN, build_table, check_compatible, format_markdown,  # noqa: E402
                                    table_metrics, write_csv)


def fake_result(psnr: dict, frames="second_half", n=10, extra=None, paper=None):
    """Minimal runner result: per-scene psnr given, ssim / lpips derived."""
    scenes = {s: {"n_frames": n, "psnr": p, "ssim": p / 40, "lpips": 1 / p, **(extra or {})}
              for s, p in psnr.items()}
    metrics = ["psnr", "ssim", "lpips"] + list(extra or {})
    mean = {m: sum(v[m] for v in scenes.values()) / len(scenes) for m in metrics}
    r = {"method": "x", "frames": frames, "metric_space": "srgb", "metrics": metrics,
         "scenes": scenes, "mean": mean, "mean_frames": mean}
    if paper is not None:
        r["paper"] = {"psnr_linear": paper}
    return r


@pytest.fixture
def four():
    return {
        "bicubic": fake_result({"A": 25.0, "B": 22.0}, paper=28.0),
        "pretrained": fake_result({"A": 28.0, "B": 24.0}, paper=31.0),
        "adapted": fake_result({"A": 29.0, "B": 24.02}),
        "oracle": fake_result({"A": 30.0, "B": 24.05}),
    }


def test_gap_closed_per_scene_and_mean(four):
    t = build_table(four)
    rows = {r["scene"]: r for r in t["rows"]}
    assert list(rows) == ["A", "B", MEAN]
    assert rows["A"]["gap_closed"] == pytest.approx(0.5)
    assert rows["A"]["adapted_gain"] == pytest.approx(1.0) and rows["A"]["oracle_gain"] == pytest.approx(2.0)
    assert rows["B"]["gap_closed"] is None                       # oracle gain 0.05 dB < 0.1
    assert rows["B"]["adapted_gain"] == pytest.approx(0.02)       # raw dB still reported
    # mean row: Gap Closed of the scene-mean PSNRs (26 -> 26.51, oracle 27.025)
    assert rows[MEAN]["gap_closed"] == pytest.approx(0.51 / 1.025)
    assert rows[MEAN]["n_frames"] == 20
    assert t["paper"] == {"bicubic": 28.0, "pretrained": 31.0, "adapted": None, "oracle": None}


def test_missing_methods_are_tbd(four):
    t = build_table({"bicubic": four["bicubic"], "pretrained": four["pretrained"]})
    row = t["rows"][0]
    assert row["values"]["adapted"]["psnr"] is None and row["gap_closed"] is None
    md = format_markdown(t)
    assert "TBD" in md and "25.00" in md and "Gap Closed" in md


def test_markdown_marks_undefined_gap(four):
    md = format_markdown(build_table(four))
    assert "50% (+1.00 / +2.00 dB)" in md
    assert "n/a, oracle gain < 0.1 dB (+0.02 / +0.05 dB)" in md
    assert "**LPIPS ↓**" in md and "**PSNR ↑**" in md


def test_incompatible_results_raise(four):
    with pytest.raises(ValueError, match="frames"):
        check_compatible({"bicubic": four["bicubic"], "oracle": fake_result({"A": 1, "B": 2}, frames="full")})
    with pytest.raises(ValueError, match="scenes"):
        check_compatible({"bicubic": four["bicubic"], "oracle": fake_result({"A": 1})})
    with pytest.raises(ValueError, match="scored frames"):
        check_compatible({"bicubic": four["bicubic"], "oracle": fake_result({"A": 1, "B": 2}, n=3)})
    with pytest.raises(ValueError, match="unknown methods"):
        build_table({"nss": four["bicubic"]})


def test_extra_metric_column_and_csv(four, tmp_path):
    four["adapted"] = fake_result({"A": 29.0, "B": 24.02}, extra={"temporal": 0.01})
    t = build_table(four)
    assert table_metrics(four) == ["psnr", "ssim", "lpips", "temporal"]
    assert t["rows"][0]["values"]["adapted"]["temporal"] == 0.01
    assert t["rows"][0]["values"]["bicubic"]["temporal"] is None
    p = write_csv(t, tmp_path / "t.csv")
    rows = list(csv.DictReader(p.open()))
    assert {"scene": "A", "n_frames": "10", "method": "gap", "metric": "gap_closed", "value": "0.5"} in rows


def test_script_end_to_end(four, tmp_path):
    paths = {}
    for m, r in four.items():
        paths[m] = tmp_path / f"{m}.json"
        paths[m].write_text(json.dumps(r))
    out = tmp_path / "table"
    cmd = [sys.executable, str(ROOT / "scripts" / "results_table.py"), "--out", str(out)]
    for m, p in paths.items():
        cmd += [f"--{m}", str(p)]
    subprocess.run(cmd, check=True, capture_output=True)
    assert "Gap Closed" in (tmp_path / "table.md").read_text()
    assert json.loads((tmp_path / "table.json").read_text())["rows"][0]["gap_closed"] == pytest.approx(0.5)
