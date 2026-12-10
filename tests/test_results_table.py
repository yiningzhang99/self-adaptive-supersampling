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
                                    lpips_gap_closed, table_metrics, write_csv)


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
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    gap = [r for r in rows if r["scene"] == "A" and r["method"] == "gap" and r["metric"] == "gap_closed"]
    assert len(gap) == 1 and float(gap[0]["value"]) == pytest.approx(0.5)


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
    assert "Gap Closed" in (tmp_path / "table.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "table.json").read_text(encoding="utf-8"))["rows"][0]["gap_closed"] == pytest.approx(0.5)


def seeded(psnrs: list[float], lpips: list[float]):
    """One fake result per seed on a single scene A."""
    out = []
    for p, l in zip(psnrs, lpips):
        r = fake_result({"A": p})
        r["scenes"]["A"]["lpips"] = r["mean"]["lpips"] = l
        out.append(r)
    return out


def test_seeds_mean_std_and_gap_per_seed():
    t = build_table({"pretrained": seeded([28.0], [0.130]),
                     "adapted": seeded([28.4, 28.6, 28.5], [0.126, 0.124, 0.125]),
                     "oracle": seeded([29.0, 29.0], [0.120, 0.120])})
    row = t["rows"][-1]
    assert t["n_seeds"] == {"bicubic": 0, "pretrained": 1, "adapted": 3, "oracle": 2}
    assert row["values"]["adapted"]["psnr"] == pytest.approx(28.5)
    assert row["std"]["adapted"]["psnr"] == pytest.approx(0.1)
    assert row["std"]["pretrained"]["psnr"] is None
    g = row["gaps"]["psnr"]
    assert g["gap_closed"] == pytest.approx(0.5)
    assert g["gap_closed_seeds"] == pytest.approx([0.4, 0.6, 0.5]) and g["gap_closed_std"] == pytest.approx(0.1)
    gl = row["gaps"]["lpips"]                                    # (0.130 - 0.125) / (0.130 - 0.120)
    assert gl["gap_closed"] == pytest.approx(0.5) and gl["adapted_gain"] == pytest.approx(0.005)
    md = format_markdown(t)
    assert "**Summary**" in md and "Adapted (ours) (3 seeds)" in md and "28.50 ± 0.10" in md
    assert "50% (seeds 50 ± 10%) (+0.50 / +1.00 dB)" in md
    assert "50% (seeds 50 ± 10%) (+0.0050 / +0.0100)" in md


def test_lpips_gap_threshold():
    assert lpips_gap_closed(0.125, 0.130, 0.120) == pytest.approx(0.5)
    assert lpips_gap_closed(0.125, 0.130, 0.1295) is None        # oracle gain 5e-4 < 1e-3
    md = format_markdown(build_table({"pretrained": seeded([28.0], [0.130]), "adapted": seeded([28.1], [0.1298]),
                                      "oracle": seeded([28.05], [0.1295])}))
    assert "n/a, oracle gain < 0.001 (+0.0002 / +0.0005)" in md
    assert "n/a, oracle gain < 0.1 dB" in md


def test_reference_column(four):
    t = build_table({**four, "reference": fake_result({"A": 31.0, "B": 27.0})})
    assert t["methods"][-1] == "reference" and t["rows"][0]["values"]["reference"]["psnr"] == 31.0
    assert "| A10 |" in format_markdown(t, {"reference": "A10"})
    assert "reference" not in build_table(four)["methods"]


def test_script_with_seeds(tmp_path):
    paths = []
    for i, r in enumerate(seeded([28.4, 28.6], [0.126, 0.124])):
        paths.append(tmp_path / f"a{i}.json")
        paths[-1].write_text(json.dumps(r))
    pre = tmp_path / "p.json"
    pre.write_text(json.dumps(seeded([28.0], [0.13])[0]))
    out = tmp_path / "t"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "results_table.py"), "--pretrained", str(pre),
                    "--adapted", *map(str, paths), "--reference", str(pre), "--reference-label", "A10",
                    "--out", str(out)], check=True, capture_output=True)
    md = (tmp_path / "t.md").read_text(encoding="utf-8")
    assert "28.50 ± 0.14" in md and "A10" in md
