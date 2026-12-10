"""Tests for the Direction 2 Q-vs-quality analysis (src/eval/q_quality.py, B16)."""
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sources import MockSource  # noqa: E402
from src.eval.q_quality import (correlations, find_checkpoints, format_report, load_rows,  # noqa: E402
                                plot_q_vs_steps, q2_selection, read_q, score_checkpoint, spearman, write_rows)
from src.models import NSSModel  # noqa: E402


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833)      # ties: average ranks
    assert math.isnan(spearman([1, 2], [1, 2])) and math.isnan(spearman([1, 1, 1], [1, 2, 3]))
    assert spearman([1, math.nan, 2, 3], [1, 5, 2, 3]) == pytest.approx(1.0)        # NaN pairs dropped


@pytest.fixture(scope="module")
def run_dir(tiny_root):
    """A fake Stage 2 run folder: config.yaml, step_*.pt (random models), log.jsonl with Q."""
    d = tiny_root / "q_run" / "tiny"
    d.mkdir(parents=True)
    cfg = {"dataset": {"scale": 2}, "model": {"base_channels": 16, "num_blocks": 1}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    for i, step in enumerate((100, 200, 300)):
        torch.manual_seed(i)
        torch.save({"model": NSSModel.from_config(cfg).state_dict()}, d / f"step_{step}.pt")
    torch.save({}, d / "step_x.pt")                                          # not a step checkpoint
    logs = [{"step": 50, "loss": 1.0}, {"step": 100, "Q": 0.3}, {"step": 200, "Q": 0.2}, {"step": 300, "Q": 0.25}]
    (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in logs))
    return d


def test_find_checkpoints_and_read_q(run_dir):
    assert [s for s, _ in find_checkpoints(run_dir)] == [100, 200, 300]
    assert read_q(run_dir / "log.jsonl") == {100: 0.3, 200: 0.2, 300: 0.25}
    assert read_q(run_dir / "log.jsonl", "q_probe") == {} and read_q(run_dir / "missing.jsonl") == {}


def test_score_checkpoint_uses_the_runner(run_dir, tiny_root):
    src = MockSource(tiny_root)
    s = score_checkpoint(run_dir / "step_100.pt", {"splits": {"test_adapt_fraction": 0.5}}, src, "tiny")
    assert set(s) == {"psnr", "psnr_linear", "lpips", "ssim"} and all(math.isfinite(v) for v in s.values())


def rows_fixture():
    """Two runs; in 'good' Q falls as PSNR rises, in 'drift' adaptation degrades after step 200."""
    rows = []
    for run, qs, ps in (("good", [0.30, 0.25, 0.20], [28.0, 28.2, 28.4]),
                        ("drift", [0.30, 0.20, 0.28], [28.0, 28.3, 27.9])):
        rows.append({"run": run, "step": 0, "checkpoint": "pre", "Q": 0.32, "psnr": 27.9, "psnr_linear": 30,
                     "lpips": 0.130, "ssim": 0.9})
        for step, q, p in zip((100, 200, 300), qs, ps):
            rows.append({"run": run, "step": step, "checkpoint": f"step_{step}.pt", "Q": q, "psnr": p,
                         "psnr_linear": p + 2, "lpips": 0.13 - (p - 27.9) / 100, "ssim": 0.9})
    return rows


def test_correlations_and_q2(tmp_path):
    rows = rows_fixture()
    c = correlations(rows)
    assert c["good"]["psnr"] == pytest.approx(-1.0) and c["good"]["lpips"] == pytest.approx(1.0)
    assert c["good"]["n"] == 4 and "pooled" in c
    q2 = q2_selection(rows)
    assert q2["drift"]["fixed"]["step"] == 300 and q2["drift"]["q_selected"]["step"] == 200
    assert q2["drift"]["hr_selected"]["step"] == 200 and q2["drift"]["pretrained"]["step"] == 0
    assert q2_selection(rows, fixed_step=100)["good"]["fixed"]["step"] == 100
    md = format_report(rows)
    assert "rho(Q, sRGB PSNR)" in md and "| good | 4 | -1.00 |" in md and "(step 200)" in md
    p = write_rows(rows, tmp_path / "q.csv")
    back = load_rows(p)
    assert len(back) == len(rows) and back[1]["Q"] == pytest.approx(0.30)
    assert plot_q_vs_steps(rows, tmp_path / "q.png").stat().st_size > 0


def test_missing_q_is_nan(tmp_path):
    rows = [{**r, "Q": math.nan} for r in rows_fixture()]
    write_rows(rows, tmp_path / "q.csv")
    assert math.isnan(load_rows(tmp_path / "q.csv")[0]["Q"])
    assert q2_selection(rows)["good"]["q_selected"] is None
    assert "n/a" in format_report(rows)
