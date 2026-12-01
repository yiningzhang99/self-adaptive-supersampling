"""Tests for src/eval/runner.py (evaluation protocol, methods, outputs)."""
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sources import FrameSource, MockSource  # noqa: E402
from src.eval.baselines import bicubic_upsample  # noqa: E402
from src.eval.metrics import psnr, psnr_linear  # noqa: E402
from src.eval.runner import (BicubicMethod, NSSMethod, evaluate, format_table,  # noqa: E402
                             paper_comparison, save_result, scored_range)
from src.models.nss import NSSModel  # noqa: E402

N = 24                      # tiny scene: one segment [0, 24)


class RecordingSource(FrameSource):
    """Wraps a source and records every (idx, with_hr) request."""

    def __init__(self, inner):
        self.inner, self.conventions, self.calls = inner, inner.conventions, []

    def scenes(self):
        return self.inner.scenes()

    def segments(self, scene):
        return self.inner.segments(scene)

    def load_frame(self, scene, idx, with_hr=True):
        self.calls.append((idx, with_hr))
        return self.inner.load_frame(scene, idx, with_hr)


@pytest.fixture(scope="module")
def nss_ckpt(tiny_root):
    """A random-weight NSS checkpoint with config.yaml next to it (as scripts/train.py writes)."""
    torch.manual_seed(0)
    run = tiny_root / "run_eval"
    run.mkdir(exist_ok=True)
    cfg = {"dataset": {"scale": 2}, "model": {"base_channels": 16, "num_blocks": 1}}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    model = NSSModel.from_config(cfg)
    torch.save({"model": model.state_dict()}, run / "best.pt")
    return run / "best.pt", model


def test_scored_range():
    assert scored_range(0, 300, "second_half", 0.5) == (150, 300)
    assert scored_range(300, 600, "second_half", 0.5) == (450, 600)
    assert scored_range(10, 20, "full", 0.5) == (10, 20)
    with pytest.raises(ValueError):
        scored_range(0, 10, "first_half", 0.5)


def test_bicubic_second_half_matches_direct(tiny_root):
    """Scores only frames 12..23, and each equals psnr(bicubic, hr) computed directly."""
    src = MockSource(tiny_root)
    res = evaluate(BicubicMethod(), src, ["tiny"], "second_half", 0.5, metrics=("psnr",),
                   device="cpu", verbose=False)
    assert [r["frame"] for r in res["per_frame"]] == list(range(12, N))
    for r in res["per_frame"][:3]:
        f = src.load_frame("tiny", r["frame"])
        direct = float(psnr(bicubic_upsample(f["color"][None]), f["hr"][None]))
        assert abs(r["psnr"] - direct) < 1e-4
    assert res["scenes"]["tiny"]["n_frames"] == 12
    assert abs(res["mean"]["psnr"] - sum(r["psnr"] for r in res["per_frame"]) / 12) < 1e-6


def test_full_scores_every_frame(tiny_root):
    res = evaluate(BicubicMethod(), MockSource(tiny_root), ["tiny"], "full", 0.5, metrics=("psnr",),
                   device="cpu", verbose=False)
    assert len(res["per_frame"]) == N


def test_no_hr_in_adaptation_half(tiny_root, nss_ckpt):
    """Recurrent methods read every frame from the segment start, but HR only for scored frames;
    non-recurrent methods do not even load the first half."""
    src = RecordingSource(MockSource(tiny_root))
    evaluate(NSSMethod(nss_ckpt[0], device="cpu"), src, ["tiny"], "second_half", 0.5,
             metrics=("psnr",), device="cpu", verbose=False)
    assert [i for i, _ in src.calls] == list(range(N))
    assert all(hr == (i >= 12) for i, hr in src.calls)
    src.calls.clear()
    evaluate(BicubicMethod(), src, ["tiny"], "second_half", 0.5, metrics=("psnr",), device="cpu", verbose=False)
    assert [i for i, _ in src.calls] == list(range(12, N)) and all(hr for _, hr in src.calls)


def test_nss_runs_from_segment_start(tiny_root, nss_ckpt):
    """Streaming NSS == model(clip) over the whole segment, scored on the second half."""
    ckpt, model = nss_ckpt
    src = MockSource(tiny_root)
    res = evaluate(NSSMethod(ckpt, device="cpu"), src, ["tiny"], "second_half", 0.5, metrics=("psnr",),
                   device="cpu", verbose=False)
    frames = [src.load_frame("tiny", i) for i in range(N)]
    clip = {k: torch.stack([f[k] for f in frames])[None] for k in ("color", "depth", "mv", "jitter")}
    with torch.no_grad():
        out, _ = model.eval()(clip)
    hr = torch.stack([f["hr"] for f in frames])[None]
    expected = psnr(out[:, 12:], hr[:, 12:], reduce=False).flatten()
    got = torch.tensor([r["psnr"] for r in res["per_frame"]])
    assert torch.allclose(got, expected, atol=1e-3), (got, expected)


def test_per_scene_checkpoint_placeholder(tiny_root, nss_ckpt):
    """'{scene}' in the checkpoint path is resolved per scene (adapted / oracle models)."""
    ckpt, _ = nss_ckpt
    pattern = str(ckpt).replace("run_eval", "run_{scene}")
    (tiny_root / "run_tiny").mkdir(exist_ok=True)
    for f in ("config.yaml", "best.pt"):
        (tiny_root / "run_tiny" / f).write_bytes((ckpt.parent / f).read_bytes())
    m = NSSMethod(pattern, device="cpu")
    assert m.model is None
    res = evaluate(m, MockSource(tiny_root), ["tiny"], "second_half", 0.5, metrics=("psnr",),
                   device="cpu", verbose=False)
    assert m.model is not None and len(res["per_frame"]) == 12


def test_result_json_and_table(tiny_root):
    res = evaluate(BicubicMethod(), MockSource(tiny_root), ["tiny"], "second_half", 0.5,
                   metrics=("psnr", "ssim"), device="cpu", verbose=False)
    path = save_result(res, tiny_root / "eval" / "bicubic.json")
    back = json.loads(path.read_text())
    assert back["metric_space"] == "srgb" and set(back["mean"]) == {"psnr", "ssim"}
    assert {"scene", "segment", "frame", "local", "psnr", "ssim"} <= set(back["per_frame"][0])
    assert "tiny" in format_table(res)


def test_paper_comparison_is_linear_mean_over_scenes(tiny_root):
    """B8: per-frame linear PSNR, averaged per scene, then over scenes (each scene weighs the same)."""
    src = MockSource(tiny_root)
    res = evaluate(BicubicMethod(), src, ["tiny"], "second_half", 0.5, metrics=("psnr",),
                   device="cpu", verbose=False)
    r0 = res["per_frame"][0]
    f = src.load_frame("tiny", r0["frame"])
    assert abs(r0["psnr_linear"] - float(psnr_linear(bicubic_upsample(f["color"][None]), f["hr"][None]))) < 1e-4
    assert abs(r0["psnr_linear"] - r0["psnr"]) > 0.1                  # really a different space
    rows = res["per_frame"]
    assert abs(res["paper"]["psnr_linear"] - sum(r["psnr_linear"] for r in rows) / len(rows)) < 1e-6
    assert "paper comparison" in format_table(res)
    # two scenes with different frame counts: mean over scenes, not over frames
    fake = [{"scene": "a", "psnr_linear": 10.0}, {"scene": "a", "psnr_linear": 20.0}, {"scene": "b", "psnr_linear": 40.0}]
    out = paper_comparison(fake, ["a", "b"])
    assert out["scenes"] == {"a": 15.0, "b": 40.0} and out["psnr_linear"] == 27.5
