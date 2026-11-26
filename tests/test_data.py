"""Tests for conventions, the mock renderer and the clip dataset. Run: pytest -q"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.conventions import (MOCK, QRISP, UnverifiedConventionError, halton,  # noqa: E402
                                  halton_jitter, to_canonical_mv)
from src.data.dataset import ClipDataset, make_windows  # noqa: E402
from src.data.mock import MockScene, MockSceneParams  # noqa: E402
from src.data.sources import MockSource  # noqa: E402


def test_halton():
    assert halton(1, 2) == 0.5 and halton(2, 2) == 0.25 and halton(3, 2) == 0.75
    assert abs(halton(1, 3) - 1 / 3) < 1e-12 and abs(halton(2, 3) - 2 / 3) < 1e-12
    js = np.stack([halton_jitter(t, MOCK) for t in range(16)])
    assert (js >= -0.5).all() and (js < 0.5).all()
    assert np.allclose(halton_jitter(3, MOCK), halton_jitter(19, MOCK))   # cycle 16


def test_unverified_qrisp_conventions_raise():
    with pytest.raises(UnverifiedConventionError):
        to_canonical_mv(np.zeros((2, 4, 4)), QRISP)


def test_mv_conversion_units_and_signs():
    raw = np.zeros((2, 4, 8), np.float32)
    raw[0], raw[1] = 0.25, 0.5          # UV units, y up, prev = cur - mv
    conv = replace(MOCK, mv_units="uv", mv_y_down=False, mv_cur_to_prev=False)
    mv = to_canonical_mv(raw, conv)
    assert np.allclose(mv[0], -0.25 * 8) and np.allclose(mv[1], 0.5 * 4)


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory):
    """A tiny mock scene written in the same layout as scripts/make_mock_data.py."""
    root = tmp_path_factory.mktemp("mock")
    p = MockSceneParams("tiny", seed=5, lr_h=24, lr_w=40, num_frames=24, stationary=(0, 16))
    sc = MockScene(p)
    frames = [sc.render_frame(t, hr_supersample=4) for t in range(p.num_frames)]
    d = root / "tiny"
    d.mkdir()
    for k in ("color", "depth", "mv", "hr"):
        np.save(d / f"{k}.npy", np.stack([f[k] for f in frames]))
    (d / "meta.json").write_text(json.dumps(dict(
        segments=[[0, p.num_frames]], stationary_segments=[[0, 16]],
        jitter=[f["jitter"].tolist() for f in frames])))
    return root


def _static_accumulate(src, scene, sign=(1, 1)):
    s0, s1 = src.stationary_segments(scene)[0]
    hr = src.load_frame(scene, s0)["hr"].numpy()
    acc, cnt = np.zeros_like(hr), np.zeros(hr.shape[1:])
    for t in range(s0, s1):
        f = src.load_frame(scene, t, with_hr=False)
        c = f["color"].numpy()
        jx, jy = f["jitter"].numpy() * np.array(sign)
        h, w = c.shape[1:]
        jj, ii = np.meshgrid(np.arange(w), np.arange(h))
        X = np.floor((jj + 0.5 + jx) * 2).astype(int)
        Y = np.floor((ii + 0.5 + jy) * 2).astype(int)
        np.add.at(cnt, (Y, X), 1)
        for ch in range(3):
            np.add.at(acc[ch], (Y, X), c[ch])
    mse = ((acc / np.maximum(cnt, 1) - hr) ** 2).mean()
    return 10 * np.log10(1 / mse), (cnt > 0).mean()


def test_static_accumulation_matches_reference(tiny_root):
    """The core premise on mock data: accumulated jittered samples ~ box-filtered HR."""
    src = MockSource(tiny_root)
    good, cov = _static_accumulate(src, "tiny")
    bad, _ = _static_accumulate(src, "tiny", sign=(1, -1))
    assert cov == 1.0
    assert good > 30 and good > bad + 8, (good, bad)


def test_mock_mv_is_cur_to_prev(tiny_root):
    """Background MV must equal cam(t) - cam(t-1) (in LR px) and be 0 in the stationary segment."""
    src = MockSource(tiny_root)
    assert torch.all(src.load_frame("tiny", 5)["mv"] == 0)
    p = MockSceneParams("tiny", seed=5, lr_h=24, lr_w=40, num_frames=24, stationary=(0, 16))
    sc = MockScene(p)
    expected = (sc.cam(20) - sc.cam(19)) / p.scale
    mv = src.load_frame("tiny", 20)["mv"]
    depth = src.load_frame("tiny", 20)["depth"][0]
    bg = depth == p.bg_depth
    assert torch.allclose(mv[0][bg], torch.tensor(expected[0], dtype=torch.float32), atol=1e-5)
    assert torch.allclose(mv[1][bg], torch.tensor(expected[1], dtype=torch.float32), atol=1e-5)


def test_clip_dataset_shapes_and_alignment(tiny_root):
    src = MockSource(tiny_root)
    ds = ClipDataset(src, make_windows(src, ["tiny"]), clip_len=4, crop_hr=32, random_crop=False)
    c = ds[0]
    assert c["color"].shape == (4, 3, 16, 16) and c["hr"].shape == (4, 3, 32, 32)
    assert c["depth"].shape == (4, 1, 16, 16) and c["mv"].shape == (4, 2, 16, 16)
    assert c["jitter"].shape == (4, 2)
    # LR crop and HR crop cover the same area: box-downsampled HR ~ LR (loosely)
    hr_down = torch.nn.functional.avg_pool2d(c["hr"], 2)
    assert (hr_down - c["color"]).abs().mean() < 0.1
