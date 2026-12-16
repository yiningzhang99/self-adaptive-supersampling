"""Tests for conventions, the mock renderer and the clip dataset. Run: pytest -q"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.conventions import (MOCK, QRISP, Conventions, UnverifiedConventionError,  # noqa: E402
                                  decode_packed_rgba, halton, halton_jitter, to_canonical_color,
                                  to_canonical_depth, to_canonical_jitter, to_canonical_mv)
from src.data.qrisp_io import (frame_path, list_segments, read_exr_rgba, read_json,  # noqa: E402
                               read_png_rgba)
from src.data.dataset import ClipDataset, make_windows  # noqa: E402
from src.data.mock import MockScene  # noqa: E402
from conftest import TINY_PARAMS  # noqa: E402
from src.data.sources import MockSource  # noqa: E402


def test_halton():
    assert halton(1, 2) == 0.5 and halton(2, 2) == 0.25 and halton(3, 2) == 0.75
    assert abs(halton(1, 3) - 1 / 3) < 1e-12 and abs(halton(2, 3) - 2 / 3) < 1e-12
    js = np.stack([halton_jitter(t, MOCK) for t in range(16)])
    assert (js >= -0.5).all() and (js < 0.5).all()
    assert np.allclose(halton_jitter(3, MOCK), halton_jitter(19, MOCK))   # cycle 16


def test_unverified_conventions_raise():
    with pytest.raises(UnverifiedConventionError):
        to_canonical_mv(np.zeros((2, 4, 4)), Conventions(name="unverified"))


# --------------------------------------------------------------------------- QRISP conventions
def test_qrisp_conventions_complete():
    """A3 exit condition: no QRISP field is left unverified (None)."""
    missing = [k for k, v in vars(QRISP).items() if v is None]
    assert not missing, missing


def test_qrisp_color_srgb_rgba():
    raw = np.zeros((4, 2, 3), np.uint8)
    raw[:3, 0, 0], raw[:3, 0, 1], raw[:3, 0, 2] = 255, 128, 10
    raw[3] = 77                                                    # alpha is ignored
    c = to_canonical_color(raw, QRISP)
    assert c.shape == (3, 2, 3) and c.dtype == np.float32
    assert np.allclose(c[:, 0, 0], 1.0) and np.allclose(c[:, 1], 0.0)
    assert np.allclose(c[:, 0, 1], ((128 / 255 + 0.055) / 1.055) ** 2.4, atol=1e-6)
    assert np.allclose(c[:, 0, 2], 10 / 255 / 12.92, atol=1e-7)   # linear toe of the sRGB curve
    with pytest.raises(ValueError):
        to_canonical_color(raw[:3], QRISP)


def _pack_rgba(d: np.ndarray) -> np.ndarray:
    """Inverse of decode_packed_rgba for d in [0, 1): (h, w) -> uint8 (4, h, w)."""
    out, rest = [], d.astype(np.float64)
    for _ in range(4):
        rest = rest * 255
        byte = np.floor(rest)
        out.append(byte)
        rest = rest - byte
    return np.stack(out).astype(np.uint8)


def test_packed_depth_decode_and_linearize():
    d = np.array([[0.0, 0.001], [0.0053, 0.7298]])
    packed = _pack_rgba(d)
    assert np.abs(decode_packed_rgba(packed)[0] - d).max() < 255.0 ** -4
    near, far = 0.3, 1000.0
    z = to_canonical_depth(packed, QRISP, near, far)
    assert z.shape == (1, 2, 2) and z.dtype == np.float32
    assert np.allclose(z[0], near + d * (far - near), rtol=1e-6)
    assert z[0, 0, 0] == pytest.approx(near) and (np.diff(z.ravel()) > 0).all()   # larger = farther
    with pytest.raises(ValueError):
        to_canonical_depth(packed, QRISP)                          # near / far required


def test_qrisp_mv_units_signs_and_order():
    h, w = 4, 8
    raw = np.zeros((2, h, w), np.float32)
    raw[0], raw[1] = 0.01, 0.02                                    # EXR R (x), G (y): UV, y up, cur - prev
    conv = replace(QRISP, mv_includes_jitter=False)
    mv = to_canonical_mv(raw, conv)
    assert np.allclose(mv[0], -0.01 * w) and np.allclose(mv[1], 0.02 * h)
    swapped = to_canonical_mv(raw[::-1].copy(), replace(conv, mv_channel_order="yx"))
    assert np.allclose(swapped, mv)
    with pytest.raises(ValueError):
        to_canonical_mv(raw, replace(conv, mv_channel_order="zz"))


def test_qrisp_mv_jitter_removed():
    raw = np.zeros((2, 3, 5), np.float32)
    raw[0], raw[1] = 0.1, -0.2
    plain = to_canonical_mv(raw, replace(QRISP, mv_includes_jitter=False))
    jc, jp = np.array([0.25, -0.1], np.float32), np.array([-0.125, 0.3], np.float32)
    mv = to_canonical_mv(raw, QRISP, jc, jp)
    assert np.allclose(mv, plain - (jc - jp)[:, None, None])
    with pytest.raises(ValueError):
        to_canonical_mv(raw, QRISP)                                # jitter of both frames required


def test_qrisp_jitter_y_up():
    j = to_canonical_jitter(np.array([0.4375, -0.2407]), QRISP)
    assert j.dtype == np.float32 and np.allclose(j, [0.4375, 0.2407])


def test_qrisp_io_channel_order(tmp_path):
    """Readers return R, G, B, A order (cv2 stores BGRA)."""
    import cv2
    rgba = np.zeros((2, 3, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 10, 20, 30, 40
    cv2.imwrite(str(tmp_path / "x.png"), rgba[..., [2, 1, 0, 3]])
    got = read_png_rgba(tmp_path / "x.png")
    assert got.shape == (4, 2, 3) and list(got[:, 0, 0]) == [10, 20, 30, 40]
    f = rgba.astype(np.float32) / 100
    cv2.imwrite(str(tmp_path / "x.exr"), f[..., [2, 1, 0, 3]])
    assert np.allclose(read_exr_rgba(tmp_path / "x.exr")[:, 0, 0], [0.1, 0.2, 0.3, 0.4], atol=1e-3)


QRISP_SCENE = Path(__file__).resolve().parents[1] / "data" / "qrisp" / "ScifiFacility"


@pytest.mark.skipif(not QRISP_SCENE.exists(), reason="QRISP data not downloaded")
def test_qrisp_real_frame_converts():
    """One real frame through the QRISP conventions: shapes, ranges, signs."""
    assert list_segments(QRISP_SCENE)[0] == (0, 30)
    seg, t = 0, 15
    cam = read_json(frame_path(QRISP_SCENE, "540p", "CameraData", seg, t, "json"))
    cam0 = read_json(frame_path(QRISP_SCENE, "540p", "CameraData", seg, t - 1, "json"))
    raw_j = lambda c: np.array([c["jitter_offset"]["x"], c["jitter_offset"]["y"]])  # noqa: E731
    jc, jp = to_canonical_jitter(raw_j(cam), QRISP), to_canonical_jitter(raw_j(cam0), QRISP)
    color = to_canonical_color(read_png_rgba(frame_path(QRISP_SCENE, "540p", "MipBiasMinus1Jittered", seg, t, "png")), QRISP)
    depth = to_canonical_depth(read_png_rgba(frame_path(QRISP_SCENE, "540p", "DepthMipBiasMinus1Jittered", seg, t, "png")),
                               QRISP, cam["near"], cam["far"])
    mv = to_canonical_mv(read_exr_rgba(frame_path(QRISP_SCENE, "540p", "MotionVectorsMipBiasMinus1Jittered", seg, t, "exr"))[:2],
                         QRISP, jc, jp)
    hr = to_canonical_color(read_png_rgba(frame_path(QRISP_SCENE, "1080p", "Enhanced", seg, t, "png")), QRISP)
    assert color.shape == (3, 540, 960) and hr.shape == (3, 1080, 1920)
    assert depth.shape == (1, 540, 960) and mv.shape == (2, 540, 960)
    assert 0 <= color.min() and color.max() <= 1 and 0 <= hr.min() and hr.max() <= 1
    assert (depth >= cam["near"]).all() and (depth <= cam["far"]).all()
    assert (np.abs(jc) <= 0.5).all()
    plain = to_canonical_mv(read_exr_rgba(frame_path(QRISP_SCENE, "540p", "MotionVectorsMipBiasMinus1", seg, t, "exr"))[:2],
                            replace(QRISP, mv_includes_jitter=False))
    assert np.median(np.abs(mv - plain)) < 0.05                    # jitter removed -> plain MVs


def test_mv_conversion_units_and_signs():
    raw = np.zeros((2, 4, 8), np.float32)
    raw[0], raw[1] = 0.25, 0.5          # UV units, y up, prev = cur - mv
    conv = replace(MOCK, mv_units="uv", mv_y_down=False, mv_cur_to_prev=False)
    mv = to_canonical_mv(raw, conv)
    assert np.allclose(mv[0], -0.25 * 8) and np.allclose(mv[1], 0.5 * 4)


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
    p = TINY_PARAMS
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


def test_config_override_merges_over_default(tmp_path, monkeypatch):
    """--config configs/qrisp.yaml only changes the keys it lists.

    Runs on a copy of configs/ without local.yaml, so a machine's own local.yaml (README §2: e.g.
    dataset.name: qrisp_cache) cannot make the test fail."""
    import shutil
    import src.config as config
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs", tmp_path / "configs", ignore=shutil.ignore_patterns("local.yaml"))
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    base, q = config.load_config(), config.load_config(tmp_path / "configs" / "qrisp.yaml")
    assert q["dataset"]["name"] == "qrisp" and q["dataset"]["scale"] == base["dataset"]["scale"]
    assert q["splits"]["test"] == ["AbandonedSchool", "SeaPort", "SpaceShipDemo"]
    assert q["splits"]["test_adapt_fraction"] == base["splits"]["test_adapt_fraction"]
    assert q["train"] == base["train"] and q["model"] == base["model"]
