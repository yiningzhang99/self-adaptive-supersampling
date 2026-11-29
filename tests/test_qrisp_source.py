"""Tests for QrispSource (A4): a tiny synthetic QRISP folder, plus real-data tests that are
skipped when data/qrisp is not downloaded. Run: pytest -q"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import ClipDataset, make_windows  # noqa: E402
from src.data.sources import QrispSource  # noqa: E402

H, W = 4, 8                          # tiny LR size; HR is 8 x 16
NEAR, FAR = 0.3, 1000.0
SEG_LEN = 4
# jitter as stored (y up) for each frame of a segment
JITTER = [(0.25, -0.125), (-0.375, 0.25), (0.125, 0.375), (-0.25, -0.375)]
MV_RAW = (0.01, -0.02)               # EXR R, G for every pixel (UV units, y up, cur - prev)


def _pack(d):
    out, rest = [], np.asarray(d, np.float64)
    for _ in range(4):
        rest = rest * 255
        byte = np.floor(rest)
        out.append(byte)
        rest = rest - byte
    return np.stack(out, -1).astype(np.uint8)            # (h, w, 4) R, G, B, A


def _write_scene(sd: Path, n_seg: int, static_seg: int | None):
    for seg in range(n_seg):
        positions, rotations = [], []
        for f in range(SEG_LEN):
            moving = static_seg != seg or f == 0              # frames 1.. of static_seg share one pose
            positions.append({"x": float(f if moving else 1), "y": 0.0, "z": 0.0})
            rotations.append({"x": 0.0, "y": float(seg), "z": 0.0})
            val = 10 * (seg * SEG_LEN + f + 1)                # unique code value per frame
            rgba = np.full((H, W, 4), [val, val, val, 200], np.uint8)
            hr = np.full((2 * H, 2 * W, 4), [val, val, val, 255], np.uint8)
            depth = _pack(np.full((H, W), 0.001 * (f + 1)))
            mv = np.zeros((H, W, 4), np.float32)
            mv[..., 0], mv[..., 1], mv[..., 3] = MV_RAW[0], MV_RAW[1], 1.0
            for res, mod, img, ext in (("540p", QrispSource.COLOR, rgba, "png"), ("1080p", QrispSource.HR, hr, "png"),
                                       ("540p", QrispSource.DEPTH, depth, "png"), ("540p", QrispSource.MV, mv, "exr"),
                                       ("540p", "Native", rgba, "png")):
                d = sd / res / mod / f"{seg:04d}"
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{f:04d}.{ext}"), img[..., [2, 1, 0, 3]])   # cv2 writes BGRA
        (sd / "540p" / "Native" / f"{seg:04d}" / "Thumbs.db").write_bytes(b"x")    # must be ignored
        (sd / "CameraData").mkdir(exist_ok=True)
        (sd / "CameraData" / f"{seg:04d}.json").write_text(json.dumps({
            "nearClip": NEAR, "farClip": FAR, "FOV": 60.0, "focalLength": 0.0,
            "jitterOffset": [{"x": x, "y": y} for x, y in JITTER], "position": positions, "rotation": rotations}))


@pytest.fixture(scope="module")
def tiny_qrisp(tmp_path_factory):
    root = tmp_path_factory.mktemp("qrisp")
    _write_scene(root / "TrainA", n_seg=2, static_seg=1)
    _write_scene(root / "TestSet" / "TestB", n_seg=1, static_seg=None)
    return root


def test_scenes_and_global_index(tiny_qrisp):
    src = QrispSource(tiny_qrisp)
    assert src.scenes() == ["TestB", "TrainA"]
    assert src.segments("TrainA") == [(0, 4), (4, 8)] and src.segments("TestB") == [(0, 4)]
    assert src.locate("TrainA", 5) == (1, 1)
    with pytest.raises(IndexError):
        src.locate("TrainA", 8)
    with pytest.raises(KeyError):
        src.segments("Nope")


def test_stationary_segments(tiny_qrisp):
    assert QrispSource(tiny_qrisp, min_stationary_len=3).stationary_segments("TrainA") == [(5, 8)]
    assert QrispSource(tiny_qrisp, min_stationary_len=4).stationary_segments("TrainA") == []
    assert QrispSource(tiny_qrisp, min_stationary_len=2).stationary_segments("TestB") == []


def test_load_frame_canonical(tiny_qrisp):
    src = QrispSource(tiny_qrisp)
    f = src.load_frame("TrainA", 6)                       # segment 1, frame 2
    assert {k: tuple(v.shape) for k, v in f.items()} == {
        "color": (3, H, W), "depth": (1, H, W), "mv": (2, H, W), "jitter": (2,), "hr": (3, 2 * H, 2 * W)}
    assert all(v.dtype == torch.float32 for v in f.values())
    srgb = lambda v: ((v / 255 + 0.055) / 1.055) ** 2.4   # noqa: E731
    assert torch.allclose(f["color"], torch.tensor(srgb(70.0)).float().expand(3, H, W), atol=1e-6)
    assert torch.allclose(f["hr"], torch.tensor(srgb(70.0)).float().expand(3, 2 * H, 2 * W), atol=1e-6)
    assert torch.allclose(f["depth"], torch.full((1, H, W), NEAR + 0.003 * (FAR - NEAR)), rtol=1e-5)
    jc = torch.tensor([JITTER[2][0], -JITTER[2][1]])      # y flipped to y down
    jp = torch.tensor([JITTER[1][0], -JITTER[1][1]])
    assert torch.allclose(f["jitter"], jc)
    expected = torch.tensor([-MV_RAW[0] * W, MV_RAW[1] * H]) - (jc - jp)
    assert torch.allclose(f["mv"], expected.view(2, 1, 1).expand(2, H, W), atol=1e-3)   # EXR is half float
    assert "hr" not in src.load_frame("TrainA", 6, with_hr=False)


def test_first_frame_of_segment_has_zero_mv(tiny_qrisp):
    src = QrispSource(tiny_qrisp)
    assert torch.all(src.load_frame("TrainA", 4)["mv"] == 0)
    assert torch.any(src.load_frame("TrainA", 5)["mv"] != 0)


def test_clips_stay_inside_segments(tiny_qrisp):
    src = QrispSource(tiny_qrisp)
    ds = ClipDataset(src, make_windows(src, ["TrainA"]), clip_len=3, crop_hr=8, random_crop=False)
    assert len(ds) == 4                                   # 2 starts per 4-frame segment
    assert sorted(ds.starts) == [("TrainA", 0), ("TrainA", 1), ("TrainA", 4), ("TrainA", 5)]
    clip = ds[0]
    assert clip["color"].shape == (3, 3, 4, 4) and clip["hr"].shape == (3, 3, 8, 8)
    assert clip["mv"].shape == (3, 2, 4, 4) and clip["jitter"].shape == (3, 2)


# --------------------------------------------------------------------------- real data
QRISP_ROOT = Path(__file__).resolve().parents[1] / "data" / "qrisp"
needs_data = pytest.mark.skipif(not (QRISP_ROOT / "ScifiFacility").exists(), reason="QRISP data not downloaded")


@needs_data
def test_real_qrisp_frames_and_clips():
    src = QrispSource(QRISP_ROOT)
    assert "ScifiFacility" in src.scenes()
    assert src.segments("ScifiFacility")[:2] == [(0, 30), (30, 60)]
    f = src.load_frame("ScifiFacility", 45)
    assert f["color"].shape == (3, 540, 960) and f["hr"].shape == (3, 1080, 1920)
    assert f["depth"].shape == (1, 540, 960) and f["mv"].shape == (2, 540, 960)
    assert float(f["depth"].min()) >= 0.3 and (f["jitter"].abs() <= 0.5).all()
    ds = ClipDataset(src, make_windows(src, ["ScifiFacility"], 30), clip_len=4, crop_hr=128)
    clip = ds[0]
    assert clip["color"].shape == (4, 3, 64, 64) and clip["hr"].shape == (4, 3, 128, 128)


@needs_data
def test_real_qrisp_stationary_and_segment_camera():
    src = QrispSource(QRISP_ROOT)
    if "SunTempleBush" in src.scenes():
        assert (9, 19) in src.stationary_segments("SunTempleBush")
    # jitter in the segment file equals the per-frame files (verified for every scene by
    # scripts/inspect_qrisp.py camera; spot-check one segment here)
    sd = QRISP_ROOT / "ScifiFacility"
    segj = json.loads((sd / "CameraData" / "0003.json").read_text())
    for t in (0, 13, 29):
        fr = json.loads((sd / "540p" / "CameraData" / "0003" / f"{t:04d}.json").read_text())
        assert fr["jitter_offset"] == segj["jitterOffset"][t] or \
            [fr["jitter_offset"][k] for k in "xy"] == [segj["jitterOffset"][t][k] for k in "xy"]
