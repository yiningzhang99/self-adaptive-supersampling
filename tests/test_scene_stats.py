"""Tests for the dev-scene statistics (src/checks/scene_stats.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.checks.scene_stats import (HIST_BINS, color_histogram, deep_distance, deep_features,  # noqa: E402
                                    distance_matrix, distinctness, frame_stats, hellinger,
                                    mean_gradient, sample_frames, scene_descriptor)
from src.data.sources import QrispSource  # noqa: E402
from test_qrisp_source import SEG_LEN, _write_scene  # noqa: E402


@pytest.fixture(scope="module")
def tiny_qrisp(tmp_path_factory):
    root = tmp_path_factory.mktemp("qrisp_stats")
    _write_scene(root / "TrainA", n_seg=3, static_seg=None)
    _write_scene(root / "TestSet" / "TestB", n_seg=1, static_seg=None)
    return root


def test_sample_frames_middle_of_each_segment(tiny_qrisp):
    src = QrispSource(tiny_qrisp)
    assert sample_frames(src, "TrainA") == [SEG_LEN // 2 + k * SEG_LEN for k in range(3)]
    two = sample_frames(src, "TrainA", max_frames=2)
    assert two == [SEG_LEN // 2, SEG_LEN // 2 + 2 * SEG_LEN]          # first and last, evenly spread


def test_color_histogram_and_gradient():
    flat = torch.full((3, 8, 8), 0.1)
    h = color_histogram(flat)
    assert h.shape == (HIST_BINS ** 3,) and h.sum() == pytest.approx(1.0) and h[0] == pytest.approx(1.0)
    assert mean_gradient(flat) == pytest.approx(0.0)
    stripes = torch.zeros(3, 8, 8)
    stripes[:, :, ::2] = 1.0
    assert mean_gradient(stripes) == pytest.approx(0.5)               # |dx| = 1 everywhere, dy = 0


def test_distances():
    p = np.array([0.5, 0.5, 0.0])
    assert hellinger(p, p) == pytest.approx(0.0, abs=1e-6)
    assert hellinger(p, np.array([0.0, 0.0, 1.0])) == pytest.approx(1.0)
    a = [np.array([1.0, 0.0]), np.array([0.0, 2.0])]
    assert deep_distance(a, a) == pytest.approx(0.0)
    assert deep_distance(a, [np.array([0.0, 1.0]), np.array([0.0, 5.0])]) == pytest.approx(0.5)


def test_distinctness_picks_scene_without_near_duplicate():
    # A and A2 are near duplicates; B is far from both -> B is most distinct, A/A2 each other's NN
    hist = {"A": [0.9, 0.1, 0, 0], "A2": [0.85, 0.15, 0, 0], "B": [0, 0, 0.5, 0.5]}
    desc = {k: {"hist": np.array(v, float)} for k, v in hist.items()}
    names, m = distance_matrix(desc, "color")
    assert names == ["A", "A2", "B"] and np.allclose(m, m.T) and np.all(np.diag(m) == 0)
    rows = distinctness(names, m)
    assert rows[0]["scene"] == "B"
    nn = {r["scene"]: r["nearest"] for r in rows}
    assert nn["A"] == "A2" and nn["A2"] == "A"
    with pytest.raises(ValueError):
        distance_matrix(desc, "xyz")


def test_scene_descriptor_refuses_test_scene(tiny_qrisp):
    src = QrispSource(tiny_qrisp)
    with pytest.raises(ValueError):
        scene_descriptor(src, "TestB")
    d = scene_descriptor(src, "TrainA")
    assert d["frames"] == 3 and d["deep"] is None
    assert d["hist"].sum() == pytest.approx(1.0)
    assert d["bicubic_psnr"] > 40                                     # constant frames: bicubic is exact


def test_qrisp_final_split():
    """B4: 9 source + 1 dev training scenes, disjoint, and the 3 official test scenes."""
    from src.config import load_config
    sp = load_config("configs/qrisp.yaml")["splits"]
    assert len(sp["source_train"]) == 9 and sp["adapt_dev"] == ["ScifiFacility"]
    assert sp["test"] == ["AbandonedSchool", "SeaPort", "SpaceShipDemo"]
    assert len(set(sp["source_train"]) | set(sp["adapt_dev"]) | set(sp["test"])) == 13


def test_frame_stats_with_deep_features():
    from src.eval.metrics import get_lpips_net
    net = get_lpips_net("cpu")
    frame = {"color": torch.rand(3, 32, 48), "hr": torch.rand(3, 64, 96)}
    s = frame_stats(frame, net)
    assert [v.shape[0] for v in s["deep"]] == [64, 192, 384, 256, 256]
    assert all(np.isfinite(v).all() for v in s["deep"])
    same = deep_features(torch.rand(3, 32, 48), net)
    assert deep_distance(same, same) == pytest.approx(0.0, abs=1e-9)
