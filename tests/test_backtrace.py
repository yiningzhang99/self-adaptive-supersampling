"""Tests for src/geometry/backtrace.py (P_{k->t}, V_{k->t}) and src/checks/dynamic_signal.py."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conftest import TINY_PARAMS  # noqa: E402
from src.checks.dynamic_signal import VARIANTS, apply_variant, dynamic_signal, load_clip  # noqa: E402
from src.data.mock import MockScene  # noqa: E402
from src.data.sources import MockSource  # noqa: E402
from src.geometry import depth_edge_free, lr_sample_positions, project_future, trace_to_past  # noqa: E402

T0, K = 17, 21            # tiny scene: frames 16-23 move (camera pan + disc)


def _clip(src, t0=T0, k=K):
    return load_clip(src, "tiny", t0, k - t0 + 1, hr_at=0), k - t0


def _masked_psnr(a, b, m):
    e = ((a - b) ** 2 * m).sum() / (m.sum() * a.shape[1])
    return float(10 * torch.log10(1 / e))


# --------------------------------------------------------------------------- unit cases
def test_trace_requires_future_frame():
    mv, depth = torch.zeros(1, 3, 2, 4, 4), torch.ones(1, 3, 1, 4, 4)
    pos = lr_sample_positions(torch.zeros(1, 2), 4, 4)
    for k, t in ((1, 1), (0, 2)):
        with pytest.raises(ValueError):
            trace_to_past(pos, k, t, mv, depth)


def test_trace_constant_translation_exact():
    """Constant MV (+1.25, -0.5) per frame, 3 steps: p_t = p_k + 3 * mv; leaving the frame -> invalid."""
    h, w = 6, 10
    mv = torch.zeros(1, 4, 2, h, w)
    mv[:, :, 0], mv[:, :, 1] = 1.25, -0.5
    depth = torch.full((1, 4, 1, h, w), 5.0)
    pos_k = lr_sample_positions(torch.tensor([[0.2, -0.3]]), h, w)
    pos_t, valid = trace_to_past(pos_k, 3, 0, mv, depth)
    assert torch.allclose(pos_t, pos_k + 3 * mv[:, 0], atol=1e-6)
    x, y = pos_t[:, 0], pos_t[:, 1]
    inside = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).float().unsqueeze(1)
    assert torch.equal(valid, inside) and 0 < float(valid.mean()) < 1


def test_depth_edge_free():
    d = torch.full((1, 1, 5, 6), 10.0)
    d[..., :, 3:] = 3.0                          # vertical edge between columns 2 and 3
    free = depth_edge_free(d, 0.05)
    assert free[..., :, [2, 3]].sum() == 0 and free[..., :, [0, 1, 4, 5]].all()


# --------------------------------------------------------------------------- mock ground truth
def test_trace_matches_analytic_motion(tiny_root):
    """Traced positions equal the analytic camera / disc displacement for every valid sample."""
    src, p, sc = MockSource(tiny_root), TINY_PARAMS, MockScene(TINY_PARAMS)
    clip, kk = _clip(src)
    pos_k = lr_sample_positions(clip["jitter"][:, kk], p.lr_h, p.lr_w)
    pos_t, valid = trace_to_past(pos_k, kk, 0, clip["mv"], clip["depth"])
    screen_obj = lambda t: sc.obj_center_world(t) - sc.cam(t)            # noqa: E731
    shift_bg = torch.tensor((sc.cam(K) - sc.cam(T0)) / p.scale, dtype=torch.float32).view(2, 1, 1)
    shift_obj = torch.tensor((screen_obj(T0) - screen_obj(K)) / p.scale, dtype=torch.float32).view(2, 1, 1)
    bg = clip["depth"][0, kk, 0] == p.bg_depth
    expected = torch.where(bg, pos_k[0] + shift_bg, pos_k[0] + shift_obj)
    v = valid[0, 0] > 0
    assert float(v.float().mean()) > 0.6
    assert float((pos_t[0] - expected).abs().amax(0)[v].max()) < 1e-4


@pytest.mark.parametrize("reject_edges", [False, True])
def test_validity_never_keeps_a_changed_surface(tiny_root, reject_edges):
    """V = 1 only if the surface seen at frame k is the one actually visible at the traced
    position in frame t (analytic depth); most unchanged samples are kept."""
    src, p, sc = MockSource(tiny_root), TINY_PARAMS, MockScene(TINY_PARAMS)
    clip, kk = _clip(src)
    pos_k = lr_sample_positions(clip["jitter"][:, kk], p.lr_h, p.lr_w)
    pos_t, valid = trace_to_past(pos_k, kk, 0, clip["mv"], clip["depth"], reject_edges=reject_edges)
    x, y = pos_t[0, 0].double() * p.scale, pos_t[0, 1].double() * p.scale
    _, depth_true, _ = sc.render_points(x, y, T0)
    inside = (x >= 0) & (x < p.lr_w * p.scale) & (y >= 0) & (y < p.lr_h * p.scale)
    same = (depth_true.float() == clip["depth"][0, kk, 0]) & inside
    v = valid[0, 0] > 0
    assert (~same & inside).sum() > 0, "test needs disocclusions in the window"
    assert (v & ~same).sum() == 0
    assert float((~v & same).sum()) < 0.15 * float(same.sum())


def test_project_future_direction(tiny_root):
    """With the reference as H_t, P_{k->t}(HR_t) ~ I_k for the correct conventions only."""
    src = MockSource(tiny_root)
    clip, kk = _clip(src)
    score = {}
    for var in VARIANTS:
        c = apply_variant(clip, var)
        pred, valid = project_future(clip["hr"], c, 0, kk, 2)
        score[var] = _masked_psnr(pred, c["color"][:, kk], valid)
    others = max(v for n, v in score.items() if n != "correct")
    assert score["correct"] > 25 and score["correct"] > others + 6, score


def test_project_future_gradient(tiny_root):
    """Gradients reach H_t, and only at HR pixels that some valid sample lands in."""
    src = MockSource(tiny_root)
    clip, kk = _clip(src)
    pred_hr = clip["hr"].clone().requires_grad_(True)
    pred, valid = project_future(pred_hr, clip, 0, kk, 2)
    ((pred - clip["color"][:, kk]) ** 2 * valid).sum().backward()
    g = pred_hr.grad.abs().sum(1)
    assert g.sum() > 0 and 0.1 < float((g > 0).float().mean()) < 0.5   # ~1 of 4 HR pixels per sample


# --------------------------------------------------------------------------- dynamic signal check
def test_dynamic_signal_on_mock(tiny_root):
    """Moving segment: traced future samples average to HR_t; every wrong convention loses clearly."""
    src = MockSource(tiny_root)
    res = {v: dynamic_signal(src, "tiny", 16, 7, v) for v in VARIANTS}
    others = max(r["psnr"] for n, r in res.items() if n != "correct")
    assert res["correct"]["psnr"] > 25 and res["correct"]["psnr"] > others + 5, res


def test_dynamic_signal_reduces_to_static(tiny_root):
    """In the static segment (zero MVs) the check is the static accumulation (B5)."""
    res = dynamic_signal(MockSource(tiny_root), "tiny", 0, 15)
    assert res["psnr"] > 30 and res["coverage"] > 0.95 and res["valid_frac"] > 0.95, res


def test_dynamic_check_target_frames(tiny_root):
    """Tiny scene: frames 0-15 static, 16-23 moving. N=4: moving-only windows start at 16..19;
    --allow-static admits every window that fits in the segment."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_dynamic_check import static_fraction, target_frames
    src = MockSource(tiny_root)
    assert target_frames(src, "tiny", 4, 1) == [16, 17, 18, 19]
    assert target_frames(src, "tiny", 4, 1, allow_static=True) == list(range(20))
    assert static_fraction(src, "tiny", 14, 4) == 0.4 and static_fraction(src, "tiny", 16, 4) == 0.0
