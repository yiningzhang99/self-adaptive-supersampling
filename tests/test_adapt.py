"""Tests for Stage 2 (src/adapt): losses, SelfAdaptTrainer, OracleTrainer, adaptation windows."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adapt.adapt import (OracleTrainer, SelfAdaptTrainer, adaptation_windows, build_adapt,  # noqa: E402
                             freeze_parameters)
from src.adapt.losses import anchor_penalty, future_l2_loss  # noqa: E402
from src.checks.dynamic_signal import load_clip  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.sources import MockSource  # noqa: E402
from src.models.nss import NSSModel  # noqa: E402


def _cfg(tiny_root, adapt_fraction=0.5, **adapt):
    """Default config on the tiny mock scene (24 frames, one segment; frames 16-23 move)."""
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["mock_root"] = str(tiny_root)
    cfg["dataset"]["name"] = "mock"
    cfg["splits"]["test_adapt_fraction"] = adapt_fraction
    cfg["adapt"].update(dict(crop_hr=32, batch_size=2, amp=False, log_every=1000, clip_len=8), **adapt)
    return cfg


def _pretrained(tmp_path, seed=0):
    torch.manual_seed(seed)
    path = tmp_path / "pre" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": NSSModel().state_dict()}, path)
    return path


# --------------------------------------------------------------------------- losses
def test_future_loss_rejects_non_future_offsets(tiny_root):
    clip = load_clip(MockSource(tiny_root), "tiny", 16, 6)
    out = torch.rand(1, 6, 3, 48, 80)
    for offsets in ([0], [0, 1], [-1]):
        with pytest.raises(ValueError):
            future_l2_loss(out, clip, offsets, 1, 2)
    with pytest.raises(ValueError):                          # 6 frames, warm-up 1, offset 5: nothing fits
        future_l2_loss(out, clip, [5], 1, 2)


def test_future_loss_prefers_the_reference(tiny_root):
    """With H_t = HR_t the loss is far lower than with a blurred or shifted prediction."""
    src = MockSource(tiny_root)
    clip = load_clip(src, "tiny", 16, 6)
    hr = torch.stack([src.load_frame("tiny", i)["hr"] for i in range(16, 22)]).unsqueeze(0)
    good, logs = future_l2_loss(hr, clip, [1, 2], 1, 2)
    shifted, _ = future_l2_loss(torch.roll(hr, 3, dims=-1), clip, [1, 2], 1, 2)
    assert float(good) < 0.3 * float(shifted) and 0.3 < logs["valid_frac"] <= 1


def test_future_loss_only_sees_frames_it_uses(tiny_root):
    """Changing the LR color of frame t does not change the target of H_t (targets are k > t);
    changing frame t+1 does."""
    clip = load_clip(MockSource(tiny_root), "tiny", 16, 4)
    out = torch.rand(1, 4, 3, 48, 80)
    base, _ = future_l2_loss(out, clip, [1], 1, 2)            # supervises t = 1, 2 with k = 2, 3
    c0 = {**clip, "color": clip["color"].clone()}
    c0["color"][:, 0] += 0.5                                  # frame 0 is never a target
    assert float(future_l2_loss(out, c0, [1], 1, 2)[0]) == pytest.approx(float(base))
    c3 = {**clip, "color": clip["color"].clone()}
    c3["color"][:, 3] += 0.5
    assert float(future_l2_loss(out, c3, [1], 1, 2)[0]) != pytest.approx(float(base))


def test_target_variant_changes_only_the_targets(tiny_root, tmp_path):
    """'correct' leaves the loss as it is; a wrong target geometry changes it; the clip is not modified."""
    from src.adapt.adapt import target_geometry
    clip = load_clip(MockSource(tiny_root), "tiny", 16, 6)
    out = torch.rand(1, 6, 3, 48, 80)
    assert target_geometry(clip, "correct") is clip
    base = float(future_l2_loss(out, clip, [1, 2], 1, 2)[0])
    mv0 = clip["mv"].clone()
    for v in ("negated_mv", "flip_jitter_y"):
        wrong = target_geometry(clip, v)
        assert float(future_l2_loss(out, wrong, [1, 2], 1, 2)[0]) != pytest.approx(base)
    assert torch.equal(clip["mv"], mv0)
    trainer = build_adapt(_cfg(tiny_root, target_variant="negated_mv"), "tiny", _pretrained(tmp_path),
                          tmp_path / "v", device="cpu")
    c = next(iter(trainer.train_loader))
    o = trainer.unroll(c)[0]
    expected = future_l2_loss(o, target_geometry(c, "negated_mv"), [1, 2], 1, 2, 0.05, True)[0]
    assert float(trainer.data_term(o, c)[0]) == pytest.approx(float(expected))


def test_blur_kernel_switch(tiny_root, tmp_path):
    """Degradation-aware loss: identity K = off; with K the loss equals the plain loss of K * H;
    the kernel file is read by the trainer and validated."""
    import json
    from src.adapt.adapt import load_blur_kernel
    from src.adapt.losses import blur_hr
    clip = load_clip(MockSource(tiny_root), "tiny", 16, 6)
    out = torch.rand(1, 6, 3, 48, 80)
    ident = torch.zeros(3, 3)
    ident[1, 1] = 1
    base = float(future_l2_loss(out, clip, [1, 2], 1, 2)[0])
    assert float(future_l2_loss(out, clip, [1, 2], 1, 2, blur_kernel=ident)[0]) == pytest.approx(base)
    k = torch.tensor([[0, .1, 0], [.1, .6, .1], [0, .1, 0]])
    flat = torch.full((1, 3, 8, 8), 0.3)
    assert torch.allclose(blur_hr(flat, k), flat)                          # kernel sums to 1: flat stays flat
    blurred = torch.stack([blur_hr(out[:, t], k) for t in range(6)], 1)
    assert float(future_l2_loss(out, clip, [1, 2], 1, 2, blur_kernel=k)[0]) == pytest.approx(
        float(future_l2_loss(blurred, clip, [1, 2], 1, 2)[0]), rel=1e-5)
    path = tmp_path / "k.json"
    path.write_text(json.dumps({"kernel": k.tolist()}))
    trainer = build_adapt(_cfg(tiny_root, target_blur=str(path)), "tiny", _pretrained(tmp_path),
                          tmp_path / "b", device="cpu")
    assert torch.allclose(trainer.blur_kernel, k) and load_blur_kernel(None) is None
    path.write_text(json.dumps({"kernel": [[1, 0], [0, 1]]}))
    with pytest.raises(ValueError):
        load_blur_kernel(path)


def test_anchor_and_freezing():
    model = NSSModel()
    frozen = freeze_parameters(model, ["recon.head"])
    assert frozen == ["recon.head.0.weight", "recon.head.0.bias"]
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    assert float(anchor_penalty(model, theta0)) == 0 and "recon.head.0.weight" not in theta0
    with torch.no_grad():
        model.recon.tail.bias += 0.1
    assert float(anchor_penalty(model, theta0)) == pytest.approx(0.01 * model.recon.tail.bias.numel(), rel=1e-4)
    with pytest.raises(ValueError):
        freeze_parameters(NSSModel(), ["no_such_module"])


# --------------------------------------------------------------------------- data
def test_adaptation_windows_are_first_halves(tiny_root):
    src = MockSource(tiny_root)
    w = adaptation_windows(src, "tiny", 0.5)
    assert [(x.start, x.end) for x in w] == [(0, 12)]


def test_self_adapt_never_loads_hr(tiny_root, tmp_path):
    trainer = build_adapt(_cfg(tiny_root), "tiny", _pretrained(tmp_path), tmp_path / "a", device="cpu")
    assert isinstance(trainer, SelfAdaptTrainer) and not isinstance(trainer, OracleTrainer)
    clip = next(iter(trainer.train_loader))
    assert "hr" not in clip and clip["start"].max() + 8 <= 12        # inside the first half
    with pytest.raises(RuntimeError):                                 # hard rule 2
        trainer.data_term(torch.rand(2, 8, 3, 32, 32), {**clip, "hr": torch.rand(2, 8, 3, 32, 32)})


# --------------------------------------------------------------------------- training
def test_self_adapt_lowers_its_loss_and_keeps_frozen_weights(tiny_root, tmp_path):
    """On the moving part of the tiny scene, a few steps lower the future-sample loss of a
    random model; frozen parameters do not move; last.pt + config files are written."""
    cfg = _cfg(tiny_root, adapt_fraction=1.0, lr=1e-3, anchor_lambda=0.0, freeze_prefix=["recon.head"],
               log_every=10)
    trainer = build_adapt(cfg, "tiny", _pretrained(tmp_path), tmp_path / "run", device="cpu")
    head0 = trainer.model.recon.head[0].weight.detach().clone()
    clip = trainer.to_device(load_clip(MockSource(tiny_root), "tiny", 14, 8))
    clip = {k: v[..., :16, :16] if v.dim() == 5 else v for k, v in clip.items()}

    def loss_now():
        with torch.no_grad():
            return float(trainer.data_term(trainer.unroll(clip)[0], clip)[0])
    before = loss_now()
    trainer.run(40)
    assert loss_now() < 0.85 * before          # ~0.77x after 40 steps; the floor is sampling noise
    assert torch.equal(trainer.model.recon.head[0].weight, head0)
    assert float(anchor_penalty(trainer.model, trainer.theta0)) > 0
    for f in ("last.pt", "config.yaml", "adapt.yaml", "log.jsonl"):
        assert (tmp_path / "run" / f).exists()


def test_oracle_uses_hr_with_same_settings(tiny_root, tmp_path):
    cfg = _cfg(tiny_root, freeze_prefix=["recon.head"])
    oracle = build_adapt(cfg, "tiny", _pretrained(tmp_path), tmp_path / "o", oracle=True, device="cpu")
    selfa = build_adapt(cfg, "tiny", _pretrained(tmp_path), tmp_path / "s", device="cpu")
    assert isinstance(oracle, OracleTrainer) and "hr" in next(iter(oracle.train_loader))
    assert oracle.frozen == selfa.frozen and oracle.cfg == selfa.cfg
    assert oracle.optimizer.param_groups[0]["lr"] == selfa.optimizer.param_groups[0]["lr"]


# --------------------------------------------------------------------------- sweep (src/adapt/tune.py)
def test_grid_tags_and_gap_closed():
    from src.adapt.tune import gap_closed, grid_combinations, setting_tag
    combos = grid_combinations({"lr": [1e-5, 3e-5], "freeze_prefix": [[], ["recon.head"]]})
    assert len(combos) == 4 and combos[1] == {"lr": 1e-5, "freeze_prefix": ["recon.head"]}
    assert setting_tag(combos[0]) == "lr=1e-05_freeze_prefix=none"
    assert setting_tag(combos[1]) == "lr=1e-05_freeze_prefix=recon.head"
    assert gap_closed(30.0, 29.0, 31.0) == pytest.approx(0.5)
    assert gap_closed(29.5, 29.0, 29.05) is None                     # oracle gain < 0.1 dB


def test_tune_runs_on_dev_only(tiny_root, tmp_path):
    """Two settings with the oracle: one row each, deltas vs pretrained, files written."""
    from src.adapt.tune import tune
    cfg = _cfg(tiny_root, steps=2)
    cfg["splits"]["adapt_dev"], cfg["splits"]["test"] = ["tiny"], ["must_not_be_used"]
    rows = tune(cfg, _pretrained(tmp_path), {"lr": [1e-5, 1e-4]}, tmp_path / "sweep", oracle=True,
                metrics=("psnr",), device="cpu")
    assert [r["lr"] for r in rows] == ["1e-05", "0.0001"]
    assert all(set(r) >= {"psnr", "d_psnr", "oracle_psnr", "gap_closed"} for r in rows)
    assert (tmp_path / "sweep" / "summary.csv").exists()
    assert (tmp_path / "sweep" / "lr=0.0001_oracle" / "tiny" / "last.pt").exists()
    with pytest.raises(KeyError):
        tune(cfg, _pretrained(tmp_path), {"no_such_key": [1]}, tmp_path / "x", device="cpu")


# --------------------------------------------------------------------------- kernel fit (scripts/fit_blur_kernel.py)
def test_blur_kernel_fit_recovers_kernel_and_matches_loss_convention():
    """Least squares on targets = K * HR recovers K, in the same tap order as blur_hr (the loss)."""
    import importlib.util
    from pathlib import Path
    from src.adapt.losses import blur_hr
    path = Path(__file__).resolve().parents[1] / "scripts" / "fit_blur_kernel.py"
    spec = importlib.util.spec_from_file_location("fit_blur_kernel", path)
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    torch.manual_seed(0)
    hr = torch.rand(3, 24, 20)
    K = torch.tensor([[0.0, 0.1, 0.0], [0.15, 0.6, 0.05], [0.0, 0.08, 0.02]])   # asymmetric on purpose
    target = blur_hr(hr[None], K)[0]
    eq = fit.NormalEquations(3, "cpu")
    w = torch.randint(1, 4, (hr[0].numel(),)).double()
    eq.add(fit.hr_patches(hr, 3).double(), target.flatten(1).double(), w)
    assert torch.allclose(eq.solve(), K, atol=1e-5)
    assert eq.mse(K) == pytest.approx(0.0, abs=1e-10)
    direct = float((((target - hr) ** 2).flatten(1) * w[None]).sum() / (3 * w.sum()))
    assert eq.mse(None) == pytest.approx(direct, rel=1e-6)
