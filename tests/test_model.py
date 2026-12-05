"""Tests for the NSS pipeline and the Stage 1 trainer."""
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import ClipDataset, make_windows  # noqa: E402
from src.data.sources import MockSource  # noqa: E402
from src.eval.metrics import psnr  # noqa: E402
from src.models.nss import NSSModel  # noqa: E402
from src.train.stage1 import SupervisedTrainer  # noqa: E402


def _random_clip(b=2, t=3, h=8, w=12):
    return {"color": torch.rand(b, t, 3, h, w), "depth": torch.rand(b, t, 1, h, w) + 1,
            "mv": torch.randn(b, t, 2, h, w), "jitter": torch.rand(b, t, 2) - 0.5}


@pytest.mark.parametrize("kw", [
    {},                                                   # default: all [Ours] switches on
    {"jitter_mode": "none", "jitter_channels": False, "use_depth_mask": False},   # closer to Mercier
    {"base_channels": 16, "num_blocks": 1, "recurrent_channels": 2},
])
def test_forward_shapes_all_switches(kw):
    model = NSSModel(**kw)
    out, state, aux = model(_random_clip(), return_aux=True)
    assert out.shape == (2, 3, 3, 16, 24)
    assert state.hist_rgb.shape == (2, 3, 16, 24) and state.hist_feat.shape[1] == model.feat_ch
    assert len(aux) == 3 and aux[0]["alpha"].shape == (2, 1, 16, 24)
    assert torch.isfinite(out).all()


def test_first_frame_has_no_valid_history():
    _, _, aux = NSSModel()(_random_clip(), return_aux=True)
    assert aux[0]["valid"].sum() == 0


def test_gradients_flow_through_time():
    """Loss on the LAST frame must reach the first frame's input via the recurrent history."""
    clip = _random_clip()
    clip["color"].requires_grad_(True)
    out, _ = NSSModel()(clip)
    out[:, -1].sum().backward()
    assert clip["color"].grad[:, 0].abs().sum() > 0


def test_switch_changes_network_input():
    clip = _random_clip(t=1)
    frame = {k: clip[k][:, 0] for k in clip}
    on, off = NSSModel(jitter_mode="placement"), NSSModel(jitter_mode="none")
    assert on.place_current(frame)[1].sum() > 0 and off.place_current(frame)[1].sum() == 0


def test_overfit_one_clip(tiny_root):
    """Sanity: the trainer can fit a single mock clip well beyond bicubic."""
    src = MockSource(tiny_root)
    ds = ClipDataset(src, make_windows(src, ["tiny"]), clip_len=4, crop_hr=32, random_crop=False)
    ds.starts = ds.starts[16:17]                       # one clip in the moving segment
    loader = DataLoader(ds, batch_size=1)
    section = {"lr": 3e-3, "amp": False, "warmup_frames": 1, "log_every": 10**9, "val_every": 10**9}
    trainer = SupervisedTrainer(NSSModel(), loader, None, section,
                                run_dir=tiny_root / "run_overfit", device="cpu")
    clip = next(iter(loader))
    with torch.no_grad():
        before = float(psnr(trainer.model(clip)[0][:, 1:], clip["hr"][:, 1:]))
    for _ in range(150):
        trainer.train_step(clip)
    with torch.no_grad():
        after = float(psnr(trainer.model(clip)[0][:, 1:], clip["hr"][:, 1:]))
    assert after > before + 3, (before, after)


def test_validate_streaming_matches_unrolled(tiny_root):
    """validate() streams frames through model.step; it must equal unrolling the whole clip."""
    from src.eval.baselines import bicubic_upsample
    src = MockSource(tiny_root)
    ds = ClipDataset(src, make_windows(src, ["tiny"]), clip_len=5, crop_hr=None, random_crop=False)
    ds.starts = ds.starts[::8]
    loader = DataLoader(ds, batch_size=2)
    section = {"lr": 1e-4, "amp": False, "warmup_frames": 1}
    torch.manual_seed(0)
    trainer = SupervisedTrainer(NSSModel(), None, loader, section, run_dir=tiny_root / "run_val", device="cpu")
    got = trainer.validate()
    ref_m, ref_b = [], []
    with torch.no_grad():
        for clip in loader:
            out, _ = trainer.model(clip)
            ref_m.append(psnr(out[:, 1:], clip["hr"][:, 1:], reduce=False).flatten())
            ref_b.append(psnr(bicubic_upsample(clip["color"][:, 1:]), clip["hr"][:, 1:], reduce=False).flatten())
    assert got["val_psnr"] == pytest.approx(float(torch.cat(ref_m).mean()), abs=1e-4)
    assert got["val_psnr_bicubic"] == pytest.approx(float(torch.cat(ref_b).mean()), abs=1e-4)
