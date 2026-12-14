"""Tests for src/viz (B6): crops, masks, videos, per-frame plots."""
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sources import MockSource  # noqa: E402
from src.eval.runner import BicubicMethod, NSSMethod, evaluate  # noqa: E402
from src.models.nss import NSSModel  # noqa: E402
from src.viz.common import collect, parse_method, segment_of, to_display  # noqa: E402
from src.viz.crops import save_crops  # noqa: E402
from src.viz.masks import save_masks  # noqa: E402
from src.viz.plots import plot_per_frame  # noqa: E402
from src.viz.video import side_by_side_video  # noqa: E402

CFG = {"dataset": {"scale": 2}, "model": {"base_channels": 16, "num_blocks": 1}}


@pytest.fixture(scope="module")
def ckpt(tiny_root):
    run = tiny_root / "run_viz"
    run.mkdir(exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(CFG))
    torch.manual_seed(0)
    torch.save({"model": NSSModel.from_config(CFG).state_dict()}, run / "best.pt")
    return run / "best.pt"


def _methods(ckpt):
    return [BicubicMethod(), NSSMethod(ckpt, device="cpu", name="nss")]


def test_to_display_is_srgb_uint8():
    x = torch.full((3, 4, 5), 0.2140)                    # linear 0.214 ~ sRGB 0.5
    d = to_display(x)
    assert d.shape == (4, 5, 3) and d.dtype == np.uint8 and abs(int(d[0, 0, 0]) - 128) <= 1


def test_parse_method(ckpt):
    assert parse_method("bicubic", CFG).name == "bicubic"
    assert parse_method("base=bicubic", CFG).name == "base"
    m = parse_method(f"pre={ckpt}", CFG)
    assert isinstance(m, NSSMethod) and m.name == "pre"
    assert parse_method(str(ckpt), CFG).name == "run_viz"


def test_collect_matches_evaluate(tiny_root, ckpt):
    """Outputs kept by collect are the same frames the runner scores (lockstep, from segment start)."""
    src = MockSource(tiny_root)
    kept = list(collect(_methods(ckpt), src, "tiny", 0, 24, [20, 23]))
    assert [k[0] for k in kept] == [20, 23] and set(kept[0][2]) == {"bicubic", "nss"}
    res = evaluate(NSSMethod(ckpt, device="cpu"), src, ["tiny"], "second_half", 0.5, ("psnr",),
                   "cpu", verbose=False)
    from src.eval.metrics import psnr
    by_frame = {r["frame"]: r["psnr"] for r in res["per_frame"]}
    assert abs(float(psnr(kept[1][2]["nss"], kept[1][1]["hr"])) - by_frame[23]) < 1e-3
    assert segment_of(src, "tiny", 23) == (0, 24)


def test_crops_and_masks(tiny_root, ckpt):
    src = MockSource(tiny_root)
    out = tiny_root / "viz"
    scores = save_crops(_methods(ckpt), src, "tiny", 20, (8, 10, 16), out / "crops.png", include_lr=True)
    assert set(scores) == {"bicubic", "nss"} and (out / "crops.png").stat().st_size > 0
    paths = save_masks(NSSMethod(ckpt, device="cpu", name="nss"), src, "tiny", [5, 20], out)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    with pytest.raises(ValueError):
        save_masks(BicubicMethod(), src, "tiny", [5], out)


@pytest.mark.parametrize("ext", ["mp4", "gif"])
def test_side_by_side_video(tiny_root, ckpt, ext):
    src = MockSource(tiny_root)
    path = side_by_side_video(_methods(ckpt), src, "tiny", 0, 6, tiny_root / "viz" / f"v.{ext}", fps=5)
    reader = imageio.get_reader(str(path), format="FFMPEG") if ext == "mp4" else imageio.get_reader(str(path))
    frames = [f for f in reader]
    assert len(frames) == 6
    assert frames[0].shape[1] == 3 * 80 and frames[0].shape[0] == 48       # 3 panels of 80x48


def test_plot_per_frame(tiny_root, ckpt):
    src = MockSource(tiny_root)
    a = evaluate(BicubicMethod(), src, ["tiny"], "full", 0.5, ("psnr",), "cpu", verbose=False)
    b = evaluate(NSSMethod(ckpt, device="cpu"), src, ["tiny"], "full", 0.5, ("psnr",), "cpu", verbose=False)
    p = plot_per_frame([a, b], tiny_root / "viz" / "psnr.png", source=src)
    assert p.exists() and p.stat().st_size > 0


def test_segment_gains_and_plot(tmp_path):
    from src.viz.plots import plot_segment_gains, segment_gains

    def res(p0, p1, lp):
        return {"per_frame": [{"scene": "A", "segment": g, "frame": i, "psnr": p, "lpips": lp}
                              for g, p in ((0, p0), (1, p1)) for i in range(2)]}
    pre, ada, ora = res(20, 30, 0.3), [res(21, 30, 0.2), res(23, 29, 0.2)], [res(24, 31, 0.1)]
    assert segment_gains(pre, ada, "psnr") == {("A", 0): pytest.approx(2.0), ("A", 1): pytest.approx(-0.5)}
    assert segment_gains(pre, ada, "lpips")[("A", 0)] == pytest.approx(0.1)      # lower LPIPS = positive gain
    out = plot_segment_gains({"x": {"pretrained": pre, "adapted": ada, "oracle": ora}}, tmp_path / "g.png")
    assert out.stat().st_size > 0
    with pytest.raises(ValueError):
        segment_gains(pre, [{"per_frame": pre["per_frame"][:3]}], "psnr")
