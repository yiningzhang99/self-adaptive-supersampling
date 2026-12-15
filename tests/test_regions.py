"""Tests for the error-by-region analysis and failure figures (B14)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sources import MockSource  # noqa: E402
from src.eval.metrics import to_metric_space  # noqa: E402
from src.eval.regions import (REGIONS, RegionAccumulator, format_region_deltas, format_regions, history_split,  # noqa: E402
                               region_deltas, region_masks, squared_error)
from src.eval.runner import BicubicMethod, scored_range  # noqa: E402
from src.viz.failures import analyze_scene  # noqa: E402

H, W, S = 32, 48, 2


def scene(value=0.2):
    hr = torch.full((1, 3, S * H, S * W), value)
    return hr, torch.zeros(1, 2, H, W), torch.ones(1, 1, H, W)


def test_static_flat_scene_is_smooth():
    hr, mv, d = scene()
    m = region_masks(hr, hr, mv, d, d, S)
    assert m["smooth"].all() and not any(m[r].any() for r in REGIONS if r != "smooth")


def test_each_region_is_detected_and_masks_partition_the_frame():
    prev, mv, d = scene()
    cur = prev.clone()
    cur[..., : S * H // 2, : S * W // 2] = 0.5                 # large bright patch: lighting change
    cur[..., S * H // 2 + 12, :] = 0.8                          # one-pixel line in both frames: detail
    prev = prev.clone()
    prev[..., S * H // 2 + 12, :] = 0.8
    dc = d.clone()
    dc[..., -4:, :] = 5.0                                      # depth jump: disoccluded
    m = region_masks(prev, cur, mv, d, dc, S)
    assert (sum(m[r].int() for r in REGIONS) == 1).all()
    assert m["no_history"][..., -S * 4:, :].all() and m["no_history"].sum() == S * 4 * S * W
    assert m["changed"][0, 0, 5, 5] and not m["changed"][0, 0, 5, -1]
    assert m["detail"][0, 0, S * H // 2 + 12, -5] and not m["changed"][0, 0, S * H // 2 + 12, -5]


def test_accumulator_matches_direct_error():
    hr, mv, d = scene()
    out = hr.clone()
    out[..., 0:4, :] = 0.4
    m = region_masks(hr, hr, mv, d, d, S)
    acc = RegionAccumulator()
    acc.add(m, {"a": squared_error(out, hr)})
    s = acc.summary()
    direct = float((to_metric_space(out) - to_metric_space(hr)).pow(2).mean())
    assert s["methods"]["a"]["smooth"]["mse"] == pytest.approx(direct, rel=1e-4)
    assert s["methods"]["a"]["smooth"]["error_share"] == 1.0 and s["pixel_share"]["smooth"] == 1.0
    assert "–" in format_regions({"x": s})                       # empty regions


def test_analyze_scene_reads_scored_hr_only(tiny_root, tmp_path):
    class Spy(MockSource):
        calls = []

        def load_frame(self, scene, idx, with_hr=True):
            self.calls.append((idx, with_hr))
            return super().load_frame(scene, idx, with_hr)

    src = Spy(tiny_root)
    s, paths = analyze_scene([BicubicMethod()], src, "tiny", "bicubic", tmp_path, verbose=False, crop=32)
    a, b = src.segments("tiny")[0]
    first, _ = scored_range(a, b, "second_half", 0.5)
    assert {i for i, hr in src.calls if hr} == set(range(first, b))
    assert sum(s["pixel_share"].values()) == pytest.approx(1.0)
    assert sum(v["error_share"] for v in s["methods"]["bicubic"].values()) == pytest.approx(1.0)
    assert sum(s["history_split"]["pixel_share"].values()) == pytest.approx(1.0)
    seg = next(iter(s["segments"].values()))
    assert seg["regions"]["pixel_share"] == pytest.approx(s["pixel_share"])          # one segment only
    assert paths and all(p.stat().st_size > 0 for p in paths)
    with pytest.raises(ValueError):
        analyze_scene([BicubicMethod()], src, "tiny", "nss", tmp_path)


def test_depth_rejection_diagnostic_recovers_forward_motion():
    from src.eval.regions import rejection_masks
    from src.geometry import history_validity
    prev = torch.full((1, 1, H, W), 20.0)
    prev[..., :, :10] = 2.0                                      # near wall
    cur = prev - 0.2                                              # camera moves forward by 0.2
    cur[..., :2, -4:] = 5.0                                       # a true disocclusion
    mv = torch.zeros(1, 2, S * H, S * W)
    m, dz = rejection_masks(cur, prev, mv, S)
    assert dz == pytest.approx(-0.2, abs=1e-5)
    assert (sum(v.int() for v in m.values()) == 1).all()
    assert torch.equal(m["accepted"], history_validity(cur, prev, mv, S) > 0.5)
    assert m["recoverable"][..., : S * 10].all() and m["rejected"].sum() == S * 2 * S * 4
    split = history_split(torch.zeros(1, 2, H, W), prev, cur, S)
    assert (sum(v.int() for v in split.values()) == 1).all()
    nh = region_masks(torch.zeros(1, 3, S * H, S * W), torch.zeros(1, 3, S * H, S * W), torch.zeros(1, 2, H, W),
                      prev, cur, S)["no_history"]
    assert torch.equal(split["recoverable"] | split["lost"], nh)


def test_region_deltas_split_the_total_change():
    hr, mv, d = scene()
    m = region_masks(hr, hr, mv, d, d, S)
    m = {"no_history": torch.zeros_like(m["smooth"]), "changed": torch.zeros_like(m["smooth"]),
         "detail": m["smooth"].clone(), "smooth": m["smooth"].clone()}
    m["detail"][..., S * H // 2:, :] = False
    m["smooth"][..., : S * H // 2, :] = False
    a, b = hr.clone(), hr.clone()
    a[...] = 0.25
    b[..., : S * H // 2, :] = 0.3                                # worse on detail
    b[..., S * H // 2:, :] = 0.21                                # better on smooth
    acc = RegionAccumulator()
    acc.add(m, {"a": squared_error(a, hr), "b": squared_error(b, hr)})
    d = region_deltas(acc.summary(), "a", "b")
    assert sum(d[r]["contribution"] for r in ("detail", "smooth")) == pytest.approx(1.0)
    assert d["smooth"]["d_psnr"] > 0 > d["detail"]["d_psnr"]
    assert "[" in format_region_deltas({"all": acc.summary()}, "a", "b")
