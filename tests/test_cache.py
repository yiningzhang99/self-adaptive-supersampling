"""Tests for the frame cache (A6): CachedSource must reproduce its source frame by frame.
Run: pytest -q"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.cache import CachedSource, build_cache  # noqa: E402
from src.data.dataset import ClipDataset, make_windows  # noqa: E402
from src.data.sources import MockSource, make_source  # noqa: E402


@pytest.fixture(scope="module")
def cached(tiny_root, tmp_path_factory):
    src = MockSource(tiny_root)
    root = tmp_path_factory.mktemp("cache")
    build_cache(src, src.scenes(), root)
    return src, CachedSource(root), root


def test_cache_matches_source(cached):
    src, cache, _ = cached
    assert cache.scenes() == src.scenes() and cache.conventions is src.conventions
    sc = "tiny"
    assert cache.segments(sc) == src.segments(sc)
    assert cache.stationary_segments(sc) == src.stationary_segments(sc)
    for idx in (0, 7, 20, 23):
        a, b = src.load_frame(sc, idx), cache.load_frame(sc, idx)
        assert a.keys() == b.keys() and all(b[k].dtype == torch.float32 for k in b)
        for k in ("depth", "mv", "jitter"):                 # stored exactly
            assert torch.equal(a[k], b[k]), k
        for k in ("color", "hr"):                           # float16 storage
            assert torch.allclose(a[k], b[k], atol=1e-3, rtol=1e-3), k
    assert "hr" not in cache.load_frame(sc, 3, with_hr=False)
    with pytest.raises(IndexError):
        cache.load_frame(sc, 24)
    with pytest.raises(KeyError):
        cache.load_frame("nope", 0)


def test_cache_clip_dataset_and_rebuild_skip(cached, capsys):
    src, cache, root = cached
    ds = ClipDataset(cache, make_windows(cache, ["tiny"], 8), clip_len=4, crop_hr=16, random_crop=False)
    ref = ClipDataset(src, make_windows(src, ["tiny"], 8), clip_len=4, crop_hr=16, random_crop=False)
    assert len(ds) == len(ref)
    a, b = ds[5], ref[5]
    assert a["color"].shape == b["color"].shape == (4, 3, 8, 8) and torch.equal(a["mv"], b["mv"])
    build_cache(src, ["tiny"], root)                         # complete scene -> skipped
    assert "already cached" in capsys.readouterr().out


def test_load_crop_equals_cropped_frame(cached):
    _, cache, _ = cached
    full = cache.load_frame("tiny", 20)
    crop = cache.load_crop("tiny", 20, y0=3, x0=5, size=8)
    for k in ("color", "depth", "mv"):
        assert torch.equal(crop[k], full[k][:, 3:11, 5:13]), k
    assert torch.equal(crop["hr"], full["hr"][:, 6:22, 10:26]) and torch.equal(crop["jitter"], full["jitter"])


def test_cache_pickles_without_arrays(cached):
    import pickle
    _, cache, _ = cached
    cache.load_frame("tiny", 3)                              # opens memory maps
    clone = pickle.loads(pickle.dumps(cache))
    assert clone._arrays == {} and torch.equal(clone.load_frame("tiny", 3)["mv"], cache.load_frame("tiny", 3)["mv"])


def test_make_source_qrisp_cache(cached):
    _, _, root = cached
    cfg = {"dataset": {"name": "qrisp_cache"}, "paths": {"cache_root": str(root), "data_root": "unused"}}
    assert isinstance(make_source(cfg), CachedSource)


def test_random_crop_clips_identical_with_and_without_load_crop(cached):
    """ClipDataset reads only the crop window from the cache (load_crop); clips must equal the
    crop-after-load path of MockSource with the same seed (same starts and windows)."""
    src, cache, _ = cached
    kw = dict(clip_len=3, crop_hr=16, random_crop=True, samples_per_epoch=5, seed=7)
    ds = ClipDataset(cache, make_windows(cache, ["tiny"], 8), **kw)
    ref = ClipDataset(src, make_windows(src, ["tiny"], 8), **kw)
    for i in range(5):
        a, b = ds[i], ref[i]
        assert a["start"] == b["start"]
        for k in ("depth", "mv", "jitter"):
            assert torch.equal(a[k], b[k]), k
        for k in ("color", "hr"):
            assert torch.allclose(a[k], b[k], atol=1e-3), k
