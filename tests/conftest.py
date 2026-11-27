"""Shared pytest fixtures."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.mock import MockScene, MockSceneParams  # noqa: E402

# Tiny mock scene: frames 0-15 static, 16-23 moving (camera pan + independently moving disc).
TINY_PARAMS = MockSceneParams("tiny", seed=5, lr_h=24, lr_w=40, num_frames=24, stationary=(0, 16))


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    """Write the tiny scene in the same layout as scripts/make_mock_data.py; return the root."""
    root = tmp_path_factory.mktemp("mock")
    p = TINY_PARAMS
    frames = [MockScene(p).render_frame(t, hr_supersample=4) for t in range(p.num_frames)]
    d = root / p.name
    d.mkdir()
    for k in ("color", "depth", "mv", "hr"):
        np.save(d / f"{k}.npy", np.stack([f[k] for f in frames]))
    (d / "meta.json").write_text(json.dumps(dict(
        segments=[[0, p.num_frames]], stationary_segments=[list(p.stationary)],
        jitter=[f["jitter"].tolist() for f in frames])))
    return root
