# Data interface (team contract)

Everything downstream of a loader (model, geometry, checks, eval, viz) depends only on what
this page describes. If you need to change it, tell the team first, then update this file,
`src/data/conventions.py` and the tests in the same commit.

## 1. Canonical frame

`FrameSource.load_frame(scene, idx, with_hr=True)` returns a dict of `torch.float32` tensors:

| Key | Shape | Meaning |
|---|---|---|
| `color` | `(3, h, w)` | LR color, **linear** RGB, range [0, 1] |
| `depth` | `(1, h, w)` | LR linear view depth, larger = farther |
| `mv` | `(2, h, w)` | LR motion vectors `(dx, dy)` in **LR pixels**, x right, y down, **current → previous**: `prev_pos = cur_pos + mv[cur_pos]`. Jitter **not** included |
| `jitter` | `(2,)` | `(jx, jy)` sample offset from the LR pixel center, LR pixels, x right, y down, in [-0.5, 0.5) |
| `hr` | `(3, H, W)` | HR reference, linear RGB [0, 1]; `H = 2h`, `W = 2w`. Only if `with_hr` |

**Pixel coordinates** are continuous: pixel `(i, j)` (row, col) covers `[j, j+1) × [i, i+1)`,
center `(j+0.5, i+0.5)`. The LR sample of pixel `(i, j)` in frame t lies at
`(j + 0.5 + jx_t, i + 0.5 + jy_t)` in LR coords, i.e. 2× that in HR coords.
At 2× it falls in HR pixel `(floor(2i + 1 + 2jy), floor(2j + 1 + 2jx))`.

For QRISP, how raw files map to this format is TBD (A): see `docs/data_conventions.md`.
Conventions not yet verified are `None` in `src/data/conventions.py` and raise if used.

## 2. Frame sources

```python
from src.config import load_config
from src.data.sources import make_source
cfg = load_config()                 # configs/default.yaml (+ configs/local.yaml)
src = make_source(cfg)              # MockSource or QrispSource, by cfg["dataset"]["name"]
src.scenes()                        # ['mock_scene_0', ...]
src.segments(scene)                 # [(start, end), ...] contiguous ranges; clips never cross them
src.stationary_segments(scene)      # [(start, end), ...] static camera (static signal check)
src.load_frame(scene, idx)          # canonical dict above
```

`QrispSource` (A) must implement `scenes`, `segments`, `load_frame` and
`stationary_segments`, and do all raw→canonical conversion through `src/data/conventions.py`.

## 3. Clips and batches

`ClipDataset(source, windows, clip_len, crop_hr=None, with_hr=True, random_crop=True)`
returns `clip_len` consecutive frames stacked on a leading T axis; a DataLoader adds B:

| Key | Batched shape |
|---|---|
| `color` | `(B, T, 3, h, w)` |
| `depth` | `(B, T, 1, h, w)` |
| `mv` | `(B, T, 2, h, w)` |
| `jitter` | `(B, T, 2)` |
| `hr` | `(B, T, 3, H, W)` |
| `scene`, `start` | list of str / tensor of int |

HR crop origins are multiples of 2, so the LR crop covers exactly the same area; jitter and
MVs are relative quantities and stay valid after cropping. No flip/rotation augmentation
(it would require changing MV and jitter signs).

`make_windows(source, scenes, window_len)` splits segments into windows;
`split_windows(windows, val_fraction, seed)` gives the 80/20 train/val split.

## 4. Mock data

`python scripts/make_mock_data.py` (~1 min) writes 4 scenes to `data/mock/`
(LR 96×128 → HR 192×256, 64 frames each, frames 0–15 stationary). Ground truth is exact:

* LR = point samples at the Halton(2,3) jittered positions (cycle 16, index `t % 16 + 1`),
* HR = box filter (8×8 supersampling) over each HR pixel,
* background pans with the camera, a foreground disc moves independently and is closer,
  so motion vectors differ per object and disocclusions exist.

Reference numbers on mock data (use them to sanity-check your code):

| Check | Expected |
|---|---|
| Bicubic vs HR | ≈ 25–27 dB |
| Static accumulation (frames 0–15), correct jitter | ≈ 36–38 dB |
| Static accumulation with a flipped jitter axis / no jitter | ≈ 19–26 dB |

Splits for mock data live in `configs/default.yaml`: scenes 0–1 source, 2 dev, 3 test.
