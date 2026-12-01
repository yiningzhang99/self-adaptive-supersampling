# Week 1–2 tasks for A (data) and B (evaluation)

Owner of this plan: C (project lead). Deadline for the whole project: **Dec 16**. All
experiments must finish by **Dec 13**, so the dates below are tight on purpose.

Read first: [README.md](../README.md) (setup), [docs/interface.md](interface.md) (data format,
coordinates, shapes). Run `python scripts/make_mock_data.py` and `pytest -q` once to check your setup.

---

## 0. Rules for everyone

1. **Work on a branch, merge through a pull request.** Branch names: `a/<task>`, `b/<task>`.
   `pytest -q` must pass before you open the PR. C reviews and merges. Do not push to `main`.
2. **Data and checkpoints never go into git** (`data/`, `runs/`, `*.pt`, `*.npy`, `*.exr` are ignored).
   Do not commit QRISP files or anything derived from them. Small numeric results (JSON / CSV)
   may go into git; images and videos go to `outputs/` (git-ignored).
3. **Conventions only in `src/data/conventions.py`.** Never hardcode MV signs/units, depth encoding,
   jitter format or color range anywhere else. If you need a new convention, add a field there.
4. **Never use test-scene HR references** for anything except final scoring (no tuning, no
   early stopping, no checkpoint selection on them).
5. **Do not copy code.** Reuse `src/geometry/` and `src/eval/`. If a shared function needs to change
   (`src/geometry/`, `src/models/`, `src/data/dataset.py`), tell C first.
6. **Comments and docstrings in English.** Each public function: purpose, inputs (names + shapes),
   outputs (names + shapes).
7. Add a test in `tests/` for every new function you write (mock data is available as the
   `tiny_root` fixture in `tests/conftest.py`).

---

## 1. What already exists (use these, do not rewrite)

```python
from src.config import load_config               # cfg = load_config()  (default.yaml + local.yaml)
from src.data.sources import make_source         # src = make_source(cfg) -> MockSource / QrispSource
from src.data.dataset import ClipDataset, make_windows, split_windows
from src.data.conventions import Conventions, QRISP, halton_jitter, to_canonical_*  # raw -> canonical
from src.geometry import (
    lr_sample_positions,   # (jitter (B,2), h, w) -> pos_lr (B,2,h,w): where each LR sample lies
    accumulate_to_hr,      # (values, pos_lr, scale, H, W) -> sums (B,C,H,W), counts (B,1,H,W)
    place_samples,         # (color, jitter, scale) -> placed (B,C,H,W), mask (B,1,H,W)
    gather_containing,     # (img_hr, pos_lr, scale) -> values at the HR pixel containing pos
    upsample_mv,           # (mv_lr (B,2,h,w), scale) -> mv_hr (B,2,H,W) in HR pixels
    backward_warp,         # (img_prev, mv, mode) -> warped, inside ; out(p) = prev(p + mv(p))
    history_validity,      # (depth_cur_lr, depth_prev_lr, mv_hr, scale, rel_thr) -> valid (B,1,H,W)
    trace_to_past,         # (pos_k, k, t, mv (B,T,2,h,w), depth (B,T,1,h,w)) -> pos_t (B,2,h,w), valid (B,1,h,w); k > t
    project_future,        # (pred_hr_t, clip, t, k, scale) -> P_{k->t}(H_t) (B,3,h,w), V_{k->t} (B,1,h,w)
)
from src.checks.dynamic_signal import (
    load_clip,             # (source, scene, start, length, hr_at) -> clip dict with batch axis 1
    accumulate_future,     # (clip, t, ks, scale) -> avg (B,3,H,W), counts (B,1,H,W), valid_frac
    dynamic_signal,        # (source, scene, t, num_future, variant) -> {psnr, coverage, spp, valid_frac}
)
from src.models.nss import NSSModel              # model = NSSModel.from_config(cfg); out, state = model(clip)
from src.eval.metrics import psnr                # (pred, target) in [0,1]
from src.eval.baselines import bicubic_upsample  # (color (...,3,h,w), scale) -> (...,3,H,W)
```

`tests/test_geometry.py::test_warp_check_on_mock` and `tests/test_data.py::_static_accumulate` are
working examples of a warp check and a static accumulation on mock data. Start from them.

---

## 2. A — Data

Goal: real QRISP frames come out of `make_source(cfg)` in the canonical format, and the warp
check proves the conventions are right. After that, `dataset.name: qrisp` in the config is the
only change needed for the model to train on real data.

### A1. Download QRISP  (start today; downloads are slow)
- Register with your own Qualcomm OneID: https://www.qualcomm.com/developer/software/qualcomm-rasterized-images-dataset
- Order: the **3 test scenes** first, then 3–4 training scenes, then the rest.
- Extract under `data/qrisp/` (git-ignored). Only the 2× data (540p inputs, 1080p enhanced
  references) is needed; skip 360p/270p if the archives allow it.
- Done when: test scenes + ≥3 training scenes are on disk; post the directory tree in the PR.

### A2. Inspect formats → `docs/data_conventions.md`
Fill every row of the table with a value **and evidence** (script name + what you saw).
Hints from the paper's Annex A (verify, do not trust):
- color: 8-bit RGBA PNG (sRGB or linear?);
- motion vectors: 16-bit EXR, **vertical in channel 0, horizontal in channel 1**, range [−1, 1],
  scale by the number of pixels, **y up**; which resolution's pixel count? jitter included?
- depth: 32-bit z packed into an 8-bit RGBA PNG, `d = R/255 + G/255² + B/255³ + A/255⁴`,
  0 = near, 1 = far (non-linear);
- jitter: per-segment JSON with camera parameters and per-frame jitter (units? sign?), plus near/far.
- Also record: stationary-camera segments (frame ranges), test segment boundaries.

### A3. Fill `conventions.QRISP` and add missing conversions — `src/data/conventions.py`
- Set every verified field of `QRISP = Conventions(...)`.
- The current converters do not cover everything QRISP needs. Add fields + code, e.g.
  `mv_channel_order` ('xy' / 'yx'), a depth encoding `'packed_rgba'` plus linearization to view
  depth using near/far from the JSON, jitter units if not LR pixels.
- Add tests in `tests/test_data.py` for each new conversion (small synthetic arrays).
- Done when: no QRISP field is `None`, all conversions tested.

### A4. `QrispSource` — `src/data/sources.py`
Implement the stub. Required methods (see the `FrameSource` docstrings and `docs/interface.md`):

| Method | Returns |
|---|---|
| `scenes()` | list of scene names |
| `segments(scene)` | `[(start, end), ...]` contiguous frame ranges (30-frame training clips, 300-frame test segments) |
| `stationary_segments(scene)` | `[(start, end), ...]` static-camera ranges |
| `load_frame(scene, idx, with_hr=True)` | dict `color (3,h,w)`, `depth (1,h,w)`, `mv (2,h,w)`, `jitter (2,)`, `hr (3,H,W)` as `torch.float32`, **canonical** (convert only via `to_canonical_*`) |

- Frame indices: choose one global index scheme per scene and document it in the docstring.
- EXR reading: e.g. `cv2` with `OPENCV_IO_ENABLE_OPENEXR=1` or `imageio`; add any new package to
  `requirements.txt`.
- Done when: `ClipDataset` over `QrispSource` returns correctly shaped clips; a test loads one
  frame if `data/qrisp` exists (skip the test otherwise with `pytest.skip`).

### A5. Warp check — `src/checks/warp_check.py` + `scripts/run_warp_check.py`
Model-free check that MVs are decoded correctly (CLAUDE.md week-1 exit condition).
- For frames t in static and moving segments: `mv_hr = upsample_mv(mv_t, 2)`,
  `valid = history_validity(depth_t, depth_{t-1}, mv_hr, 2)`,
  warp `hr_{t-1}` with `backward_warp(..., mv_hr)`; PSNR vs `hr_t` on valid pixels.
- Report three variants per frame: correct MVs, negated MVs, zero MVs (as in
  `test_warp_check_on_mock`). Output a small table per scene (print + CSV in `runs/checks/`).
- Done when: correct ≫ negated and correct ≫ zero on moving segments, and correct is near-lossless
  on static segments. If not, fix the conventions (A3), not the check.
- Mock reference: correct 34–39 dB, negated 14–19 dB, zero 17–22 dB.

### A6. Crop cache (after A4) — `src/data/cache.py` + `scripts/build_cache.py`
PNG/EXR decoding will be the training bottleneck. Pre-extract training data into memory-mappable
arrays (e.g. per-clip `.npy` in canonical format, color as float16) and expose them through a
`CachedSource(FrameSource)` with the same interface, so trainers do not change.
- Done when: `scripts/train.py` runs on the cache and data loading is not the bottleneck
  (compare `sec_per_step` with `scripts/benchmark.py`).

### A7. Benchmark on the RTX 5070
`python scripts/benchmark.py` and `python scripts/benchmark.py --crop 264 --sizes M L --batches 4 8 --clips 8 16`;
paste both tables into the PR.

**A dates:** A1 start now · A2–A3 by **Nov 30** · A4 + A5 by **Dec 1** · A6 by **Dec 2** (pretraining
must start by Dec 2 to have a checkpoint on Dec 3).

---

## 3. B — Evaluation, baseline, signal check

Goal: one command scores any method exactly as the protocol requires (CLAUDE.md §5), and the
static signal check confirms the method's premise. Develop everything on mock data now; switch
to QRISP when A4 lands.

### B1. Metrics — `src/eval/metrics.py`
- Keep `psnr`; add `ssim(pred, target)` and `lpips(pred, target)` (package `lpips`, AlexNet,
  load the network once and cache it).
- Same inputs for all: `(..., 3, H, W)` in [0, 1]; clamp predictions.
- **Color space:** metrics must be computed in one fixed space for all methods. Add a single
  function `to_metric_space(img)` and use it everywhere; what it does (identity or linear→sRGB)
  is decided once A2 knows QRISP's color space — leave a TODO until then.
- Tests: identical images → PSNR = inf/large, SSIM = 1, LPIPS ≈ 0; noise lowers all.

**B1 进度（11/28，分支 `b/metrics`）：已完成**
- `src/eval/metrics.py`：新增 `ssim`、`lpips`（AlexNet，每个设备只加载一次）和 `to_metric_space`，`psnr` 保留。
- 指标统一在 **sRGB** 下计算（QRISP 原图是 sRGB），每个指标在函数内部自己做转换。要改只需改 `METRIC_SPACE`。B3 在 QRISP 上用论文的 29.51 dB 验证：sRGB 下低 3 dB，linear 且按场景平均时吻合（29.2–30.0），由 C 决定用哪个（见 B3）。新增 `srgb_to_linear`。
- 注意：Stage 1 的 `val_psnr` 现在也是 sRGB，在 mock 上比 linear 高 1–2 dB。
- 测试：`tests/test_metrics.py`，SSIM 和 skimage 的误差 < 1e-4。

### B2. Evaluation runner — `src/eval/runner.py` + `scripts/evaluate.py`
```
python scripts/evaluate.py --method bicubic                       --split test --frames second_half
python scripts/evaluate.py --method nss --checkpoint runs/X/best.pt --split test --frames second_half
python scripts/evaluate.py --method bicubic --split test --frames full     # sanity check vs 29.51 dB
```
- `--split` reads scene lists from `configs/default.yaml` (`source_train`, `adapt_dev`, `test`).
- For NSS models: run the model **through the whole segment from its first frame** (it is
  recurrent; the first half is LR input only, allowed), and **score only frames in the second
  half** (`--frames second_half`; split point = `splits.test_adapt_fraction`).
- Output: per-scene and mean PSNR/SSIM/LPIPS, printed and saved to `runs/eval/<name>.json`, plus
  per-frame PSNR (needed for temporal plots).
- Design for reuse: a method is anything that maps a segment's frames to HR outputs; bicubic,
  pretrained, adapted and oracle models must all go through the same scoring code.

**B2 进度（11/28，分支 `b/runner`）：已完成**
- `src/eval/runner.py` 加 `scripts/evaluate.py`。一个 method 只需实现 `reset(scene)` 和 `step(frame)`，已有 `BicubicMethod` 和 `NSSMethod`；checkpoint 路径可以带 `{scene}`，用于每个场景单独的 adapted / oracle 模型。
- 逐帧流式处理，内存不随段长增加。循环模型从段首开始跑，**只有要打分的帧才读取 HR**，前半段读不到 HR（有测试验证）。
- 输出每个场景的结果、按场景平均、按帧平均，以及逐帧 PSNR/SSIM/LPIPS，存到 `runs/eval/<name>.json`。
- 测试：`tests/test_eval_runner.py`。设备默认 cuda，没有就用 cpu（MPS 不支持 warp 用的 border padding）。bicubic 可以用 `--device mps`（Mac GPU，结果和 cpu 一致，1500 帧 1080p 约 6 分钟，cpu 要 1 小时以上）；NSS 只能用 cuda 或 cpu。

### B3. Bicubic baseline
- Mock now; QRISP when A4 is ready: full test set (target ≈ **29.51 dB**, the paper's number —
  if far off, the loader or evaluation is wrong; tell A and C), then second halves.
- Done when: both numbers are in the PR description and saved JSONs.

**B3 进度（11/28）：mock 上已完成，QRISP 待 A4 合并**
- mock 测试集（mock_scene_3）bicubic：后半段 25.36 dB / SSIM 0.872 / LPIPS 0.028，全部帧 25.37 dB。
- mock 上的 NSS（3000 步，`best.pt` 是第 1000 步）：测试集后半段 28.21 dB，dev 29.09 dB；source val 是 31.98 dB，说明存在泛化差距。全部结果见 `results/mock/`（在 `b/part-b` 分支）。

**B3 进度（11/29）：QRISP 已完成，结果见 `results/qrisp/README.md`**
- 测试集 bicubic（sRGB）：全部帧 **26.46 dB** / SSIM 0.807 / LPIPS 0.207，后半段 25.88 dB。分场景：AbandonedSchool 25.23、SeaPort 23.44、SpaceShipDemo 29.19 dB。
- ⚠️ 比论文的 29.51 低约 3 dB，但不是读取代码的问题：`scripts/run_bicubic_sweep.py` 直接读 PNG，对全部 1500 帧算遍各种输入、插值和打分空间的组合，我们这一组得到的数完全一样（26.46 / 25.88）。用 sRGB 打分时没有任何组合能到 29.51；**改用 linear 打分并按场景平均，得到 29.2–30.0 dB，正好包住 29.51**，说明论文很可能是 linear 打分、按场景平均。**需 C 决定**：保持 sRGB，还是改用 linear（`METRIC_SPACE`）。

### B4. Choose the dev scene — `configs/default.yaml`
- Among the 10 training scenes, pick the one most visually distinct from the other 9 (look at
  frames; optionally compare color/texture statistics). Write the reason in the PR.
- Fill `splits.source_train` (the other 9), `splits.adapt_dev`, `splits.test` with real names.

**B4 进度（11/29）：未开始，等数据**
- 需要全部 10 个训练场景，现在只有 4 个（另外 6 个还没下载：FloodedGrounds、FloodedGroundsBridges、SciFiBase、SunTemple、SunTempleLamps、CB-Apocalypse）。B 的 Mac 暂时用 `configs/local.yaml`（git-ignored）：`source_train` 为现有 4 个，`test` 为 3 个测试场景，`adapt_dev` 为空。

### B5. Static signal check — `src/checks/static_signal.py` + `scripts/run_static_check.py`
The method's premise: averaging jittered LR samples per HR pixel reproduces the reference.
- For each `(s, e)` in `source.stationary_segments(scene)`: for frames s..e−1,
  `pos = lr_sample_positions(jitter, h, w)`, accumulate with `accumulate_to_hr(color, pos, 2, H, W)`
  (sum `sums` and `counts` over frames); average = sums / counts; compare with `hr_s`:
  PSNR on covered pixels, coverage (fraction of HR pixels with ≥1 sample), and mean samples per pixel.
- Controls: repeat with a flipped jitter x / y axis and with zero jitter; the correct convention
  must win by a wide margin.
- Mock reference (16 static frames): correct 36–38 dB, flipped/zero 19–26 dB.
- QRISP stops are ~10 frames: report coverage and samples per pixel, since 10 frames give fewer
  samples than one full Halton cycle.
- Done when: runs on mock with the numbers above; on QRISP as soon as A4 lands.
- Shortcut: `dynamic_signal(source, scene, s, e - s - 1)` on a stationary segment is the same
  accumulation using future frames only (tested in `tests/test_backtrace.py`). Write the static
  check either on top of `accumulate_future` / `apply_variant`, or directly with
  `accumulate_to_hr` as above, but add the flipped-x control there too.

**B5 进度（11/29，分支 `b/part-b`）：mock 和 QRISP 都已完成**
- `src/checks/static_signal.py` 加 `scripts/run_static_check.py --split <split>`：对每个静止段累加 jitter 采样，与 HR 比较（linear RGB，只算有采样的像素），并报告 coverage 和 spp。对照组为 x 翻转、y 翻转和零 jitter。结果写入 `runs/checks/static_<split>.csv`。
- mock 结果（16 帧）：正确 jitter 为 37.8 / 36.1 / 37.2 dB（scene 0 / 1 / 3），对照组 18.7–25.1 dB，coverage 1.0，spp 4.0。
- 测试：`tests/test_static_signal.py`，与 `test_data.py` 的 numpy 实现误差 < 1e-3。
- QRISP（11/29，4 个训练场景，69 个静止段，spp 约 2.5）：正确 jitter 在 69/69 个段里都比 x、y 翻转高（中位数 +3.4 dB），jitter 约定得到确认。零 jitter 只低 1.0 dB，并在 17 段里反而更高，这些段 PSNR 低（17–23 dB），可能是摄像机停住时有物体在动。

### B7. Dynamic signal check (code exists) — `src/checks/dynamic_signal.py` + `scripts/run_dynamic_check.py`
The premise for moving frames: LR samples of frames t+1 .. t+N, traced back to frame t through
MVs (`trace_to_past`) and filtered by the depth test, average to `hr_t`. This is the model-free
gate before Stage 2. C wrote the code and tests; **B owns it from now on** (runs, reports, extends).
- Run: `python scripts/run_dynamic_check.py --split source_train --num-future 16` (also with
  `--reject-edges`). Output: per target frame, PSNR for the variants `correct`, `negated_mv`,
  `zero_mv`, `flip_mv_y`, `flip_jitter_y`, plus coverage, samples per covered pixel (spp) and
  fraction of samples kept by the validity test. CSV in `runs/checks/`.
- Mock reference (N = 16): correct 30–34 dB; negated / zero / flipped MV 13–17 dB; flipped
  jitter 21–30 dB. Correct grows with N (N=4: 28.7, 16: 33.5, 40: 35.3 dB on mock_scene_0),
  i.e. the gap to the static 36–38 dB is sampling noise, not bias. Traced positions match the
  analytic motion to < 1e-4 px.
- Coverage can be low for small N: camera motion can push the samples of several consecutive
  frames into the same HR sub-pixel (mock_scene_0: coverage 0.28 at N=4). Report it on QRISP.
- On QRISP: run once A4 + A5 pass. Done when correct ≫ all wrong variants on moving segments of
  the source scenes; put the table in the PR and tell C the numbers (they decide whether Stage 2
  goes ahead).

**B7 进度（11/29）：mock 和 QRISP 都已跑，代码未改；N 等 C 决定**
- `--num-future 16`（mock_scene_0/1，每个 scene 4 个目标帧）：正确 30.9–32.7 dB，negated / zero / flip MV 13.3–16.9 dB，flip jitter 23.3–27.6 dB，coverage 0.72–0.97，kept 0.91–0.93。与参考值吻合。
- `--reject-edges`：正确 31.2–33.4 dB（+0–0.7 dB），kept 0.89–0.91。
- ⚠️ **QRISP 问题（需 C 决定）**：`target_frames` 要求 t..t+N 中没有静止帧。QRISP 训练段只有 30 帧，并且有静止段，所以 N=16 时 SunTempleBush、ScifiBaseNightStartStop（静止 9–19）和 ScifiBaseStartStop 一个目标帧都没有，只有 ScifiFacility 能跑。用 QRISP 段结构模拟：静止 9–19 时，N≤10 才有目标帧；ScifiBaseStartStop 需要 N≤8。可选方案：在 QRISP 上用 N=8，或者允许窗口里包含静止帧。
- **QRISP 实跑（11/29）**：N=16 只有 ScifiFacility 有 40 个目标帧，正确 24.5 dB，错误 MV 13.6–14.8，翻转 jitter 22.6；N=8 时 4 个场景共 98 个目标帧，正确 24.7–29.5 dB，在 97/98 帧里赢过所有错误变体（错误 MV 低 8–11 dB，翻转 jitter 低 1.2–2.2 dB）。约定得到确认。加 `--reject-edges` 后正确 +0.3–4.6 dB，coverage 下降。
- ⚠️ coverage 0.4–0.6、kept 0.4–0.7，比 mock 低很多（0.72–0.97 / 0.91–0.93），即不到一半的 HR 像素有目标。详见 `results/qrisp/README.md`。

### B6. Visualization — `src/viz/`
- Starting point: `scripts/compare_frames.py` (temporary, written by C) already draws LR input |
  bicubic | NSS | HR with zoomed crops, error maps, alpha / valid masks, per-frame PSNR and a GIF
  into `outputs/compare/`. Limits: mock data only, one model, GIF only. Build B6 on top of it,
  then delete the script once `src/viz/` covers it.
- `crops.py`: given a frame index and a box, save a grid of zoomed crops
  (bicubic | pretrained | adapted | reference), nearest-neighbour zoom.
- `video.py`: side-by-side mp4 of two or more methods over a segment (`imageio`).
- Mask view: show `alpha` and `valid` from `model(clip, return_aux=True)` as images.

**B6 进度（11/28，分支 `b/viz`）：已完成**
- `src/viz/`：`crops.py`（放大对比图，可加 LR 输入）、`video.py`（多个方法并排的 mp4 或 GIF，逐帧写入，宽度超过 3840 时自动缩小）、`masks.py`（输出、误差图、alpha、valid、placed samples）、`plots.py`（从 runner JSON 画逐帧 PSNR）。
- 命令行：`scripts/visualize.py crops|video|masks|psnr-plot`；method 写成 `-m bicubic` 或 `-m 名字=路径.pt`，路径可以带 `{scene}`。图按 sRGB 显示，和打分用的色彩空间一致。
- `scripts/compare_frames.py` 已删除（功能已被覆盖）；`requirements.txt` 新增 `imageio-ffmpeg`。
- mock 的评估 JSON 和检查 CSV 提交在 `results/mock/`。图和视频不进 git，用 README 里的 `scripts/visualize.py` 命令重新生成到 `outputs/viz/`。测试：`tests/test_viz.py`。
- QRISP 上的图要等 C 训好 QRISP 的 NSS checkpoint，代码不用改，命令照用。

**B 总结（11/29，全部在 `b/part-b`，PR #10）**
- 已完成：B1、B2、B6；B3、B5、B7 在 mock 和 QRISP 上都已跑完。数字在 `results/mock/` 和 `results/qrisp/`（只有 JSON/CSV）。
- QRISP 已下载到 B 的 Mac：3 个测试场景和 A 已有的 4 个训练场景，只解压了 540p 和 1080p，`data/qrisp/` 共 52 GB，帧数与 A 一致。
- 等 C：① 打分空间用 sRGB 还是 linear（B3）；② B7 在 QRISP 上的 N（16 只有 ScifiFacility 能用，8 四个场景都有）；③ 合并 PR #10；④ QRISP 的 NSS checkpoint（用来评估 NSS 和画图）。
- 等数据：B4 需要剩下的 6 个训练场景。
- 给组员用的：`scripts/extract_qrisp.sh <下载目录>`（合并分卷，跳过 270p 和 360p，解压到 `data/qrisp/`），`configs/local.example.yaml`（复制成 `configs/local.yaml` 即可用 QRISP）。

**B dates:** B1, B2, B5 on mock by **Nov 30** · B3 (QRISP) and B4 within one day of A4 ·
B7 on QRISP within one day of A5 · B6 by **Dec 4**.

---

## 4. Week 2 preview (so you can plan)

| Who | Task |
|---|---|
| A | Pretraining runs on the 5070 (with C's settings); dynamic signal check data support |
| B | Dynamic signal check on QRISP (B7); generalization-gap evaluation on the dev scene; report sections (Data, Evaluation) |
| C | `SelfAdaptTrainer` (Stage 2, on top of `project_future`); pretraining settings; report sections (Method) |

## 5. Who owns which files

| Path | Owner | Others |
|---|---|---|
| `src/data/conventions.py` (QRISP part), `src/data/sources.py` (QrispSource), `src/data/cache.py`, `src/checks/warp_check.py`, `docs/data_conventions.md` | A | read only |
| `src/eval/`, `src/checks/static_signal.py`, `src/checks/dynamic_signal.py`, `scripts/run_dynamic_check.py`, `src/viz/`, `configs/default.yaml` (splits) | B | read only |
| `src/geometry/`, `src/models/`, `src/train/`, `src/adapt/`, `src/data/dataset.py`, `src/data/mock.py` | C | ask C before changing |
