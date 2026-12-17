# Team tasks (A: data / baseline, B: evaluation, C: model / Stage 2)

> **Current plan: §5 (Week 3 and delivery).** Week 2 (§4) and the week-1 task specs (§2, §3) are
> kept for reference, with status notes.
> **A and C: please check [Open requests from B (Dec 14)](#open-requests-from-b-dec-14)** (tick a box when done).

Owner of this plan: C (project lead). Deadline for the whole project: **Dec 20** (extended; was Dec 16). Team target (Dec 14):
**experiments and code finished by Dec 16, full report draft by Dec 17**, then only polishing.

Read first: [README.md](../README.md) (setup), [docs/interface.md](interface.md) (data format,
coordinates, shapes). Run `python scripts/make_mock_data.py` and `pytest -q` once to check your setup.

---

## 0. Rules for everyone

1. **Work on a branch, merge through a pull request.** Branch names: `a/<task>`, `b/<task>`.
   `pytest -q` must pass before you open the PR. C reviews and merges. Do not push to `main`.
2. **Data and checkpoints never go into git** (`data/`, `runs/`, `*.pt`, `*.npy`, `*.exr` are ignored).
   Exceptions agreed by the team: the H1 checkpoint `results/qrisp/a10/best.pt` (Dec 7) and the H3
   seed-0 test checkpoints in `results/qrisp/h3/checkpoints_s0/` (Dec 15), 0.5 MB each.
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
from src.config import load_config               # cfg = load_config("configs/qrisp.yaml")  (default + qrisp + local)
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
from src.eval.metrics import psnr, ssim, lpips   # (pred, target) in [0,1], scored in sRGB
from src.eval.runner import scored_range         # frames scored on a segment (second half)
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

**B1 status (Nov 28): done**
- `src/eval/metrics.py`: added `ssim`, `lpips` (AlexNet, loaded once per device), `to_metric_space`
  and `srgb_to_linear`; `psnr` kept.
- All metrics are computed in **sRGB** (QRISP images are sRGB); each metric converts internally,
  switch via `METRIC_SPACE`. Decision on the paper mismatch: see B3.
- Note: Stage 1 `val_psnr` is now sRGB too (1–2 dB higher than linear on mock).
- Tests: `tests/test_metrics.py` (SSIM matches skimage to < 1e-4).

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

**B2 status (Nov 28): done**
- `src/eval/runner.py` + `scripts/evaluate.py`. A method implements `reset(scene)` and
  `step(frame)`; `BicubicMethod` and `NSSMethod` exist. Checkpoint paths may contain `{scene}`
  (per-scene adapted / oracle models).
- Frames are streamed (memory does not grow with segment length). Recurrent models run from the
  segment start; **HR is loaded only for scored frames**, never for the first half (tested).
  `scored_range(...)` defines the scored frames; Stage 2 reuses it for the half split.
- Output: per scene, mean over scenes, mean over frames, and per-frame PSNR/SSIM/LPIPS in
  `runs/eval/<name>.json`.
- Tests: `tests/test_eval_runner.py`. Device: cuda, else cpu (MPS lacks the border padding used by
  the warp). Bicubic also runs with `--device mps` (same numbers; 1500 frames at 1080p in ~6 min vs
  >1 h on cpu); NSS needs cuda or cpu.

### B3. Bicubic baseline
- Mock now; QRISP when A4 is ready: full test set (target ≈ **29.51 dB**, the paper's number —
  if far off, the loader or evaluation is wrong; tell A and C), then second halves.
- Done when: both numbers are in the PR description and saved JSONs.

**B3 status (Nov 29): done on mock and QRISP** (numbers: `results/mock/`, `results/qrisp/README.md`)
- Mock test (mock_scene_3), bicubic: second half 25.36 dB / SSIM 0.872 / LPIPS 0.028; full 25.37 dB.
  Mock NSS (3000 steps, `best.pt` = step 1000): test second half 28.21 dB, dev 29.09 dB, source
  val 31.98 dB, so there is a generalization gap.
- QRISP test, bicubic (sRGB): full **26.46 dB** / SSIM 0.807 / LPIPS 0.207; second half 25.88 dB.
  Per scene (full): AbandonedSchool 25.23, SeaPort 23.45, SpaceShipDemo 29.19 dB.
- ~3 dB below the paper's 29.51, **not a loader bug**: `scripts/run_bicubic_sweep.py` recomputes
  PSNR straight from the PNGs for all 1500 test frames under every input folder × interpolation
  space × metric space and reproduces 26.46 / 25.88 exactly. No sRGB setting reaches 29.51;
  **linear-RGB PSNR averaged over the 3 scenes gives 29.2–30.0 dB**, bracketing the paper, which
  most likely scored in linear RGB, mean over scenes.
- **Decision (C, Dec 1):** the main table stays in **sRGB** (standard for 8-bit images; LPIPS needs
  sRGB). The runner additionally reports **linear-RGB PSNR, mean over scenes**, used only to
  compare with the paper. All methods and Gap Closed use the sRGB numbers. → task B8.

### B4. Choose the dev scene — `configs/default.yaml`
- Among the 10 training scenes, pick the one most visually distinct from the other 9 (look at
  frames; optionally compare color/texture statistics). Write the reason in the PR.
- Fill `splits.source_train` (the other 9), `splits.adapt_dev`, `splits.test` with real names.

**B4 status (Nov 29): waiting for data**
- Needs all 10 training scenes; 4 are on disk. Missing: FloodedGrounds, FloodedGroundsBridges,
  SciFiBase, SunTemple, SunTempleLamps, CB-Apocalypse.
- Until then use the **provisional split in `configs/qrisp.yaml`** (`--config configs/qrisp.yaml`):
  source = ScifiFacility, ScifiBaseStartStop, ScifiBaseNightStartStop; dev = SunTempleBush (the
  only non-sci-fi scene of the four); test = the 3 test scenes. B4 replaces it with the final split.
- Dec 1: replaced, see "B4 status (Dec 1)" in section 4 (dev = ScifiFacility).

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

**B5 status (Nov 29): done on mock and QRISP**
- `src/checks/static_signal.py` + `scripts/run_static_check.py --split <split>`: accumulates the
  jittered samples of each stationary range and compares with HR (linear RGB, covered pixels),
  reporting coverage and spp. Controls: flipped x, flipped y, zero jitter. CSV:
  `runs/checks/static_<split>.csv`.
- Mock (16 frames): correct 37.8 / 36.1 / 37.2 dB (scenes 0 / 1 / 3), controls 18.7–25.1 dB,
  coverage 1.0, spp 4.0. Tests: `tests/test_static_signal.py` (matches the numpy version in
  `test_data.py` to < 1e-3).
- QRISP (4 training scenes, 69 stationary ranges, spp ≈ 2.5): correct beats both flipped axes in
  **69 / 69** ranges (median +3.4 dB), so the jitter convention is confirmed. Zero jitter is only
  1.0 dB lower and wins in 17 ranges, all low-PSNR ones (17–23 dB), most likely objects moving
  while the camera is stopped.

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

**B7 status (Nov 29): done on mock and QRISP; the gate passes**
- Mock, `--num-future 16` (mock_scene_0/1, 4 targets each): correct 30.9–32.7 dB, negated / zero /
  flipped MV 13.3–16.9 dB, flipped jitter 23.3–27.6 dB, coverage 0.72–0.97, kept 0.91–0.93
  (matches the reference). `--reject-edges`: correct 31.2–33.4 dB, kept 0.89–0.91.
- QRISP issue: target frames needed t..t+N free of stationary frames. Training segments are only 30
  frames and contain stops, so with N = 16 only ScifiFacility has targets.
- QRISP runs: N = 16, ScifiFacility only (40 targets): correct 24.5 dB, wrong MV 13.6–14.8,
  flipped jitter 22.6. N = 8, all 4 scenes (98 targets): correct 24.7–29.5 dB, beats every wrong
  variant in **97 / 98** frames (wrong MV 8–11 dB lower, flipped jitter 1.2–2.2 dB lower):
  conventions confirmed. `--reject-edges` adds +0.3–4.6 dB (SunTempleBush 29.1 → 33.7) at the cost
  of coverage.
- Risk for Stage 2: coverage 0.4–0.6 and kept 0.4–0.7, far below mock (0.72–0.97 / 0.91–0.93),
  i.e. fewer than half of the HR pixels get a target.
- **Decision (C, Dec 1):** on QRISP use **N = 8** (now the script default for non-mock datasets);
  `--allow-static` (admits windows with stationary frames, reports `static_frac`) is the fallback.
  Stage 2 treats `reject_edges` as a tunable, default on, tuned on the dev scene only.

### B6. Visualization — `src/viz/`
- Starting point: `scripts/compare_frames.py` (temporary, written by C) already draws LR input |
  bicubic | NSS | HR with zoomed crops, error maps, alpha / valid masks, per-frame PSNR and a GIF
  into `outputs/compare/`. Limits: mock data only, one model, GIF only. Build B6 on top of it,
  then delete the script once `src/viz/` covers it.
- `crops.py`: given a frame index and a box, save a grid of zoomed crops
  (bicubic | pretrained | adapted | reference), nearest-neighbour zoom.
- `video.py`: side-by-side mp4 of two or more methods over a segment (`imageio`).
- Mask view: show `alpha` and `valid` from `model(clip, return_aux=True)` as images.

**B6 status (Nov 28): done**
- `src/viz/`: `crops.py` (zoomed comparison grid, optional LR input), `video.py` (side-by-side mp4
  or GIF, streamed, downscaled above 3840 px wide), `masks.py` (output, error map, alpha, valid,
  placed samples), `plots.py` (per-frame PSNR from runner JSONs).
- CLI: `scripts/visualize.py crops|video|masks|psnr-plot`; methods as `-m bicubic` or
  `-m name=path.pt` (path may contain `{scene}`). Images shown in sRGB, like the metrics.
- `scripts/compare_frames.py` removed (covered by `src/viz/`); `requirements.txt` adds `imageio-ffmpeg`.
- Figures and videos are not committed: regenerate into `outputs/viz/` with the commands in
  README. Tests: `tests/test_viz.py`. QRISP figures need a QRISP NSS checkpoint; no code change.

**B tools for the team:** `scripts/extract_qrisp.sh <download dir>` (merges split archives, skips
270p / 360p, extracts into `data/qrisp/`); `configs/local.example.yaml` (per-machine override).

**B week-1 dates (met):** B1, B2, B5 on mock by Nov 30 · B3 and B7 on QRISP on Nov 29 · B6 on Nov 28.
B4 done on Dec 1 (see section 4).

---

## 4. Week 2 (Nov 30 – Dec 6) — closed; open items carried into §5

**Week 1 outcome.** A1–A6 merged (PRs #1–#5): QRISP loads in the canonical format, the warp
check passes on all 7 scenes, the crop cache works. B1–B3, B5–B7 merged (PR #10). Static and
dynamic signal checks pass on QRISP, so **Stage 2 goes ahead**. Hardware note: B's QRISP copy is
on a Mac (NSS runs on cuda or cpu only), so long trainings run on **A's RTX 5070**.

**Critical path:** A downloads the 6 missing scenes → B4 final split → A pretrains on 9 source
scenes → C runs Stage 2 on the dev scene. If the scenes are not on disk by **Dec 2**, continue
with the provisional split (`configs/qrisp.yaml`) and swap in the final split later.

| Who | Task | Due |
|---|---|---|
| **A** | A8. Download the 6 missing training scenes (FloodedGrounds, FloodedGroundsBridges, SciFiBase, SunTemple, SunTempleLamps, CB-Apocalypse); add them to the cache — **done** | Dec 2 |
| | A7. Benchmark on the 5070 (tables in a PR or the chat) — reported in A's PR | Dec 2 |
| | A9. **Stage 1 trial run** on the provisional split: `python scripts/train.py --config configs/qrisp.yaml` (dataset `qrisp_cache`). Goal: trains on real data and beats bicubic on the dev scene. Send C the `log.jsonl` — **done**, see A9 status below | Dec 2 |
| | A10. **Final pretraining** on the 9 source scenes of B4 (settings from C after A9): `python scripts/train.py --config configs/qrisp.yaml --max-steps 60000 --run-name a10_final`, then share `best.pt` + `log.jsonl` with B and C | Dec 4 |
| **B** | B4. Final dev scene + splits in `configs/default.yaml` (as soon as the 10 scenes exist) — **done Dec 1, PR #12** (split in `configs/qrisp.yaml`) | Dec 2 |
| | B8. Runner: add linear-RGB PSNR, mean over scenes, as an extra field (paper comparison only; see B3 decision) — **done Dec 1, PR #11** | Dec 2 |
| | B9. Generalization gap: NSS vs bicubic on the dev scene and on the source val split, with A's checkpoint. Tiny gap → propose a re-split | Dec 5 |
| | B10. QRISP figures (crops, side-by-side video) for bicubic vs pretrained NSS | Dec 5 |
| | Report: Data and Evaluation sections | Dec 6 |
| **C** | `SelfAdaptTrainer` (`src/adapt/`): future-sample L2 + anchor, running on mock with Gap Closed — **done Dec 4** (mock dev: 74% Gap Closed) | Dec 2 |
| | First Stage 2 runs on the dev scene with A's checkpoint | Dec 5 |
| | Oracle setup (`OracleTrainer`, `scripts/adapt.py --oracle`) — **done Dec 4** | Dec 5 |
| | Report: Method section (incl. deviations from Mercier) | Dec 6 |

**B8 status (Dec 1, branch `b/linear-psnr`): done**
- `src/eval/metrics.py`: `psnr_linear` (linear RGB, independent of `METRIC_SPACE`).
  `src/eval/runner.py`: every scored frame also gets `psnr_linear`; the result has a `paper` field
  (linear PSNR per scene and mean over scenes), and the printed table adds one line marked
  "paper comparison only". Main numbers and Gap Closed are unchanged (sRGB).
- QRISP bicubic, `--config configs/qrisp.yaml`: test full **29.22 dB** (paper 29.51), test second
  half 28.07. Dev, after B4 (ScifiFacility): linear 24.62 / 24.40, sRGB 23.79 / 23.56 dB (full /
  second half); the earlier SunTempleBush dev numbers (sRGB 23.05) are superseded. JSONs in
  `results/qrisp/eval/`.
- Tests: `test_psnr_linear_ignores_metric_space`, `test_paper_comparison_is_linear_mean_over_scenes`.
- Also: `configs/local.example.yaml` now holds only per-machine paths (it no longer overrides
  `splits`, so `configs/qrisp.yaml` applies); report draft for Data / Evaluation in
  `docs/report/data_evaluation.md`.

**B4 status (Dec 1, branch `b/dev-split`): done**
- Data: all 10 training scenes extracted on B's Mac (all frames and camera files checked).
- `src/checks/scene_stats.py` + `scripts/run_scene_stats.py`: per scene, AlexNet (LPIPS) features
  and a color histogram of the LR input, nearest-neighbour distance between scenes; training
  scenes only. Contact sheet: `--grid` → `outputs/b4/scene_grid.png`.
- **Dev = ScifiFacility**: most distinct by far (deep 0.184 vs 0.099 next, color 0.47 vs 0.25),
  the only bright white interior, no sibling scene (the other scenes form families: ScifiBase ×3,
  SunTemple ×3, FloodedGrounds ×2), mid-difficulty bicubic (23.8 dB), and most Stage 2 targets
  in B7. Source = the other 9. Table and reasons: `results/qrisp/README.md` (B4).
- The split lives in **`configs/qrisp.yaml`**, not in `default.yaml`, which keeps the mock split
  so mock runs and tests still work. Test: `test_qrisp_final_split`.
- For A: A10 (final pretraining) uses this split (all 10 training scenes needed on A's machine).
  A9 (the trial) used the provisional split, where ScifiFacility was a source scene.

**B status (Dec 1): everything that can run without a checkpoint is done**
- Done: B1–B8. Merged: B1–B3, B5–B7 (PR #10). Waiting for C's review: B8 (PR #11), then B4
  (PR #12, built on #11).
- Data on B's Mac: all 13 QRISP scenes (10 training + 3 test), 540p + 1080p, ~120 GB.
- Report Data / Evaluation: draft in `docs/report/data_evaluation.md`; the NSS / adapted / oracle
  rows are TBD.
- Blocked on A's pretrained checkpoint (A10): B9 (generalization gap), B10 (QRISP figures), and
  the remaining report numbers.

**A status (Dec 4)**
- A8 done: all 10 training scenes downloaded and cached.
- A9 done (provisional split, 20k steps, dev = SunTempleBush): source val NSS 28.29 vs bicubic
  25.48 dB (+2.8); dev second half NSS 25.15 / SSIM 0.749 / LPIPS 0.221 vs bicubic 23.05 / 0.697 /
  0.284 (+2.1 dB). Val PSNR still rising at 20k steps. Superseded by A10 (ScifiFacility was a
  source scene in A9).
- Validation out-of-memory fix: `BaseTrainer.validate` streams frames (branch `a/val-memory`).

**C status (Dec 4): Stage 2 code done** (`src/adapt/`, `scripts/adapt.py`, `tests/test_adapt.py`)
- `SelfAdaptTrainer`: future-sample L2 (k = t+1, t+2, V_{k->t} with `reject_edges`) + anchor;
  adaptation frames = first half of every segment (`scored_range`); HR is never loaded.
  `OracleTrainer`: same data, crops, steps, lr, freezing and anchor, Stage 1's L1 vs HR.
  One model per scene, only `last.pt`; scores come from `scripts/evaluate.py`.
- Mock dev (mock_scene_2, second half), 500 steps, lr 1e-5: pretrained 29.09 dB, **adapted 30.82**,
  oracle 31.43 → **Gap Closed 74%**; LPIPS 0.074 → 0.054 (oracle 0.047).
- Next: first runs on ScifiFacility as soon as A10's checkpoint is shared.

Run any script on QRISP with `--config configs/qrisp.yaml` (merged over `default.yaml`; a
`configs/local.yaml` is still merged last, so remove its `splits` to use the final split).

## 5. Week 3 (Dec 7 – 13), wrap-up (Dec 14 – 17) and delivery (Dec 18 – 20)

### Open requests from B (Dec 14)

Everything in B's part that does not need H3 is done and on `main` (pushed directly, without a PR).
Details and numbers: [results/qrisp/README.md](../results/qrisp/README.md).

**For A — needed for the final table and figures (H3, Dec 15)**
- [x] (A, Dec 15: done, `results/qrisp/h3/`) Score the 6 H3 runs with `--metrics psnr ssim lpips temporal` (the command that `adapt.py`
  prints does not include `temporal`) and commit the 6 JSONs to `results/qrisp/h3/`.
- [x] (A, Dec 15: done, in git at `results/qrisp/h3/checkpoints_s0/`, agreed by the team) Share the **seed 0** checkpoints of the 3 test scenes through the shared folder, not git
  (0.5 MB each): `h3_adapt_test_s0/<scene>/{best_q.pt,config.yaml}` and
  `h3_oracle_test_s0/<scene>/{last.pt,config.yaml}`.

B needs about 3 hours after both have arrived.

**For C — report wording (draft due Dec 17)**
- [x] (C, Dec 15: kept in both drafts, yours and Method / Discussion) **SSIM on A10 (dev).** It drops a little (0.880 → 0.877) while LPIPS improves: please state both.
  By region (seed 0), fine detail gains 0.20 dB and smooth areas lose 0.26 dB, so total PSNR stays flat.
- [x] (C, Dec 15: used in the Discussion draft; on the test scenes tdiff rises slightly, +9 % / +4 % on AbandonedSchool / SpaceShipDemo, so the report says so) **Flicker.** Adaptation adds none on dev (A10, seed 0): tdiff 1.71e-3 → 1.66e-3, lower in 17 of
  21 segments.
- [x] (C, Dec 15: agreed and checked on the CSVs; findings §8.6 and the Method draft now use your sentence) **Q2 (findings §8.6).** Step 2000 is an isolated bad step: worst of the 15 checkpoints in 2 of 7
  runs, while 1800 and 2200 are normal. "Fixed 2000 steps drifts" therefore overstates the effect.
  Suggested: "in all 7 runs the lowest-Q checkpoint beats at least 11 of the 15 scored checkpoints".
- [x] (C, Dec 15: noted in findings §8.6; C9 and the test oracles use the same 15 / 130-frame training data as the adapted runs) **A10 oracle.** It trains on all 21 dev segments, the adapted runs on 15 (6 are probes): please say so.
- [x] (C, Dec 15: confirmed, keep it as limitation / future work; the Discussion draft also lists it as one possible cause of the PSNR loss on the test scenes) **Depth test (please confirm).** When the camera moves forward, the history depth test rejects
  usable pixels: about 30 % on dev, 7 % on test. Stage 2 loses targets there too, and segments with
  more wrong rejections gain less LPIPS (ρ = −0.75 on A10, correlation only). The model is unchanged
  (H2 is frozen); B wrote it up as limitation / future work. OK?
- [x] (C, Dec 15: seen) **For information.** B rebuilt `h2_dev/table_dev_a10.*` and `c9/table_c9.*` with a bicubic row; all
  other numbers are unchanged.

Planned per week, with **three fixed hand-offs**. Outside them nobody waits for anybody: every
task below needs only your own machine, the data you already have, and the hand-offs listed
before it. Checkpoints go to the team's shared folder (link in the group chat), not git; the exceptions
are H1 (`results/qrisp/a10/`, Dec 7) and the H3 seed-0 checkpoints (`results/qrisp/h3/checkpoints_s0/`, Dec 15).

| Hand-off | What | From → to | Date |
|---|---|---|---|
| **H1** | A10 pretrained model: `best.pt` + `config.yaml` + `log.jsonl`, in git at `results/qrisp/a10/` (done Dec 7) | A → B, C | **Dec 6** |
| **H2** | Final Stage 2 settings in the `adapt:` section of `configs/qrisp.yaml` (frozen, never edited afterwards): blur kernel K, lr / steps, the `Q` stopping rule (`best_q.pt`) — **done Dec 14** | C → all | **Dec 14** |
| **H3** | Self-adapted and oracle runs of the 3 test scenes, 3 seeds (A14); the dev runs are done (C, `results/qrisp/h2_dev/`) | A → B, C | **Dec 15** |

**Dec 7 update.** Stage 2 status: [stage2_dev_findings.md](stage2_dev_findings.md) §8. The plain
loss gives no sRGB gain on dev. The degradation-aware loss (blur kernel K) improves LPIPS
consistently (3 seeds), but sRGB stays ≈ 0. The dev oracle's ceiling is only +0.17 dB. New work
from [stage2_next_directions.md](stage2_next_directions.md):
- Direction 1: a narrow source model, to measure adaptation where there is headroom.
- Direction 2: the held-out sample loss `Q` as a reference-free quality estimate and stopping
  rule.
- Stabilizers S1–S4.

Changes to the plan:
- H2 and H3 move by one day.
- C5 (test-scene self-adaptation) moves to A, who has the test scenes and a faster GPU.
- New tasks: A16–A17, B16, C7–C9.

**What to do after `git pull` (Dec 7).** Nothing new to install, and no new data to download.
- **Everyone** reads
  [stage2_dev_findings.md](stage2_dev_findings.md) §0 and §8 (10 min), and
  [stage2_next_directions.md](stage2_next_directions.md) §0–§2.
- **A**, in order:
  1. A16 (short, about 10 min).
  2. Start A17 right after; it trains for a few hours.
  3. A11 while A17 trains.
  4. A12.
  5. After H2: A14, then A15.
- **B**, in order:
  1. B9 and B11 (needs only H1, already on `main`).
  2. B12 (now with seeds and the Direction 1 table).
  3. B13.
  4. B16: write the evaluation part now; add the `Q` column after C7 is pushed.
- **C**: C7, C9 (after A17), then H2. C8 on hold (Dec 10).
- A hand-off counts as done when its files are on `main`, or in the shared folder for
  checkpoints, and the commit message names the task (e.g. `A16: ...`). `git log` shows who is
  done; no extra message is needed.

**Dec 10 update.** Direction 2 passed on dev ([stage2_dev_findings.md](stage2_dev_findings.md) §8.6):
the probe loss `Q` tracks linear PSNR and LPIPS, and keeping the lowest-Q checkpoint (`best_q.pt`)
keeps sRGB within 0.04 dB of the pretrained model over 3 seeds, and LPIPS improves by about 0.004
(about 91 % of the 3-seed oracle's LPIPS gain; the oracle's sRGB gain is only +0.18 dB). Proposed H2: dev K, lr 3e-5, 3000 steps,
Q every 100 steps, `best_q.pt`; probe `{frames: 20}` on the test scenes.
- **H2 now waits for C9** (decided Dec 10): C9 runs on dev, so its result may still change the
  settings. C9 needs `a_narrow` from A17. **A: A17 is now the item that blocks H2 and H3; run it
  first.**
- `scripts/adapt.py` now prints the score command with `best_q.pt` when `adapt.probe` is set.
- Nothing new to install or download. B: nothing new; C ran B16 on the Q1/Q2 runs
  (`results/qrisp/stage2_dev/q_vs_quality.*`, `q2_seeds.*`).

**Dec 14 update: H2 is frozen.** C9 ([stage2_dev_findings.md](stage2_dev_findings.md) §8.7):
with the narrow source model `a_narrow`, which has headroom on dev, reference-free adaptation
gains **+0.21 ± 0.02 dB sRGB (Gap Closed 49 %) and 89 % of the oracle's LPIPS gain** over 3
seeds. `best_q.pt` beats `last.pt`, and wrong target geometry (C1) removes the gain. With A10 (little
headroom) the method keeps sRGB and gains 92 % of the oracle's LPIPS gain.
- The frozen settings are the `adapt:` section at the end of `configs/qrisp.yaml`:
  - dev K; lr 3e-5; 3000 steps;
  - probe `{frames: 20}`, Q every 100 steps;
  - self-adaptation is scored with `best_q.pt`, the oracle with `last.pt`. `scripts/adapt.py`
    prints the right command for each.
- Dev results for the final tables (A10 and `a_narrow`, 3 seeds, all JSONs) are in
  `results/qrisp/h2_dev/` and `results/qrisp/c9/`, with tables built by `scripts/results_table.py`
  (`table_dev_a10.md`, `table_c9.md`). **A14 now covers the test scenes only.**
- `configs/qrisp.yaml` now sets `probe: {frames: 20}`, which does not fit the 15-frame dev
  windows. Any **dev** run with this config must add `--set probe null --set eval_every 0`
  (`tune_adapt.py`), as A15 now does.

**New dates (Dec 14).** The course deadline is Dec 20. Team target: all runs, scoring and code
finished by **Dec 16**; full report draft by **Dec 17**; Dec 18–20 polishing and submission only.

**What to do after `git pull` (Dec 14).** Nothing new to install or download.
- **A**: A14 now (test scenes only, start with the dry run), then A15 if time allows.
- **B**: check the two dev tables (B12, Direction 1 table: `results/qrisp/c9/table_c9.md`), then
  B15 / B10 / B14 after H3.
- **C**: C6 after H3; report text for Method and Stage 2 results now.

**Dec 16: everything that is left before the report, in one pass.** `git pull` first. H3 is on
`main` (test results: adapted LPIPS 0.1439 → 0.1370 on all 3 scenes, better than the oracle;
PSNR 27.89 → 27.79, oracle 28.05; details in C's Discussion draft). The report itself is not part
of this list. Tick each box when its files are pushed; commit messages start with the task name.

*A, in this order (GPU):*
- [x] (A, Dec 16: 3 seeds, `results/qrisp/a18/`) **A18. Narrow model on the test scenes** (new, Dec 15). Why: the PSNR gain with headroom
  (Gap Closed 49 %, C9) was measured on the dev scene, where the settings were tuned. `a_narrow`
  has headroom on the test scenes too, so this checks that the result transfers. Same frozen H2
  settings, only the start model changes; each scene once per seed, nothing re-tuned. Seed 0
  first (about 1.5 h on the 5070), seeds 1 and 2 only if time allows. With `runs/a_narrow/best.pt`:
  ```
  python scripts/evaluate.py --config configs/qrisp.yaml --method nss --checkpoint runs/a_narrow/best.pt --split test --frames second_half --metrics psnr ssim lpips temporal --name a18_pretrained_test
  python scripts/adapt.py --config configs/qrisp.yaml --checkpoint runs/a_narrow/best.pt --split test --seed 0 --run-name a18_adapt_test_s0
  python scripts/adapt.py --config configs/qrisp.yaml --checkpoint runs/a_narrow/best.pt --split test --seed 0 --oracle --run-name a18_oracle_test_s0
  ```
  Score both runs with the command `adapt.py` prints, plus `--metrics psnr ssim lpips temporal`
  (as in A14). Commit the 3 JSONs (`runs/eval/a18_*.json`) to `results/qrisp/a18/`. If A cannot
  run it, C runs the same commands after downloading the test scenes.
- [x] (A, Dec 16: `results/qrisp/ablations/` + README) **A15. Ablations on dev** (row A15 below, 3 seeds each). Most important: no K
  (`a15_no_k`). Every command needs `--set probe null --set eval_every 0`.
- [x] (A, Dec 16: from the unzipped zip in a new env, pytest 154 passed / 5 skipped, README §3 + §4 checked, 2 test fixes (no git in the zip; local.yaml), A10 dev score reproduced exactly; zip `outputs/submission.zip`, 6.1 MB) **A11 + A12 final pass.** Fresh clone of `main` → clean environment → README → `pytest`.
  Also check README section 4 (*Reproducing the numbers in the report*, new Dec 15): every command
  must at least start without an argument error (`--help`, or run it on mock where possible).
  Then build the zip with `python scripts/package_submission.py`. **Decided Dec 15: the zip contains
  the checkpoints that are in git on purpose** (`results/qrisp/a10/best.pt` and
  `results/qrisp/h3/checkpoints_s0/`, about 4 MB), so that the README's evaluation commands run for a
  grader; no other `.pt`, no data. The script already does this. If the code changes after this,
  rebuild the zip on Dec 18–20 (C will say so).

*B (CPU):*
- [x] (B, Dec 15: `results/qrisp/table_test.md`; H3 JSONs checked, same 750 frames; report rows filled) **B15. Final test table** with the H3 JSONs: `python scripts/results_table.py --bicubic
  results/qrisp/eval/b11_bicubic_test_second_half.json --pretrained
  results/qrisp/eval/b11_pretrained_test_second_half.json --adapted results/qrisp/h3/h3_adapt_test_s*.json
  --oracle results/qrisp/h3/h3_oracle_test_s*.json --out results/qrisp/table_test` (with temporal
  columns). Fill the TBD rows of your Evaluation draft from it.
- [x] (B, Dec 17) **Report on Overleaf rewritten** as connected prose, all review comments resolved (commits `8a4a05c`, `84fa352`,
  `c678a80` there). No measured value changed. Section 5.2 is now "LPIPS gains are consistent, PSNR gains are not"; Related Work has three
  paragraphs; training settings and hardware moved to Appendix C; Figure 3 is new (`scripts/lpips_crops.py`). **A, C: please read your
  sections once.** Before submission: `\shownotesfalse` in `main.tex`.
- [x] (C, Dec 16: `results/qrisp/a18/table_a18.{md,csv,json}`, summary in `results/qrisp/README.md` §A18) **Direction 1 test table** after A18: the same script with `--pretrained
  results/qrisp/a18/a18_pretrained_test.json --adapted results/qrisp/a18/a18_adapt_test_s*.json
  --oracle results/qrisp/a18/a18_oracle_test_s*.json --reference
  results/qrisp/eval/b11_pretrained_test_second_half.json --reference-label "A10 pretrained" --out
  results/qrisp/a18/table_a18`.
- [x] (B, Dec 15: `results/qrisp/regions_test_h3_s0{.md,_deltas.md}`, summary in `results/qrisp/README.md` §B14 after adaptation. Answer: AbandonedSchool seg 1 → mostly **smooth** areas (75 % of the added error); SpaceShipDemo seg 1 → mostly the **changed** region (energy core, 65 %); wrongly rejected depth-test pixels only 11 % / 1 %. On all 3 scenes smooth areas lose 0.2–0.5 dB while detail changes little or improves) **Region analysis of the test outputs** (B14 regions: no history / changed / detail /
  smooth) for adapted and oracle, seed 0 (checkpoints in `results/qrisp/h3/checkpoints_s0/`).
  Question from C: where does PSNR fall on AbandonedSchool and SpaceShipDemo (mostly their second
  segments: −0.30 / −0.23 dB)? Is it the "changed" region (wrong MVs, e.g. the SpaceShipDemo energy
  core), the smooth region, or the pixels the depth test rejects?
- [x] (B, Dec 15: `outputs/b10/` crops at frame 225, videos of AbandonedSchool seg 1, SpaceShipDemo seg 1, SeaPort seg 0, per-frame PSNR / LPIPS / tdiff, test gain per segment; `outputs/b14/` failure crops of the adapted model) **B10 + B14 figures** with adapted and oracle (seed 0): zoomed crops, side-by-side video per
  test scene, per-frame PSNR, failure crops. Images and videos go to `outputs/` (not git).
- [x] (B, Dec 15: 6 figures + `captions.txt` in git instead of the shared folder, `docs/report/figures/` (4 MB, the only images in git; source files in `outputs/`): 3 test crops, dev and test gain per segment, SpaceShipDemo failure crop) **Report figures.** Pick the figures for the report (suggested: one crop comparison per test
  scene — bicubic / pretrained / adapted / oracle / reference; the dev gain-per-segment plot; one
  failure crop) and put them as PNG (or PDF) in the shared folder, one file per figure, with a one-line
  caption each in a text file next to them. C adds them to the LaTeX report.

*Report (Dec 15 decisions).* The report is written in LaTeX; C creates the project and invites A and
B. Until then, write your sections locally (markdown is fine) and paste them in when invited. The
course requires these sections; owners:

| Section | Owner | Draft |
|---|---|---|
| Title, names | C | – |
| Introduction | C | Dec 17 |
| Related Work | A | Dec 17 |
| Methodology | C | `docs/report/method.md` (local) |
| Data | B | `docs/report/data_evaluation.md` |
| Implementation Details (preprocessing, all hyperparameters: lr, Adam betas, batch size, weight decay, steps, hardware, run times) | C | Dec 17 |
| Results | B (tables, figures, Evaluation text) + C (Stage 2 test text) | Dec 17 |
| Discussion (what we learned, challenges, limitations) | C, with B's limitation paragraph | Dec 17 |
| Appendix: data processing and reproduction | A | Dec 17 |

*C:* done Dec 15: README Stage 2 rows + section 4 (reproduction), zip with the agreed checkpoints. Then the report (Intro, Method, Implementation Details, Discussion); runs A18 instead of A if needed.

**Status Dec 16 (C).** Every run, score, table and figure is in; the Dec 16 list is complete. Nothing
is left outside the report except the final zip:
- The LaTeX project is open. C collects all report material (own sections, B's
  Data / Evaluation, A18, A15, figures, references) in one local markdown file and moves it into
  LaTeX. A and B: paste or send your sections as before.
- *A:* Related Work and the appendix (data processing and reproduction), Dec 17. Send C the zip
  `outputs/submission.zip` you built and checked on Dec 16. If any code changes after that, C will
  ask for one more build + unzip check (Dec 18–20).
- *B:* nothing open. Keep `docs/report/data_evaluation.md` as the source for Data / Evaluation.
  - (B, Dec 16) `data_evaluation.md` is updated: **A18 and A15 sections added**, result tables and gains
    recomputed from the per-frame JSONs (all match). **C: please take the new version.** Wording corrected:
    the oracle does train on test references; detail is not "same or better" everywhere (−0.02 / +0.18 /
    −0.08 dB); the depth test is no longer called the most direct improvement (it explains little of the
    test PSNR loss); SeaPort caption (stone pavement, not a wooden floor).
  - New optional figure: `docs/report/figures/fig_test_segment_gains_both_models.png` (A10 + narrow).
  - **A / C, small wording point in `results/qrisp/ablations/README.md`:** "No edge rejection halves the
    linear-PSNR gain" is +0.124 → +0.080 dB, about one third less; the LPIPS difference is within the
    seed spread. Also worth a sentence from A18: tdiff rises 14 % on SpaceShipDemo.
- The report figures stay in git (`docs/report/figures/`, 4 MB), agreed Dec 16; the zip excludes PNGs.

Fallbacks. H1 late: C tunes on SunTempleBush with the A9 checkpoint (held out in A9) and only
re-checks the final settings on ScifiFacility; H2 stays Dec 10. Behind schedule overall: cut in
the order of stage2_next_directions.md §4 (S4 → S2 → Q2 → Direction 1 seeds), then CLAUDE.md (ablations and viewer, then t+2, then a single test scene). Nothing is
cut yet.

### A — pretrained baseline, oracle, reproducibility
| Task | Needs | Due |
|---|---|---|
| A10. Final pretraining (§4) → **H1** | – | Dec 6 |
| A11. **Clean-environment check of README** (hard rule 7: code that does not run gets zero): new conda env, follow README literally from install to `pytest`, mock training, evaluation, adaptation; fix every gap in README / `requirements.txt` (incl. the RTX 5070 CUDA 12.8 install) | – | Dec 9 |
| A12. Packaging script for the submission zip (code, configs, docs, `results/` JSON/CSV; no data, checkpoints, `runs/`, `outputs/`, CLAUDE.md; **also exclude `results/qrisp/a10/best.pt`**, which is in git only as the H1 exception); test that the zip passes A11 | – | Dec 11 |
| A13. **Cancelled Dec 14** (no time; it would compete with A14 / A15 for the GPU). (Optional, **lowest priority now**: run only when the GPU is free of A16 / A17 / A14; Stage 1 ablation) pretrain the closer-to-Mercier variants on the 9 source scenes, same settings as A10: (a) `use_depth_mask: false`, (b) `jitter_mode: none, jitter_channels: false`. B scores them on dev (B9 commands) | – | Dec 10 |
| A14. **Oracle and self-adapted runs on the test scenes** (self-adaptation was C5, moved to A on Dec 7). Start only after H2 is pushed (`git pull`; the `adapt:` section of `configs/qrisp.yaml` then holds the frozen settings, including `target_blur` and `probe`). First, a 10-min dry run of the probe split on the test scenes (LR only, no training): `python scripts/diagnostics/probe_dry_run.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --split test --probe "{frames: 20}"`; each scene must print training windows, probe items and a finite `Q0` (C could not run it: no test scenes on C's machine). For each seed S in 0, 1, 2, on the `test` split only (the dev runs are done, Dec 14): `python scripts/adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --split test --seed S --run-name h3_adapt_test_sS`, then the same with `--oracle --run-name h3_oracle_test_sS`. The printed score command uses `best_q.pt` for self-adaptation and `last.pt` for the oracle; do not change it. Score each run with the command `adapt.py` prints at the end **plus `--metrics psnr ssim lpips temporal`** (B13; the command includes `--name <run-name>`, so the result lands in `runs/eval/<run-name>.json` and runs do not overwrite each other); commit these JSONs as `results/qrisp/h3/<run-name>.json`. Run the test scenes exactly once with the frozen settings; nothing is re-tuned after seeing test scores (hard rule 2). Put the `runs/adapt/h3_*` folders (checkpoints) in the shared folder → **H3**. On an RTX 5070, about 15 min per run (3 scenes), 18 runs | H1, H2 | Dec 15 |
| A15. (Optional ablation, Stage 2) on dev, after H2, 3 seeds per change, one change at a time: `python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set probe null --set eval_every 0 --set seed 0 1 2 --set target_blur null --name a15_no_k` (`probe null`: the frozen `{frames: 20}` does not fit the dev windows; the reference rows with the frozen settings are `results/qrisp/stage2_dev/oracle3_seeds.csv`). **No K (`target_blur null`) is the most important ablation.** Then `--set reject_edges false --name a15_no_edges` and `--set future_offsets "[1]" --name a15_t1` (same command with `--set probe null --set eval_every 0`, `target_blur` left as frozen). Commit each `runs/tune/<name>/summary.csv` as `results/qrisp/ablations/<name>.csv` | H1, H2 | Dec 16 |
| A16. (**Supporting analysis only since Dec 10; no longer blocks H2**, which uses the dev-fitted K) Fit the blur kernel K on the 9 source scenes (`git pull` first; needs the 9 source scenes, about 1 min per scene, any GPU): `python scripts/fit_blur_kernel.py --config configs/qrisp.yaml`. It writes `results/qrisp/calibration/blur_kernel.json`: commit and push it, and paste the printed table (per-scene K and held-out MSE) into the commit message. The report uses the per-scene kernels to show whether K is a property of the renderer | – | when the GPU is free |
| A17. **Direction 1: narrow source model `a_narrow`** (stage2_next_directions.md §1). Pretrain on the 3 SunTemple scenes only, with the A10 settings, as in the committed `configs/qrisp_narrow.yaml`: `python scripts/train.py --config configs/qrisp_narrow.yaml --max-steps 20000 --run-name a_narrow`. Then: (1) copy `runs/a_narrow/config.yaml` and `log.jsonl` to `results/qrisp/a_narrow/` and commit them; (2) put `runs/a_narrow/best.pt` in the shared folder under `a_narrow/best.pt` (not in git: the checkpoint exception covers A10 only); (3) fit its kernel: `python scripts/fit_blur_kernel.py --config configs/qrisp_narrow.yaml --out results/qrisp/a_narrow/blur_kernel.json` and commit it. Done when all three are pushed or uploaded | – | start Dec 7, done Dec 8 |
| A18. **Narrow model on the test scenes** (Dec 15): frozen H2 settings, start model `a_narrow`; seed 0 first. Commands in the Dec 16 list above. JSONs → `results/qrisp/a18/` | H2, A17 | Dec 16 |
| Report: Related Work; appendix "data processing and reproduction" (QRISP conventions, cache, how to rerun) | – | Dec 17 (draft) |

### B — evaluation, results, figures
| Task | Needs | Due |
|---|---|---|
| B9. Generalization gap (§4): NSS vs bicubic on dev and on the source val split | H1 | Dec 7 |
| B11. Test baselines: bicubic and pretrained NSS on the 3 test scenes, second halves (+ full for bicubic, already done) | H1 | Dec 8 |
| B12. **Results table script**: read the evaluation JSONs → final table per scene + mean: PSNR / SSIM / LPIPS for bicubic, pretrained, adapted, oracle; **mean ± std over the 3 seeds** for adapted and oracle; Gap Closed per scene (raw dB too when the oracle gain < 0.1 dB); LPIPS reported with equal weight to PSNR (the dev gain is in LPIPS); the linear-PSNR row. Also the Direction 1 table (`a_narrow`: pretrained / adapted / oracle on ScifiFacility, with A10 as the reference). Build and test it now on mock JSONs | – | Dec 9 |
| B13. **Temporal stability metric** (success criterion: no new temporal artifacts), e.g. warping error between consecutive outputs vs the same quantity for HR, on valid pixels; add to the runner as an optional metric. Build and test on mock now | – | Dec 10 |
| B10. Figures and videos: bicubic / pretrained now (after H1); adapted / oracle after H3. Zoomed crops, side-by-side video per test scene, per-frame PSNR plot | H1, H3 | Dec 16 |
| B14. Failure-case figures (occlusion, lighting, alpha / valid masks) and (optional) the viewer | H3 | Dec 16 |
| B16. **Direction 2, Q1 analysis script** `scripts/diagnostics/stage2_q_vs_quality.py` (stage2_next_directions.md §2.2). Input: a run folder with checkpoints `step_*.pt` and the `Q` values that C7 logs in `log.jsonl`. For each checkpoint, run the evaluation runner (`src/eval/runner.evaluate`, second halves of the dev scene) → `results/qrisp/stage2_dev/q_vs_quality.csv` (step, Q, sRGB PSNR, linear PSNR, LPIPS), Spearman ρ of Q against each metric, and the plot `outputs/stage2_next/q_vs_steps.png`. You can write the evaluation part now (on any `runs/tune/*` checkpoints, e.g. from A15's sweeps or your own `tune_adapt.py` run); the `Q` column needs C7 (pushed by Dec 8, commit message starts with `C7`). Then the Q2 table: fixed steps vs `best_q.pt` vs best-by-HR checkpoint, 3 seeds | C7 for `Q` | Dec 9 |
| B15. Score everything after H3 (adapted, oracle, A15 ablations, A18) and fill the results table (commands in the Dec 16 list) | H3 | Dec 16 |
| Report: Data, Evaluation, Results tables and figures | – | Dec 17 (draft) |

**B12 + B13 status (Dec 5, branch `b/results-table`): done**
- B12: `src/eval/results_table.py` + `scripts/results_table.py --bicubic A.json --pretrained B.json
  --adapted C.json --oracle D.json --out results/qrisp/table_test`. Checks that all JSONs score the
  same scenes / frames; writes .md / .csv / .json: per scene + mean over scenes, every metric,
  Gap Closed on sRGB PSNR with the raw adapted / oracle gains in dB ("n/a" when the oracle gain is
  < 0.1 dB), and the linear-PSNR paper row. Missing methods show "TBD", so the table can be built
  as H1 / H3 results arrive.
- B13: `src/eval/temporal.py`, optional metric: `scripts/evaluate.py --metrics psnr ssim lpips
  temporal`. On consecutive scored frames, warp the previous output and reference with the MVs,
  keep depth-consistent pixels; `tdiff` = mean squared difference between the output's and the
  reference's frame-to-frame change (main number; 0 = changes exactly like the reference),
  `twarp` / `twarp_ref` = warping error of output / reference. Uses HR of scored frames only.
- Mock (all four methods, `results/mock/table_*.md`): dev 25.97 / 29.09 / 30.46 / 30.74 dB, Gap
  Closed 83%; test 25.36 / 28.21 / 30.12 / 31.06 dB, 67%. tdiff: adapted < pretrained on both
  (test 3.4e-4 vs 4.5e-4): no new temporal artifacts on mock.
- Tests: `tests/test_results_table.py` (6), `tests/test_temporal.py` (6); pytest 127 passed.
- For B11 / B15: score every method with `--metrics psnr ssim lpips temporal` so the table carries
  the temporal columns.

**B11 + B10 (part) status (Dec 7, branch `b/results-table`)**
- B11 done: bicubic and A10 NSS on the 3 test scenes, second halves, with temporal
  (`results/qrisp/table_test.md`, `results/qrisp/README.md` §B11). Mean over scenes: PSNR 25.37 →
  27.89 dB (+2.52), SSIM 0.795 → 0.856, LPIPS 0.217 → 0.144, tdiff 5.4e-3 → 1.9e-3. Adapted /
  oracle columns read TBD until H3. Dev table too (`results/qrisp/table_adapt_dev.md`, with temporal:
  23.56 → 26.98 dB, tdiff 7.8e-3 → 1.7e-3).
- B10 (bicubic / pretrained part) done: crops per test scene, per-frame PSNR and tdiff plots,
  side-by-side videos of segment 0 in `outputs/b10/` (not in git). NSS blurs thin branches / text.
- B9 done (`results/qrisp/b9_generalization_gap.md`, README §B9): same protocol (every frame of
  30-frame clips) on source val (A's 44 held-out clips) and dev. NSS − bicubic: source val
  +2.76 dB (24.99 → 27.74), dev **+3.32** (23.79 → 27.11), test second halves +2.52. No gap
  against bicubic, dev even easier than test for the pretrained model; no re-split proposed.
  For C: judge dev headroom by the oracle gain (C3); if it is tiny, tell B before H2.
- Fix: the temporal metric falls back to the CPU on MPS (MPS grid_sample has no border padding).
- **Score on CPU, not MPS:** a long bicubic run on MPS gave a few impossible frames (SSIM up to
  1.7); all bicubic runs redone on CPU (identical to B3), B4 stats re-checked on CPU (identical).
  `evaluate` now raises on impossible scores (`check_range`).
- Runs on the Mac: NSS on CPU ≈ 1 s/frame at 1080p, test set ≈ 1 h.

**B12 (seeds) + B16 status (Dec 7, branch `b/results-table`)**
- B12 extended: `scripts/results_table.py` takes several JSONs per method (seeds → mean ± std),
  Gap Closed on sRGB PSNR **and** on LPIPS (same weight; LPIPS undefined when the oracle improves
  it by < 1e-3), per-seed Gap Closed (each adapted seed vs the oracle mean), a summary table
  (PSNR and LPIPS side by side) and an optional `--reference` column for the Direction 1 table (A10
  next to `a_narrow`; command in the script docstring). Checked on mock with 3 seeds:
  `results/mock/table_*_seeds.md` (dev 84 ± 1%, test 68 ± 1%; LPIPS Gap Closed > 100%).
- B16 evaluation part done: `scripts/diagnostics/stage2_q_vs_quality.py` + `src/eval/q_quality.py`.
  Scores every `step_<N>.pt` of a run folder with the standard runner (sRGB PSNR, linear PSNR,
  LPIPS), reads `Q` from `log.jsonl` (key `--q-key`, default `Q`), Spearman ρ per run and
  pooled, Q2 table (fixed steps / lowest Q / best by HR), plot. Reuses already scored rows, so it
  can be rerun as runs finish. Pipeline checked on mock (`results/mock/stage2_q/`).
  **For C (C7):** save `step_<N>.pt` with `config.yaml` in the same folder, log `{"step": N, "Q": …}`
  in `log.jsonl` (other key: tell B or use `--q-key`). Scoring costs ~10 min per checkpoint on dev on
  the Mac CPU, so for the Q1 sweeps (30 checkpoints × 3 settings) whoever has the GPU should run the
  script with `--device cuda` (or `--every 2`), and commit the CSV.
- **For A (A14):** score H3 runs with `--metrics psnr ssim lpips temporal` added to the command that
  `adapt.py` prints, so the final table carries the temporal columns.
- Tests: `tests/test_results_table.py` (10), `tests/test_q_quality.py` (5); pytest 146 passed.

**B status (Dec 14, on `main`): everything that does not need H3 is done**

| Task | Status |
|---|---|
| B1–B9, B11, B13 | done (PRs #10–#14) |
| B12 + dev tables | done. The 15 dev JSONs (`h2_dev/`, `c9/`) rechecked from their per-frame rows; both tables rebuilt with the bicubic row. Test table waits for H3 |
| B16 | done (script B, runs C); the plot now has separate panels for Q and PSNR |
| B14 | tool, pretrained on test, and pretrained / adapted / oracle on dev done; adapted / oracle on test wait for the H3 checkpoints |
| Dev seed 0 reproduced | done: same as C's run (per-frame PSNR within 0.0015 dB), now with temporal metrics. Adaptation adds no flicker (tdiff 1.71e-3 → 1.66e-3) |
| B10 | bicubic / pretrained + gain per segment (dev) done; adapted / oracle on test wait for H3 |
| B15 | waits for H3; commands below |
| Report (Data, Evaluation, Results) | all rows filled except adapted / oracle on the test scenes |

- Requests to A and C: see "Open requests from B" at the start of §5.
- **After H3** (B, about 3 h on the Mac CPU):
  1. `python scripts/results_table.py` with the H3 JSONs (first example in its docstring) → `table_test`.
  2. `python scripts/plot_segment_gains.py --group "Test scenes" ...` (gain per segment).
  3. `python scripts/failure_cases.py` with adapted and oracle (example in its docstring).
  4. `python scripts/visualize.py crops | video`, same frames and boxes as before: frame 225; y x size
     = AbandonedSchool 352 928 192, SeaPort 544 736 192, SpaceShipDemo 448 1536 192.
  5. Fill the two TBD rows of the report.

### C — Stage 2
| Task | Needs | Due |
|---|---|---|
| C1. Download ScifiFacility + the 3 test scenes (own Qualcomm account), cache ScifiFacility | – | Dec 6 |
| C2. (Preview) A9 checkpoint on SunTempleBush: pretrained / adapted / oracle | A9 `best.pt` | Dec 6 |
| C3. **Dev tuning** on ScifiFacility only (findings §3, §8). Done: lr / steps, C1 wrong-geometry control, D1 bias diagnosis, blur kernel K (`adapt.target_blur`, `scripts/fit_blur_kernel.py`), 3 seeds. Current best: K, lr 1e-5 × 2000 | H1 | Dec 9 |
| C7. **Direction 2 in the trainer — done Dec 10.** `adapt.probe` (`{segments_every: 4}` on dev, `{frames: 20}` on test scenes), `adapt.eval_every`, `adapt.save_steps`; `Q` (src/adapt/probe.py) logged in `log.jsonl` at step 0 and every `eval_every` steps; lowest-Q checkpoint saved as `best_q.pt`, plus `step_<N>.pt` if `save_steps`. Never reads HR (tested). **Q1 and Q2 done Dec 10** (findings §8.6): Q tracks linear PSNR / LPIPS; `best_q.pt` stops the drift over 3 seeds. Dev oracle with 3 seeds at the H2 candidate: +0.18 ± 0.02 dB; `best_q.pt` closes about 91 % of the LPIPS gap, sRGB ≈ 0 (findings §8.6) | H1 | Dec 11 |
| C8. (**On hold**, decided Dec 10) **Stabilizers S1–S4** on dev (offsets t+1…t+4 / t+8 with K, larger batch, EMA, last-layer only), each 3 seeds; keep one only if it improves the mean without raising the std | H1 | Dec 9 |
| C9. **Done Dec 14** (findings §8.7: Gap Closed 49 % sRGB, 89 % LPIPS, 3 seeds; C1 control removes the gain). **Direction 1 adaptation runs:** `a_narrow` on ScifiFacility, with the H2 candidate settings. Gap check first (go if the oracle gains ≥ 0.5 dB); then pretrained / adapted (`best_q.pt`) / oracle, 3 seeds; C1 control once. **H2 is frozen after C9** | A17 | A17 + 1 day |
| C4. **Done Dec 14.** Freeze the settings in the `adapt:` section of `configs/qrisp.yaml` (with `target_blur: results/qrisp/stage2_dev/blur_kernel_dev_3x3.json`, the dev-fitted K, decided Dec 10; the report states that K comes from the dev scene) and push; commit message starts with `H2` → **H2** | C3, C7 (Q1/Q2), C9 | after C9; course deadline extended |
| C5. ~~Self-adaptation on the test scenes~~ → moved to **A14** (Dec 7) | – | – |
| C6. Analysis: Q vs PSNR over steps (dev done, §8.6), valid fraction per scene, where adaptation helps / hurts on the test scenes (with B14). Dec 15: per-segment test gains done (PSNR loss is mostly in the second segment of AbandonedSchool and SpaceShipDemo: −0.30 / −0.23 dB; LPIPS improves in every segment). **For B:** region analysis (no history / changed / detail / smooth) of the adapted and oracle seed-0 outputs on the test scenes, to check the hypotheses in C's Discussion draft | H3 | Dec 16 |
| Report: Intro, Method (incl. deviations from Mercier), Results / Discussion text for Stage 2 | – | Dec 17 (draft) |

### Delivery (Dec 18 – 20) — no new experiments
| A | B | C |
|---|---|---|
| Final clean-environment run of the final code; build the zip (A12) | Check every number in the report against its JSON; final figures | Merge the report sections, proofread, PDF; submit code zip + PDF by **Dec 20** |

## 6. Who owns which files

| Path | Owner | Others |
|---|---|---|
| `src/data/conventions.py` (QRISP part), `src/data/sources.py` (QrispSource), `src/data/cache.py`, `src/checks/warp_check.py`, `docs/data_conventions.md` | A | read only |
| `src/eval/`, `src/checks/static_signal.py`, `src/checks/dynamic_signal.py`, `scripts/run_dynamic_check.py`, `src/viz/`, `configs/qrisp.yaml` (splits), results-table script | B | read only |
| `src/geometry/`, `src/models/`, `src/train/`, `src/adapt/`, `src/data/dataset.py`, `src/data/mock.py` | C | ask C before changing |
| `configs/qrisp.yaml` `adapt:` section (frozen at H2) | C | read only |
| packaging script, README install section | A | tell A |
