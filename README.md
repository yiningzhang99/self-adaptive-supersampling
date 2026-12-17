# Reference-Free Scene Adaptation for Temporal Neural Supersampling

CPSC 480/580 Computer Vision final project (Yale, Fall 2026).

We pretrain a small temporal neural supersampling (NSS) model with HR references on source
scenes, then adapt it to a new scene **without references**, using the renderer's own jittered
LR samples from future frames (traced back with exact jitter + motion vectors) as L2 targets.

Data conventions are in [docs/data_conventions.md](docs/data_conventions.md); the team data
interface (tensor names, shapes, coordinates) is in [docs/interface.md](docs/interface.md); team
tasks and file ownership are in [docs/tasks.md](docs/tasks.md).

## 1. Setup

```bash
conda env create -f environment.yml
conda activate nss
```

If conda refuses with `CondaToSNonInteractiveError` (Anaconda default-channel Terms of Service),
either accept the terms yourself, or create the env from conda-forge only:

```bash
conda create -y -n nss --override-channels -c conda-forge python=3.10 pip
conda activate nss
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Check: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

One build (torch 2.7.1 + CUDA 12.8) for all team GPUs; tested on Windows 11 with an RTX 2060
(6 GB, NVIDIA driver 555) and an RTX 5070 Laptop GPU (8 GB, driver 592.27; Blackwell needs this
CUDA 12.8 build, older CUDA builds of torch do not run on it). Long trainings run on the RTX 5070.

Clean-environment check (A11, final pass Dec 16): the unzipped submission
(`scripts/package_submission.py`) + `conda env create -f environment.yml` on Windows 11 / RTX 5070
runs every mock row of §3 and every command of §4 (on mock data, or `--help` for QRISP-only
scripts); `pytest -q` gives 154 passed, 5 skipped (3 need QRISP on disk, 1 needs an Apple GPU, 1
needs a git checkout). With QRISP, the committed `results/qrisp/a10/best.pt` reproduces the dev
score exactly (26.98 dB / 0.880 / 0.127). Two Windows tips:
- If packages installed with `pip install --user` shadow the env's own, run with user site-packages
  off: `set PYTHONNOUSERSITE=1` (cmd) or `$env:PYTHONNOUSERSITE=1` (PowerShell).
- If a console shows garbled arrows (`→`) on a non-UTF-8 code page, `set PYTHONIOENCODING=utf-8`.

## 2. Data

Data and checkpoints are never committed to git.

**Mock data (no download needed):**

```bash
python scripts/make_mock_data.py
```

This writes a small synthetic dataset to `data/mock/` in the same per-frame format the real
loader produces (known Halton jitter, known motion, box-filtered HR reference), so every
component can be tested against ground truth.

**QRISP (real data):** register with your own Qualcomm OneID and download from
<https://www.qualcomm.com/developer/software/qualcomm-rasterized-images-dataset>.
Put all parts of a scene (`<name>.z01`, `<name>.zip`, ...) in one folder, then

```bash
bash scripts/extract_qrisp.sh ~/Downloads        # merges split archives, skips 270p/360p -> data/qrisp/
python scripts/evaluate.py --config configs/qrisp.yaml ...   # QRISP settings + final split (B4)
```

Training reads the frames many times, so build the frame cache first (~20 MB per frame, about
150 GB for the 10 training scenes, about 2.6 frames/s to build): `python scripts/build_cache.py
--config configs/qrisp.yaml` (add `--scenes AbandonedSchool SeaPort SpaceShipDemo` for the test
scenes, needed by Stage 2 on them), then set `dataset: {name: qrisp_cache}` in `configs/local.yaml`.

`configs/local.example.yaml` shows per-machine overrides (e.g. data on another drive).

Layout and conventions: `docs/data_conventions.md`. 3 test scenes + 10 training scenes, 540p +
1080p only: ~120 GB.

## 3. Running

| Step | Command | Status |
|---|---|---|
| Generate mock data (~1 min) | `python scripts/make_mock_data.py` | done |
| Unit tests | `pytest -q` | done |
| Stage 1 training | `python scripts/train.py [--config configs/qrisp.yaml] [--max-steps N] [--run-name NAME] [--resume]` (`--resume` continues `runs/NAME/` from `last.pt`) | runs on mock + QRISP (A10: `results/qrisp/a10/`) |
| Memory/speed benchmark | `python scripts/benchmark.py [--crop 128]` | done |
| Dynamic signal check (model-free) | `python scripts/run_dynamic_check.py [--split source_train] [--num-future 8]` | runs on mock + QRISP |
| Static signal check (model-free) | `python scripts/run_static_check.py [--split source_train]` | runs on mock + QRISP |
| Evaluation (PSNR / SSIM / LPIPS, sRGB) | `python scripts/evaluate.py --method bicubic\|nss [--checkpoint runs/X/best.pt] --split test --frames second_half` (on CUDA or CPU; MPS gave wrong scores) | runs on mock + QRISP |
| Bicubic setting sweep (B3 diagnostic) | `python scripts/run_bicubic_sweep.py --split test [--device mps]` | runs on QRISP |
| Scene statistics for the dev split (B4) | `python scripts/run_scene_stats.py --config configs/qrisp.yaml [--device cpu] [--grid]` | runs on QRISP |
| Temporal stability metric (B13) | add `--metrics psnr ssim lpips temporal` to `evaluate.py` → `tdiff`, `twarp`, `twarp_ref` (`src/eval/temporal.py`) | runs on QRISP |
| Final results table (B12) | `python scripts/results_table.py --bicubic A.json --pretrained B.json --adapted C_s0.json C_s1.json C_s2.json --oracle D_s*.json [--reference E.json --reference-label A10] --out results/qrisp/table_test` (missing methods → TBD; several JSONs = seeds → mean ± std; Gap Closed on PSNR and LPIPS) | runs on QRISP |
| Generalization gap (B9) | `python scripts/evaluate.py ... --split source_val --frames full`, then `python scripts/generalization_gap.py --out results/qrisp/b9_generalization_gap` | runs on QRISP |
| Q vs quality, Direction 2 (B16) | `python scripts/diagnostics/stage2_q_vs_quality.py --config configs/qrisp.yaml --run LABEL=runs/adapt/<run>/ScifiFacility --pretrained results/qrisp/a10/best.pt` → `results/qrisp/stage2_dev/q_vs_quality.{csv,md}`, `outputs/stage2_next/q_vs_steps.png` | runs on QRISP |
| Figures / videos | `python scripts/visualize.py crops\|video\|masks\|psnr-plot ...` (see the script docstring) | runs on mock + QRISP |
| Gain per segment, adapted vs oracle | `python scripts/plot_segment_gains.py --group TITLE PRE.json "ADAPTED_s?.json" "ORACLE_s?.json" --out outputs/b10/gains.png` | runs on QRISP |
| Errors by region + failure crops (B14) | `python scripts/failure_cases.py --config configs/qrisp.yaml --split test -m bicubic -m pretrained=results/qrisp/a10/best.pt --subject pretrained --out results/qrisp/regions_test_pretrained` | runs on QRISP |
| Figure 3: windows with the largest LPIPS reduction | `python scripts/lpips_crops.py --config configs/qrisp.yaml` (CPU, about 10 min) | done |
| Depth-test rejection diagnostic (B14) | `python scripts/diagnostics/depth_test_rejection.py --config configs/qrisp.yaml --out results/qrisp/depth_test_rejection` | runs on QRISP |
| Stage 2 adaptation (one model per scene, no HR) | `python scripts/adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --split test [--seed S] [--run-name NAME]` (frozen settings: `adapt:` in `configs/qrisp.yaml`), then the score command it prints (`evaluate.py ... --checkpoint "runs/adapt/NAME/{scene}/best_q.pt"`: the lowest-Q checkpoint, chosen without HR) | runs on mock + QRISP (H3: `results/qrisp/h3/`) |
| Oracle (reference fine-tuning, upper bound) | same as Stage 2 plus `--oracle`; scored at `last.pt` (printed) | runs on mock + QRISP |
| Stage 2 sweep on the dev scene | `python scripts/tune_adapt.py --checkpoint runs/X/best.pt --set lr 1e-5 1e-4 --set steps 200 500 [--oracle]` → `runs/tune/NAME/summary.csv` | runs on mock |
| Blur kernel K of the degradation-aware Stage 2 loss (`adapt.target_blur`) | `python scripts/fit_blur_kernel.py --config configs/qrisp.yaml [--scenes ...] [--out results/qrisp/calibration/blur_kernel.json]` (source scenes by default; test scenes refused) | needs QRISP (HR) |
| Probe split dry run (test scenes, LR only) | `python scripts/diagnostics/probe_dry_run.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --split test` | runs on QRISP |
| Submission zip (A12) | `python scripts/package_submission.py` → `outputs/submission.zip`: git-tracked code, configs, docs, tests, `results/`, plus the A10 and seed-0 test checkpoints (no data, other checkpoints, `runs/`, `outputs/`) | done |

## 4. Reproducing the numbers in the report

Every number in the report comes from a JSON or CSV in `results/` (tables: `scripts/results_table.py`).
The commands below regenerate them on QRISP (section 2). On the RTX 5070 the whole Stage 2 part takes
about 6 h; Stage 1 about 1 h with the frame cache. Without QRISP, use the mock rows of section 3.

**Stage 1** (or use the committed `results/qrisp/a10/best.pt`):
```
python scripts/train.py --config configs/qrisp.yaml --max-steps 60000 --run-name a10                 # main model
python scripts/train.py --config configs/qrisp_narrow.yaml --max-steps 20000 --run-name a_narrow     # 3 SunTemple scenes only
```

**Blur kernel K** (committed: `results/qrisp/stage2_dev/blur_kernel_dev_3x3.json`, fitted on the
first halves of the dev scene; test scenes are refused):
```
python scripts/fit_blur_kernel.py --config configs/qrisp.yaml --scenes ScifiFacility --out results/qrisp/stage2_dev/blur_kernel_fitscript_dev.json
```

**Test scenes, main table** (frozen settings; each seed once; JSONs in `results/qrisp/h3/`):
```
python scripts/evaluate.py --config configs/qrisp.yaml --method bicubic --split test --frames second_half --metrics psnr ssim lpips temporal --name b11_bicubic_test_second_half
python scripts/evaluate.py --config configs/qrisp.yaml --method nss --checkpoint results/qrisp/a10/best.pt --split test --frames second_half --metrics psnr ssim lpips temporal --name b11_pretrained_test_second_half
# for S in 0 1 2:
python scripts/adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --split test --seed S --run-name h3_adapt_test_sS
python scripts/adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --split test --seed S --oracle --run-name h3_oracle_test_sS
#   then the score command each run prints, plus --metrics psnr ssim lpips temporal
python scripts/results_table.py --bicubic runs/eval/b11_bicubic_test_second_half.json --pretrained runs/eval/b11_pretrained_test_second_half.json --adapted runs/eval/h3_adapt_test_s*.json --oracle runs/eval/h3_oracle_test_s*.json --out results/qrisp/table_test
```
The same with `--checkpoint runs/a_narrow/best.pt` and run names `a18_*` gives the narrow-model test
table (`results/qrisp/a18/`).

**Dev scene** (Stage 2 development; `results/qrisp/h2_dev/`, `results/qrisp/c9/`,
`results/qrisp/stage2_dev/`). The dev adaptation windows are 15 frames long, so the dev runs use a
segment probe instead of the frozen `{frames: 20}`:
```
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set lr 3e-5 --set steps 3000 --set seed 0 1 2 --set probe null --set eval_every 0 --oracle --name oracle3
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint runs/a_narrow/best.pt --set lr 3e-5 --set steps 3000 --set seed 0 1 2 --set probe "{segments_every: 4}" --set eval_every 100 --oracle --name c9
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set lr 1e-5 3e-5 1e-4 --set steps 3000 --set probe "{segments_every: 4}" --set eval_every 100 --set save_steps true --name q1
python scripts/diagnostics/stage2_q_vs_quality.py --config configs/qrisp.yaml --run lr3e-5=runs/tune/q1/<run folder>/ScifiFacility --pretrained results/qrisp/a10/best.pt --every 2 --device cuda
```
Ablations of Stage 2 on dev (A15; `results/qrisp/ablations/`, one change each, scored at `last.pt`):
```
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set probe null --set eval_every 0 --set seed 0 1 2 --set target_blur null --name a15_no_k
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set probe null --set eval_every 0 --set seed 0 1 2 --set reject_edges false --name a15_no_edges
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set probe null --set eval_every 0 --set seed 0 1 2 --set future_offsets "[1]" --name a15_t1
```
The adapted dev models of the tables are the `best_q.pt` of these runs, scored with `evaluate.py
--split adapt_dev` (`tune_adapt.py` itself scores `last.pt`). Findings and all intermediate results:
`docs/stage2_dev_findings.md`.

## 5. Repository layout

```
configs/      scene splits, frame ranges, paths, hyperparameters
docs/         data conventions, task notes
src/data/     loaders, conventions module (single source of data conventions)
src/geometry/ jitter placement, warping, depth masks, back-tracing (shared)
src/models/   NSS model
src/train/    Stage 1 supervised training
src/adapt/    Stage 2 reference-free adaptation
src/eval/     metrics, bicubic baseline, evaluation runner
src/checks/   warp check, static/dynamic signal checks
src/viz/      crops, side-by-side videos
scripts/      one-command entry points
tests/        unit tests (pytest)
```
