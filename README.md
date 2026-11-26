# Reference-Free Scene Adaptation for Temporal Neural Supersampling

CPSC 480/580 Computer Vision final project (Yale, Fall 2026).

We pretrain a small temporal neural supersampling (NSS) model with HR references on source
scenes, then adapt it to a new scene **without references**, using the renderer's own jittered
LR samples from future frames (traced back with exact jitter + motion vectors) as L2 targets.

Design notes, rules, and the weekly plan are in [CLAUDE.md](CLAUDE.md).
Data conventions are in [docs/data_conventions.md](docs/data_conventions.md).

## 1. Setup

```bash
conda env create -f environment.yml
conda activate nss
```

Tested on Windows 11 + RTX 2060 (6 GB), CUDA 12.1 wheels.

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
Extract under `data/qrisp/` (layout: TBD, see `docs/data_conventions.md`).

## 3. Running

| Step | Command | Status |
|---|---|---|
| Generate mock data | `python scripts/make_mock_data.py` | WIP |
| Stage 1 training | `python scripts/train.py --config configs/default.yaml` | WIP |
| Evaluation | TBD | TBD |
| Stage 2 adaptation | TBD | TBD |

## 4. Repository layout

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
