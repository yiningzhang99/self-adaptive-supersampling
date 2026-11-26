# Reference-Free Scene Adaptation for Temporal Neural Supersampling

CPSC 480/580 Computer Vision final project (Yale, Fall 2026).

We pretrain a small temporal neural supersampling (NSS) model with HR references on source
scenes, then adapt it to a new scene **without references**, using the renderer's own jittered
LR samples from future frames (traced back with exact jitter + motion vectors) as L2 targets.

Design notes, rules, and the weekly plan are in [CLAUDE.md](CLAUDE.md).
Data conventions are in [docs/data_conventions.md](docs/data_conventions.md); the team data
interface (tensor names, shapes, coordinates) is in [docs/interface.md](docs/interface.md).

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
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Check: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

Tested on Windows 11 + RTX 2060 (6 GB), torch 2.5.1+cu121.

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
| Generate mock data (~1 min) | `python scripts/make_mock_data.py` | done |
| Unit tests | `pytest -q` | done |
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
