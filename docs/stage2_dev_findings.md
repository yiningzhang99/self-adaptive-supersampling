# Stage 2 on the dev scene: first real results and diagnosis (Dec 6)

This file is for the whole team and for AI assistants helping you read it. It records the first
real Stage 2 experiments on the dev scene, what we learned from them, and what happens next.
Every number below comes from the CSV or the scripts listed in §7.

## 0. Summary

| | linear PSNR (the loss's space) | sRGB PSNR (main metric) | LPIPS ↓ |
|---|---|---|---|
| Pretrained (A10) | 27.54 | 26.98 | 0.127 |
| Self-adapted, best setting (lr 3e-5, 1000 steps) | **+0.18** | −0.05 | 0.137 (worse) |
| Oracle, same setting | +0.17 | +0.17 | 0.125 |

1. **The reference-free loss works for what it optimizes.** In linear RGB, self-adaptation gains
   as much as the oracle (Gap Closed about 100 %). Future jittered samples do carry the
   information.
2. **It does not show in the main metric.** In sRGB the gain is about 0, and LPIPS gets worse in
   every run. Adaptation adds **low-frequency error**: dark regions get brighter and the
   brightest get darker. Linear L2 barely penalizes this; sRGB metrics amplify it.
3. **The room for improvement is small on this scene.** Even the oracle (fine-tuning with HR)
   gains at most +0.19 dB sRGB. No reference-free method can beat that.
4. **Ruled out:**
   - a "jitter shortcut";
   - lack of compute;
   - too few future frames;
   - too little training: it gets *worse* with more.
5. **Next:** one targeted fix (a reference-free low-frequency consistency term), then a team
   decision. H2 moves from Dec 9 to about Dec 10 (§6).

## 1. Progress so far

| Item | Status |
|---|---|
| Stage 1 baseline (A10, H1) | done. Dev second half: NSS 26.98 / 0.880 / 0.127 vs bicubic 23.56 / 0.808 / 0.219 |
| Stage 2 code: `src/adapt/` (loss, `SelfAdaptTrainer`, `OracleTrainer`), `scripts/adapt.py`, `scripts/tune_adapt.py` | done, unit-tested on mock |
| Dev data on C's machine (ScifiFacility, cache) | done Dec 6 |
| First real Stage 2 runs on dev (this file) | done Dec 6 |
| H2 (frozen Stage 2 settings) | **not yet**: see §6 |
| A11 README check, B12 results table, B13 temporal metric | in progress (unaffected) |

## 2. Setup of all runs

- **Model:** A10 checkpoint `results/qrisp/a10/best.pt` (45,652 parameters).
- **Dev scene:** ScifiFacility, 630 frames in 21 segments of 30 frames.
  - Adapt on the first 15 frames of every segment, with no HR.
  - Score on the last 15 frames (315 frames), with the standard runner (`src/eval/runner.py`).
- **Stage 2 defaults** (`configs/default.yaml`, `adapt:`):
  - future offsets t+1, t+2;
  - 8-frame clips, 128×128 HR crops, batch 4;
  - λ (anchor) 1e-3, `reject_edges: true`, AMP;
  - one model per scene.
- **Oracle:** identical, but L1 vs HR replaces the future-sample loss.
- **Hardware:** RTX 2060. The pretrained score is identical to the RTX 5070 run (26.98), so
  the hardware does not change results.
  - One setting (adapt + oracle + 2 evaluations) takes about 6–10 min.
- **Metrics:**
  - sRGB PSNR / SSIM / LPIPS is the main table, fixed before the experiments.
  - Linear PSNR is the field the runner already records for the paper comparison.

## 3. All results (dev, second halves)

Deltas are relative to the pretrained model (sRGB 26.979, linear 27.538, LPIPS 0.1268).

| Run | Δ sRGB PSNR | Δ linear PSNR | LPIPS | Oracle Δ sRGB | Oracle Δ linear |
|---|---|---|---|---|---|
| lr 1e-5, 500 steps (defaults) | +0.047 | +0.105 | 0.1330 | +0.097 | +0.083 |
| lr 1e-5, 1000 | −0.039 | +0.148 | 0.1355 | +0.142 | +0.136 |
| lr 1e-5, 2000 | +0.001 | +0.164 | 0.1360 | +0.166 | +0.167 |
| lr 3e-5, 1000 | −0.050 | **+0.181** | 0.1366 | +0.169 | +0.169 |
| lr 3e-5, 2000 | −0.006 | +0.169 | 0.1367 | +0.180 | +0.182 |
| lr 1e-4, 2000 | −0.383 | +0.104 | 0.1451 | +0.188 | +0.205 |
| lr 3e-4, 2000 | −0.992 | −0.177 | 0.1560 | +0.165 | +0.203 |
| lr 1e-3, 2000 | −1.222 | −0.622 | 0.1639 | +0.058 | +0.078 |
| *Prototype:* offsets t+1…t+4, lr 3e-5, 1000 | −0.050 | +0.167 | 0.1388 | – | – |
| *Prototype:* sRGB-weighted loss, t+1, t+2 | −0.125 | +0.085 | 0.1381 | – | – |
| *Prototype:* sRGB-weighted loss, t+1…t+4 | −0.112 | +0.073 | 0.1388 | – | – |

Full numbers, including SSIM, are in `results/qrisp/stage2_dev/dev_runs.csv`.

## 4. Diagnostics and what they show

All diagnostics below need no training: they analyze the checkpoints from §3.

### 4.1 The loss points in the right direction

We scored several outputs with the Stage 2 loss on the dev first halves (lower is better).

| Output | Loss |
|---|---|
| **HR reference** | **0.00262** |
| Pretrained | 0.00334 |
| Adapted (lr 1e-4) | 0.00329 |
| Oracle (lr 1e-4) | 0.00330 |

HR has the lowest loss: the closer to the truth, the lower the loss. The core assumption holds.
The per-sample noise (about 0.0026) is far larger than the model's distance to HR (about
0.0007), so the gradient is mostly noise. This is why large learning rates overfit.

### 4.2 No jitter shortcut

**Hypothesis.** The network sees J_t, and the Halton sequence is fixed, so it could predict
where the samples of t+1 and t+2 land. It would then fix only those HR pixels.

**Test.** On the scored halves, we split HR pixels into those hit by the traced t+1 and t+2
samples (26 %) and the rest.

| Model | Hit pixels | Missed pixels |
|---|---|---|
| Adapted lr 1e-5 | +0.22 dB | +0.15 dB |
| Adapted lr 1e-4 | +0.15 dB | +0.10 dB |
| Oracle lr 1e-4 | +0.25 dB | +0.19 dB |

The pattern is the same as the oracle's and missed pixels improve too, so there is no shortcut.
This table uses linear MSE pooled over pixels, which is why it is positive while the sRGB scores
are not.

### 4.3 The gain is in linear space, not in sRGB

The model and the loss work in linear RGB; the main metrics are computed in sRGB. §3 shows the
split: at small learning rates, linear PSNR matches the oracle (+0.16–0.18), while sRGB PSNR is
about 0.

### 4.4 Where the sRGB error comes from

**Error by frequency** (sRGB). Low-pass is an 8×8 average; high-pass is the rest.

| Model | Gradient energy / HR | Low-freq error | High-freq error |
|---|---|---|---|
| Pretrained | 0.778 | 0.0320 | 0.3154 |
| Adapted lr 3e-5 | 0.721 | **0.0385** | 0.3136 |
| Adapted lr 1e-4 | 0.756 | **0.0529** | 0.3260 |
| Oracle lr 1e-4 | 0.740 | 0.0294 | 0.3038 |

Adaptation leaves detail error unchanged but raises **large-area (tone) error**. The oracle
lowers both.

**Signed bias by brightness** (linear). Pixels are binned by HR luminance; each column is the
mean of (value − HR).

| HR luminance | Share | Samples | Pretrained | Adapted lr 3e-5 |
|---|---|---|---|---|
| < 0.002 | 2.0 % | +0.0022 | +0.0082 | **+0.0121** |
| 0.002–0.02 | 5.4 % | about +0.0018 | about +0.0048 | about +0.0068 |
| 0.02–0.1 | 22.5 % | about +0.0015 | about +0.0044 | about +0.0064 |
| 0.1–0.5 | 44 % | about +0.0010 | about +0.0020 | about +0.0015 |
| ≥ 0.5 | 26 % | −0.0048 | −0.0054 | **−0.0099** |

What this table shows:
- Adaptation pushes dark pixels brighter and the brightest darker, beyond the targets
  themselves; only the mid-tones improve.
- In linear L2, an error of +0.004 on a dark pixel costs almost nothing. sRGB multiplies it many
  times (the slope of the sRGB curve near black is up to 12.9).
- The targets themselves are slightly too bright in dark areas and too dark in bright ones. A
  plausible cause is small misregistration of traced samples, which blurs the targets. This is
  not proven.

### 4.5 Prototypes that did not help

| Prototype | Result | Why |
|---|---|---|
| **sRGB-slope-weighted loss.** Each sample is weighted by the squared sRGB slope at the detached prediction. It keeps the per-pixel optimum at the sample mean, but errors count as in sRGB. | Worse: −0.12 sRGB | Dark samples have huge relative noise (std 0.02–0.03 for values below 0.02), so the weights blow up the gradient variance |
| **More future frames** (t+1…t+4) | Same as t+1, t+2 | More samples do not address a tone bias |

## 5. Interpretation

- **The method is not broken.** It reaches the oracle in the metric it optimizes. Mercier et al.
  also report linear PSNR, so on the paper's metric we close the gap.
- **The remaining problem is specific.** The adapted model shifts tones in very dark and very
  bright regions. This is a low-frequency effect, so it can be targeted directly.
- **We must not switch the main metric to linear after seeing results.** The report will show
  both. "Closes the gap in linear space but not in sRGB / perceptual metrics, and here is why"
  is a valid finding.
- **The ceiling on dev is small** (oracle +0.17–0.19 dB). Absolute gains will be small whatever
  we do. Test scenes may have more room, but we may not look at them to decide (hard rule 2).

## 6. Plan

### 6.1 Next experiment (C, Dec 7): low-frequency consistency

Add a reference-free term that keeps the low-pass of the adapted output equal to the pretrained
model's output on the same input. Adaptation can then change detail but not tone.

$$
\mathcal L = \mathcal L_\text{future} + \lambda\|\theta-\theta_0\|^2 + \mu\,\big\|\,\mathrm{LP}(\hat H^\theta_t) - \mathrm{LP}(\hat H^{\theta_0}_t)\big\|^2
$$

- LP = average pooling. The pretrained output is computed without gradients, and no HR is used.
- Prototype first, outside the repo code, then 3–4 settings (μ, lr).
- **Success criterion:** sRGB PSNR up and LPIPS not worse on dev, with linear PSNR still up.
- Optionally also try training only the last layer.

### 6.2 Team decision after 6.1 (Dec 7–8)

| Outcome of 6.1 | Direction |
|---|---|
| sRGB and LPIPS improve with linear | Continue as planned. The low-frequency term becomes part of the method and is an extra contribution |
| No improvement | Keep the method; the report becomes analysis-centred (linear gap closed, sRGB not, with the diagnosis above). No new direction: one week is too short |

### 6.3 What has to happen before H2

1. **C:** run 6.1 and share the results.
2. **All:** decide the direction (6.2).
3. **C**, if 6.1 works:
   - move the term into `src/adapt/losses.py` behind a config key, with unit tests;
   - add `psnr_linear` to the `tune_adapt.py` summary;
   - run a small grid with 2–3 seeds, because the effects are about 0.1 dB, close to
     seed-to-seed noise.
4. **C:** freeze the `adapt:` section of `configs/qrisp.yaml` (H2), target **Dec 10** instead of
   Dec 9. H3 moves to Dec 12. The delivery dates (Dec 14–16) do not move.
5. **B:** in the results table (B12), add linear PSNR as a column for every method, not only the
   paper row. sRGB stays the main table.
6. **A and B:** build and test your pipelines now with the current defaults. Re-running
   adaptation or the oracle per scene takes minutes once H2 is fixed, so no work is lost.

## 7. Reproducing

Data: ScifiFacility under `data/qrisp/`, cached with `scripts/build_cache.py`, and
`dataset.name: qrisp_cache` in `configs/local.yaml`.

**Sweeps** (outputs go to `runs/tune/<name>/`, git-ignored):

```
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --oracle --name dev_first_check
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set lr 1e-4 3e-4 1e-3 --set steps 2000 --oracle --name dev_probe_lr
python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt --set lr 1e-5 3e-5 --set steps 1000 2000 --oracle --name dev_sweep_lowlr
```

**Diagnostics** (`scripts/diagnostics/`, run from the repo root after the sweeps):

| Script | Section |
|---|---|
| `stage2_loss_vs_hr.py` | §4.1 |
| `stage2_shortcut_check.py` | §4.2 |
| `stage2_lin_vs_srgb.py` | §3 / §4.3 |
| `stage2_bias_by_brightness.py` | §4.4 bias |
| `stage2_sharpness.py` | §4.4 frequency |
| `stage2_proto_weighted.py` | §4.5, writes `runs/tune/proto_weighted/` |

These are one-off analysis scripts, not part of the pipeline. The checkpoint paths inside
them point to the sweep folders above.

## 8. Bias diagnostics and controls (Dec 7)

Plan: `docs/stage2_bias_diagnostics.md`. Tables: `results/qrisp/stage2_dev/c1_wrong_geometry.csv`,
`results/qrisp/stage2_dev/d1_bias_by_structure.csv`.

### 8.1 C1: wrong target geometry (the signal is real)

The same setting as the best run (lr 3e-5, 1000 steps). Only the geometry used to trace the
targets changes (`adapt.target_variant`, ablation switch); the model input stays correct.

| Target geometry | Δ sRGB PSNR | Δ linear PSNR | LPIPS |
|---|---|---|---|
| **correct** | −0.05 | **+0.18** | 0.137 |
| jitter y flipped (sub-pixel error only) | −1.20 | −0.67 | 0.214 |
| MV y flipped | −4.05 | −3.25 | 0.268 |
| MV set to zero | −5.73 | −4.82 | 0.305 |
| MV negated | −6.66 | −5.77 | 0.303 |

What this table shows:
- Only the exact geometry helps. The gain comes from the renderer's exact jitter and motion,
  not from generic fine-tuning.
- Getting only the sub-pixel jitter position wrong already turns +0.18 into −0.67 dB.
- The `correct` row reproduces §3 exactly, so the runs are deterministic.

### 8.2 D1 (traced part, dev): the targets are blurrier than the reference

**Setup** (`scripts/diagnostics/stage2_bias_by_structure.py`):
- Data: scored halves of every second dev segment.
- Measure: signed bias (value − HR) of the linear luminance.
- Binning:
  - luminance;
  - structure of the HR luminance in a 5×5 window: flat, local max, local min;
  - motion: still if |MV| < 0.25 LR px per frame.

**Results** (collapsed over motion):

| HR luminance | Class | Target (t+1) | Pretrained | Adapted | Oracle |
|---|---|---|---|---|---|
| < 0.002 | local min | +0.0048 | +0.0176 | **+0.0261** | +0.0157 |
| 0.002–0.02 | local min | +0.0036 | +0.0107 | **+0.0157** | +0.0097 |
| 0.02–0.1 | local max | −0.0023 | −0.0049 | −0.0038 | −0.0065 |
| 0.02–0.1 | local min | +0.0050 | +0.0130 | **+0.0176** | +0.0114 |
| 0.1–0.5 | local max | −0.0060 | −0.0167 | −0.0192 | −0.0221 |
| 0.1–0.5 | local min | +0.0085 | +0.0209 | +0.0221 | +0.0173 |
| ≥ 0.5 | local max | −0.0116 | −0.0226 | **−0.0320** | −0.0283 |
| ≥ 0.5 | local min | +0.0074 | +0.0185 | +0.0148 | +0.0153 |
| any | flat | within ±0.0007 | within ±0.0006 | within ±0.0011 | within ±0.0002 |

**Reading against the hypotheses:**

| Hypothesis | Prediction | Observed | Verdict |
|---|---|---|---|
| H-tone (curve after averaging) | sign follows luminance inside both local max and local min | bright local minima are **+**, mid local maxima are **−**: sign follows structure at every luminance | **ruled out** as the main cause |
| Global tone / exposure difference between LR and HR renders | bias in flat regions | flat bias about 0 at every luminance | **ruled out** |
| H-blur (misregistration in our tracing) | bias about 0 on still pixels, larger for t+2 | still pixels are biased as much as or more than moving ones (e.g. 0.02–0.1 local max: still −0.009, moving −0.002); t+2 is only slightly larger than t+1 in a few bins | at most a **minor** part |
| **H-mip (LR render blurrier than the reference)** | structure-following bias, also on still pixels, similar for t+1 / t+2 | yes | **main cause** |

**Interpretation.**
- The traced samples are, on average, a slightly low-passed version of the reference. Local
  maxima come out darker and local minima brighter, independent of our tracing.
- Likely origin: the LR frames are rendered with trilinear texture filtering at mip bias −1,
  while the reference is shaded at 2160p and box-downsampled (8× MSAA only antialiases geometry
  edges).
- Self-adaptation learns this blur. Compared with the oracle, the adapted model lifts dark local
  minima the most (+0.026 vs +0.016 below 0.002). This is the dark-region brightening that sRGB
  and LPIPS penalize.

**Consequences for the fixes (§2 of the plan):**
- F1 (sRGB loss) and F2 (luminance-only calibration) do not address a structure-dependent blur.
  F3 (stricter rejection) does not remove a bias that is present on still pixels.
- The direct fix models the blur in the forward operator:
  - compare $P_{k\to t}(K * \hat H_t)$ with $I_k$, where $K$ is a small kernel fitted once on
    scenes where HR is allowed;
  - the per-pixel optimum is then the un-blurred image (degradation-aware loss);
  - test first: does $K * \mathrm{HR}$ remove the bias of the targets (no training)?
- F4 (low-frequency consistency) remains the fallback.

### 8.3 K check: a fixed blur of the reference explains most of the target bias

`scripts/diagnostics/stage2_blur_kernel.py` fits a blur kernel K by weighted least squares
(equivalently, one linear convolution layer trained with L2):

- **Fit data:** traced t+1 / t+2 samples vs the HR neighbourhood, on the dev **first halves**.
  This is a prototype; the method will fit K on source scenes.
- **Test data:** the scored halves, frames not used for the fit.

**The fitted kernel** (3×3, sums to 0.998; 5×5 is the same with an outer ring of about 0):

```
-0.004  +0.074  -0.011
+0.103  +0.661  +0.108
-0.007  +0.074  +0.000
```

**Held-out results:**
- The MSE of the targets drops from 0.00336 (vs HR) to 0.00322 (vs K∗HR). Most of the
  remaining error is sample noise, about 0.0026.
- The structure-following bias shrinks by 80–90 % in the mid and bright bins:
  - 0.1–0.5 local max: −0.0064 → +0.0008;
  - ≥ 0.5 local max: −0.0151 → −0.0026.
- In the darkest bin (< 0.002 local min, about 2 % of pixels) K over-corrects:
  +0.0049 → −0.0057. The blur is weaker in very dark regions.

### 8.4 Degradation-aware Stage 2 loss: P(K ∗ Ĥ_t) vs I_k

Switch `adapt.target_blur: <kernel JSON>`; null keeps the plain loss. The kernel is
`results/qrisp/stage2_dev/blur_kernel_dev_3x3.json`. Results are in
`results/qrisp/stage2_dev/blur_k3_runs.csv`.

| Setting | Loss | Δ sRGB PSNR | Δ linear PSNR | Δ SSIM | LPIPS (pretrained 0.1268) |
|---|---|---|---|---|---|
| lr 3e-5, 1000 | plain | −0.050 | +0.181 | −0.005 | 0.1366 |
| lr 3e-5, 1000 | **with K** | **+0.012** | +0.129 | −0.002 | **0.1229** |
| lr 1e-5, 2000 | plain | +0.001 | +0.164 | −0.005 | 0.1360 |
| lr 1e-5, 2000 | **with K** | **+0.027** | +0.111 | −0.003 | **0.1233** |
| lr 1e-4, 2000 | plain | −0.383 | +0.104 | −0.025 | 0.1451 |
| lr 1e-4, 1000 | **with K** | **+0.026** | +0.115 | −0.002 | **0.1219** |
| *oracle* (lr 3e-5, 1000) | L1 vs HR | +0.169 | +0.169 | +0.001 | 0.1249 |

What this table shows:
- With K, **LPIPS improves instead of degrading**: 0.122–0.123, better than the pretrained model
  and even better than the oracle.
- sRGB PSNR turns slightly positive, about 15 % of the oracle's gain.
- At lr 1e-4 × 1000, K gives +0.03 dB (plain at lr 1e-4 × 2000: −0.38 dB). §8.5 corrects this:
  with K at lr 1e-4 × 2000 the result is still −0.35 dB, so K does not remove the drift.
- Linear PSNR gains less (+0.11 to +0.13 instead of +0.16 to +0.18). This fits the change: the
  model no longer reproduces the renderer's blur, which linear PSNR had rewarded.

Caveats:
- K was fitted on dev first halves.
- Every run used a single seed, and the sRGB effects are only about 0.03 dB.

### 8.5 Larger lr, seeds, and the formal kernel fit (Dec 7, later)

**Larger lr / more steps, with K** (seed 0):

| Setting | Δ sRGB | Δ linear | LPIPS |
|---|---|---|---|
| lr 1e-4, 2000 | −0.353 | +0.052 | 0.1328 |
| lr 3e-4, 1000 | −0.102 | −0.028 | 0.1237 |
| lr 3e-4, 2000 | −0.812 | −0.224 | 0.1380 |

K does not stop the drift of longer or faster training. The usable range is about
lr × steps ≤ 1e-4 × 1000.

**Seeds** (the seed changes the crops and their order; the pretrained model is the same):

| Setting | seed | Δ sRGB | Δ linear | Δ SSIM | LPIPS |
|---|---|---|---|---|---|
| lr 1e-4, 1000 | 0 / 1 / 2 | +0.026 / −0.183 / −0.026 | +0.115 / +0.080 / +0.126 | −0.002 / −0.012 / −0.009 | 0.1219 / 0.1270 / 0.1273 |
| lr 1e-5, 2000 | 0 / 1 / 2 | +0.027 / −0.019 / −0.034 | +0.111 / +0.048 / +0.096 | −0.003 / −0.007 / −0.004 | 0.1233 / 0.1226 / 0.1234 |

- **sRGB PSNR: no gain.** The means are −0.061 (lr 1e-4) and −0.009 (lr 1e-5). The seed-0
  numbers of §8.4 were the luckiest of three seeds.
- **LPIPS: the gain holds at lr 1e-5 × 2000.** All three seeds score 0.1226–0.1234 against
  0.1268 pretrained (about −0.004, which is better than the oracle's 0.1249). At lr 1e-4 the gain
  holds for one seed only.
- **Linear PSNR stays positive for all seeds** (+0.05 to +0.13), but varies a lot between seeds.
- **SSIM is slightly worse for every seed.**
- The oracle was run with one seed only, so its variance is unknown. The dev headroom
  (+0.17 dB) is not much larger than this seed spread.

**Formal kernel fit.** `scripts/fit_blur_kernel.py` fits K on any scenes whose HR may be used.
- Default scenes: `splits.source_train`. Test scenes are refused. For the dev scene, only the
  first halves are read.
- Even frames fit K; odd frames are held out.
- It writes the pooled K, per-scene kernels (to check that K transfers across scenes) and the
  held-out MSE to `results/qrisp/calibration/blur_kernel.json`.
- On the dev first halves, it reproduces the prototype: centre 0.658 vs 0.661, sum 0.999.
  Held-out target MSE: 0.002910 vs HR, 0.002775 vs K∗HR (−4.6 %). Runtime: 30 s.
- Output: `results/qrisp/stage2_dev/blur_kernel_fitscript_dev.json`.
- For A or B (source scenes):
  `python scripts/fit_blur_kernel.py --config configs/qrisp.yaml`.

**Status after §8.5.**
- On dev, the degradation-aware loss fixes the perceptual degradation of plain Stage 2: LPIPS
  improves consistently at lr 1e-5 × 2000.
- It does not give a reliable PSNR gain.
- Whether this is enough for the project is a team decision (§6.2).

### 8.6 Probe loss Q: quality signal and checkpoint choice (Q1/Q2, Dec 10)

**What Q is.** The Stage 2 loss, P(K ∗ Ĥ_t) vs I_k, measured on probe frames held out from
training (`src/adapt/probe.py`), with no gradients and no HR. With `adapt.probe` set, the trainer
logs Q at step 0 and every `eval_every` steps and keeps the lowest-Q checkpoint as `best_q.pt`.

**Setup.**
- Dev K (`results/qrisp/stage2_dev/blur_kernel_dev_3x3.json`), 3000 steps.
- Probe: every 4th segment of the dev adaptation halves (`{segments_every: 4}`, 72 scored frames).
- Q every 100 steps; `save_steps: true` keeps every checkpoint.
- Every 2nd checkpoint was scored on every 2nd frame of the evaluation halves
  (`scripts/diagnostics/stage2_q_vs_quality.py --every 2`).
- Runs: Q1 = lr 1e-5 / 3e-5 / 1e-4, seed 0. Q2 = lr 1e-5 / 3e-5, seeds 1 and 2.
- Results: `results/qrisp/stage2_dev/q_vs_quality.{csv,md}` (Q1) and `q2_seeds.{csv,md}` (Q2).

**Q1: does Q track quality?** Spearman ρ over 17 checkpoints per run. Q is a loss, so the
expected signs are ρ < 0 against PSNR and ρ > 0 against LPIPS.

| Runs | ρ(Q, sRGB PSNR) | ρ(Q, linear PSNR) | ρ(Q, LPIPS) |
|---|---|---|---|
| seed 0, lr 1e-4 / 1e-5 / 3e-5 | −0.55 / −0.39 / −0.33 | −0.72 / −0.59 / −0.60 | +0.48 / +0.70 / +0.42 |
| seed 0, pooled (51) | −0.34 | −0.67 | +0.52 |
| seeds 1–2, pooled (68) | −0.15 | −0.41 | +0.33 |

- All signs are as expected against linear PSNR and LPIPS, in every run.
- Q tracks linear PSNR best, as expected: it is computed in linear space.
- Against sRGB PSNR, the correlation is weak and not reliable (two of four seed-1/2 runs have
  ρ > 0). The sRGB changes between checkpoints are only a few hundredths of a dB.

**Q2: which checkpoint?** Change against the pretrained model (26.979 dB / LPIPS 0.1268), on
the same frames. "Best by HR" is an upper bound, not a method.

| lr | seed | fixed 2000 steps | lowest Q (`best_q.pt`) | best by HR |
|---|---|---|---|---|
| 3e-5 | 0 / 1 / 2 | −0.391 / −0.107 / −0.107 dB | +0.009 / −0.021 / +0.002 dB | +0.009 / −0.019 / +0.002 dB |
| 3e-5 | LPIPS | 0.1248 / 0.1234 / 0.1251 | 0.1222 / 0.1229 / 0.1242 | 0.1222 / 0.1226 / 0.1242 |
| 1e-5 | 0 / 1 / 2 | −0.181 / −0.078 / −0.078 dB | −0.007 / −0.037 / −0.004 dB | +0.013 / +0.004 / +0.005 dB |
| 1e-5 | LPIPS | 0.1236 / 0.1225 / 0.1242 | 0.1225 / 0.1225 / 0.1231 | 0.1220 / 0.1243 / 0.1240 |

- **The lowest-Q checkpoint does not drift.** In all 6 runs, sRGB stays within 0.04 dB of the
  pretrained model and LPIPS improves by 0.003–0.005. Mean over seeds at lr 3e-5: −0.003 dB,
  LPIPS −0.0037.
- **A fixed step can be a bad step.** All 6 runs lose 0.08–0.39 dB sRGB at step 2000, but step
  2000 is an isolated bad step: it is the worst checkpoint in only 2 of the 7 runs (Q1 + Q2), and
  its neighbours 1800 and 2200 are normal. The full evaluation below shows only −0.04 dB at step 3000.
  The fair summary: in all 7 runs, the lowest-Q checkpoint beats at least 11 of the other 14
  scored checkpoints in sRGB PSNR (B, Dec 14; checked by C).
- **The HR-chosen checkpoint does not gain sRGB either.** On dev, the method has no sRGB headroom
  to select from, so the claim is perceptual quality (LPIPS) without loss of PSNR, not a PSNR
  gain.
- Not comparable with §8.5: these numbers use every 2nd frame and a 3000-step schedule.

**Full evaluation with a 3-seed oracle** (H2 candidate: K, lr 3e-5, 3000 steps; every frame
of the evaluation halves; mean over seeds 0/1/2; oracle = same settings, L1 vs HR, `last.pt`).
Note: this oracle ran without a probe, so it trains on all 21 dev segments, while the adapted
runs train on 15 (6 are probe segments). In C9 (§8.7) and on the test scenes (H2), the oracle uses
the same training frames as the adapted model.
Results: `results/qrisp/stage2_dev/oracle3_seeds.csv` and `bestq_full_eval.csv`.

| Model | sRGB PSNR | LPIPS | linear PSNR |
|---|---|---|---|
| Pretrained (A10) | 26.979 | 0.1268 | 27.539 |
| Adapted, `last.pt` (step 3000) | −0.037 (−0.039 / −0.026 / −0.047) | 0.1237 | +0.124 |
| Adapted, `best_q.pt` | −0.016 (+0.009 / −0.021 / −0.037) | 0.1228 | +0.065 |
| Oracle | +0.179 (+0.160 / +0.190 / +0.187) | 0.1224 | +0.189 |

- The oracle gain is now measured over 3 seeds: +0.18 ± 0.02 dB sRGB. Its seed spread is small,
  so the headroom estimate is reliable, and it is small.
- Gap Closed with `best_q.pt`: sRGB about −9 % (raw −0.016 dB, inside the seed spread); LPIPS
  about 91 % (−0.0040 of the oracle's −0.0044); linear PSNR 34 %.
- `best_q.pt` vs `last.pt` at step 3000: +0.02 dB sRGB and better LPIPS, but less linear PSNR
  (+0.065 vs +0.124). At the end of a 3000-step run, Q selection is a small gain and insurance
  against drift, not a large effect.

**Dry run of frames mode (test-scene probe).**
- `scripts/diagnostics/probe_dry_run.py` splits the adaptation frames with a given `probe` setting
  and computes Q at step 0, reading LR only.
- Dev adaptation windows are 15 frames, so `{frames: 20}` cannot be used on dev (no training
  window). `{frames: 5}` on dev splits correctly: training windows of 10 frames; the probe scores
  the last frames, and their targets are not in any training window. Q0 = 0.003561 over 63 frames.
- The test scenes are not on C's machine. The dry run with `{frames: 20}` on the test split
  is part of A14 (command in docs/tasks.md).

**Status after §8.6.** Q-based checkpoint choice is the proposed stopping rule for H2
(lr 3e-5, 3000 steps, `best_q.pt`). H2 is frozen after C9 (narrow source model, Direction 1),
because C9 is also a dev experiment and may still change the settings.

### 8.7 Direction 1: narrow source model on the dev scene (C9, Dec 14)

**Setup.**
- Model: `a_narrow` (A17), pretrained on the 3 SunTemple scenes only. On ScifiFacility it is
  0.93 dB below A10, so the adaptation has headroom.
- Stage 2: the H2 candidate settings (dev K, lr 3e-5, 3000 steps, probe `{segments_every: 4}`,
  Q every 100 steps), seeds 0/1/2.
- Oracle: the same settings (same training frames, probe segments held out), L1 vs HR,
  scored at `last.pt`.
- Every frame of the evaluation halves.
- Tables: `results/qrisp/c9/table_c9.md`; JSONs and CSVs in `results/qrisp/c9/`.
- The go/no-go rule (oracle gain ≥ 0.5 dB) gave 0.44 dB with seed 0. Since that is 2.4× the A10
  headroom and adaptation already gained +0.25 dB, the seeds were run anyway (decided Dec 14).

| Model | sRGB PSNR | LPIPS | linear PSNR |
|---|---|---|---|
| a_narrow pretrained | 26.05 | 0.1712 | 26.87 |
| Adapted, `best_q.pt` (method) | **26.26 ± 0.02** (+0.19 / +0.22 / +0.23) | **0.1545 ± 0.0010** | 27.19 |
| Adapted, `last.pt` (step 3000) | 26.24 ± 0.06 (+0.25 / +0.13 / +0.19) | 0.1558 | 27.22 |
| Oracle | 26.49 ± 0.01 | 0.1524 ± 0.0003 | 27.32 |
| A10 pretrained (reference) | 26.98 | 0.1268 | 27.54 |

- **With headroom, reference-free adaptation gains real sRGB PSNR.** Gap Closed is 49 ± 5 %
  sRGB (+0.21 of +0.44 dB) and 89 ± 5 % LPIPS. Every seed gains, and the gains are about ten times
  the seed spread.
- **`best_q.pt` beats `last.pt`.** It gives a higher mean, a third of the spread
  (±0.02 vs ±0.06 dB) and better LPIPS. Linear PSNR is slightly lower (+0.31 vs +0.35). This
  confirms the Q stopping rule.
- **The A10 result is the low-headroom case.** On A10 the oracle gains only +0.18 dB (§8.6). There
  the method keeps sRGB (−0.02 dB) and gains 92 % of the oracle's LPIPS improvement
  (`results/qrisp/h2_dev/table_dev_a10.md`). The two models together show that the method
  recovers about half of what reference fine-tuning recovers, and that it does not hurt when
  there is nothing to recover.

**C1 control on a_narrow** (seed 0, `last.pt`). The target jitter's y is flipped, so only a
sub-pixel error remains; everything else is identical:

| Target geometry | Δ sRGB | LPIPS | Δ linear |
|---|---|---|---|
| correct | +0.25 | 0.1541 | +0.37 |
| jitter y flipped | −0.34 | 0.1962 | +0.08 |

As on A10 (§8.1), the gain needs the exact sampling positions, so it is not generic fine-tuning.

**H2 frozen (Dec 14), `adapt:` in `configs/qrisp.yaml`:**
- dev K; lr 3e-5; 3000 steps; anchor, offsets and crops as in default.yaml;
- probe `{frames: 20}` (the last 20 adaptation frames of each test segment), Q every 100 steps;
- self-adaptation is scored with `best_q.pt`, the oracle with `last.pt` (the score command printed
  by `scripts/adapt.py`).
- Protocol difference to state in the report: the dev scene uses `{segments_every: 4}`, because
  its 15-frame adaptation windows are shorter than 20 frames (§8.6). The test scenes use
  `{frames: 20}`.
