# Stage 2: next directions (Dec 7)

For the whole team and AI assistants. Follows `stage2_dev_findings.md` §8 and
`stage2_bias_diagnostics.md`. Read §8 of the findings first.

## 0. Where we are and why this file exists

What is established on dev (ScifiFacility):
- **The signal is real.** Wrong target geometry destroys the gain (C1: jitter-y flip −0.67 dB,
  wrong MVs −3 to −6 dB linear); the HR reference has the lowest Stage 2 loss (§4.1).
- **With the blur kernel K**, LPIPS improves for all 3 seeds at lr 1e-5 × 2000 (0.1226–0.1234
  vs 0.1268 pretrained, better than the oracle's 0.1249). Linear PSNR is positive for all seeds.
- **No reliable sRGB PSNR gain.** Seed means −0.06 / −0.01 dB.

Why PSNR does not move:
1. **Low ceiling.** Even the oracle gains only +0.17 dB sRGB on dev; the seed spread is about as
   large.
2. **Noisy signal.** Per-sample noise (~0.0026) is about 4× the model's distance to HR (~0.0007),
   so most of each gradient step fits noise, and only lr × steps ≤ 1e-4 × 1000 is usable.
3. **Sparse signal.** t+1 / t+2 samples hit only ~26 % of HR pixels.
4. **Slightly biased targets** (LR renders are blurrier than HR), now mostly fixed by K.

No method can exceed the oracle's +0.17 dB on dev. To get a clear, measurable result before
Dec 13 we add **two directions** that keep the research question and reuse the existing code, plus
a few cheap stabilizers. Hard rules are unchanged: test-scene HR is never used before final
scoring, and the main metric stays sRGB.

---

## 1. Direction 1 — measure adaptation where there is room: controlled domain shift

**Question.** When a new scene really does hurt the pretrained model, how much of that loss can
reference-free adaptation recover? On dev the loss is tiny, so we create a setting where it is
large, instead of changing the method.

### 1.1 Setup
- **Narrow source model `a_narrow`:** pretrain on **one scene family** only, with the A10 settings
  and fewer steps. Proposed family: the three **SunTemple** scenes (visually far from ScifiFacility:
  outdoor/warm vs bright white sci-fi interior). Fallback if SunTemple is unsuitable: the three
  ScifiBase scenes (closer, so a smaller gap).
- **Target:** ScifiFacility (the dev scene), same first-half / second-half protocol as §2 of the
  findings. This keeps test scenes untouched.
- **Runs on the target**, all from `a_narrow`:
  - pretrained (no adaptation);
  - self-adapted with the current best Stage 2 setting (with K, lr 1e-5 × 2000, plus any
    stabilizer from §3 that has passed);
  - oracle (same setting, L1 vs HR);
  - 3 seeds each for self-adapted and oracle.
- **Reference point:** the A10 model on ScifiFacility (26.98 dB sRGB) shows what "trained on more
  data" gives. Report it in the same table.

### 1.2 What to check first
Before spending adaptation runs, confirm the gap: `a_narrow` on the target vs `a_narrow` on its
own validation clips, and oracle gain on the target. **Go** if the oracle gains ≥ 0.5 dB sRGB on
the target; if it is smaller, switch to the more distant family or train fewer steps.

### 1.3 Success
- **Primary:** Gap Closed (sRGB) on the target, mean over 3 seeds, with std. A clear positive
  fraction (e.g. ≥ 20 %) with LPIPS better than pretrained is a positive result for the research
  question.
- **Secondary:** the same table in linear PSNR, and the C1 wrong-geometry control repeated once
  on `a_narrow` (shows the gain still comes from exact geometry when the gap is large).

### 1.4 Cost and owner
- Pretraining `a_narrow`: one run on a free GPU, a few hours (A10 settings, e.g. 15–20k steps).
  **Start today (Dec 7).** Owner: A (or whoever has a free GPU).
- Adaptation runs: about 10 min each on the RTX 2060 → about 1.5 h for all seeds. Owner: C.
- Config: a committed `configs/qrisp_narrow.yaml` (merged over `configs/qrisp.yaml`), with
  `splits.source_train: [SunTemple, SunTempleBush, SunTempleLamps]` and
  `splits.adapt_dev: [ScifiFacility]`. It must be committed, not kept in `configs/local.yaml`,
  so that the reported numbers can be reproduced from the repo (hard rule 7).
- Checkpoint: commit only `config.yaml` + `log.jsonl` under `results/qrisp/a_narrow/`. Share
  `best.pt` through the team's shared folder: the git exception for checkpoints covers A10 only.
- Blur kernel: fit K on the narrow source scenes
  (`python scripts/fit_blur_kernel.py --config configs/qrisp_narrow.yaml
  --out results/qrisp/a_narrow/blur_kernel.json`), not on ScifiFacility.
- Caveat for the report: ScifiFacility is also the scene the Stage 2 settings were tuned on, so
  this target is slightly optimistic. If there is time, add a second target that was not used
  for tuning, e.g. one ScifiBase scene. For that scene, A10 is not a fair reference point,
  because A10 trained on it.

### 1.5 How it reads in the report
"On a scene where the pretrained model has little to gain (dev), adaptation improves LPIPS but
not PSNR, because the ceiling is within seed noise. Under a controlled domain shift where the
oracle gains X dB, reference-free adaptation recovers Y % of it."

---

## 2. Direction 2 — the Stage 2 loss as a reference-free quality signal and stopping rule

**Question.** Does the renderer-sample loss, measured on held-out future frames, track true
image quality well enough to (a) rank models and (b) choose when to stop adapting on a scene
without HR?

**Why it matters.**
- It turns our signal into a second use: a **no-reference quality estimate** for rendered frames,
  which the rendering literature lists as an open need.
- It fixes a practical problem we already hit: adaptation drifts when trained too long, and on a
  new scene there is no HR to tell when to stop. A reference-free stopping rule makes the
  method usable as is.

### 2.1 The quality estimate
For a model and a scene, the **held-out sample loss** `Q` is the Stage 2 loss (the K-aware
version, `P(K ∗ Ĥ_t)` vs `I_k`, with the depth mask) computed **without gradients** on frames
that are **not** used for adaptation updates:
- Split the adaptation half of each segment into **adapt frames** and **probe frames** (the end
  of the adaptation half). Gradients use adapt frames only; `Q` uses probe frames only. Two
  constraints keep the probe frames held out and the evaluation half untouched:
  1. **No target may lie in the evaluation half.** For a probe frame t, every target k = t + o
     must satisfy k < first scored frame. So with offsets {1, 2}, the last two probe frames serve
     only as targets, never as t.
  2. **Training clips must not use probe frames,** neither as inputs nor as targets. The
     model's history for a probe frame comes from running, without gradients, over the adapt
     frames before it.
- With the 15-frame adaptation halves of dev, only one or two probe t per segment remain. **On
  dev, hold out whole segments instead** (for example 5 of the 21), and compute `Q` on all their
  adaptation-half frames. On test scenes (150-frame adaptation halves), use the last ~20 frames
  of each adaptation half.
- `Q` contains a large constant noise floor (per-sample noise ≈ 0.0026, while model differences
  are ≈ 0.0001). The probe set must therefore stay fixed across checkpoints, so that the floor
  cancels in comparisons.
- Average over all probe frames and all valid samples. Report `Q` per scene.

### 2.2 Experiment Q1 — does Q track quality? (dev only)
1. Re-run Stage 2 on dev with checkpoints every 100 steps up to 3000 steps, at three settings that
   span good to drifting: lr 1e-5, 3e-5, 1e-4 (with K). One seed each first.
2. For every checkpoint: `Q` on probe frames, and the true sRGB PSNR, linear PSNR and LPIPS on the
   evaluation halves (standard runner).
3. Report Spearman correlation between `Q` and each true metric, per setting and pooled. Plot `Q`
   and sRGB PSNR against steps on the same figure (`outputs/stage2_next/q_vs_steps.png`).
4. Also score the existing checkpoints from findings §3 and §8 (pretrained, plain, with K, oracle,
   C1 variants) and report the rank correlation across these models.

### 2.3 Experiment Q2 — reference-free early stopping
- **Rule:** during adaptation, compute `Q` every 100 steps and keep the checkpoint with the
  lowest `Q` (optionally: stop after 3 evaluations without improvement).
- **Compare** on dev, 3 seeds: fixed steps (current H2 candidate) vs `Q`-selected checkpoint vs
  the HR-selected best checkpoint (oracle stopping, upper bound only).
- **Success:** the `Q`-selected checkpoint is never worse than pretrained in sRGB PSNR and LPIPS,
  and closes a clear part of the gap between fixed steps and oracle stopping. If Q1 shows a strong
  correlation, the stopping rule goes into H2 (it is reference-free, so it is allowed on test
  scenes).

### 2.4 Implementation notes
- Add `adapt.probe_frames` (frames held out at the end of each adaptation half, or held-out segments on dev — see §2.1;
  default 0 = off) and `adapt.eval_every` (default 0 = off) in `configs/default.yaml`.
- In `SelfAdaptTrainer`: every `eval_every` steps, compute `Q` with `torch.no_grad()` on the probe
  frames; log it in `log.jsonl`; save the checkpoint with the best `Q` as `best_q.pt` next to
  `last.pt`.
- `scripts/diagnostics/stage2_q_vs_quality.py`: reads the checkpoint folder, runs the evaluation
  runner on each checkpoint, writes `results/qrisp/stage2_dev/q_vs_quality.csv` and the plot.
- Unit test on mock: `Q` of the HR reference < `Q` of the pretrained model < `Q` of a model with
  wrong-geometry targets.
- `Q` must never read HR. Add an assertion like the one in `SelfAdaptTrainer`.

### 2.5 Cost and owner
- Owner: C (trainer changes) and B (analysis script, plots). About half a day of code; runs are
  about 10–15 min each.

### 2.6 How it reads in the report
"The renderer-sample loss on held-out frames ranks models in the same order as the true metrics
(Spearman ρ = …), and selecting the adaptation checkpoint by this loss avoids the drift of fixed
schedules without any reference image."

---

## 3. Cheap stabilizers (try alongside, keep only what helps)

These address the noise, not the ceiling, so they will not make large gains on dev. Each is a
config change and a ~10-minute run. Judge them by **mean and std over 3 seeds** (sRGB, linear,
LPIPS), against the current best (with K, lr 1e-5 × 2000).

| ID | Change | Why |
|---|---|---|
| S1 | More future frames **with K**: offsets t+1…t+4, then t+1…t+8 | More samples per step lowers gradient noise. The earlier t+1…t+4 test ran without K, when the targets were still biased |
| S2 | Larger effective batch: batch 8–16 or full-frame crops (gradient accumulation if memory is short) | Same reason, more samples per step |
| S3 | **EMA of weights** (decay 0.99–0.999), evaluate the EMA model | Averages out seed-to-seed noise; a few lines of code |
| S4 | Update only the last layer / blending head (already supported as a freezing choice) | Fewer free parameters fit less noise; same idea as adaptive parameter preservation in test-time adaptation for SR |

Keep a stabilizer for H2 only if it improves the 3-seed mean without increasing the std.

---

## 4. Schedule

Summary only; the binding tasks, commands and dates are in [tasks.md](tasks.md) §5.

| Date | A | B | C |
|---|---|---|---|
| Dec 7 | A16 (fit K on source scenes), then start `a_narrow` pretraining (A17) | Analysis script for Q1 (on existing checkpoints first) | `probe_frames` / `eval_every` / `best_q.pt` in the trainer; S1–S3 runs |
| Dec 8 | A11 README check | Q1 on the new checkpoint sweeps; correlation table and plot | Q1 sweeps (3 settings × 30 checkpoints); S4; first `a_narrow` adaptation if ready |
| Dec 9 | A11 / A12 (C runs the Direction 1 gap check and adaptation, C9) | Q2 comparison table | Decide stopping rule + stabilizers |
| Dec 10 | — | — | **Freeze H2**: K + chosen settings + (if Q2 passes) `Q`-based stopping |
| Dec 11–13 | A14 oracle + self-adapted runs on test (C5 moved to A) | B12 results table incl. Directions 1 and 2 | C6 analysis, ablation table, report |

Cut order if behind: S4 → S2 → Q2 (keep Q1 correlation) → Direction 1 seeds (keep 1 seed).
Never cut: H2 / H3 on test scenes, the README check.

## 5. Report structure after these directions

1. **The renderer's samples are a valid supervision signal:** C1 wrong-geometry controls, linear
   gap closed, loss ordering, LPIPS improvement with K (3 seeds).
2. **How much it can recover depends on the headroom:** dev (small ceiling, gains within seed
   noise) vs Direction 1 (controlled shift, Gap Closed = Y %), plus the test scenes.
3. **The same signal is a reference-free quality estimate:** Direction 2 correlation and
   early-stopping results.

Test-scene results are reported as they come, after H2, whatever they show.

## 6. Related work to cite for these directions

Check every entry below (authors, venue, year) against the paper itself before it goes into the report.

- H. Choi et al., *Online Neural Denoising with Cross-Regression for Interactive Rendering*, ACM
  TOG (SIGGRAPH Asia) 2024: trains a denoiser online using only runtime image sequences, no
  reference images. Closest rendering precedent for reference-free adaptation.
- Z. Deng et al., *Efficient Test-Time Adaptation for Super-Resolution with Second-Order
  Degradation and Reconstruction* (SRTTA), NeurIPS 2023: test-time adaptation for SR; keeps most
  parameters fixed to avoid forgetting (related to S4).
- J. Yoo and T. H. Kim, *Self-Supervised Adaptation for Video Super-Resolution*, 2021: test-time
  adaptation of a pretrained VSR network without ground truth, with test-time distillation.
- G. Bhat et al., *Self-Supervised Burst Super-Resolution*, ICCV 2023; J. Lehtinen et al.,
  *Noise2Noise*, ICML 2018 (already cited).
- The need for no-reference quality assessment of rendered content is noted in, e.g., work on
  classifier-guided temporal supersampling (Computer Graphics Forum, 2023).
