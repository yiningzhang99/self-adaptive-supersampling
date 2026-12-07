# Stage 2 bias diagnostics and controls (plan for Dec 7–8)

For the whole team and AI assistants. Follows `stage2_dev_findings.md`. Read that file first.

## 0. Why this file exists

Stage 2 closes the oracle gap in **linear** PSNR on dev but not in **sRGB** PSNR / LPIPS. The
adapted model brightens dark pixels and darkens the brightest ones (findings §4.4).

The key clue is the `Samples` column of findings §4.4: **the traced targets themselves are
biased** by brightness (+0.0022 in the darkest bin, −0.0048 in the brightest). The model is not
inventing the error; it is learning a biased target more faithfully. Fixing the targets is
therefore more direct than regularizing the output.

There are two candidate causes. They need different fixes, so we first tell them apart:

| Hypothesis | Mechanism | Predicts |
|---|---|---|
| **H-blur**: misregistration / blur | Traced samples land slightly off; averaging them blurs the target. Local maxima get darker, local minima brighter | Bias appears at **edges and small bright/dark details**, near zero in **flat regions** |
| **H-tone**: averaging domain mismatch | The HR reference (2160p + 8× MSAA, downsampled) was most likely averaged **before** tone mapping / sRGB encoding, while our samples are **after** it. A nonlinear curve applied after averaging ≠ averaging after the curve: in the toe (darks) the mean of mapped values is too bright, near saturation (brights) it is too dark | Bias depends on **absolute luminance**, and is present **even in flat regions** |

The signs observed (dark +, bright −) fit both, which is why we need the tests below.

**Data rules.** Diagnostics D1–D3 use source scenes and the dev scene (ScifiFacility), where HR is
allowed. **Never test scenes** (hard rule 2). D1–D3 need no training.

---

## 1. Diagnostics (no training)

### D1. Bias in flat vs edge regions — separates H-blur from H-tone

**Owner:** B. **Time:** ~2 h. **Script:** `scripts/diagnostics/stage2_bias_flat_vs_edge.py`
(extend `stage2_bias_by_brightness.py`).

Inputs, two sources of "targets":
1. **Static:** the static-check accumulation (`accumulate_to_hr` over each stationary range in
   the 9 source scenes + dev), average = sums / counts, covered pixels with counts ≥ 2.
2. **Traced:** the exact Stage 2 targets on dev first halves: `accumulate_future(clip, t, ks=[1, 2], scale=2)`
   with `reject_edges` as in `configs/default.yaml`.

For each target pixel:
- `L_hr` = linear luminance of HR (0.2126 R + 0.7152 G + 0.0722 B).
- `c` = local contrast of HR luminance: standard deviation in a 5×5 window (linear).
- Contrast class by quantiles of `c` within the scene: **flat** (lowest 30 %), **mid**, **edge**
  (highest 20 %).
- Bias = mean of (target − HR), per channel then averaged, **linear**.

Output: a table (CSV `runs/diagnostics/bias_flat_vs_edge.csv`) with rows = the 5 luminance bins
of findings §4.4 (< 0.002, 0.002–0.02, 0.02–0.1, 0.1–0.5, ≥ 0.5) and columns = flat / mid /
edge, for static and traced separately. Also print the pixel share per cell.

**Decision rule** (use the darkest and brightest bins):

| Result | Conclusion |
|---|---|
| Flat-region bias ≥ about half of the all-pixel bias, same sign | **H-tone** dominates |
| Flat-region bias ≈ 0, bias concentrated in edge class | **H-blur** dominates |
| Both clearly present | Mixed: apply the H-tone fix and tighter rejection |

Sanity check: also bin the **pretrained** output the same way. If its bias pattern matches the
targets', report it (it suggests the pretrained model learned the same mismatch from HR-supervised
training on smoothed inputs).

### D2. Which averaging domain matches the reference — tests H-tone directly

**Owner:** B. **Time:** ~1 h (same loop as D1, static targets only).

On every stationary range (source + dev), build three averages per HR pixel from the same samples:
1. **linear:** `srgb_to_linear(samples)` averaged, then compared in linear (current method).
2. **sRGB:** the raw sRGB-encoded values (`uint8 / 255`, no conversion) averaged, then
   `srgb_to_linear` of the average.
3. (reference point) **nearest single sample**: the one sample per HR pixel closest to the pixel
   center, no averaging.

For each: PSNR vs HR in sRGB and linear (covered pixels, counts ≥ 2), and the signed bias per
luminance bin (flat pixels only, using D1's contrast classes).

Output: `runs/diagnostics/averaging_domain.csv` + a 3-row summary table.

**Reading it:**
- If (2) has clearly smaller bright/dark bias and higher PSNR than (1), the reference behaves like an
  average of encoded values → fix **F1** (loss in sRGB).
- If neither (1) nor (2) removes the bias, the mismatch is a curve we do not have (tone mapping
  before encoding) → fix **F2** (calibrated targets).

### D3. Calibration curve from source scenes — tests whether the bias is correctable

**Owner:** B. **Time:** ~1–2 h.

1. On the **9 source scenes** only (static ranges, flat + mid pixels, counts ≥ 2): for each
   channel, bin pixels by the **linear sample average** `a` (fine bins, e.g. 64 log-spaced bins in
   [1e-4, 1]) and record the mean of `HR − a` per bin. This is the bias curve `b(a)`.
2. **Stability:** fit `b(a)` on a random half of the source scenes and evaluate on the other half
   (and on dev). Report the residual bias per luminance bin before and after correction
   `a + b(a)`.
3. Plot `b(a)` for each fold in one figure: `outputs/diagnostics/bias_curve.png`.

**Pass** if the curve is smooth, similar across folds, and removes most of the bias on held-out
scenes and on dev. Save the curve as `results/qrisp/calibration/bias_curve.json` (bin centers +
values per channel). Source scenes may use HR, so this is allowed for the method.

---

## 2. Candidate fixes (choose on dev only, after D1–D3)

All fixes are reference-free on the target scene. Implement behind config keys in
`src/adapt/losses.py`, prototype first.

| ID | When | Change | Config key (proposal) |
|---|---|---|---|
| **F1** | D2: sRGB averaging matches the reference | Compute the future-sample L2 on **sRGB-encoded** values: `linear_to_srgb(P(Ĥ))` vs the raw sRGB sample (`uint8 / 255`, not a linear→sRGB round trip). The per-pixel optimum becomes the sRGB-domain mean. Note: this is **not** the earlier sRGB-slope-weighted prototype, whose optimum stayed at the linear mean | `adapt.loss_space: srgb` (default `linear`) |
| **F2** | D3 passes | **Debias targets** before the loss: `target = sample + b(â)`, where `â` is the matching value of the **pretrained** prediction (computed without gradients, so the correction does not move with θ). Curve from `results/qrisp/calibration/bias_curve.json` | `adapt.target_calibration: <path or null>` |
| **F3** | D1: H-blur dominates | Stricter target selection: tighter depth-test threshold, reject samples whose traced position moved more than a threshold between t+1 and t+2, keep `reject_edges` | `adapt.reject_rel_thr`, `adapt.max_trace_disagreement` |
| **F4** | Fallback / combine | C's planned low-frequency consistency term to the pretrained output (findings §6.1). Prevents tone drift, but also blocks real low-frequency improvements (the oracle lowers low-frequency error 0.032 → 0.029) | `adapt.lf_consistency_weight` |

**Evaluation of each fix on dev** (same protocol as findings §3): best lr / steps from §3 (lr 3e-5,
1000 and 2000 steps), report Δ sRGB PSNR, Δ linear PSNR, LPIPS, and the bias-by-brightness table.
**Success:** sRGB PSNR up, LPIPS not worse, linear PSNR still up, dark / bright bias smaller than
pretrained. Run the winner with **3 seeds** before H2.

---

## 3. Controls that show self-adaptation works (independent of the sRGB fix)

These support the claim "the reference-free signal carries real information" whatever happens
in sRGB. Each run takes about 6–10 min on dev.

### C1. Wrong-geometry targets (most important)

**Owner:** C. Same setting as the best run (lr 3e-5, 1000 steps), one change: the targets are
built with wrong geometry, reusing the variants of the dynamic check (`apply_variant`):

| Variant | What changes |
|---|---|
| `correct` | baseline (already have it) |
| `negated_mv` | motion vectors negated when tracing |
| `zero_jitter` | sample positions at pixel centers |
| `shuffled_jitter` | jitter offsets permuted across frames within the clip |
| `flip_jitter_y` | jitter y sign flipped |

Add a debug-only key `adapt.target_variant` (default `correct`, documented as an ablation switch,
never used in H2).

**Expected:** only `correct` gives a linear gain close to the oracle; wrong variants give clearly
smaller gains or losses. This shows the gain comes from the exact jitter and motion, not from
generic fine-tuning. Table: Δ linear, Δ sRGB, LPIPS per variant.

### C2. Seeds

3 seeds for: self-adapted (best setting), oracle (same setting), and the chosen fix. Report mean ±
std. Effects are ~0.1–0.2 dB, so without this no claim is safe.

### C3. Second held-out scene (replication without test data)

**Owner:** C (task C2 in `tasks.md`). Use the **A9** checkpoint, trained with **SunTempleBush held
out**. Run pretrained / self-adapted / oracle on SunTempleBush with the same settings (split
override in `configs/local.yaml`; do not commit). If the A9 checkpoint is no longer available,
skip and say so in the report.

### C4. Already planned (A15, after H2)

`future_offsets: [1]`; `reject_edges: false`; another freezing choice.

### C5. Optional: larger domain gap

Only if a GPU is free: pretrain on one scene family (e.g. the three SunTemple scenes) with the A10
settings and fewer steps, then adapt to ScifiFacility. A bigger oracle gain makes the mechanism
easier to see. Skip if it threatens Dec 13.

---

## 4. Schedule and outputs

| Date | B | C | A |
|---|---|---|---|
| Dec 7 | D1, D2 | F4 prototype (as planned), C1 runs | A11 README check (unchanged) |
| Dec 8 | D3; share D1–D3 tables in the team chat | Pick fix (F1 / F2 / F3 / F4) on dev from D1–D3; C3 | Help C with seeds (C2) if a GPU is free |
| Dec 9–10 | B12 table: add rows for C1 controls and seeds | Winner with 3 seeds → **freeze H2 (Dec 10)** | A14 oracle runs after H2 |

All new numbers go into a new section **§8 "Bias diagnostics and controls"** at the end of
`stage2_dev_findings.md`, with the CSV paths. Scripts go into `scripts/diagnostics/`; outputs into
`runs/diagnostics/` (git-ignored) except `results/qrisp/calibration/bias_curve.json`.

## 5. How this goes into the report

Two levels of evidence:
1. **The signal is real:** loss ordering (HR lowest), no shortcut, C1 wrong-geometry controls, linear
   gap closed, C2 seeds, C3 replication.
2. **Turning it into perceptual gains:** sRGB / LPIPS results, the D1–D3 diagnosis of the target bias,
   and the fix (or, if none works, the analysis of why).

The main metric stays sRGB, as fixed before the experiments.
