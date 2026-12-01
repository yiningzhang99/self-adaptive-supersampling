# QRISP results (B, Nov 29)

Numbers only (JSON / CSV); no QRISP frames, images or checkpoints. Data: the 3 test scenes and
the 4 training scenes A has (ScifiFacility, ScifiBaseStartStop, ScifiBaseNightStartStop,
SunTempleBush), extracted to `data/qrisp/` (540p + 1080p only). B5 / B7 ran on all 4 training
scenes; the eval JSONs (Dec 1) use the provisional split of `configs/qrisp.yaml`
(`--config configs/qrisp.yaml`; dev = SunTempleBush).

## B3. Bicubic baseline (`eval/`, `scripts/evaluate.py --config configs/qrisp.yaml --method bicubic`)

Metric space sRGB (src/eval/metrics.py). Input = `540p/MipBiasMinus1Jittered` (the method's
input), bicubic in linear RGB, reference = `1080p/Enhanced`. Last column (B8): linear-RGB PSNR,
mean over scenes, the runner's `paper` field (paper comparison only).

| Split / frames | PSNR (mean over frames) | PSNR (mean over scenes) | SSIM | LPIPS | linear PSNR, mean over scenes |
|---|---|---|---|---|---|
| test, full (1500) | **26.46** | 25.96 | 0.807 | 0.207 | **29.22** (paper: 29.51) |
| test, second half (750) | **25.88** | 25.37 | 0.798 | 0.212 | 28.07 |
| dev (SunTempleBush), full (330) | 23.05 | 23.05 | 0.697 | 0.284 | 27.35 |
| dev, second half (165) | 23.05 | 23.05 | 0.697 | 0.284 | 27.33 |

Per scene (test, full): AbandonedSchool 25.23, SeaPort 23.45, SpaceShipDemo 29.19 dB.
(The Nov 29 JSONs had one bad frame, SeaPort 120: 21.34 instead of 24.11 dB, from a run made
while other jobs were loading the machine; recomputed on cpu and mps it is 24.11, as in the sweep.
The Dec 1 JSONs are correct; the means change by < 0.01 dB.)

**Paper: 29.51 dB, we get 26.46 dB (−3 dB).** Not a loader bug. `python scripts/run_bicubic_sweep.py
--split test` (src/checks/bicubic_sweep.py, per-frame CSV in `checks/qrisp_bicubic_sweep.csv`)
recomputes PSNR straight from the PNGs for all 1500 test frames under every combination of input
folder × upsampler × interpolation space × metric space, and reproduces our 26.46 / 25.88 dB
exactly. Full set, bicubic:

| Input (540p) | interp. | metric sRGB, mean over frames | metric linear, mean over frames | metric linear, **mean over scenes** |
|---|---|---|---|---|
| MipBiasMinus1Jittered (ours) | linear | **26.46** (ours) | 30.22 | **29.22** |
| Native | sRGB | 27.66 | 31.08 | 29.97 |
| MipBiasMinus1 | sRGB | 28.20 | 31.49 | 30.43 |
| 1080p Native (not an upsampler) | – | 32.00 | 35.47 | |

No sRGB-space setting reaches 29.51 dB (best: 28.66, MipBiasMinus1 + bilinear). **Linear-space
PSNR averaged over the 3 scenes gives 29.2–30.0 dB, which brackets the paper's 29.51**, so the
paper most likely scored in linear RGB, mean over scenes. Decision for C: keep sRGB (standard for
8-bit images; LPIPS needs sRGB anyway), or switch `METRIC_SPACE` to linear for PSNR / SSIM to
be comparable with the paper's table. Either way all methods are scored the same way. Per scene,
ours in linear: AbandonedSchool 30.14, SeaPort 24.23, SpaceShipDemo 33.30 dB.

## B5. Static signal check (`checks/qrisp_static_source_train.csv`)

69 stationary-camera ranges (4–11 frames, spp 1.0–2.8, coverage 0.5–1.0). Mean per scene
(PSNR, linear RGB, covered pixels):

| Scene | ranges | correct | flip jitter x | flip jitter y | zero jitter |
|---|---|---|---|---|---|
| ScifiFacility | 1 | 31.57 | 26.80 | 25.27 | 29.28 |
| ScifiBaseStartStop | 37 | 28.55 | 25.04 | 24.61 | 27.46 |
| ScifiBaseNightStartStop | 20 | 29.72 | 27.68 | 26.62 | 29.34 |
| SunTempleBush | 11 | 30.50 | 26.29 | 27.18 | 29.09 |

- Jitter convention confirmed: correct beats both flipped axes in **69 / 69** ranges (median +3.4 dB).
- Zero jitter is close (median −1.0 dB) and wins in 17 / 69 ranges; those are the low ranges
  (17–23 dB), most likely objects moving while the camera is stopped. With only ~2.5 samples per
  HR pixel (vs 4 on mock) the gain over zero jitter is small.

## B7. Dynamic signal check (`checks/qrisp_dynamic_source_train_*.csv`)

Mean over target frames (PSNR, linear RGB); `kept` = fraction of samples passing the depth test.

| N | Scene | targets | correct | negated / zero / flip-y MV | flip jitter y | cov | spp | kept |
|---|---|---|---|---|---|---|---|---|
| 16 | ScifiFacility | 40 | 24.50 | 13.6 / 14.7 / 14.8 | 22.61 | 0.41 | 3.5 | 0.39 |
| 16 + reject edges | ScifiFacility | 40 | 25.00 | 13.6 / 14.8 / 14.9 | 23.02 | 0.39 | 3.5 | 0.36 |
| 8 | ScifiFacility | 61 | 24.68 | 13.6 / 14.8 / 14.9 | 22.48 | 0.42 | 2.2 | 0.47 |
| 8 | ScifiBaseStartStop | 6 | 29.47 | 19.1 / 20.7 / 21.0 | 27.44 | 0.64 | 2.1 | 0.69 |
| 8 | ScifiBaseNightStartStop | 20 | 28.65 | 20.3 / 20.4 / 21.0 | 27.17 | 0.63 | 2.2 | 0.68 |
| 8 | SunTempleBush | 11 | 29.08 | 18.8 / 20.2 / 20.8 | 27.91 | 0.54 | 1.9 | 0.53 |
| 8 + reject edges | ScifiFacility | 61 | 25.15 | 13.7 / 14.9 / 15.0 | 22.85 | 0.39 | 2.2 | 0.45 |
| 8 + reject edges | ScifiBaseStartStop | 6 | 30.70 | 19.4 / 21.1 / 21.3 | 28.51 | 0.59 | 2.1 | 0.63 |
| 8 + reject edges | ScifiBaseNightStartStop | 20 | 28.97 | 20.3 / 20.4 / 20.9 | 27.46 | 0.57 | 2.2 | 0.62 |
| 8 + reject edges | SunTempleBush | 11 | 33.70 | 18.9 / 20.5 / 21.1 | 31.04 | 0.36 | 2.0 | 0.37 |

- MV / jitter conventions confirmed on moving frames: correct beats every wrong variant in
  39 / 40 (N = 16) and 97 / 98 (N = 8) target frames; wrong MVs are 8–11 dB lower, flipped jitter
  1.2–2.2 dB lower.
- `--reject-edges` raises correct by +0.3–4.6 dB (SunTempleBush 29.1 → 33.7) at the cost of
  coverage (SunTempleBush 0.54 → 0.36); still 97 / 98 wins.
- N = 16 gives targets only in ScifiFacility (the other scenes stop every ~30 frames, see the B7
  note in docs/tasks.md); N = 8 gives targets in all 4 scenes.
- Compared with mock (coverage 0.72–0.97, kept 0.91–0.93), coverage (0.4–0.6) and kept
  (0.4–0.7) are low on QRISP: fewer than half of the HR pixels get a target. Stage 2 will
  supervise only those pixels.
