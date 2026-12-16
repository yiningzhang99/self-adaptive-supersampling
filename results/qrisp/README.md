# QRISP results (B, Nov 29; split updated Dec 1)

Numbers only (JSON / CSV); no QRISP frames, images or checkpoints. Data in `data/qrisp/`
(540p + 1080p only): the 3 test scenes and, since Dec 1, all 10 training scenes. B5 / B7 ran on the first 4 training scenes (ScifiFacility, ScifiBaseStartStop,
ScifiBaseNightStartStop, SunTempleBush). The eval JSONs use the final split of
`configs/qrisp.yaml` (B4, `--config configs/qrisp.yaml`; dev = ScifiFacility).

## B3. Bicubic baseline (`eval/`, `scripts/evaluate.py --config configs/qrisp.yaml --method bicubic`)

Metric space sRGB (src/eval/metrics.py). Input = `540p/MipBiasMinus1Jittered` (the method's
input), bicubic in linear RGB, reference = `1080p/Enhanced`. Last column (B8): linear-RGB PSNR,
mean over scenes, the runner's `paper` field (paper comparison only).

| Split / frames | PSNR (mean over frames) | PSNR (mean over scenes) | SSIM | LPIPS | linear PSNR, mean over scenes |
|---|---|---|---|---|---|
| test, full (1500) | **26.46** | 25.96 | 0.807 | 0.207 | **29.22** (paper: 29.51) |
| test, second half (750) | **25.88** | 25.37 | 0.798 | 0.212 | 28.07 |
| dev (ScifiFacility), full (630) | 23.79 | 23.79 | 0.816 | 0.215 | 24.62 |
| dev, second half (315) | 23.56 | 23.56 | 0.808 | 0.219 | 24.40 |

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

## B4. Dev scene (`checks/qrisp_scene_stats.json`, `python scripts/run_scene_stats.py --device mps --grid`)

Training scenes only (test scenes are refused). Per scene, the middle frame of each segment
(≤ 40 frames) of the LR input, in sRGB: AlexNet features of the LPIPS net (5 layers,
unit-normalized per pixel, averaged over space) and a 4×4×4 color histogram. Distance between
scenes: cosine distance averaged over the 5 layers (deep), Hellinger distance (color).
Distinctness = distance to the nearest other scene. All 10 training scenes.

| Scene | deep: nearest | dist | color: nearest | dist | grad | bicubic (dB, sRGB) |
|---|---|---|---|---|---|---|
| **ScifiFacility** | ScifiBaseStartStop | **0.184** | SunTempleBush | **0.473** | 0.034 | 23.81 |
| ScifiBaseNightStartStop | SunTempleLamps | 0.099 | CBApocalypse | 0.237 | 0.015 | 27.30 |
| SunTempleBush | FloodedGroundsBridges | 0.089 | SunTemple | 0.200 | 0.051 | 22.57 |
| SunTemple | SunTempleLamps | 0.073 | SunTempleBush | 0.200 | 0.026 | 30.25 |
| SunTempleLamps | SunTemple | 0.073 | ScifiBase | 0.207 | 0.024 | 26.86 |
| FloodedGroundsBridges | FloodedGrounds | 0.063 | FloodedGrounds | 0.254 | 0.056 | 20.75 |
| CBApocalypse | FloodedGrounds | 0.042 | FloodedGrounds | 0.146 | 0.031 | 26.33 |
| FloodedGrounds | CBApocalypse | 0.042 | CBApocalypse | 0.146 | 0.041 | 23.87 |
| ScifiBase | ScifiBaseStartStop | 0.023 | ScifiBaseStartStop | 0.194 | 0.038 | 23.62 |
| ScifiBaseStartStop | ScifiBase | 0.023 | ScifiBase | 0.194 | 0.038 | 23.51 |

(grad: mean luminance gradient of the LR frame; bicubic: on the sampled frames.)

**Dev = ScifiFacility** (`configs/qrisp.yaml`):
- Most distinct on both measures, by a wide margin (deep 0.184 vs 0.099 next; color 0.47 vs
  0.25 next). It is the only bright, white, clean interior (look at `outputs/b4/scene_grid.png`).
- No sibling: the other scenes come in families sharing geometry and assets (ScifiBase,
  -StartStop, -NightStartStop; SunTemple, -Bush, -Lamps; FloodedGrounds, -Bridges). Holding out
  one family member would leave its near duplicate in the source set and hide the
  generalization gap. CBApocalypse also has no sibling, but it is close to FloodedGrounds.
- Mid difficulty for bicubic (23.8 dB; the scenes range from 20.8 to 30.3).
- Most Stage 2 signal (B7): the only scene with N = 16 targets, and 61 of the 98 N = 8 targets.
- Trade-off: SpaceShipDemo (test) is also a sci-fi interior, so the source set loses its most
  similar scene. That is the point of a dev scene (an unseen scene, like the test scenes), and the
  ScifiBase family stays in the source set.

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

## B11. Test baselines with the A10 checkpoint (`table_test.md`, `eval/b11_*.json`)

Test scenes, second halves (750 frames), sRGB, with the temporal metric (B13):

```
python scripts/evaluate.py --config configs/qrisp.yaml --method bicubic --split test --frames second_half --metrics psnr ssim lpips temporal --device mps --name b11_bicubic_test_second_half
python scripts/evaluate.py --config configs/qrisp.yaml --method nss --checkpoint results/qrisp/a10/best.pt --split test --frames second_half --metrics psnr ssim lpips temporal --device cpu --name b11_pretrained_test_second_half
python scripts/results_table.py --bicubic results/qrisp/eval/b11_bicubic_test_second_half.json --pretrained results/qrisp/eval/b11_pretrained_test_second_half.json --out results/qrisp/table_test
```

| Scene | frames | PSNR bicubic → NSS | SSIM | LPIPS | tdiff |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 25.12 → 27.83 (+2.72) | 0.742 → 0.812 | 0.245 → 0.158 | 5.7e-3 → 1.7e-3 |
| SeaPort | 150 | 22.79 → 25.25 (+2.46) | 0.781 → 0.852 | 0.247 → 0.168 | 5.8e-3 → 1.6e-3 |
| SpaceShipDemo | 300 | 28.20 → 30.58 (+2.38) | 0.862 → 0.905 | 0.161 → 0.106 | 4.7e-3 → 2.4e-3 |
| **mean over scenes** | 750 | **25.37 → 27.89 (+2.52)** | 0.795 → 0.856 | 0.217 → 0.144 | 5.4e-3 → 1.9e-3 |

- Bicubic second half reproduces B3 exactly (25.88 dB mean over frames).
- **Score on CPU, not MPS.** A first bicubic run on MPS gave a few impossible frames (SSIM up to
  1.7, PSNR off by up to 0.02 dB in the scene mean), not reproducible frame by frame. All B9 / B11
  numbers here are CPU runs (NSS always ran on CPU); `evaluate` now raises on impossible scores.
- Linear-RGB PSNR (paper comparison only): bicubic 28.07, NSS 30.52 dB.
- Temporal: NSS removes most of the bicubic jitter shimmer (tdiff ÷3). NSS `twarp` (1.9e-3) is
  below the reference's own `twarp_ref` (2.9e-3): it is temporally *smoother* than the reference
  (over-smoothing of changes, e.g. the very low twarp on AbandonedSchool, 7e-4 vs 1.7e-3).
- Per segment the gain is +1.8 to +3.0 dB (per frame +0.9 to +5.9), but the absolute level varies more:
  AbandonedSchool seg 0 (dense foliage) 22.8 dB vs seg 1 32.9 dB; SpaceShipDemo seg 1 drops from
  ~35 to ~20 dB at its end (both methods, `outputs/b10/psnr_test.png`).
- Visual (`outputs/b10/crops_*`, frame 225 of segment 0, box = largest bicubic error): NSS removes
  the jitter aliasing but blurs thin branches and small text (AbandonedSchool) → a candidate
  for B14 and for what Stage 2 could recover.

Dev (ScifiFacility second half, 315 frames, `table_adapt_dev.md`, `eval/b11_*_adapt_dev_second_half.json`):
bicubic 23.56 / 0.808 / 0.219, NSS 26.98 / 0.880 / 0.127 (matches A's H1 numbers); tdiff
7.8e-3 → 1.7e-3. Ready for C / B15 to add the adapted and oracle columns.

## B9. Generalization gap (`b9_generalization_gap.md`, `eval/b9_*_full.json`)

Same protocol on both sides: every frame of 30-frame clips, sRGB, A10 `best.pt`. Source val =
exactly the 44 windows Stage 1 held out (`src/eval/gap.py`; bicubic 24.76 dB over frames matches
A's training log, 24.77), dev = all 21 ScifiFacility segments.

```
python scripts/evaluate.py --config configs/qrisp.yaml --method bicubic --split source_val --frames full --device mps --name b9_bicubic_source_val_full
python scripts/evaluate.py --config configs/qrisp.yaml --method nss --checkpoint results/qrisp/a10/best.pt --split source_val --frames full --device cpu --name b9_pretrained_source_val_full
(same with --split adapt_dev, names b9_*_adapt_dev_full)
python scripts/generalization_gap.py --eval-dir runs/eval --out results/qrisp/b9_generalization_gap
```

| Split | frames | PSNR bicubic → NSS | gain | SSIM | LPIPS |
|---|---|---|---|---|---|
| source val (9 scenes, held-out clips) | 1320 | 24.99 → 27.74 | +2.76 | 0.776 → 0.843 | 0.249 → 0.160 |
| dev ScifiFacility | 630 | 23.79 → 27.11 | **+3.32** | 0.816 → 0.883 | 0.215 → 0.126 |
| test, second halves (B11, for reference) | 750 | 25.37 → 27.89 | +2.52 | 0.795 → 0.856 | 0.217 → 0.144 |

- **No generalization gap measured against bicubic:** NSS gains more on the unseen dev scene
  (+3.32 dB) than on held-out clips of its own training scenes (+2.76; per source scene +2.4 to
  +3.6). Source val is not "easy" either: the held-out clips are different 30-frame segments of
  the same scenes, and gains per scene vary as much as dev vs source.
- The test scenes gain less (+2.52, second halves; all three below dev), so **dev looks easier
  for the pretrained model than test**. Stage 2 headroom on dev may be smaller than on test.
- **No re-split proposed.** What matters for Stage 2 is the oracle gain on dev (C3): as long as
  the oracle gains clearly more than 0.1 dB over pretrained, dev can tune Stage 2. If C finds
  the dev oracle gain tiny, re-check with a test-like dev scene (B4 runner-up) before H2.

## Dev tables checked (B, Dec 14) (`h2_dev/table_dev_a10.md`, `c9/table_c9.md`)

All 15 JSONs of `h2_dev/` and `c9/` recomputed from their per-frame rows: means match, and all
score the same 315 frames as the B11 baselines. Both tables rebuilt with the bicubic row. Points to
state next to them:
- **SSIM** goes the other way on A10: 0.880 → 0.877 (adapted), 0.882 (oracle). LPIPS improves in
  21 / 21 segments, PSNR and SSIM in 6 / 21. With `a_narrow`: PSNR 20 / 21, SSIM 18 / 21, LPIPS
  21 / 21 (`python scripts/plot_segment_gains.py`, figure `outputs/b10/dev_segment_gains.png`).
- The **A10 oracle** comes from a run without probe (`stage2_dev/oracle3_seeds.csv`), so it trains on
  all 21 segments, while the adapted runs hold out 6 of 21 as probes. Its Gap Closed is therefore
  slightly conservative. The `a_narrow` oracle uses the same training frames as the adapted runs.
- **Q2 comparison.** "Fixed 2000 steps" is an unlucky step: in 2 of the 7 runs it is the worst of the
  15 scored checkpoints, while steps 1800 and 2200 are normal (isolated dips, not steady drift).
  A fairer statement, true in all 7 runs: the lowest-Q checkpoint has a better sRGB PSNR than at
  least 11 of the 15 scored checkpoints (`stage2_dev/q_vs_quality.csv`, `q2_seeds.csv`).

### Dev seed 0 reproduced, with temporal metrics (B, Dec 14)

Adapted and oracle seed 0 trained again with the frozen settings on another machine (Mac) and scored
on the CPU (`eval/b_dev_adapted_s0.json`, `eval/b_dev_oracle_s0.json`). Same lowest-Q step as C's run
(2200), and per-frame PSNR within 0.0015 dB of C's files.

| Dev, seed 0 | PSNR | SSIM | LPIPS | tdiff | twarp (reference: 1.63e-3) |
|---|---|---|---|---|---|
| Bicubic | 23.56 | 0.808 | 0.2194 | 7.79e-3 | 7.51e-3 |
| Pretrained | 26.98 | 0.880 | 0.1268 | 1.71e-3 | 1.38e-3 |
| Adapted | 26.99 | 0.878 | 0.1222 | 1.66e-3 | 1.33e-3 |
| Oracle | 27.14 | 0.882 | 0.1212 | 1.69e-3 | 1.39e-3 |

**Adaptation adds no flicker on dev:** tdiff is 3 % lower than pretrained on average, lower in 17 of
21 segments, and at most 1 % higher in the others. Per segment: `tdiff_dev_segments_s0.md`. One seed, A10 only.

## B14. Where the errors are (`regions_test_pretrained.md`, `depth_test_rejection.md`)

`scripts/failure_cases.py` puts every pixel of the scored halves in one region (definitions in
`src/eval/regions.py`) and saves the worst crop per region (`outputs/b14/`, not in git). Pretrained
A10 on the test scenes: share of pixels → share of the squared error (PSNR of the region):

| Scene | no history | changed | detail | smooth |
|---|---|---|---|---|
| AbandonedSchool | 25% → 37% (23.5 dB) | 0.4% → 1% (21.2) | 13% → 42% (20.5) | 61% → 20% (30.2) |
| SeaPort | 6% → 12% (22.4 dB) | 0.8% → 4% (18.6) | 13% → 69% (17.8) | 80% → 15% (32.1) |
| SpaceShipDemo | 13% → 10% (28.2 dB) | **4% → 47% (16.7)** | 4% → 26% (18.7) | 79% → 16% (34.1) |

- **Detail** (thin structures, fine texture) is the main error in two scenes.
- **Changed** = the reference changes although the MVs say the surface is the same. In
  SpaceShipDemo this is the animated energy core in segment 1 (glowing rings, sparks, light rays),
  whose motion the MVs do not describe; the PSNR falls from ~35 to ~20 dB as it fills the view. Future samples are wrong targets
  for such pixels too, so Stage 2 cannot fix them.

Dev, A10, seed 0 (`regions_dev_a10_s0.md`), PSNR of each region in dB:

| Region | pixels | pretrained | adapted | oracle |
|---|---|---|---|---|
| no history | 37.5% | 27.05 | 26.99 | 27.20 |
| changed | 2.1% | 23.40 | 23.23 | 23.57 |
| detail | 7.3% | 18.88 | **19.08** | 18.97 |
| smooth | 53.1% | 31.62 | 31.36 | 31.97 |

Adaptation improves fine detail (+0.20 dB, more than the oracle's +0.09) and loses a little
everywhere else (smooth −0.26, changed −0.17, no history −0.06). This is why the total PSNR stays
flat; it fits the LPIPS gain. In the worst crops the three models look almost the same: the change is small.

**The depth test rejects usable history** (`python scripts/diagnostics/depth_test_rejection.py
--config configs/qrisp.yaml --out results/qrisp/depth_test_rejection`). `history_validity` compares a
surface's depth now with its depth one frame earlier (5 % tolerance). When the camera moves
forward, the depth of every static surface shrinks by the same dz, so near surfaces fail
although their history is fine. Shifting the previous depth by the frame's median dz recovers them:

| Scored halves, mean over segments | accepted | recoverable with dz | other rejected | reference residual: accepted / recoverable / other |
|---|---|---|---|---|
| dev ScifiFacility (21 segments) | 61.6% | **30.1%** (6–53%) | 7.6% | 0.038 / 0.041 / 0.207 |
| test (5 segments) | 84.5% | 6.7% (1–12%) | 7.7% | 0.045 / 0.029 / 0.139 |

- The residual is the RMS of hr_t − W(hr_{t−1}) (sRGB). Recoverable pixels look like accepted ones;
  the other rejected pixels (true disocclusions) are 3–5× worse.
- The same test is used by the model (history blending), by the Stage 2 back-tracing (fewer valid
  targets) and by the `tdiff` mask.
- On dev, the adapted LPIPS gain per segment falls with the recoverable share (Spearman ρ = −0.75
  with A10, −0.58 with `a_narrow`); for the A10 oracle, which does not use the test in its loss,
  ρ = +0.10 (`a_narrow` oracle: −0.40). A correlation over 21 segments of one scene, not a proof.
- **Nothing was changed:** the settings are frozen (H2) and the models were trained with this test.
  For the report: limitation and future work (compare depths after removing the camera's dz).

## B15. Final test table (`table_test.md`, H3 = `h3/h3_{adapt,oracle}_test_s{0,1,2}.json`)

```
python scripts/results_table.py --bicubic results/qrisp/eval/b11_bicubic_test_second_half.json --pretrained results/qrisp/eval/b11_pretrained_test_second_half.json --adapted results/qrisp/h3/h3_adapt_test_s*.json --oracle results/qrisp/h3/h3_oracle_test_s*.json --out results/qrisp/table_test
```

Checked (B, Dec 15): all 6 H3 JSONs score the same 750 frames as the B11 baselines, and their means
match a recomputation from the per-frame rows.

| Test, mean over scenes | PSNR | SSIM | LPIPS | tdiff |
|---|---|---|---|---|
| Bicubic | 25.37 | 0.795 | 0.2173 | 5.41e-3 |
| Pretrained | 27.89 | 0.856 | 0.1439 | 1.89e-3 |
| Adapted (3 seeds) | 27.79 ± 0.05 | 0.853 | 0.1370 ± 0.0009 | 1.96e-3 |
| Oracle (3 seeds) | 28.05 ± 0.01 | 0.861 | 0.1382 ± 0.0001 | 1.89e-3 |
| Gap Closed | −56 % (−0.09 of +0.16 dB) | | 122 % | |

- **LPIPS** improves on every scene and in 5 / 5 segments, more than with the oracle on AbandonedSchool
  and SpaceShipDemo (Gap Closed 380 % and 126 %), less on SeaPort (25 %).
- **PSNR** falls on AbandonedSchool (−0.19 dB) and SpaceShipDemo (−0.12), +0.04 on SeaPort; better in
  1 / 5 segments (oracle: 5 / 5). Figure: `python scripts/plot_segment_gains.py --group "A10 on the test
  scenes (segment)" results/qrisp/eval/b11_pretrained_test_second_half.json "results/qrisp/h3/h3_adapt_test_s?.json"
  "results/qrisp/h3/h3_oracle_test_s?.json" --out outputs/b10/test_segment_gains.png`.
- **tdiff** rises slightly: AbandonedSchool +9 %, SpaceShipDemo +4 %, SeaPort −3 % (oracle unchanged).

## B14 after adaptation: where the PSNR goes (test, seed 0) (`regions_test_h3_s0.md`, `regions_test_h3_s0_deltas.md`)

```
python scripts/failure_cases.py --config configs/qrisp.yaml --split test -m pretrained=results/qrisp/a10/best.pt -m "adapted=results/qrisp/h3/checkpoints_s0/h3_adapt_test_s0/{scene}/best_q.pt" -m "oracle=results/qrisp/h3/checkpoints_s0/h3_oracle_test_s0/{scene}/last.pt" --subject adapted --base pretrained --out results/qrisp/regions_test_h3_s0 --device cpu
```

`--base` adds `_deltas.md`: the change of each region's PSNR, and the region's share of the change
of the total squared error, per scene and per segment. A second partition splits the pixels by the
history depth test: `history` (accepted), `recoverable` (rejected only because of the camera's depth
change, see the depth-test section above) and `lost`. Seed 0 is worse than the 3-seed mean on
SpaceShipDemo (per-frame PSNR −0.25 dB vs −0.12). Change of the adapted model vs pretrained, seed 0,
second segments, where most of the loss is (C's question):

| Segment (seed 0, pooled PSNR) | total | no history | changed | detail | smooth | recoverable pixels |
|---|---|---|---|---|---|---|
| AbandonedSchool seg 1 | −0.30 | −0.26 [26 %] | −0.30 [1 %] | +0.03 [−2 %] | **−0.54 [75 %]** | −0.24 [11 %] |
| SpaceShipDemo seg 1 | −0.34 | −0.20 [5 %] | **−0.39 [65 %]** | −0.11 [8 %] | −0.63 [22 %] | −0.35 [1 %] |

(dB; in brackets the share of the increase of the total squared error.)

- **AbandonedSchool:** the loss is mostly in **smooth** areas (75 %), not in fine detail (+0.03 dB).
- **SpaceShipDemo:** two thirds of the loss is in the **changed** region (4 % of the pixels: the
  animated energy core, whose motion the MVs do not describe); smooth areas add 22 %.
- **Depth test:** the wrongly rejected (`recoverable`) pixels explain little of it (11 % and 1 %).
- **Pattern on all three scenes:** smooth areas get worse after adaptation (−0.21, −0.46, −0.44 dB over
  the whole scene) and fine detail changes little or improves (−0.02, +0.18, −0.08 dB). This matches the
  LPIPS gain and the PSNR loss, and the dev result (detail +0.20 dB, smooth −0.26 dB). The oracle
  improves smooth areas on every scene (+0.17 to +0.48 dB).
- Failure crops of the adapted model: `outputs/b14/failure_<scene>_<region>_adapted.png` (not in git).
  The thin branches of AbandonedSchool stay blurred in all three models; the adapted rock texture is
  slightly sharper.


## A18. Narrow model on the test scenes (`a18/table_a18.md`, `a18/a18_*.json`)

Start model `a_narrow` (pretrained on the 3 SunTemple scenes, 20k steps), frozen H2 settings,
nothing re-tuned; 3 seeds (A, Dec 16). Table (C, Dec 16):

```
python scripts/results_table.py --bicubic results/qrisp/eval/b11_bicubic_test_second_half.json --pretrained results/qrisp/a18/a18_pretrained_test.json --adapted results/qrisp/a18/a18_adapt_test_s*.json --oracle results/qrisp/a18/a18_oracle_test_s*.json --reference results/qrisp/eval/b11_pretrained_test_second_half.json --reference-label "A10 pretrained" --out results/qrisp/a18/table_a18
```

| Test, mean over scenes | PSNR | SSIM | LPIPS | tdiff |
|---|---|---|---|---|
| Pretrained (narrow) | 27.32 | 0.838 | 0.1814 | 2.05e-3 |
| Adapted (3 seeds) | 27.20 ± 0.02 | 0.834 | 0.1742 ± 0.0028 | 2.13e-3 |
| Oracle (3 seeds) | 27.51 ± 0.01 | 0.844 | 0.1688 ± 0.0002 | 1.99e-3 |
| Gap Closed | −60 % (−0.12 of +0.19 dB) | | 57 ± 22 % | |

- **LPIPS** improves on every scene (Gap Closed AbandonedSchool 137 %, SeaPort 17 %, SpaceShipDemo
  72 %) and in 8 of 9 scene × seed runs (SeaPort seed 0: +0.0022).
- **PSNR** rises on SeaPort only (+0.08 dB, every seed), falls on AbandonedSchool (−0.21) and
  SpaceShipDemo (−0.22). The dev PSNR gain of this model (C9: +0.21 dB, 49 %) does not transfer.
- **Headroom:** the oracle gains only +0.19 dB, although the narrow model is 0.57 dB below A10 on these
  scenes: 130 training frames per segment do not close that difference even with references.
- With A10 (H3) LPIPS improves in 9 of 9 scene × seed runs, so 17 of 18 over both models.
