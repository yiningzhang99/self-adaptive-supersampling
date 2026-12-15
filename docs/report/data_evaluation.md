# Report draft: Data and Evaluation sections (owner: B)

Draft for the final report. All numbers are measured (pretrained = A10 `best.pt`; test-scene
adapted / oracle = A's H3 runs, 3 seeds, `results/qrisp/table_test.md`). Sources for every number:
`results/qrisp/README.md` and `results/mock/README.md`.

---

## Data

**Dataset.** We use the Qualcomm Rasterized Images for Super-resolution Processing dataset
(QRISP; Mercier et al., ICCV 2023). Every frame is rendered at several resolutions with the
auxiliary buffers a real-time upscaler receives: color, depth, motion vectors (MVs) and the
per-frame sub-pixel camera jitter. We study 2× upscaling: inputs are 960×540 (540p) and targets
1920×1080 (1080p). The input is the jittered, mip-bias −1 render (`MipBiasMinus1Jittered`, with
its depth and MV buffers). The reference is `Enhanced`: a 2160p render with 8× MSAA, downscaled 2×.

**Scenes and splits.** QRISP has 10 training scenes cut into 30-frame clips, and 3 test scenes
(AbandonedSchool: 2 segments, SeaPort: 1, SpaceShipDemo: 2) of 300 consecutive frames each, 1500
test frames in total. Following the paper, we never train on the test scenes with references.
From the training scenes we hold out one **dev scene**. It is used to develop and tune the
reference-free adaptation (Stage 2), so the test scenes are used only for the final scores. The
other 9 scenes are the **source** scenes for supervised pretraining (Stage 1), with an 80/20 clip
split for validation.

The dev scene should be as unseen as a test scene, so we hold out the training scene that is most
distinct from the other nine. Many QRISP scenes are variants of one level that share geometry and
assets (ScifiBase, ScifiBaseStartStop, ScifiBaseNightStartStop; SunTemple, SunTempleBush,
SunTempleLamps; FloodedGrounds, FloodedGroundsBridges). Holding out one of them would leave a
near duplicate in the source set. We describe each scene by AlexNet features and a color
histogram of its input frames, and measure the distance to its nearest other scene.
**ScifiFacility**, the only bright, white interior, is the most distinct by a wide margin: its
nearest-neighbour distance is 0.18 in features and 0.47 in color, while every other scene has
one below 0.10 and 0.26. It is of medium difficulty (bicubic 23.8 dB, range 20.8–30.3 dB over the
training scenes) and contains the longest camera motions, which give the most Stage 2 targets.

**Conventions.** We convert every buffer once, in a single module, to a canonical format:
- color: linear RGB in [0, 1];
- MVs: in LR pixels, pointing from the current to the previous frame, without jitter;
- jitter: in LR pixels in [−0.5, 0.5).

The raw QRISP encodings were verified on the data, not taken from the paper:
- **Color** is stored as 8-bit sRGB.
- **Depth** is a float packed into the four bytes of an RGBA PNG. It is linear between the
  near and far planes, not the non-linear encoding the paper describes.
- **MVs** are stored in UV units with y pointing up. The horizontal component is in channel R,
  the opposite of what the paper states. The stored MVs include the jitter difference between
  consecutive frames, which we subtract.

Three model-free checks confirm these conventions:
1. **Warp check.** Warping the previous reference with the decoded MVs reproduces the current
   frame far better than negated or zero MVs, on all 7 scenes checked.
2. **Static check.** On frames where the camera is still, averaging the jittered LR samples per
   HR pixel beats the same average with either jitter axis flipped, in 69 of 69 stationary
   ranges (median +3.4 dB).
3. **Dynamic check.** Tracing LR samples of the next N = 8 frames back to frame t through the MVs
   and a depth test approximates the reference better than every wrong variant (negated, zero or
   y-flipped MVs, flipped jitter) in 97 of 98 target frames.

The dynamic check is the premise of our Stage 2 targets. It also shows their main limitation on
real data: with N = 8 only 40–60 % of the HR pixels receive a sample (coverage), against 72–97 %
on synthetic data.

**Test protocol.** Each 300-frame test segment is split in half. The first half is the
adaptation part: a method may use its LR inputs and buffers, never its references. Recurrent
models run from the first frame of the segment, so their history is warmed up when scoring
starts. Only the second half (frames 150–299 of each segment, 750 frames in total) is scored.
The evaluation code reads references only for scored frames, and a unit test enforces this.

---

## Evaluation

**Metrics.** We report PSNR, SSIM and LPIPS between the output and the `Enhanced` reference,
over the full 1920×1080 frame.
- All three are computed in **sRGB**, the space in which QRISP stores its images and in which
  LPIPS was trained. Model outputs are clamped to [0, 1] and encoded once, in one function, so
  every method is scored identically.
- **SSIM** uses an 11×11 Gaussian window (σ = 1.5) on the valid region and matches
  scikit-image to < 10⁻⁴.
- **LPIPS** uses the AlexNet variant; lower is better.
- **Averaging.** Metrics are averaged per frame, then over the frames of a scene, then over
  scenes, so each scene counts equally.

**Comparison with the paper.** On the full test set, bicubic upsampling of our input gives
**26.46 dB** sRGB PSNR (mean over frames), while the paper reports 29.51 dB. We traced the gap to
how PSNR is computed, not to the data pipeline:
- A separate script recomputes PSNR directly from the PNG files for every combination of input
  buffer, interpolation space and metric space, and reproduces our number exactly.
- No setting reaches 29.51 dB when PSNR is computed in sRGB.
- PSNR computed in **linear RGB and averaged over the three scenes** gives 29.2 dB for our
  jittered input and 30.0 dB for the unjittered `Native` input, which brackets the paper's value.

We therefore keep sRGB for every number in the main table, and additionally report linear-RGB
PSNR averaged over scenes, only to place our numbers next to the paper's.

**Baselines and reference points.**

| Method | Training data | Role |
|---|---|---|
| Bicubic | none | lower bound |
| Pretrained NSS (Stage 1) | references of the 9 source scenes | starting point of adaptation |
| Adapted NSS (Stage 2, ours) | + LR inputs of the test adaptation half, no references | our method |
| Oracle | + references of the test adaptation half | upper bound for adaptation |

Gap Closed = (adapted − pretrained) / (oracle − pretrained), computed on sRGB PSNR and on LPIPS
of the scored halves (n/a when the oracle gain is below 0.1 dB or 0.001 LPIPS). It is the fraction of the improvement available from scene-specific references that the
reference-free adaptation recovers.

**Results (scored second halves, sRGB).**

| Method | PSNR | SSIM | LPIPS ↓ | tdiff ↓ | PSNR, linear, mean over scenes (paper comparison) |
|---|---|---|---|---|---|
| Bicubic | 25.37 | 0.795 | 0.217 | 5.4e-3 | 28.07 (full set: 29.22; paper: 29.51) |
| Pretrained NSS | 27.89 | 0.856 | 0.144 | 1.9e-3 | 30.52 |
| Adapted NSS (ours) | 27.79 ± 0.05 | 0.853 | 0.137 ± 0.001 | 2.0e-3 | 30.51 |
| Oracle | 28.05 ± 0.01 | 0.861 | 0.138 ± 0.000 | 1.9e-3 | 30.75 |
| *Gap Closed* | *−56 % (−0.09 of +0.16 dB)* | | *122 %* | | |

Mean over the 3 scenes; adapted and oracle: mean ± std over 3 seeds (each scene adapted once per seed,
settings frozen on the dev scene before any test run).

Per scene (sRGB PSNR, bicubic → pretrained): AbandonedSchool 25.12 → 27.83, SeaPort 22.79 →
25.25, SpaceShipDemo 28.20 → 30.58 dB. The pretrained model gains +2.4 to +2.7 dB on every scene.

On the test scenes, adaptation without references improves LPIPS on every scene (AbandonedSchool
0.158 → 0.147, SeaPort 0.168 → 0.165, SpaceShipDemo 0.106 → 0.099) and in all 5 segments, on average
more than the oracle does (−0.0069 vs −0.0056). PSNR, however, falls slightly (−0.09 dB; per scene
−0.19, +0.04, −0.12 dB) while the oracle gains +0.16 dB: adaptation does not recover the oracle's
PSNR gain on the test scenes. SSIM follows PSNR (0.856 → 0.853; oracle 0.861). The loss is
concentrated in the second segments of AbandonedSchool (−0.30 dB) and SpaceShipDemo (−0.23 dB)
(`outputs/b10/test_segment_gains.png`); the region analysis below looks at where it comes from.

**Temporal stability.** Since NSS is recurrent, adaptation could add flicker that per-frame
metrics miss. For consecutive scored frames we warp the previous output and the previous
reference to the current frame with the MVs, keep pixels that are inside the frame and pass a
depth test, and measure how much the output changes along the motion beyond what the reference
changes: tdiff = mean((D_out − D_ref)²), with D = x_t − warp(x_{t−1}) in sRGB (0 when the output
changes exactly like the reference). It uses only references of scored frames. Bicubic flickers
with the camera jitter (tdiff 5.4e-3); the pretrained model removes most of it (1.9e-3). Its own
frame-to-frame change (1.9e-3) is even below the reference's (2.9e-3): it is temporally smoother
than the reference. After adaptation on the test scenes, tdiff rises slightly (1.89e-3 → 1.96e-3 ±
0.02e-3; AbandonedSchool +9 %, SpaceShipDemo +4 %, SeaPort −3 %), while the oracle stays at 1.89e-3.
This is small next to the bicubic level (5.4e-3), but adaptation does make the output a little less
stable on two of the three scenes.

SeaPort is the hardest scene and SpaceShipDemo the easiest. Even the native 1080p render scores
only 32.0 dB against the reference over the full set (35.5 dB in linear RGB), because the
reference is supersampled.

**Stage 2 on the dev scene** (ScifiFacility, second halves, 315 frames; mean ± std over 3 seeds;
`results/qrisp/h2_dev/`, `results/qrisp/c9/`). We start from two pretrained models: the main model
(9 source scenes) and a narrow model pretrained on the three SunTemple scenes only, which is
0.93 dB worse on this scene and therefore has more to gain.

| Start model | Method | PSNR | SSIM | LPIPS ↓ |
|---|---|---|---|---|
| – | Bicubic | 23.56 | 0.808 | 0.2194 |
| Main | Pretrained | 26.98 | 0.880 | 0.1268 |
| Main | Adapted (ours) | 26.96 ± 0.02 | 0.877 | 0.1228 ± 0.0005 |
| Main | Oracle | 27.16 ± 0.02 | 0.882 | 0.1224 ± 0.0010 |
| | *Gap Closed* | *−9 % (−0.02 of +0.18 dB)* | | *92 %* |
| Narrow | Pretrained | 26.05 | 0.859 | 0.1712 |
| Narrow | Adapted (ours) | 26.26 ± 0.02 | 0.860 | 0.1545 ± 0.0010 |
| Narrow | Oracle | 26.49 ± 0.01 | 0.866 | 0.1524 ± 0.0003 |
| | *Gap Closed* | *49 % (+0.21 of +0.44 dB)* | | *89 %* |

With the main model there is almost no PSNR to gain: even reference fine-tuning adds only 0.18 dB.
Adaptation keeps PSNR (−0.02 dB), lowers SSIM slightly (−0.002) and recovers most of the oracle's
LPIPS gain. With the narrow model it recovers about half of the oracle's PSNR gain. LPIPS
improves in all 21 segments for both models; PSNR improves in 6 of 21 segments with the main model
and in 20 of 21 with the narrow one (Figure: `outputs/b10/dev_segment_gains.png`). Two
caveats: the Stage 2 settings were tuned on this scene, and the main model's oracle also trained on
the 6 segments that the adapted runs hold out to choose their checkpoint.

Adaptation does not add flicker on this scene (main model, seed 0): tdiff is 1.71e-3 for the
pretrained, 1.66e-3 for the adapted and 1.69e-3 for the oracle model (bicubic: 7.79e-3), and it is
lower than pretrained in 17 of 21 segments. The flat PSNR hides two opposite effects (regions defined
under *Failure cases*): the adapted model is better on fine detail (18.88 → 19.08 dB, 7 % of the
pixels, 44 % of the error) and slightly worse on smooth areas (31.62 → 31.36 dB).

**Generalization gap.** Adaptation can only help if the pretrained model is worse on an unseen
scene than on the scenes it was trained on. We score the source validation clips (the 44 clips
held out from Stage 1, 1320 frames) and the dev scene (630 frames) with the same protocol, every
frame of the 30-frame clips. NSS gains +2.76 dB over bicubic on source validation (24.99 → 27.74)
and +3.32 dB on the dev scene (23.79 → 27.11); on the test second halves it gains +2.52 dB.
Measured against bicubic, the pretrained model therefore generalizes to the unseen dev scene as
well as to new clips of its training scenes, and the test scenes are somewhat harder than dev.
Whether there is room for adaptation is measured directly by the oracle gain: on the dev scene it
is only +0.18 dB (below), so the dev scene has little headroom; on the test scenes it is +0.16 dB
on average (+0.07 to +0.24 dB per scene), equally small.

**Qualitative results.** Zoomed crops and side-by-side videos of bicubic, pretrained, adapted,
oracle (seed 0) and reference frames (`scripts/visualize.py`, `outputs/b10/`). At frame level the three
NSS models are hard to tell apart (e.g. AbandonedSchool frame 225: 22.57 / 22.50 / 22.68 dB); the
differences of the tables are spread thinly over the image. In SpaceShipDemo all NSS models turn
the small particles of the reference into larger blue blobs. The pretrained model removes
the jagged, flickering edges of bicubic but blurs thin structures, such as bare branches and
small text in AbandonedSchool, which the reference shows sharply. Per-frame PSNR follows the
content: both methods drop together, e.g. from about 35 to 20 dB at the end of the second
SpaceShipDemo segment. The pretrained model is better on every one of the 750 scored frames; its
gain is +1.8 to +3.0 dB per segment and +0.9 to +5.9 dB per frame.

**Failure cases.** We assign every scored pixel to one of four regions: *no history* (the warped
position is outside the frame or fails the depth test), *changed* (the reference changes along
the motion at low frequency: lighting, or effects the MVs do not describe), *detail* (strong
reference gradients) and *smooth* (the rest). For the pretrained model on the test scenes:

| Scene | no history | changed | detail | smooth |
|---|---|---|---|---|
| AbandonedSchool | 25 % → 37 % | 0.4 % → 1 % | 13 % → 42 % | 61 % → 20 % |
| SeaPort | 6 % → 12 % | 0.8 % → 4 % | 13 % → 69 % | 80 % → 15 % |
| SpaceShipDemo | 13 % → 10 % | 4 % → 47 % | 4 % → 26 % | 79 % → 16 % |

(share of pixels → share of the squared error). Fine detail dominates in two scenes. In
SpaceShipDemo almost half of the error comes from 4 % of the pixels: an animated energy core
(glowing rings, sparks, light rays) whose motion the motion vectors do not describe. Samples of future frames are wrong targets for such pixels too, so our
adaptation cannot correct them.

**Where adaptation loses PSNR.** Comparing the adapted model (seed 0) with the pretrained one region by
region, smooth areas get worse on all three test scenes (−0.21, −0.46 and −0.44 dB), while fine
detail stays the same or improves (SeaPort +0.18 dB); the oracle improves smooth areas everywhere
(+0.17 to +0.48 dB). The same split appears on the dev scene (detail +0.20 dB, smooth −0.26 dB).
This is consistent with the better LPIPS and the lower PSNR. In the second AbandonedSchool segment,
where PSNR falls most (−0.30 dB), 75 % of the added squared error is in smooth areas. In the second
SpaceShipDemo segment (−0.34 dB), 65 % is in the 4 % of pixels around the animated energy core,
whose motion the MVs do not describe: there the Stage 2 targets, traced along those MVs, are wrong.
Pixels that the depth test rejects only because the camera moves forward account for 11 % and 1 %
of the added error, so they do not explain the loss. These are one seed's numbers; seed 0 loses more
PSNR on SpaceShipDemo than the 3-seed mean (−0.25 vs −0.12 dB).

**Limitation: the depth test.** History is rejected when a surface's depth differs by more than 5 %
between two frames. Forward camera motion changes the depth of all static surfaces by the same
amount, so near surfaces are rejected although they are visible in both frames. On the dev scene
this affects 30 % of the pixels on average (6–53 % per segment; 7 % on the test scenes): after removing
the median depth change of the frame they pass the test, and the reference matches its warped
previous frame there as well as on accepted pixels (RMS 0.041 vs 0.038; other rejected pixels 0.207).
The same test removes Stage 2 targets. Per segment, the LPIPS gain of the adapted main model falls
with the share of wrongly rejected pixels (Spearman ρ = −0.75 over 21 segments), while the
oracle's does not (ρ = 0.10). We found this after freezing the settings and did not change them;
a test that accounts for camera motion is the most direct improvement we see.
