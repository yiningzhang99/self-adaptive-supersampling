# Report draft: Data and Evaluation sections (owner: B)

Draft for the final report (due Dec 16). Numbers marked **TBD** need C's Stage 2 / oracle runs
(H3); everything else is measured (pretrained = A10 `best.pt`). Sources for every number:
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

Gap Closed = (adapted − pretrained) / (oracle − pretrained), computed on sRGB PSNR of the scored
halves. It is the fraction of the improvement available from scene-specific references that the
reference-free adaptation recovers.

**Results (scored second halves, sRGB).**

| Method | PSNR | SSIM | LPIPS ↓ | tdiff ↓ | PSNR, linear, mean over scenes (paper comparison) |
|---|---|---|---|---|---|
| Bicubic | 25.37 | 0.795 | 0.217 | 5.4e-3 | 28.07 (full set: 29.22; paper: 29.51) |
| Pretrained NSS | 27.89 | 0.856 | 0.144 | 1.9e-3 | 30.52 |
| Adapted NSS | TBD | TBD | TBD | TBD | TBD |
| Oracle | TBD | TBD | TBD | TBD | TBD |

Per scene (sRGB PSNR, bicubic → pretrained): AbandonedSchool 25.12 → 27.83, SeaPort 22.79 →
25.25, SpaceShipDemo 28.20 → 30.58 dB. The pretrained model gains +2.4 to +2.7 dB on every scene.

**Temporal stability.** Since NSS is recurrent, adaptation could add flicker that per-frame
metrics miss. For consecutive scored frames we warp the previous output and the previous
reference to the current frame with the MVs, keep pixels that are inside the frame and pass a
depth test, and measure how much the output changes along the motion beyond what the reference
changes: tdiff = mean((D_out − D_ref)²), with D = x_t − warp(x_{t−1}) in sRGB (0 when the output
changes exactly like the reference). It uses only references of scored frames. Bicubic flickers
with the camera jitter (tdiff 5.4e-3); the pretrained model removes most of it (1.9e-3). Its own
frame-to-frame change (1.9e-3) is even below the reference's (2.9e-3): it is temporally smoother
than the reference.

Per scene, bicubic (sRGB PSNR, second half): AbandonedSchool 25.12, SeaPort 22.79,
SpaceShipDemo 28.20 dB. SeaPort is the hardest scene and SpaceShipDemo the easiest; even the
native 1080p render scores only 32.0 dB against the reference over the full set (35.5 dB in
linear RGB), because the reference is supersampled.

**Generalization gap.** Adaptation can only help if the pretrained model is worse on an unseen
scene than on the scenes it was trained on. We score the source validation clips (the 44 clips
held out from Stage 1, 1320 frames) and the dev scene (630 frames) with the same protocol, every
frame of the 30-frame clips. NSS gains +2.76 dB over bicubic on source validation (24.99 → 27.74)
and +3.32 dB on the dev scene (23.79 → 27.11); on the test second halves it gains +2.52 dB.
Measured against bicubic, the pretrained model therefore generalizes to the unseen dev scene as
well as to new clips of its training scenes, and the test scenes are somewhat harder than dev.
Whether there is room for adaptation is measured directly by the oracle gain (TBD).

**Qualitative results.** Zoomed crops and side-by-side videos of bicubic, pretrained, (adapted,
TBD) and reference frames (`scripts/visualize.py`, `outputs/b10/`). The pretrained model removes
the jagged, flickering edges of bicubic but blurs thin structures, such as bare branches and
small text in AbandonedSchool, which the reference shows sharply. Per-frame PSNR follows the
content: both methods drop together, e.g. from about 35 to 20 dB at the end of the second
SpaceShipDemo segment, and the pretrained model stays 2–3 dB above bicubic throughout.
