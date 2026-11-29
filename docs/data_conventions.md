# QRISP data conventions

Owner: **A**. Fill this in after inspecting the real files. Every confirmed value must also be
set in `src/data/conventions.py` (the only place the code reads conventions from).

Status legend: TBD / mock-assumed / **confirmed** (with evidence: script + result).

| Item | Value | Status | Evidence |
|---|---|---|---|
| Directory layout / file naming | `data/qrisp/<Scene>/<res>/<Modality>/<seg:04d>/<frame:04d>.<ext>`, test scenes under `data/qrisp/TestSet/`; frame numbers restart at 0000 in each segment. See [Directory layout](#directory-layout) | **confirmed** | `find` + `ls` on the extracted archives (A1) |
| Color file format (PNG / EXR), bit depth | 8-bit RGBA PNG (540p: 960x540, 1080p: 1920x1080); alpha varies (26..255) and is not used | **confirmed** | `scripts/inspect_qrisp.py files`: shape (4, 540, 960) uint8, alpha range 26..255 |
| Color space (sRGB / linear), range | sRGB-encoded, 0..255; converted to linear [0, 1] (`color_space='srgb'`, `color_max=255`) | **confirmed** (visual) | `scripts/inspect_qrisp.py color`: the PNGs carry no sRGB/gAMA chunk, so decided visually: stored values look natural shown as sRGB, encoding them once more looks washed out (`runs/checks/color_space_check.png`); median code value 77/255 |
| Depth format and encoding (reversed-Z? linear? NDC?) | 8-bit RGBA PNG packing a float d in [0, 1): `d = R/255 + G/255² + B/255³ + A/255⁴` (R most significant). **Linear**, not NDC: view depth `z = near + d·(far − near)`; 0 = near plane, larger = farther. near/far from the camera JSON (0.3 / 1000 in every scene checked). The paper's non-linear formula does not fit these files | **confirmed** | `scripts/inspect_qrisp.py depth`: R-first decoding is smooth (mean step 0.0002 vs 0.18 A-first). Reprojecting depth with the two camera poses reproduces the MVs to a median 0.002–0.013 px (5 moving frames, 4 scenes); `d·far` gives 0.1–2.3 px, the paper's non-linear 0 = near 55–125 px, reversed-Z 6.6–18 px |
| Motion vector direction (current→previous?) | Raw MV = current − previous position, i.e. `prev = cur − mv` (`mv_cur_to_prev=False`) | **confirmed** | `scripts/inspect_qrisp.py mv`: warping Native t−1 → t gives 25.3 dB with this sign vs ≤ 19.0 dB for every other combination (no warp: 17.2 dB), mean of 5 moving frames |
| Motion vector units (pixels / NDC / UV) and resolution | EXR channels A, B, G, R (half). **R = horizontal, G = vertical** (the paper says vertical is channel 0); B = 0, A = 1. Units: fraction of the image (UV), `dx = R·w`, `dy = G·h` at 540p (`mv_units='uv'`, `mv_channel_order='xy'`) | **confirmed** | `scripts/inspect_qrisp.py mv` (UV 25.3 dB vs NDC 19.0 dB, swapped channels ≤ 17.5 dB) and `depth` (camera reprojection agrees to 0.003 px, which pins the magnitude) |
| MV sign convention (+y up or down?) | +y up (`mv_y_down=False`) | **confirmed** | `scripts/inspect_qrisp.py mv`: y-down variant 18.5 dB vs 25.3 dB |
| Does MV include jitter? | `MotionVectorsMipBiasMinus1Jittered`: **yes**, MV = scene motion + (j_cur − j_prev) in canonical units (`mv_includes_jitter=True`; the converter subtracts it). Plain `MotionVectorsMipBiasMinus1`: no | **confirmed** | `scripts/inspect_qrisp.py mv_jitter`: jittered − plain MV = (−0.615, −0.336) px vs j_cur − j_prev = (−0.625, −0.333); after subtraction the folders agree to a median 0.004–0.02 px |
| Per-frame jitter stored? Where / format | Yes: `540p/CameraData/<seg>/<frame>.json` → `jitter_offset {x, y}` (same values in `1080p/CameraData` and in `CameraData/<seg>.json` → `jitterOffset[]`). Range x [−0.469, 0.438], y [−0.463, 0.389] (`jitter_source='stored'`) | **confirmed** | file inspection + `scripts/inspect_qrisp.py jitter` |
| Camera pose source (segment vs per-frame JSON) | Use the segment file `CameraData/<seg>.json` (`nearClip`, `farClip`, `FOV`, `jitterOffset[]`, `position[]`, `rotation[]`, one entry per frame). Jitter is identical in both files in every scene, but in **SpaceShipDemo the per-frame poses are wrong** (all 600 frames differ) | **confirmed** | `scripts/inspect_qrisp.py camera`: SpaceShipDemo depth reprojection with the per-frame pose 17–71 px vs 0.001–0.024 px with the segment pose; poses identical in the 6 other scenes |
| If not stored: Halton(2,3) index ↔ frame index mapping | Not needed: jitter is stored per frame | n/a |  |
| Jitter units and sign (LR pixels, origin at pixel center?) | 540p (LR) pixels, offset from the pixel center; x right, **y up** → canonical `(x, −y)` (`jitter_units='lr_pixels'`, `jitter_y_down=False`) | **confirmed** | `scripts/inspect_qrisp.py jitter`: measured sub-pixel shift of `MipBiasMinus1Jittered` vs `MipBiasMinus1` (same frame) = +1.004·x and −0.991·y, corr ≥ 0.995, n = 99 frames in 3 scenes; residual vs `to_canonical_jitter` median 0.011 px |
| Stationary-camera segments (scene, frame ranges) | Frames whose camera pose (position + rotation in `CameraData/<seg>.json`) is exactly the same; see [Static-camera ranges](#static-camera-ranges) | **confirmed** | `scripts/inspect_qrisp.py stops` |
| Test segment boundaries (scene, frame ranges) | AbandonedSchool: segments 0000, 0001; SeaPort: 0000; SpaceShipDemo: 0000, 0001. Every test segment is its own folder of 300 frames (0000–0299) | **confirmed** | `scripts/inspect_qrisp.py stops`, folder listing |

## Directory layout

Downloaded with A1 (2026-11-29). Each archive extracts to a top folder `QRISP/`; extract into `data/`
so that it becomes `data/qrisp/` (Windows paths are case-insensitive). The 270p and 360p folders
were skipped during extraction (we only use 2x).

```
data/qrisp/
├── ScifiFacility/              train, 21 segments x 30 frames
├── ScifiBaseStartStop/         train, 21 segments x 30 frames (has stops)
├── ScifiBaseNightStartStop/    train, 20 segments x 30 frames (has stops)
├── SunTempleBush/              train, 11 segments x 30 frames (has stops)
└── TestSet/
    ├── AbandonedSchool/        test, 2 segments x 300 frames
    ├── SeaPort/                test, 1 segment  x 300 frames
    └── SpaceShipDemo/          test, 2 segments x 300 frames
```

Inside every scene (`<seg>` = `0000`, `0001`, ...; `<frame>` = `0000` ... `0029` for training
clips, `0000` ... `0299` for test segments):

```
<Scene>/
├── CameraData/<seg>.json                                  one JSON per segment
├── 540p/                                                  LR input (960x540)
│   ├── Native/<seg>/<frame>.png                           color, no mip bias, no jitter
│   ├── MipBiasMinus1/<seg>/<frame>.png                    color, mip bias -1
│   ├── MipBiasMinus1Jittered/<seg>/<frame>.png            color, mip bias -1, jittered
│   ├── DepthMipBiasMinus1[Jittered]/<seg>/<frame>.png     depth (packed into RGBA, A2 to verify)
│   ├── MotionVectorsMipBiasMinus1[Jittered]/<seg>/<frame>.exr
│   └── CameraData/<seg>/<frame>.json                      per-frame camera data
└── 1080p/                                                 HR (1920x1080)
    ├── Native/<seg>/<frame>.png                           native 1080p render
    ├── Enhanced/<seg>/<frame>.png                         reference (2160p MSAAx8, downscaled 2x)
    ├── CameraData/<seg>/<frame>.json
    └── DLSS2/, FSR/ <seg>/<frame>.png                     commercial baselines, test scenes only
```

Notes for the loader (A4):
- Some folders contain a Windows `Thumbs.db`; only read files matching `\d{4}\.(png|exr|json)`.
- Not downloaded yet (6 train scenes): FloodedGrounds, FloodedGroundsBridges, SciFiBase,
  SunTemple, SunTempleLamps, CB-Apocalypse.
- Image sizes checked: 540p PNGs are 960x540 RGBA uint8, 1080p PNGs 1920x1080 RGBA uint8.
- What the folders and JSON fields contain: see the table above (A2).

## Static-camera ranges

From `python scripts/inspect_qrisp.py stops`: per segment, `[start, end)` local frame numbers of
runs of ≥ 2 frames with exactly the same camera pose, taken from the segment file
`CameraData/<seg>.json` (see the camera-file row above). Characters can still move during a stop.

| Scene | Static ranges |
|---|---|
| ScifiBaseStartStop | two stops of ~10 frames per segment, e.g. seg 0: 0–7, 16–26; seg 2: 10–20 (41 ranges) |
| ScifiBaseNightStartStop | every segment: 9–19 |
| SunTempleBush | every segment: 9–19 |
| ScifiFacility | seg 9: 2–5, 10–21, 21–23 |
| SeaPort (test) | seg 0: 19–39, 204–224 |
| SpaceShipDemo (test) | seg 0: 170–181 plus short runs 119–122, 156–159; seg 1: short runs 272–274, 285–294 |
| AbandonedSchool (test) | seg 1 only, short runs: 79–82, 87–91, 99–101, 218–232, 273–293, 295–298 |

Neighbouring runs (e.g. 87–89 and 89–91) are separated by a tiny camera change. A4's
`stationary_segments` should compute these from the JSON the same way and drop very short runs.

## Which folders the conventions describe

`conventions.QRISP` describes the inputs we train on: `540p/MipBiasMinus1Jittered` (color),
`540p/DepthMipBiasMinus1Jittered` (depth), `540p/MotionVectorsMipBiasMinus1Jittered` (MVs, jitter
included: `to_canonical_mv` needs the canonical jitter of this and the previous frame), jitter, near/far
and poses from the segment file `CameraData/<seg>.json`, and `1080p/Enhanced` (HR reference, same color
convention). For the plain MV folder use `replace(QRISP, mv_includes_jitter=False)`.

## Mock data (generated directly in the canonical format)

See `src/data/conventions.py`. Summary:
- Color: float32 RGB in [0, 1], linear.
- Depth: float32, linear view depth (larger = farther).
- Motion vectors: LR-pixel units, point from the current frame to the previous frame
  (`prev_pos = cur_pos + mv`), jitter **not** included.
- Jitter: offset of the sample from the LR pixel center, in LR pixels, in [-0.5, 0.5).

## Checks
- A2 inspection: `python scripts/inspect_qrisp.py` → every value in the table above (output quoted in the Evidence column).
- Warp check (A5): `python scripts/run_warp_check.py --dataset qrisp` (8 moving + 8 static frames per
  scene; PSNR of the warped HR frame t−1 vs HR frame t on valid pixels, linear RGB) → **all scenes pass**:

  | Scene | moving: correct / negated / zero (dB) | static: correct (dB), unchanged pixels |
  |---|---|---|
  | AbandonedSchool | 34.9 / 23.0 / 23.7 | 57.6, 97.2 % |
  | ScifiBaseNightStartStop | 38.6 / 23.4 / 24.4 | 53.6, 99.0 % |
  | ScifiBaseStartStop | 32.7 / 17.8 / 19.5 | 52.7, 99.6 % |
  | ScifiFacility | 29.3 / 15.0 / 16.5 | 91.9, 100 % |
  | SeaPort | 27.5 / 17.7 / 18.2 | 37.7, 95.5 % |
  | SpaceShipDemo | 36.8 / 24.4 / 25.9 | 54.7, 94.0 % |
  | SunTempleBush | 30.4 / 20.5 / 21.8 | 42.2, 97.5 % |

  Moving frames: correct MVs beat negated / zero MVs by 10–15 dB. Static frames: near-lossless
  except where the scene animates without MVs (SeaPort: swinging lamps, flickering lights and
  specular glints; the median per-pixel difference is 0, but those ~1–2 % of pixels pull the mean
  PSNR to 37.7 dB). Criterion for static frames: ≥ 40 dB or ≥ 95 % of valid pixels within 1/255.
  Mock data gives correct 34–39 dB, negated 14–19 dB, zero 17–22 dB (the reference numbers).
- Static signal check: → result:
