# QRISP data conventions

Owner: **A**. Fill this in after inspecting the real files. Every confirmed value must also be
set in `src/data/conventions.py` (the only place the code reads conventions from).

Status legend: TBD / mock-assumed / **confirmed** (with evidence: script + result).

| Item | Value | Status | Evidence |
|---|---|---|---|
| Directory layout / file naming | `data/qrisp/<Scene>/<res>/<Modality>/<seg:04d>/<frame:04d>.<ext>`, test scenes under `data/qrisp/TestSet/`; frame numbers restart at 0000 in each segment. See [Directory layout](#directory-layout) | **confirmed** | `find` + `ls` on the extracted archives (A1) |
| Color file format (PNG / EXR), bit depth | | TBD | |
| Color space (sRGB / linear), range | | TBD | |
| Depth format and encoding (reversed-Z? linear? NDC?) | | TBD | |
| Motion vector direction (current→previous?) | | TBD | |
| Motion vector units (pixels / NDC / UV) and resolution | | TBD | |
| MV sign convention (+y up or down?) | | TBD | |
| Does MV include jitter? | | TBD | |
| Per-frame jitter stored? Where / format | | TBD | |
| If not stored: Halton(2,3) index ↔ frame index mapping | | TBD | |
| Jitter units and sign (LR pixels, origin at pixel center?) | | TBD | |
| Stationary-camera segments (scene, frame ranges) | | TBD | |
| Test segment boundaries (scene, frame ranges) | | TBD | |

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
- What "Jittered", the JSON fields and the depth/MV encodings mean
  exactly is A2 (rows below), not confirmed by A1.

## Mock-data assumptions (what the code assumes until confirmed)

See `src/data/conventions.py`. Summary:
- Color: float32 RGB in [0, 1], linear.
- Depth: float32, linear view depth (larger = farther).
- Motion vectors: LR-pixel units, point from the current frame to the previous frame
  (`prev_pos = cur_pos + mv`), jitter **not** included.
- Jitter: offset of the sample from the LR pixel center, in LR pixels, in [-0.5, 0.5).

## Checks
- Warp check: `python scripts/run_warp_check.py ...` → result:
- Static signal check: → result:
