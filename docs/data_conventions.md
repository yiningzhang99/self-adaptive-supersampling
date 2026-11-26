# QRISP data conventions

Owner: **A**. Fill this in after inspecting the real files. Every confirmed value must also be
set in `src/data/conventions.py` (the only place the code reads conventions from).

Status legend: TBD / mock-assumed / **confirmed** (with evidence: script + result).

| Item | Value | Status | Evidence |
|---|---|---|---|
| Directory layout / file naming | | TBD | |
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
