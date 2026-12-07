| Split | frames | PSNR bicubic | PSNR NSS | gain (dB) | SSIM bicubic → NSS | LPIPS bicubic → NSS |
|---|---|---|---|---|---|---|
| source_val | 1320 | 24.98 | 27.74 | +2.77 | 0.779 → 0.843 | 0.249 → 0.160 |
| dev | 630 | 23.79 | 27.11 | +3.32 | 0.819 → 0.883 | 0.215 → 0.126 |

PSNR gain on source val minus gain on dev: -0.55 dB (means over scenes, sRGB, every frame of 30-frame clips).

Per source scene (val clips), PSNR:

| Scene | frames | bicubic | NSS | gain |
|---|---|---|---|---|
| SunTempleBush | 120 | 22.49 | 24.91 | +2.43 |
| CBApocalypse | 150 | 25.76 | 28.26 | +2.49 |
| ScifiBaseStartStop | 120 | 23.44 | 27.01 | +3.57 |
| FloodedGroundsBridges | 120 | 21.29 | 24.35 | +3.06 |
| FloodedGrounds | 180 | 22.53 | 25.08 | +2.55 |
| ScifiBaseNightStartStop | 120 | 28.82 | 31.69 | +2.87 |
| SunTemple | 210 | 28.47 | 30.84 | +2.36 |
| ScifiBase | 270 | 23.69 | 26.37 | +2.68 |
| SunTempleLamps | 30 | 28.30 | 31.18 | +2.89 |
