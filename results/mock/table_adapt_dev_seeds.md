**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 25.97 | 0.0805 |
| Pretrained | 29.09 | 0.0726 |
| Adapted (ours) (3 seeds) | 30.46 ± 0.01 | 0.0642 ± 0.0005 |
| Oracle (3 seeds) | 30.73 ± 0.02 | 0.0662 ± 0.0002 |
| Gap Closed (adapted / oracle gain) | 84% (seeds 84 ± 1%) (+1.38 / +1.65 dB) | 131% (seeds 131 ± 7%) (+0.0085 / +0.0065) |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| mock_scene_2 | 32 | 25.97 | 29.09 | 30.46 ± 0.01 | 30.73 ± 0.02 | 84% (seeds 84 ± 1%) (+1.38 / +1.65 dB) |
| **mean over scenes** | 32 | 25.97 | 29.09 | 30.46 ± 0.01 | 30.73 ± 0.02 | 84% (seeds 84 ± 1%) (+1.38 / +1.65 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 0.856 | 0.914 | 0.934 ± 2.16e-04 | 0.937 ± 1.87e-04 |
| **mean over scenes** | 32 | 0.856 | 0.914 | 0.934 ± 2.16e-04 | 0.937 ± 1.87e-04 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| mock_scene_2 | 32 | 0.0805 | 0.0726 | 0.0642 ± 0.0005 | 0.0662 ± 0.0002 | 131% (seeds 131 ± 7%) (+0.0085 / +0.0065) |
| **mean over scenes** | 32 | 0.0805 | 0.0726 | 0.0642 ± 0.0005 | 0.0662 ± 0.0002 | 131% (seeds 131 ± 7%) (+0.0085 / +0.0065) |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 6.06e-03 | 5.34e-04 | 3.93e-04 ± 6.62e-06 | 3.49e-04 ± 5.58e-07 |
| **mean over scenes** | 32 | 6.06e-03 | 5.34e-04 | 3.93e-04 ± 6.62e-06 | 3.49e-04 ± 5.58e-07 |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 5.90e-03 | 3.57e-04 | 2.22e-04 ± 7.03e-06 | 1.81e-04 ± 7.39e-07 |
| **mean over scenes** | 32 | 5.90e-03 | 3.57e-04 | 2.22e-04 ± 7.03e-06 | 1.81e-04 ± 7.39e-07 |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 2.30e-04 | 2.30e-04 | 2.30e-04 ± 0.000 | 2.30e-04 ± 0.000 |
| **mean over scenes** | 32 | 2.30e-04 | 2.30e-04 | 2.30e-04 ± 0.000 | 2.30e-04 ± 0.000 |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 23.97 · Pretrained 27.55 · Adapted (ours) 28.82 · Oracle 29.08 (paper bicubic: 29.51 dB, test set, full segments).
