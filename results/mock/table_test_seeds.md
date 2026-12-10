**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 25.36 | 0.0280 |
| Pretrained | 28.21 | 0.0512 |
| Adapted (ours) (3 seeds) | 30.13 ± 0.03 | 0.0249 ± 0.0005 |
| Oracle (3 seeds) | 31.05 ± 0.05 | 0.0297 ± 0.0007 |
| Gap Closed (adapted / oracle gain) | 68% (seeds 68 ± 1%) (+1.92 / +2.85 dB) | 122% (seeds 122 ± 2%) (+0.0263 / +0.0215) |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| mock_scene_3 | 32 | 25.36 | 28.21 | 30.13 ± 0.03 | 31.05 ± 0.05 | 68% (seeds 68 ± 1%) (+1.92 / +2.85 dB) |
| **mean over scenes** | 32 | 25.36 | 28.21 | 30.13 ± 0.03 | 31.05 ± 0.05 | 68% (seeds 68 ± 1%) (+1.92 / +2.85 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 0.872 | 0.930 | 0.954 ± 3.97e-04 | 0.964 ± 3.77e-04 |
| **mean over scenes** | 32 | 0.872 | 0.930 | 0.954 ± 3.97e-04 | 0.964 ± 3.77e-04 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| mock_scene_3 | 32 | 0.0280 | 0.0512 | 0.0249 ± 0.0005 | 0.0297 ± 0.0007 | 122% (seeds 122 ± 2%) (+0.0263 / +0.0215) |
| **mean over scenes** | 32 | 0.0280 | 0.0512 | 0.0249 ± 0.0005 | 0.0297 ± 0.0007 | 122% (seeds 122 ± 2%) (+0.0263 / +0.0215) |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 6.79e-03 | 4.53e-04 | 3.59e-04 ± 1.34e-05 | 2.38e-04 ± 1.83e-06 |
| **mean over scenes** | 32 | 6.79e-03 | 4.53e-04 | 3.59e-04 ± 1.34e-05 | 2.38e-04 ± 1.83e-06 |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 6.75e-03 | 4.04e-04 | 3.17e-04 ± 1.37e-05 | 2.00e-04 ± 2.15e-06 |
| **mean over scenes** | 32 | 6.75e-03 | 4.04e-04 | 3.17e-04 ± 1.37e-05 | 2.00e-04 ± 2.15e-06 |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 8.89e-05 | 8.89e-05 | 8.89e-05 ± 0.000 | 8.89e-05 ± 0.000 |
| **mean over scenes** | 32 | 8.89e-05 | 8.89e-05 | 8.89e-05 ± 0.000 | 8.89e-05 ± 0.000 |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 24.19 · Pretrained 27.59 · Adapted (ours) 29.28 · Oracle 30.24 (paper bicubic: 29.51 dB, test set, full segments).
