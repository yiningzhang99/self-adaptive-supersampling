**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| mock_scene_3 | 32 | 25.36 | 28.21 | 30.12 | 31.06 | 67% (+1.91 / +2.86 dB) |
| **mean over scenes** | 32 | 25.36 | 28.21 | 30.12 | 31.06 | 67% (+1.91 / +2.86 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 0.872 | 0.930 | 0.954 | 0.964 |
| **mean over scenes** | 32 | 0.872 | 0.930 | 0.954 | 0.964 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 0.028 | 0.051 | 0.025 | 0.029 |
| **mean over scenes** | 32 | 0.028 | 0.051 | 0.025 | 0.029 |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 6.79e-03 | 4.53e-04 | 3.44e-04 | 2.39e-04 |
| **mean over scenes** | 32 | 6.79e-03 | 4.53e-04 | 3.44e-04 | 2.39e-04 |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 6.75e-03 | 4.04e-04 | 3.02e-04 | 2.02e-04 |
| **mean over scenes** | 32 | 6.75e-03 | 4.04e-04 | 3.02e-04 | 2.02e-04 |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_3 | 32 | 8.89e-05 | 8.89e-05 | 8.89e-05 | 8.89e-05 |
| **mean over scenes** | 32 | 8.89e-05 | 8.89e-05 | 8.89e-05 | 8.89e-05 |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 24.19 · Pretrained 27.59 · Adapted (ours) 29.27 · Oracle 30.24 (paper bicubic: 29.51 dB, test set, full segments).
