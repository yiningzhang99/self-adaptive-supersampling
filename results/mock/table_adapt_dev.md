**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| mock_scene_2 | 32 | 25.97 | 29.09 | 30.46 | 30.74 | 83% (+1.37 / +1.66 dB) |
| **mean over scenes** | 32 | 25.97 | 29.09 | 30.46 | 30.74 | 83% (+1.37 / +1.66 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 0.856 | 0.914 | 0.934 | 0.937 |
| **mean over scenes** | 32 | 0.856 | 0.914 | 0.934 | 0.937 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 0.081 | 0.073 | 0.065 | 0.066 |
| **mean over scenes** | 32 | 0.081 | 0.073 | 0.065 | 0.066 |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 6.06e-03 | 5.34e-04 | 3.86e-04 | 3.50e-04 |
| **mean over scenes** | 32 | 6.06e-03 | 5.34e-04 | 3.86e-04 | 3.50e-04 |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 5.90e-03 | 3.57e-04 | 2.14e-04 | 1.81e-04 |
| **mean over scenes** | 32 | 5.90e-03 | 3.57e-04 | 2.14e-04 | 1.81e-04 |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| mock_scene_2 | 32 | 2.30e-04 | 2.30e-04 | 2.30e-04 | 2.30e-04 |
| **mean over scenes** | 32 | 2.30e-04 | 2.30e-04 | 2.30e-04 | 2.30e-04 |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 23.97 · Pretrained 27.55 · Adapted (ours) 28.81 · Oracle 29.08 (paper bicubic: 29.51 dB, test set, full segments).
