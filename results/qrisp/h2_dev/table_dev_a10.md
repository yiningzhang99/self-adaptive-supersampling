**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 23.56 | 0.2194 |
| Pretrained | 26.98 | 0.1268 |
| Adapted (ours) (3 seeds) | 26.96 ± 0.02 | 0.1228 ± 0.0005 |
| Oracle (3 seeds) | 27.16 ± 0.02 | 0.1224 ± 0.0010 |
| Gap Closed (adapted / oracle gain) | -9% (seeds -9 ± 13%) (-0.02 / +0.18 dB) | 92% (seeds 92 ± 11%) (+0.0041 / +0.0044) |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 23.56 | 26.98 | 26.96 ± 0.02 | 27.16 ± 0.02 | -9% (seeds -9 ± 13%) (-0.02 / +0.18 dB) |
| **mean over scenes** | 315 | 23.56 | 26.98 | 26.96 ± 0.02 | 27.16 ± 0.02 | -9% (seeds -9 ± 13%) (-0.02 / +0.18 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| ScifiFacility | 315 | 0.808 | 0.880 | 0.877 ± 1.08e-03 | 0.882 ± 1.05e-04 |
| **mean over scenes** | 315 | 0.808 | 0.880 | 0.877 ± 1.08e-03 | 0.882 ± 1.05e-04 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 0.2194 | 0.1268 | 0.1228 ± 0.0005 | 0.1224 ± 0.0010 | 92% (seeds 92 ± 11%) (+0.0041 / +0.0044) |
| **mean over scenes** | 315 | 0.2194 | 0.1268 | 0.1228 ± 0.0005 | 0.1224 ± 0.0010 | 92% (seeds 92 ± 11%) (+0.0041 / +0.0044) |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 24.40 · Pretrained 27.54 · Adapted (ours) 27.60 · Oracle 27.73 (paper bicubic: 29.51 dB, test set, full segments).
