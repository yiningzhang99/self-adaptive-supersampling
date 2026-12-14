**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 23.56 | 0.2194 |
| Pretrained | 26.05 | 0.1712 |
| Adapted (ours) (3 seeds) | 26.26 ± 0.02 | 0.1545 ± 0.0010 |
| Oracle (3 seeds) | 26.49 ± 0.01 | 0.1524 ± 0.0003 |
| A10 pretrained | 26.98 | 0.1268 |
| Gap Closed (adapted / oracle gain) | 49% (seeds 49 ± 5%) (+0.21 / +0.44 dB) | 89% (seeds 89 ± 5%) (+0.0167 / +0.0188) |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 23.56 | 26.05 | 26.26 ± 0.02 | 26.49 ± 0.01 | 26.98 | 49% (seeds 49 ± 5%) (+0.21 / +0.44 dB) |
| **mean over scenes** | 315 | 23.56 | 26.05 | 26.26 ± 0.02 | 26.49 ± 0.01 | 26.98 | 49% (seeds 49 ± 5%) (+0.21 / +0.44 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained |
|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 0.808 | 0.859 | 0.860 ± 4.36e-04 | 0.866 ± 2.23e-04 | 0.880 |
| **mean over scenes** | 315 | 0.808 | 0.859 | 0.860 ± 4.36e-04 | 0.866 ± 2.23e-04 | 0.880 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 0.2194 | 0.1712 | 0.1545 ± 0.0010 | 0.1524 ± 0.0003 | 0.1268 | 89% (seeds 89 ± 5%) (+0.0167 / +0.0188) |
| **mean over scenes** | 315 | 0.2194 | 0.1712 | 0.1545 ± 0.0010 | 0.1524 ± 0.0003 | 0.1268 | 89% (seeds 89 ± 5%) (+0.0167 / +0.0188) |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 24.40 · Pretrained 26.87 · Adapted (ours) 27.19 · Oracle 27.32 · A10 pretrained 27.54 (paper bicubic: 29.51 dB, test set, full segments).
