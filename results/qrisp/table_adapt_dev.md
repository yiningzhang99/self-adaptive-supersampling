**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 23.56 | 0.2194 |
| Pretrained | 26.98 | 0.1268 |
| Adapted (ours) | TBD | TBD |
| Oracle | TBD | TBD |
| Gap Closed (adapted / oracle gain) | TBD | TBD |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 23.56 | 26.98 | TBD | TBD | TBD |
| **mean over scenes** | 315 | 23.56 | 26.98 | TBD | TBD | TBD |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| ScifiFacility | 315 | 0.808 | 0.880 | TBD | TBD |
| **mean over scenes** | 315 | 0.808 | 0.880 | TBD | TBD |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| ScifiFacility | 315 | 0.2194 | 0.1268 | TBD | TBD | TBD |
| **mean over scenes** | 315 | 0.2194 | 0.1268 | TBD | TBD | TBD |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| ScifiFacility | 315 | 7.79e-03 | 1.71e-03 | TBD | TBD |
| **mean over scenes** | 315 | 7.79e-03 | 1.71e-03 | TBD | TBD |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| ScifiFacility | 315 | 7.51e-03 | 1.38e-03 | TBD | TBD |
| **mean over scenes** | 315 | 7.51e-03 | 1.38e-03 | TBD | TBD |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| ScifiFacility | 315 | 1.63e-03 | 1.63e-03 | TBD | TBD |
| **mean over scenes** | 315 | 1.63e-03 | 1.63e-03 | TBD | TBD |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 24.40 · Pretrained 27.54 · Adapted (ours) TBD · Oracle TBD (paper bicubic: 29.51 dB, test set, full segments).
