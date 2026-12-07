**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 25.37 | 0.2173 |
| Pretrained | 27.89 | 0.1439 |
| Adapted (ours) | TBD | TBD |
| Oracle | TBD | TBD |
| Gap Closed (adapted / oracle gain) | TBD | TBD |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 25.12 | 27.83 | TBD | TBD | TBD |
| SeaPort | 150 | 22.79 | 25.25 | TBD | TBD | TBD |
| SpaceShipDemo | 300 | 28.20 | 30.58 | TBD | TBD | TBD |
| **mean over scenes** | 750 | 25.37 | 27.89 | TBD | TBD | TBD |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 0.742 | 0.812 | TBD | TBD |
| SeaPort | 150 | 0.781 | 0.852 | TBD | TBD |
| SpaceShipDemo | 300 | 0.862 | 0.905 | TBD | TBD |
| **mean over scenes** | 750 | 0.795 | 0.856 | TBD | TBD |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 0.2445 | 0.1584 | TBD | TBD | TBD |
| SeaPort | 150 | 0.2467 | 0.1675 | TBD | TBD | TBD |
| SpaceShipDemo | 300 | 0.1608 | 0.1058 | TBD | TBD | TBD |
| **mean over scenes** | 750 | 0.2173 | 0.1439 | TBD | TBD | TBD |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 5.71e-03 | 1.72e-03 | TBD | TBD |
| SeaPort | 150 | 5.82e-03 | 1.59e-03 | TBD | TBD |
| SpaceShipDemo | 300 | 4.71e-03 | 2.37e-03 | TBD | TBD |
| **mean over scenes** | 750 | 5.41e-03 | 1.89e-03 | TBD | TBD |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 4.81e-03 | 7.07e-04 | TBD | TBD |
| SeaPort | 150 | 5.63e-03 | 1.36e-03 | TBD | TBD |
| SpaceShipDemo | 300 | 7.44e-03 | 3.56e-03 | TBD | TBD |
| **mean over scenes** | 750 | 5.96e-03 | 1.88e-03 | TBD | TBD |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) | Oracle |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 1.65e-03 | 1.65e-03 | TBD | TBD |
| SeaPort | 150 | 1.91e-03 | 1.91e-03 | TBD | TBD |
| SpaceShipDemo | 300 | 5.26e-03 | 5.26e-03 | TBD | TBD |
| **mean over scenes** | 750 | 2.94e-03 | 2.94e-03 | TBD | TBD |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 28.07 · Pretrained 30.52 · Adapted (ours) TBD · Oracle TBD (paper bicubic: 29.51 dB, test set, full segments).
