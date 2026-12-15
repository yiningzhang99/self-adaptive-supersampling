**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 25.37 | 0.2173 |
| Pretrained | 27.89 | 0.1439 |
| Adapted (ours) (3 seeds) | 27.79 ± 0.05 | 0.1370 ± 0.0009 |
| Oracle (3 seeds) | 28.05 ± 0.01 | 0.1382 ± 0.0001 |
| Gap Closed (adapted / oracle gain) | -56% (seeds -56 ± 33%) (-0.09 / +0.16 dB) | 122% (seeds 122 ± 16%) (+0.0069 / +0.0056) |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 25.12 | 27.83 | 27.64 ± 0.01 | 27.90 ± 0.01 | n/a, oracle gain < 0.1 dB (-0.19 / +0.07 dB) |
| SeaPort | 150 | 22.79 | 25.25 | 25.29 ± 0.04 | 25.44 ± 0.03 | 20% (seeds 20 ± 20%) (+0.04 / +0.19 dB) |
| SpaceShipDemo | 300 | 28.20 | 30.58 | 30.45 ± 0.12 | 30.82 ± 0.01 | -51% (seeds -51 ± 50%) (-0.12 / +0.24 dB) |
| **mean over scenes** | 750 | 25.37 | 27.89 | 27.79 ± 0.05 | 28.05 ± 0.01 | -56% (seeds -56 ± 33%) (-0.09 / +0.16 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 0.742 | 0.812 | 0.814 ± 8.33e-04 | 0.817 ± 5.37e-04 |
| SeaPort | 150 | 0.781 | 0.852 | 0.843 ± 3.08e-03 | 0.858 ± 5.42e-04 |
| SpaceShipDemo | 300 | 0.862 | 0.905 | 0.902 ± 2.92e-03 | 0.909 ± 3.21e-04 |
| **mean over scenes** | 750 | 0.795 | 0.856 | 0.853 ± 2.18e-03 | 0.861 ± 1.38e-04 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 0.2445 | 0.1584 | 0.1471 ± 0.0004 | 0.1554 ± 0.0005 | 380% (seeds 380 ± 14%) (+0.0113 / +0.0030) |
| SeaPort | 150 | 0.2467 | 0.1675 | 0.1654 ± 0.0004 | 0.1593 ± 0.0006 | 25% (seeds 25 ± 5%) (+0.0021 / +0.0082) |
| SpaceShipDemo | 300 | 0.1608 | 0.1058 | 0.0985 ± 0.0024 | 0.1000 ± 0.0011 | 126% (seeds 126 ± 41%) (+0.0072 / +0.0057) |
| **mean over scenes** | 750 | 0.2173 | 0.1439 | 0.1370 ± 0.0009 | 0.1382 ± 0.0001 | 122% (seeds 122 ± 16%) (+0.0069 / +0.0056) |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 5.71e-03 | 1.72e-03 | 1.87e-03 ± 2.81e-05 | 1.75e-03 ± 4.15e-05 |
| SeaPort | 150 | 5.82e-03 | 1.59e-03 | 1.55e-03 ± 3.48e-05 | 1.56e-03 ± 4.35e-05 |
| SpaceShipDemo | 300 | 4.71e-03 | 2.37e-03 | 2.47e-03 ± 4.99e-05 | 2.36e-03 ± 1.80e-06 |
| **mean over scenes** | 750 | 5.41e-03 | 1.89e-03 | 1.96e-03 ± 1.84e-05 | 1.89e-03 ± 2.34e-05 |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 4.81e-03 | 7.07e-04 | 9.31e-04 ± 4.51e-05 | 8.01e-04 ± 6.79e-05 |
| SeaPort | 150 | 5.63e-03 | 1.36e-03 | 1.10e-03 ± 5.28e-05 | 1.34e-03 ± 5.86e-05 |
| SpaceShipDemo | 300 | 7.44e-03 | 3.56e-03 | 3.43e-03 ± 1.45e-04 | 3.78e-03 ± 6.51e-05 |
| **mean over scenes** | 750 | 5.96e-03 | 1.88e-03 | 1.82e-03 ± 6.07e-05 | 1.97e-03 ± 5.40e-05 |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) |
|---|---|---|---|---|---|
| AbandonedSchool | 300 | 1.65e-03 | 1.65e-03 | 1.65e-03 ± 0.000 | 1.65e-03 ± 0.000 |
| SeaPort | 150 | 1.91e-03 | 1.91e-03 | 1.91e-03 ± 0.000 | 1.91e-03 ± 0.000 |
| SpaceShipDemo | 300 | 5.26e-03 | 5.26e-03 | 5.26e-03 ± 0.000 | 5.26e-03 ± 0.000 |
| **mean over scenes** | 750 | 2.94e-03 | 2.94e-03 | 2.94e-03 ± 0.000 | 2.94e-03 ± 0.000 |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 28.07 · Pretrained 30.52 · Adapted (ours) 30.51 · Oracle 30.75 (paper bicubic: 29.51 dB, test set, full segments).
