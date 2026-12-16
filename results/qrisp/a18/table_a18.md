**Summary** (mean over scenes, second_half frames)

| Method | PSNR ↑ | LPIPS ↓ |
|---|---|---|
| Bicubic | 25.37 | 0.2173 |
| Pretrained | 27.32 | 0.1814 |
| Adapted (ours) (3 seeds) | 27.20 ± 0.02 | 0.1742 ± 0.0028 |
| Oracle (3 seeds) | 27.51 ± 0.01 | 0.1688 ± 0.0002 |
| A10 pretrained | 27.89 | 0.1439 |
| Gap Closed (adapted / oracle gain) | -60% (seeds -60 ± 10%) (-0.12 / +0.19 dB) | 57% (seeds 57 ± 22%) (+0.0072 / +0.0126) |

**PSNR ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 25.12 | 27.32 | 27.11 ± 0.05 | 27.45 ± 0.01 | 27.83 | -155% (seeds -155 ± 37%) (-0.21 / +0.13 dB) |
| SeaPort | 150 | 22.79 | 24.69 | 24.77 ± 0.04 | 25.04 ± 0.02 | 25.25 | 22% (seeds 22 ± 10%) (+0.08 / +0.35 dB) |
| SpaceShipDemo | 300 | 28.20 | 29.94 | 29.72 ± 0.07 | 30.04 ± 0.03 | 30.58 | n/a, oracle gain < 0.1 dB (-0.22 / +0.09 dB) |
| **mean over scenes** | 750 | 25.37 | 27.32 | 27.20 ± 0.02 | 27.51 ± 0.01 | 27.89 | -60% (seeds -60 ± 10%) (-0.12 / +0.19 dB) |

**SSIM ↑** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 0.742 | 0.796 | 0.794 ± 1.70e-03 | 0.801 ± 6.24e-04 | 0.812 |
| SeaPort | 150 | 0.781 | 0.830 | 0.826 ± 2.81e-03 | 0.841 ± 5.01e-04 | 0.852 |
| SpaceShipDemo | 300 | 0.862 | 0.888 | 0.884 ± 1.45e-03 | 0.891 ± 8.09e-04 | 0.905 |
| **mean over scenes** | 750 | 0.795 | 0.838 | 0.834 ± 1.27e-03 | 0.844 ± 4.22e-04 | 0.856 |

**LPIPS ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained | Gap Closed (adapted / oracle gain) |
|---|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 0.2445 | 0.1957 | 0.1843 ± 0.0016 | 0.1874 ± 0.0007 | 0.1584 | 137% (seeds 137 ± 19%) (+0.0114 / +0.0083) |
| SeaPort | 150 | 0.2467 | 0.2102 | 0.2067 ± 0.0049 | 0.1900 ± 0.0008 | 0.1675 | 17% (seeds 17 ± 25%) (+0.0034 / +0.0201) |
| SpaceShipDemo | 300 | 0.1608 | 0.1384 | 0.1316 ± 0.0021 | 0.1289 ± 0.0019 | 0.1058 | 72% (seeds 72 ± 23%) (+0.0068 / +0.0095) |
| **mean over scenes** | 750 | 0.2173 | 0.1814 | 0.1742 ± 0.0028 | 0.1688 ± 0.0002 | 0.1439 | 57% (seeds 57 ± 22%) (+0.0072 / +0.0126) |

**TDIFF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 5.71e-03 | 1.88e-03 | 1.90e-03 ± 4.13e-05 | 1.81e-03 ± 4.77e-05 | 1.72e-03 |
| SeaPort | 150 | 5.82e-03 | 1.77e-03 | 1.63e-03 ± 3.40e-06 | 1.61e-03 ± 2.74e-05 | 1.59e-03 |
| SpaceShipDemo | 300 | 4.71e-03 | 2.49e-03 | 2.85e-03 ± 5.19e-05 | 2.56e-03 ± 3.26e-05 | 2.37e-03 |
| **mean over scenes** | 750 | 5.41e-03 | 2.05e-03 | 2.13e-03 ± 2.10e-05 | 1.99e-03 ± 1.30e-05 | 1.89e-03 |

**TWARP ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 4.81e-03 | 8.49e-04 | 8.62e-04 ± 6.21e-05 | 7.61e-04 ± 7.21e-05 | 7.07e-04 |
| SeaPort | 150 | 5.63e-03 | 1.45e-03 | 7.76e-04 ± 6.64e-05 | 1.29e-03 ± 3.61e-05 | 1.36e-03 |
| SpaceShipDemo | 300 | 7.44e-03 | 3.72e-03 | 2.80e-03 ± 1.80e-04 | 3.58e-03 ± 1.66e-04 | 3.56e-03 |
| **mean over scenes** | 750 | 5.96e-03 | 2.01e-03 | 1.48e-03 ± 8.83e-05 | 1.87e-03 ± 7.97e-05 | 1.88e-03 |

**TWARP_REF ↓** (second_half frames)

| Scene | frames | Bicubic | Pretrained | Adapted (ours) (3 seeds) | Oracle (3 seeds) | A10 pretrained |
|---|---|---|---|---|---|---|
| AbandonedSchool | 300 | 1.65e-03 | 1.65e-03 | 1.65e-03 ± 0.000 | 1.65e-03 ± 0.000 | 1.65e-03 |
| SeaPort | 150 | 1.91e-03 | 1.91e-03 | 1.91e-03 ± 0.000 | 1.91e-03 ± 0.000 | 1.91e-03 |
| SpaceShipDemo | 300 | 5.26e-03 | 5.26e-03 | 5.26e-03 ± 0.000 | 5.26e-03 ± 0.000 | 5.26e-03 |
| **mean over scenes** | 750 | 2.94e-03 | 2.94e-03 | 2.94e-03 ± 0.000 | 2.94e-03 ± 0.000 | 2.94e-03 |

Paper comparison only, linear-RGB PSNR mean over scenes: Bicubic 28.07 · Pretrained 30.12 · Adapted (ours) 30.00 · Oracle 30.35 · A10 pretrained 30.52 (paper bicubic: 29.51 dB, test set, full segments).
