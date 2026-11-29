# Mock-data results (B, Nov 28)

Small result files from runs on the synthetic mock data (`python scripts/make_mock_data.py`), committed
so the team can see them without rerunning. No data and no checkpoints are here.

Model: `scripts/train.py --max-steps 3000 --val-every 1000 --run-name mock_3k` (default config,
CPU, ~0.5 s/step). `best.pt` = step 1000 (source val PSNR 31.98 dB, sRGB); `last.pt` = step 3000
(31.57 dB). Config and training log: `train/`.

## Evaluation (`eval/`, `scripts/evaluate.py`; sRGB metric space)

| Method | Split / frames | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| bicubic | test (mock_scene_3), second half | 25.36 | 0.872 | 0.028 |
| bicubic | test, full | 25.37 | 0.872 | 0.028 |
| bicubic | adapt_dev (mock_scene_2), second half | 25.97 | 0.856 | 0.081 |
| NSS best (step 1000) | test, second half | 28.21 | 0.930 | 0.051 |
| NSS best | test, full | 28.40 | 0.932 | 0.047 |
| NSS best | adapt_dev, second half | 29.09 | 0.914 | 0.073 |
| NSS last (step 3000) | test, second half | 28.79 | 0.938 | 0.046 |

Generalization gap: source val 31.98 dB vs dev 29.09 / test 28.21 dB. NSS beats bicubic in PSNR /
SSIM, but has worse LPIPS on the test scene (output smoother than the reference, see
`figures/crops_*.png`). The last checkpoint is better on test than best-by-source-val; it is reported
only for information (test HR must not choose checkpoints).

## Model-free checks (`checks/`)

- `static_*.csv` (B5): correct jitter 36.1–37.8 dB; flipped x / y, zero jitter 18.7–25.1 dB; coverage 1, spp 4.
- `dynamic_source_train_N16*.csv` (B7, N = 16): correct 30.9–32.7 dB (31.2–33.4 with
  `--reject-edges`); wrong MVs 13.3–16.9 dB; flipped jitter 23.3–27.6 dB.

## Figures (`figures/`, `scripts/visualize.py`)

- `crops_mock_scene_3_t40_bicubic_nss.png`: LR | bicubic | NSS | reference with zoomed crops.
- `masks_nss_mock_scene_3_t{8,40}.png`: output, error map, alpha, history valid, placed samples.
- `psnr_test_full.png`: per-frame PSNR, bicubic vs NSS (bicubic oscillates with the 16-frame Halton cycle).
- `video_mock_scene_3_0-64_bicubic_nss.mp4`: bicubic | NSS | reference.
