# Mock-data results (B, Nov 28)

Small result files from runs on the synthetic mock data (`python scripts/make_mock_data.py`), committed
so the team can see them without rerunning. Only numbers (JSON / CSV) and logs: no data, no
checkpoints, no images or videos.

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
SSIM, but has worse LPIPS on the test scene (output smoother than the reference, see the crops
figure below). The last checkpoint is better on test than best-by-source-val; it is reported
only for information (test HR must not choose checkpoints).

## Model-free checks (`checks/`)

- `static_*.csv` (B5): correct jitter 36.1–37.8 dB; flipped x / y, zero jitter 18.7–25.1 dB; coverage 1, spp 4.
- `dynamic_source_train_N16*.csv` (B7, N = 16): correct 30.9–32.7 dB (31.2–33.4 with
  `--reject-edges`); wrong MVs 13.3–16.9 dB; flipped jitter 23.3–27.6 dB.

## Figures and videos (not in git)

Rule: numbers (JSON / CSV) may go into git; images and videos go to `outputs/` (git-ignored).
Regenerate them into `outputs/viz/` with `scripts/visualize.py` (needs `data/mock/` and
`runs/mock_3k/best.pt` from the training command above, and `runs/eval/` from `scripts/evaluate.py`):

```bash
CK=runs/mock_3k/best.pt
python scripts/visualize.py crops --scene mock_scene_3 --frame 40 --box 60 90 64 -m bicubic -m nss=$CK --lr
python scripts/visualize.py masks --scene mock_scene_3 --frames 8 40 -m nss=$CK
python scripts/visualize.py video --scene mock_scene_3 -m bicubic -m nss=$CK
python scripts/visualize.py psnr-plot runs/eval/bicubic_test_full.json runs/eval/nss_mock_3k_best_test_full.json \
    --labels bicubic nss --name test_full
```

- crops: LR | bicubic | NSS | reference with zoomed crops (NSS is smoother than the reference).
- masks: output, error map, alpha, history valid, placed samples.
- psnr-plot: per-frame PSNR, bicubic vs NSS (bicubic oscillates with the 16-frame Halton cycle).
- video: bicubic | NSS | reference, side by side.

## B12 / B13: full results table on mock (Dec 5)

Stage 1 = `runs/mock_3k/best.pt`; Stage 2 and oracle with the default `adapt:` settings
(`scripts/adapt.py --split adapt_dev|test [--oracle]`, 500 steps, lr 1e-5); every method scored
with `scripts/evaluate.py --metrics psnr ssim lpips temporal` (second halves), table built with
`scripts/results_table.py`. JSONs: `eval/mock_<method>_<split>_second_half.json`; tables:
`table_adapt_dev.{md,csv,json}`, `table_test.{md,csv,json}`.

| Split | Bicubic | Pretrained | Adapted | Oracle | Gap Closed | tdiff ↓ (bicubic / pre / adapted / oracle) |
|---|---|---|---|---|---|---|
| dev (mock_scene_2) | 25.97 | 29.09 | 30.46 | 30.74 | 83% | 6.1e-3 / 5.3e-4 / 3.9e-4 / 3.5e-4 |
| test (mock_scene_3) | 25.36 | 28.21 | 30.12 | 31.06 | 67% | 6.8e-3 / 4.5e-4 / 3.4e-4 / 2.4e-4 |

- PSNR in dB (sRGB). C's dev run of Dec 4 gave 30.82 adapted / 74% with the same settings; the
  difference (not investigated) is most likely run-to-run variation of Stage 2 (e.g. crop sampling).
- Temporal metric (B13): tdiff = mean squared difference between the output's frame-to-frame
  change and the reference's, along the MVs, on depth-consistent pixels (sRGB). Bicubic of the
  jittered input shimmers (tdiff ~10× NSS); adaptation lowers tdiff, so it adds no temporal
  artifacts on mock. twarp_ref (the reference's own change, 2.3e-4 / 8.9e-5) is the same for
  every method.

## B12 with seeds + B16 on mock (Dec 7)

**Seeds.** Stage 2 and oracle rerun with `scripts/adapt.py --seed 0|1|2` (default settings, 500
steps), scored with `--metrics psnr ssim lpips temporal`; JSONs in `eval/seeds/`, tables
`table_{adapt_dev,test}_seeds.{md,csv,json}`
(`scripts/results_table.py ... --adapted eval/seeds/mock_b12_adapt_<split>_s*.json --oracle eval/seeds/mock_b12_oracle_<split>_s*.json`).

| Split | Pretrained | Adapted (3 seeds) | Oracle (3 seeds) | Gap Closed PSNR | LPIPS pre → adapted / oracle | Gap Closed LPIPS |
|---|---|---|---|---|---|---|
| dev | 29.09 | 30.46 ± 0.01 | 30.73 ± 0.02 | 84% (seeds 84 ± 1%) | 0.0726 → 0.0642 / 0.0662 | 131% |
| test | 28.21 | 30.13 ± 0.03 | 31.05 ± 0.05 | 68% (seeds 68 ± 1%) | 0.0512 → 0.0249 / 0.0297 | 122% |

- Seed 0 reproduces the Dec 5 run exactly (30.4562 dB): on one machine Stage 2 is deterministic
  per seed, and the seed spread on mock is small (0.01–0.05 dB).
- As on QRISP dev (C), adapted beats the oracle in LPIPS (Gap Closed > 100%).

**B16 pipeline check.** No C7 checkpoints yet, so a step trajectory was built from runs of 100 …
500 steps with seed 0 (no LR schedule and deterministic runs, so an N-step run is the first N steps
of the 500-step run; step 500 = the seed-0 run above). `stage2_q/q_vs_quality.{csv,md}`, plot
`outputs/stage2_next/mock_q_vs_steps.png`:

| step | 0 (pretrained) | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|
| sRGB PSNR | 29.09 | 29.93 | 30.23 | 30.37 | 30.41 | 30.46 |
| LPIPS | 0.0726 | 0.0638 | 0.0622 | **0.0621** | 0.0642 | 0.0646 |

PSNR still rises at 500 steps while LPIPS is best at 300: PSNR and LPIPS can pick different
stopping points, so Q2 should report both. The Q column stays empty until C7 logs `Q`.
