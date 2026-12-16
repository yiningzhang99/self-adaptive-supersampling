# A15: Stage 2 ablations on the dev scene (A, Dec 16)

A10 start model, ScifiFacility second halves, frozen H2 settings except one change each, 3 seeds.
`python scripts/tune_adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt
--set probe null --set eval_every 0 --set seed 0 1 2 <change> --name <name>` (`probe null`: the frozen
`{frames: 20}` does not fit the 15-frame dev windows, so every run is scored at its last step, 3000).
Reference with the frozen settings, same protocol: `results/qrisp/stage2_dev/oracle3_seeds.csv`.

Change from pretrained A10 (mean ± std over 3 seeds; LPIPS: negative = better):

| Run | Change | Δ PSNR sRGB (dB) | Δ PSNR linear (dB) | Δ SSIM | Δ LPIPS |
|---|---|---|---|---|---|
| frozen (reference) | – | −0.037 ± 0.011 | +0.124 ± 0.018 | −0.0070 ± 0.0006 | **−0.0032 ± 0.0009** |
| `a15_no_k` | `target_blur: null` (no K) | −0.084 ± 0.036 | +0.185 ± 0.002 | −0.0082 ± 0.0007 | **+0.0102 ± 0.0013** |
| `a15_no_edges` | `reject_edges: false` | −0.080 ± 0.022 | +0.080 ± 0.024 | −0.0090 ± 0.0016 | −0.0020 ± 0.0015 |
| `a15_t1` | `future_offsets: [1]` | −0.041 ± 0.024 | +0.116 ± 0.015 | −0.0054 ± 0.0012 | −0.0032 ± 0.0014 |

- **No K** is the decisive change: without the blur kernel LPIPS gets clearly worse (+0.010 instead of
  −0.003, all 3 seeds), sRGB PSNR drops twice as much, while linear PSNR rises most (+0.19): the
  plain L2 target pulls the output towards the blurrier renderer samples.
- **No edge rejection** halves the linear-PSNR gain and doubles the sRGB loss; LPIPS gain shrinks.
- **t+1 only** is within noise of the frozen t+1, t+2 on every metric (t+2 adds targets, not quality here).
