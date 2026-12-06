# H1: A10 pretrained NSS model (A, Dec 7)

Stage 1 supervised pretraining on the 9 source scenes of the final split (`configs/qrisp.yaml`),
60,000 steps, RTX 5070 Laptop (about 0.06 s/step).

- `best.pt`: step 60,000 (also the last step), source val PSNR **27.50 dB** (bicubic 24.77 dB).
  Contains `model`, `optimizer`, `step`, `best_val`.
- `config.yaml`: the config the run used (`paths` reset to the repo defaults). The run read the
  frame cache (`dataset.name: qrisp_cache`); `num_workers` was lowered from 4 to 2 after 25k steps.
- `log.jsonl`: the full training log, steps 50 to 60,000, no repeated steps. The run was resumed from
  `last.pt` at steps 25,000 and 40,000 (`scripts/train.py --resume`).

Source val PSNR (dB): 2.5k 25.98, 10k 26.77, 25k 27.16, 40k 27.40, 50k 27.46, 60k 27.50.

## Dev scene ScifiFacility, second half (315 frames; `results/qrisp/eval/a10_*.json`)

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicubic | 23.56 | 0.808 | 0.219 |
| NSS A10 `best.pt` | **26.98** | **0.880** | **0.127** |

```
python scripts/evaluate.py --config configs/qrisp.yaml --method nss --checkpoint results/qrisp/a10/best.pt --split adapt_dev --frames second_half --metrics psnr ssim lpips
python scripts/adapt.py --config configs/qrisp.yaml --checkpoint results/qrisp/a10/best.pt ...
```
