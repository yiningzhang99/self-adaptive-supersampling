# A17: narrow source model `a_narrow` (Direction 1, A, Dec 14)

`python scripts/train.py --config configs/qrisp_narrow.yaml --max-steps 20000 --run-name a_narrow`:
the A10 settings, trained on the 3 SunTemple scenes only (RTX 5070 Laptop, frame cache, ~0.04 s/step).

- `config.yaml` (`paths` reset to the repo defaults), `log.jsonl` (steps 50 to 20,000).
- `best.pt` = step 20,000: source val PSNR **32.08 dB** (bicubic 29.58; the val clips are SunTemple
  clips, so not comparable with A10's 27.50). Not in git: in the team's shared folder as `a_narrow/best.pt`.
- `blur_kernel.json`: K fitted on the 3 SunTemple scenes (`scripts/fit_blur_kernel.py --config
  configs/qrisp_narrow.yaml --out results/qrisp/a_narrow/blur_kernel.json`), centre 0.559.

Source val PSNR (dB): 2.5k 30.79, 5k 30.98, 7.5k 31.22, 10k 31.53, 12.5k 31.69, 15k 31.85, 17.5k 31.95, 20k 32.08.
