**Q1: Spearman rho of Q against true quality** (Q is a loss: expect rho < 0 vs PSNR, > 0 vs LPIPS)

| Run | checkpoints with Q | rho(Q, sRGB PSNR) | rho(Q, linear PSNR) | rho(Q, LPIPS) |
|---|---|---|---|---|
| lr1e-5 | 0 | n/a | n/a | n/a |
| pooled | 0 | n/a | n/a | n/a |

**Q2: which checkpoint** (sRGB PSNR dB / LPIPS; HR-selected is an upper bound, not a method)

| Run | pretrained | fixed steps | lowest Q | best by HR |
|---|---|---|---|---|
| lr1e-5 | 29.085 / 0.0726 (step 0) | 30.456 / 0.0646 (step 500) | n/a | 30.456 / 0.0646 (step 500) |
