**Q1: Spearman rho of Q against true quality** (Q is a loss: expect rho < 0 vs PSNR, > 0 vs LPIPS)

| Run | checkpoints with Q | rho(Q, sRGB PSNR) | rho(Q, linear PSNR) | rho(Q, LPIPS) |
|---|---|---|---|---|
| lr1e-4 | 17 | -0.55 | -0.72 | +0.48 |
| lr1e-5 | 17 | -0.39 | -0.59 | +0.70 |
| lr3e-5 | 17 | -0.33 | -0.60 | +0.42 |
| pooled | 51 | -0.34 | -0.67 | +0.52 |

**Q2: which checkpoint** (sRGB PSNR dB / LPIPS; HR-selected is an upper bound, not a method)

| Run | pretrained | fixed steps | lowest Q | best by HR |
|---|---|---|---|---|
| lr1e-4 | 26.979 / 0.1268 (step 0) | 26.422 / 0.1276 (step 2000) | 26.964 / 0.1239 (step 1000) | 26.964 / 0.1239 (step 1000) |
| lr1e-5 | 26.979 / 0.1268 (step 0) | 26.798 / 0.1236 (step 2000) | 26.972 / 0.1225 (step 2200) | 26.992 / 0.1220 (step 2400) |
| lr3e-5 | 26.979 / 0.1268 (step 0) | 26.588 / 0.1248 (step 2000) | 26.988 / 0.1222 (step 2200) | 26.988 / 0.1222 (step 2200) |
