**Q1: Spearman rho of Q against true quality** (Q is a loss: expect rho < 0 vs PSNR, > 0 vs LPIPS)

| Run | checkpoints with Q | rho(Q, sRGB PSNR) | rho(Q, linear PSNR) | rho(Q, LPIPS) |
|---|---|---|---|---|
| lr1e-05_s1 | 17 | +0.05 | -0.27 | +0.43 |
| lr1e-05_s2 | 17 | +0.18 | -0.47 | +0.49 |
| lr3e-05_s1 | 17 | -0.25 | -0.17 | +0.23 |
| lr3e-05_s2 | 17 | -0.27 | -0.48 | +0.47 |
| pooled | 68 | -0.15 | -0.41 | +0.33 |

**Q2: which checkpoint** (sRGB PSNR dB / LPIPS; HR-selected is an upper bound, not a method)

| Run | pretrained | fixed steps | lowest Q | best by HR |
|---|---|---|---|---|
| lr1e-05_s1 | 26.979 / 0.1268 (step 0) | 26.901 / 0.1225 (step 2000) | 26.942 / 0.1225 (step 2600) | 26.983 / 0.1243 (step 600) |
| lr1e-05_s2 | 26.979 / 0.1268 (step 0) | 26.901 / 0.1242 (step 2000) | 26.975 / 0.1231 (step 2400) | 26.984 / 0.1240 (step 400) |
| lr3e-05_s1 | 26.979 / 0.1268 (step 0) | 26.872 / 0.1234 (step 2000) | 26.958 / 0.1229 (step 2600) | 26.960 / 0.1226 (step 200) |
| lr3e-05_s2 | 26.979 / 0.1268 (step 0) | 26.872 / 0.1251 (step 2000) | 26.981 / 0.1242 (step 2400) | 26.981 / 0.1242 (step 2400) |
