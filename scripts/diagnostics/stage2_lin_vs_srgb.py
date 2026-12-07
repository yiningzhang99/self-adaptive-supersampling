# Stage 2 dev diagnostic (Dec 6), see docs/stage2_dev_findings.md. Run from the repo root after the sweeps listed there.
import json, glob, os
rows = []
for f in sorted(glob.glob('runs/tune/*/eval/*.json')):
    f2 = f.replace(os.sep, '/'); n = f2.split('tune/')[1].replace('/eval/', ' : ')[:-5]
    if n.endswith('pretrained') and 'dev_first' not in n: continue
    d = json.load(open(f))
    rows.append((n, d['mean']['psnr'], d['paper']['psnr_linear'], d['mean'].get('lpips')))
pre = [r for r in rows if r[0].endswith('pretrained')][0]
print(f"{'run':50s} sRGB   dsRGB   linear dlin    lpips")
for n, s, l, lp in rows:
    print(f'{n:50s} {s:.3f} {s-pre[1]:+.3f}  {l:.3f} {l-pre[2]:+.3f}  {lp:.4f}')
