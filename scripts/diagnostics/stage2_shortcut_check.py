# Stage 2 dev diagnostic (Dec 6), see docs/stage2_dev_findings.md. Run from the repo root after the sweeps listed there.
"""Shortcut check: does adaptation improve HR pixels hit by samples of frames t+1, t+2 and
degrade the others? Error vs HR split by hit / not hit, on the scored second halves."""
import sys, torch
sys.path.insert(0, '.')
from src.config import load_config
from src.data.sources import make_source
from src.checks.dynamic_signal import load_clip
from src.eval.runner import NSSMethod
from src.geometry import project_future

cfg = load_config('configs/qrisp.yaml'); src = make_source(cfg); S = 'ScifiFacility'
T = 'runs/tune/'
models = {'pretrained': 'results/qrisp/a10/best.pt',
          'adapt 1e-5 x2000': T + 'dev_sweep_lowlr/lr=1e-05_steps=2000/ScifiFacility/last.pt',
          'adapt 1e-4 x2000': T + 'dev_probe_lr/lr=0.0001_steps=2000/ScifiFacility/last.pt',
          'adapt 1e-3 x2000': T + 'dev_probe_lr/lr=0.001_steps=2000/ScifiFacility/last.pt',
          'oracle 1e-4 x2000': T + 'dev_probe_lr/lr=0.0001_steps=2000_oracle/ScifiFacility/last.pt'}
models = {k: NSSMethod(v, cfg, device='cpu').model.cuda().eval() for k, v in models.items()}
acc = {k: {'hit': [0., 0], 'miss': [0., 0]} for k in models}
for s, e in src.segments(S)[::2]:                       # 11 segments
    L = e - s
    clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in load_clip(src, S, s, L).items()}
    with torch.no_grad():
        outs = {k: m(clip)[0][0].float() for k, m in models.items()}
    for t in range(L // 2, L - 2):                      # scored half, t+2 inside the segment
        hr = src.load_frame(S, s + t)['hr'].cuda()
        p = torch.zeros(1, 3, *hr.shape[-2:], device='cuda', requires_grad=True)
        tot = 0
        for k in (t + 1, t + 2):
            lr, valid = project_future(p, clip, t, k, 2, 0.05, True)
            tot = tot + (lr * valid).sum()
        tot.backward()
        hit = (p.grad[0, 0] > 0)
        for name, o in outs.items():
            err = ((o[t] - hr) ** 2).mean(0)
            for key, m in (('hit', hit), ('miss', ~hit)):
                acc[name][key][0] += float(err[m].sum()); acc[name][key][1] += int(m.sum())
frac = acc['pretrained']['hit'][1] / (acc['pretrained']['hit'][1] + acc['pretrained']['miss'][1])
print(f"hit pixels: {frac:.1%} of HR pixels")
import math
base = {key: acc['pretrained'][key][0] / acc['pretrained'][key][1] for key in ('hit', 'miss')}
for name, a in acc.items():
    r = {key: a[key][0] / a[key][1] for key in ('hit', 'miss')}
    print(f"{name:18s} MSE hit {r['hit']:.6f} ({10*math.log10(base['hit']/r['hit']):+.3f} dB)  "
          f"miss {r['miss']:.6f} ({10*math.log10(base['miss']/r['miss']):+.3f} dB)")
