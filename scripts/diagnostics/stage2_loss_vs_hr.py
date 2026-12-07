# Stage 2 dev diagnostic (Dec 6), see docs/stage2_dev_findings.md. Run from the repo root after the sweeps listed there.
"""Is the Stage 2 loss lowest at the reference? future_l2_loss of HR vs model outputs on dev first halves."""
import sys, torch
sys.path.insert(0, '.')
from src.config import load_config
from src.data.sources import make_source
from src.checks.dynamic_signal import load_clip
from src.eval.runner import NSSMethod
from src.adapt.losses import future_l2_loss
from src.adapt.adapt import adaptation_windows

cfg = load_config('configs/qrisp.yaml'); src = make_source(cfg); a = cfg['adapt']
T = 'runs/tune/dev_probe_lr/'
models = {'pretrained': 'results/qrisp/a10/best.pt',
          'adapted lr1e-4': T + 'lr=0.0001_steps=2000/ScifiFacility/last.pt',
          'oracle lr1e-4': T + 'lr=0.0001_steps=2000_oracle/ScifiFacility/last.pt'}
models = {k: NSSMethod(v, cfg, device='cpu').model.cuda().eval() for k, v in models.items()}
wins = adaptation_windows(src, 'ScifiFacility', 0.5)[::3]          # 7 segments, first-half windows
acc = {}
for w in wins:
    clip = load_clip(src, 'ScifiFacility', w.start, 8)
    hr = torch.stack([src.load_frame('ScifiFacility', w.start + i)['hr'] for i in range(8)]).unsqueeze(0)
    clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in clip.items()}
    outs = {'HR reference': hr.cuda()}
    with torch.no_grad():
        for k, m in models.items():
            outs[k] = m(clip)[0].float()
    for k, o in outs.items():
        for rej in (True, False):
            l, logs = future_l2_loss(o, clip, (1, 2), 1, 2, a['rel_threshold'], rej)
            acc.setdefault((k, rej), []).append((float(l), logs['valid_frac']))
for (k, rej), v in acc.items():
    print(f"{k:16s} reject_edges={rej!s:5s}  loss {sum(x for x, _ in v)/len(v):.6f}  valid {sum(y for _, y in v)/len(v):.3f}")
