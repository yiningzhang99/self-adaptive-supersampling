# Stage 2 dev diagnostic (Dec 6), see docs/stage2_dev_findings.md. Run from the repo root after the sweeps listed there.
"""Is the adapted model blurrier? Gradient energy (sRGB) of outputs relative to HR, scored halves,
plus the frequency split of the error (low-pass vs high-pass part)."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from src.config import load_config
from src.data.sources import make_source
from src.checks.dynamic_signal import load_clip
from src.eval.runner import NSSMethod
from src.eval.metrics import linear_to_srgb

cfg = load_config('configs/qrisp.yaml'); src = make_source(cfg); S = 'ScifiFacility'; T = 'runs/tune/'
models = {'pretrained': 'results/qrisp/a10/best.pt',
          'adapt 3e-5x1000': T + 'dev_sweep_lowlr/lr=3e-05_steps=1000/ScifiFacility/last.pt',
          'adapt 1e-4x2000': T + 'dev_probe_lr/lr=0.0001_steps=2000/ScifiFacility/last.pt',
          'oracle 1e-4x2000': T + 'dev_probe_lr/lr=0.0001_steps=2000_oracle/ScifiFacility/last.pt'}
models = {k: NSSMethod(v, cfg, device='cpu').model.cuda().eval() for k, v in models.items()}
def grad_e(x):
    return float((x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean())
def low(x):
    return F.avg_pool2d(x, 8)
acc = {k: [0., 0., 0.] for k in models}; hr_e = 0.
for s, e in src.segments(S)[::2]:
    L = e - s
    clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in load_clip(src, S, s, L).items()}
    with torch.no_grad():
        outs = {k: m(clip)[0][0].float() for k, m in models.items()}
        for t in range(L // 2, L):
            hr = linear_to_srgb(src.load_frame(S, s + t)['hr'].cuda().clamp(0, 1))[None]
            hr_e += grad_e(hr)
            for n, o in outs.items():
                y = linear_to_srgb(o[t].clamp(0, 1))[None]; d = y - hr
                acc[n][0] += grad_e(y)
                acc[n][1] += float((low(d) ** 2).mean())                          # low-frequency error
                acc[n][2] += float(((d - F.interpolate(low(d), scale_factor=8)) ** 2).mean())   # high-frequency error
print(f"{'model':18s} grad energy / HR   low-freq MSE   high-freq MSE   (sRGB)")
for n, a in acc.items():
    print(f"{n:18s} {a[0]/hr_e:.4f}            {a[1]:.5f}        {a[2]:.5f}")
