# Stage 2 dev diagnostic (Dec 6), see docs/stage2_dev_findings.md. Run from the repo root after the sweeps listed there.
"""Are traced future samples unbiased w.r.t. HR, per brightness bin? Signed mean of I_k - P(HR),
and of P(model) - P(HR) for pretrained / adapted, binned by P(HR) luminance (linear)."""
import sys, torch
sys.path.insert(0, '.')
from src.config import load_config
from src.data.sources import make_source
from src.checks.dynamic_signal import load_clip
from src.eval.runner import NSSMethod
from src.geometry import project_future
from src.eval.metrics import linear_to_srgb

cfg = load_config('configs/qrisp.yaml'); src = make_source(cfg); S = 'ScifiFacility'
models = {'pre': 'results/qrisp/a10/best.pt',
          'ada': 'runs/tune/dev_sweep_lowlr/lr=3e-05_steps=1000/ScifiFacility/last.pt'}
models = {k: NSSMethod(v, cfg, device='cpu').model.cuda().eval() for k, v in models.items()}
edges = torch.tensor([0, .002, .005, .01, .02, .05, .1, .2, .5, 1.01])
nb = len(edges) - 1
acc = {k: torch.zeros(nb, dtype=torch.float64) for k in ('n', 'samp', 'samp_s', 'pre', 'ada', 'pre_s', 'ada_s', 'sq_samp')}
for s, e in src.segments(S)[::2]:
    L = e - s
    clip = {k: v.cuda() if torch.is_tensor(v) else v for k, v in load_clip(src, S, s, L).items()}
    with torch.no_grad():
        outs = {k: m(clip)[0][0].float() for k, m in models.items()}
        for t in range(1, L - 2):
            hr = src.load_frame(S, s + t)['hr'].cuda()[None]
            for k in (t + 1, t + 2):
                ph, v = project_future(hr, clip, t, k, 2, 0.05, True)
                ik = clip['color'][:, k].float()
                pp = {n: project_future(o[t][None], clip, t, k, 2, 0.05, True)[0] for n, o in outs.items()}
                m = v[0, 0] > 0
                lum = ph[0].mean(0)[m]
                b = (torch.bucketize(lum, edges.cuda(), right=True) - 1).clamp(0, nb - 1)
                def add(key, val):
                    acc[key] += torch.bincount(b, weights=val.double(), minlength=nb).cpu()
                add('n', torch.ones_like(lum))
                add('samp', (ik[0].mean(0) - ph[0].mean(0))[m])
                add('sq_samp', ((ik[0] - ph[0]) ** 2).mean(0)[m])
                add('samp_s', (linear_to_srgb(ik[0].clamp(0, 1)).mean(0) - linear_to_srgb(ph[0].clamp(0, 1)).mean(0))[m])
                for n in ('pre', 'ada'):
                    add(n, (pp[n][0].mean(0) - ph[0].mean(0))[m])
                    add(n + '_s', ((linear_to_srgb(pp[n][0].clamp(0, 1)) - linear_to_srgb(ph[0].clamp(0, 1))) ** 2).mean(0)[m])
n = acc['n']
print("HR lum bin      share   bias(sample-HR) lin   noise std   bias pre    bias ada   | sRGB MSE pre   ada")
for i in range(nb):
    if n[i] == 0: continue
    print(f"[{edges[i]:.3f},{edges[i+1]:.3f}) {n[i]/n.sum():6.1%}   {acc['samp'][i]/n[i]:+.5f}           {(acc['sq_samp'][i]/n[i])**.5:.4f}     "
          f"{acc['pre'][i]/n[i]:+.5f}   {acc['ada'][i]/n[i]:+.5f}   | {acc['pre_s'][i]/n[i]:.6f}  {acc['ada_s'][i]/n[i]:.6f}")
