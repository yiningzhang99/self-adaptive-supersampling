# Stage 2 dev diagnostic (Dec 6), see docs/stage2_dev_findings.md. Run from the repo root after the sweeps listed there.
"""Prototype (not in the repo): sRGB-slope-weighted future L2 vs plain, and offsets 1..4.
Weight w = (d sRGB / d x)^2 at the detached prediction: the per-sample minimizer is still the mean
of the targets (w does not depend on the target), but errors are weighed as in sRGB space."""
import copy, sys, torch
sys.path.insert(0, '.')
from src.config import load_config
from src.data.sources import make_source
from src.adapt.adapt import build_adapt, SelfAdaptTrainer
from src.geometry import project_future
from src.eval.runner import NSSMethod, evaluate, save_result

def srgb_slope2(x):
    x = x.clamp(1e-4, 1.0)
    d = torch.where(x <= 0.0031308, torch.full_like(x, 12.92), 1.055 / 2.4 * x ** (1 / 2.4 - 1))
    return d * d

class Weighted(SelfAdaptTrainer):
    def data_term(self, outputs, clip):
        c = self.cfg; offs = [int(o) for o in c.get('future_offsets', (1, 2))]; w0 = int(c.get('warmup_frames', 1))
        num, den = outputs.new_zeros((), dtype=torch.float32), 0.0
        for t in range(w0, outputs.shape[1] - max(offs)):
            p = outputs[:, t].float()
            for o in offs:
                lr, v = project_future(p, clip, t, t + o, self.scale, float(c['rel_threshold']), bool(c['reject_edges']))
                w = srgb_slope2(lr.detach()) * v
                num = num + (w * (lr - clip['color'][:, t + o].float()) ** 2).sum()
                den += float(w.sum())
        loss = num / max(den, 1e-8)
        return loss, {'l2w': float(loss.detach())}

cfg = load_config('configs/qrisp.yaml'); src = make_source(cfg); S = 'ScifiFacility'
ck = 'results/qrisp/a10/best.pt'; out = 'runs/tune/proto_weighted/'
variants = {'weighted_o12': (True, (1, 2)), 'weighted_o1234': (True, (1, 2, 3, 4)), 'plain_o1234': (False, (1, 2, 3, 4))}
for name, (weighted, offs) in variants.items():
    c = copy.deepcopy(cfg); c['adapt'].update(lr=3e-5, steps=1000, future_offsets=list(offs))
    tr = build_adapt(c, S, ck, out + name + '/' + S, False)
    if weighted: tr.__class__ = Weighted
    tr.run(1000)
    res = evaluate(NSSMethod(out + name + '/{scene}/last.pt', c), src, [S], 'second_half', 0.5,
                   ('psnr', 'ssim', 'lpips'), None, verbose=False)
    save_result(res, out + 'eval/' + name + '.json')
    m = res['mean']
    print(f"{name}: sRGB {m['psnr']:.3f} ({m['psnr']-26.9785:+.3f})  linear {res['paper']['psnr_linear']:.3f} "
          f"({res['paper']['psnr_linear']-27.538:+.3f})  ssim {m['ssim']:.4f}  lpips {m['lpips']:.4f}", flush=True)
