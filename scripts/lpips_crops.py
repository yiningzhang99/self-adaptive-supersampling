"""Figure 3 of the report: per test scene, the window in which adaptation lowers LPIPS most.

Runs bicubic, pretrained, adapted and oracle (seed 0) up to one frame, computes the spatial LPIPS map
of each output, averages it over 128-pixel windows (stride 32) and shows the window with the largest
reduction from pretrained to adapted. Prints the share of windows that improve. CPU: about 10 min.

    python scripts/lpips_crops.py --config configs/qrisp.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import REPO_ROOT, load_config  # noqa: E402
from src.data.sources import make_source  # noqa: E402
from src.eval.metrics import to_metric_space  # noqa: E402
from src.viz.common import collect, parse_method, segment_of, to_display  # noqa: E402

H3 = "results/qrisp/h3/checkpoints_s0"
METHODS = ["bicubic", "pretrained=results/qrisp/a10/best.pt",
           f"adapted={H3}/h3_adapt_test_s0/{{scene}}/best_q.pt",
           f"oracle={H3}/h3_oracle_test_s0/{{scene}}/last.pt"]
LABELS = {"bicubic": "Bicubic", "pretrained": "Pretrained", "adapted": "Adapted (ours)", "oracle": "Oracle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qrisp.yaml")
    ap.add_argument("--scenes", nargs="+", default=["AbandonedSchool", "SpaceShipDemo"])
    ap.add_argument("--frame", type=int, default=225)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "viz" / "fig_crops_lpips.png"))
    args = ap.parse_args()
    import lpips
    cfg = load_config(args.config)
    source = make_source(cfg)
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval()
    s, stride = args.size, args.size // 4
    n = len(args.scenes)
    fig, ax = plt.subplots(n, 5, figsize=(10, 2.17 * n), squeeze=False)
    for r, scene in enumerate(args.scenes):
        methods = [parse_method(m, cfg, "cpu") for m in METHODS]
        start, _ = segment_of(source, scene, args.frame)
        _, f, outs, _ = next(collect(methods, source, scene, start, args.frame + 1, [args.frame], "cpu"))
        win = {}
        with torch.no_grad():
            for k, o in outs.items():
                m = net(to_metric_space(o)[None], to_metric_space(f["hr"])[None], normalize=True)
                win[k] = F.avg_pool2d(m, s, stride)[0, 0]
        drop = win["pretrained"] - win["adapted"]
        i, j = divmod(int(drop.argmax()), drop.shape[1])
        y, x = i * stride, j * stride
        print(f"{scene}: LPIPS falls in {float((drop > 0).float().mean()):.1%} of the windows; shown y={y} x={x}",
              {k: round(float(v[i, j]), 3) for k, v in win.items()})
        for c, (k, img) in enumerate([*outs.items(), ("reference", f["hr"])]):
            a = ax[r, c]
            a.imshow(to_display(img)[y:y + s, x:x + s], interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            value = f"{float(win[k][i, j]):.3f}" if k in win else ""
            a.set_title(f"{LABELS.get(k, 'Reference')} {value}" if r == 0 else value, fontsize=12, pad=4)
        ax[r, 0].set_ylabel(scene, fontsize=12)
    fig.subplots_adjust(left=.03, right=.998, top=.93, bottom=.005, wspace=.03, hspace=.14)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("->", args.out)


if __name__ == "__main__":
    main()
