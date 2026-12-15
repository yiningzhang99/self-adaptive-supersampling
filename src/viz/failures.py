"""Failure-case figures (B14): the worst crop of every region, all methods next to the reference."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ..data.sources import FrameSource  # noqa: E402
from ..eval.regions import NO_HISTORY_SPLIT, REGIONS, RegionAccumulator, history_split, region_masks, squared_error  # noqa: E402
from ..eval.runner import INPUT_KEYS, Method, scored_range  # noqa: E402
from .common import to_display  # noqa: E402

CASES = ("no_history", "changed", "detail")            # regions that get a figure


class WorstCrops:
    """Keeps, per region, the crop where the subject method loses most squared error in that region."""

    def __init__(self, size: int = 192, stride: int = 32):
        self.size, self.stride = size, stride
        self.best: dict[str, dict] = {}

    def update(self, idx: int, masks: dict, err: torch.Tensor, images: dict[str, torch.Tensor],
               aux: dict[str, torch.Tensor]):
        """images {label: (3,H,W)} and aux {label: (1,H,W)} are cropped and stored if this frame is worse."""
        for r in CASES:
            pooled = F.avg_pool2d(err * masks[r], self.size, self.stride)
            v, i = pooled.flatten().max(0)
            if float(v) <= self.best.get(r, {"score": 0.0})["score"]:
                continue
            y, x = (int(q) * self.stride for q in divmod(int(i), pooled.shape[-1]))
            cut = lambda t: t[..., y:y + self.size, x:x + self.size].cpu().clone()  # noqa: E731,B023
            self.best[r] = {"score": float(v), "frame": idx, "box": (y, x, self.size),
                            "images": {k: cut(t) for k, t in images.items()},
                            "aux": {k: cut(t) for k, t in aux.items()},
                            "mask": cut(masks[r][0].float()), "err": cut(err[0])}


def failure_figure(case: dict, region: str, scene: str, subject: str, path: str | Path) -> Path:
    """Row 1: LR / methods / reference. Row 2: error of the subject, region mask, alpha, history validity."""
    top = [(k, to_display(v)) for k, v in case["images"].items()]
    bottom = [(f"|{subject} - reference| (RMS)", case["err"][0].sqrt().numpy(), dict(cmap="magma", vmin=0, vmax=0.3)),
              (f"region: {region}", case["mask"][0].numpy(), dict(cmap="gray", vmin=0, vmax=1))]
    bottom += [(k, v[0].numpy(), dict(cmap="gray", vmin=0, vmax=1)) for k, v in case["aux"].items()]
    n = max(len(top), len(bottom))
    fig, ax = plt.subplots(2, n, figsize=(2.9 * n, 6.8), squeeze=False)
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])                                  # keep the frame: some maps are all white
    for row, used in ((ax[0], len(top)), (ax[1], len(bottom))):
        for a in row[used:]:
            a.axis("off")
    for a, (label, img) in zip(ax[0], top):
        a.imshow(img, interpolation="nearest")
        a.set_title(label, fontsize=10)
    for a, (label, img, kw) in zip(ax[1], bottom):
        a.imshow(img, interpolation="nearest", **kw)
        a.set_title(label, fontsize=10)
    y, x, s = case["box"]
    fig.suptitle(f"{scene}, frame {case['frame']}, crop y={y} x={x} ({s} px)", fontsize=11)
    fig.tight_layout(h_pad=1.5)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


@torch.no_grad()
def analyze_scene(methods: list[Method], source: FrameSource, scene: str, subject: str, out_dir: str | Path,
                  adapt_fraction: float = 0.5, device: str = "cpu", verbose: bool = True,
                  crop: int = 192) -> tuple[dict, list[Path]]:
    """Region errors of all methods on the second halves of a scene, plus the failure figures.

    Methods run from each segment start (as in the evaluation runner). subject: name of the method
    whose worst crops are shown (its alpha / validity maps too, if it is an NSS model).
    Returns: (summary, figure paths). summary = RegionAccumulator.summary() of the scene, plus
        "history_split": the same for the NO_HISTORY_SPLIT partition, and
        "segments": {"seg <i> [s,e)": {"regions": summary, "history_split": summary}} per segment.
    """
    names = [m.name for m in methods]
    if subject not in names or len(set(names)) != len(names):
        raise ValueError(f"subject {subject!r} must be one of the (unique) method names {names}")
    scale = source.conventions.scale
    acc, worst = RegionAccumulator(), WorstCrops(crop)
    acc_h, segs = RegionAccumulator(NO_HISTORY_SPLIT), {}
    for g, (s, e) in enumerate(source.segments(scene)):
        seg_acc, seg_h = RegionAccumulator(), RegionAccumulator(NO_HISTORY_SPLIT)
        first, _ = scored_range(s, e, "second_half", adapt_fraction)
        for m in methods:
            m.reset(scene)
        prev = None
        for idx in range(s, e):
            f = source.load_frame(scene, idx, with_hr=idx >= first)
            frame = {k: f[k].unsqueeze(0).to(device) for k in INPUT_KEYS}
            outs = {m.name: m.step(frame) for m in methods if m.recurrent or idx > first}
            if idx < first:
                continue
            hr = f["hr"].unsqueeze(0).to(device)
            if prev is not None:
                masks = region_masks(prev[0], hr, frame["mv"], prev[1], frame["depth"], scale)
                errs = {n: squared_error(o, hr) for n, o in outs.items()}
                split = history_split(frame["mv"], prev[1], frame["depth"], scale)
                for a, m in ((acc, masks), (seg_acc, masks), (acc_h, split), (seg_h, split)):
                    a.add(m, errs)
                aux = next(m for m in methods if m.name == subject).aux()
                maps = {lab: aux[k][0].cpu() for lab, k in (("alpha (1 = current frame)", "alpha"),
                                                            ("history valid", "valid")) if k in aux}
                worst.update(idx, masks, errs[subject], {**{n: o[0].cpu() for n, o in outs.items()},
                                                         "reference": hr[0].cpu()}, maps)
            prev = (hr, frame["depth"])
        segs[f"seg {g} [{s},{e})"] = {"regions": seg_acc.summary(), "history_split": seg_h.summary()}
        if verbose:
            print(f"  {scene} [{s},{e}) done", flush=True)
    paths = [failure_figure(c, r, scene, subject, Path(out_dir) / f"failure_{scene}_{r}_{subject}.png")
             for r, c in worst.best.items()]
    return {**acc.summary(), "history_split": acc_h.summary(), "segments": segs}, paths


__all__ = ["CASES", "REGIONS", "WorstCrops", "analyze_scene", "failure_figure"]
