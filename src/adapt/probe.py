"""Held-out probe loss Q: a reference-free quality estimate and stopping signal for Stage 2.  [Ours]

    adaptation half of every segment  [s, first scored frame)
        │  split_probe(cfg['adapt']['probe'])
        ├── training windows   (gradients; ClipDataset)
        └── probe items        (no gradients, no HR)
                 │  run the model frame by frame from the item start (history warm-up)
                 ▼
            Q = Σ_t Σ_k ||V_{k->t} ⊙ (P_{k->t}(K ∗ H_t) − I_k)||² / (3 · #valid)
                t in [q_from, end − 1 − max(offsets)],  k = t + offsets

Q is the Stage 2 loss (src/adapt/losses.future_sq_err) on frames that never enter training,
so it can rank checkpoints and pick when to stop without any HR reference (allowed on test
scenes). All probe samples are pooled before dividing, so the probe set's constant noise floor is
the same for every checkpoint of a run and cancels in comparisons.

Two probe modes (docs/stage2_next_directions.md §2.1):
    {"segments_every": n}  whole adaptation halves of segments 0, n, 2n, ... are probes
                           (dev: 15-frame halves are too short to split inside).
    {"frames": n}          the last n frames of every adaptation half are probes; training
                           windows end before them, so no training clip reads them as input or
                           target, and probe targets k stay inside the adaptation half.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..data.dataset import Window
from ..data.sources import FrameSource
from .losses import future_sq_err

LR_KEYS = ("color", "depth", "mv", "jitter")


@dataclass(frozen=True)
class ProbeItem:
    """One probe: run the model over [window.start, window.end), score t >= q_from."""
    window: Window
    q_from: int


def split_probe(windows: list[Window], probe: dict | None, offsets, warmup_frames: int,
                clip_len: int) -> tuple[list[Window], list[ProbeItem]]:
    """Split the adaptation windows into training windows and probe items.

    Args:
        windows: adaptation halves, one per segment (adaptation_windows).
        probe: None / {} (off: all windows train), {"segments_every": n} or {"frames": n}.
        offsets: future offsets of the loss; warmup_frames: first frames without supervision;
        clip_len: training clip length (every training window must hold one clip).
    Returns:
        (training windows, probe items).
    Raises ValueError if a probe has no scorable frame or no training window is left.
    """
    if not probe:
        return list(windows), []
    max_off = max(int(o) for o in offsets)
    train, items = [], []
    if "segments_every" in probe:
        every = int(probe["segments_every"])
        for i, w in enumerate(windows):
            if i % every == 0:
                items.append(ProbeItem(w, w.start + warmup_frames))
            else:
                train.append(w)
    elif "frames" in probe:
        n = int(probe["frames"])
        for w in windows:
            cut = w.end - n
            if cut - w.start >= clip_len:
                train.append(Window(w.scene, w.start, cut))
            items.append(ProbeItem(w, max(cut, w.start + warmup_frames)))
    else:
        raise ValueError(f"unknown probe setting {probe}: use segments_every or frames")
    for it in items:
        if it.q_from > it.window.end - 1 - max_off:
            raise ValueError(f"probe {it} has no frame t with all targets t + {max_off} inside the window")
    if not train:
        raise ValueError(f"probe {probe} leaves no training window")
    return train, items


@torch.no_grad()
def probe_loss(model, source: FrameSource, items: list[ProbeItem], offsets, scale: int,
               rel_threshold: float, reject_edges: bool, blur_kernel: torch.Tensor | None,
               device, use_amp: bool = False) -> dict:
    """Q of the model on the probe items. Never loads HR (with_hr=False, checked).

    Returns: {"Q": pooled loss, "q_valid": number of valid samples, "q_frames": number of scored t}.
    """
    was_training = model.training
    model.eval()
    offsets = [int(o) for o in offsets]
    max_off = max(offsets)
    sq_err, n_valid, n_t = 0.0, 0.0, 0
    for it in items:
        w = it.window
        frames = []
        for idx in range(w.start, w.end):
            f = source.load_frame(w.scene, idx, with_hr=False)
            if "hr" in f:
                raise RuntimeError("probe loss must not see HR references (hard rule 2)")
            frames.append({k: f[k].unsqueeze(0) for k in LR_KEYS})
        state = None
        for i, idx in enumerate(range(w.start, w.end - max_off)):
            frame = {k: v.to(device) for k, v in frames[i].items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out, state, _ = model.step(frame, state)
            if idx < it.q_from:
                continue
            sub = {k: torch.stack([frames[i + j][k] for j in range(max_off + 1)], 1).to(device) for k in LR_KEYS}
            e, n, _ = future_sq_err(out, sub, 0, offsets, scale, rel_threshold, reject_edges, blur_kernel)
            sq_err += float(e)
            n_valid += n
            n_t += 1
    model.train(was_training)
    return {"Q": sq_err / (3.0 * max(n_valid, 1.0)), "q_valid": n_valid, "q_frames": n_t}
