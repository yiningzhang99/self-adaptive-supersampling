"""Stage 2 losses.  [Ours]

    L = sum_{t, k in t+offsets} || V_{k->t} * (P_{k->t}(H_t) - I_k) ||^2 / #valid  +  lambda * ||theta - theta_0||^2

The data term compares the model's HR prediction at frame t with the renderer's own jittered LR
samples of FUTURE frames k > t (hard rule 4), traced back to frame t (src/geometry/backtrace.py).
It must be L2 (hard rule 3): the jittered samples are noisy but unbiased measurements of the
reference, and L2 converges to their mean (Noise2Noise), L1 to their median.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..geometry import project_future


def blur_hr(pred: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """K * H: the renderer's sampling blur applied to an HR image (degradation-aware loss).  [Ours]

    Args:
        pred (B, 3, H, W): HR prediction.
        kernel (n, n): blur kernel (n odd), the same for every channel; replicate padding.
    Returns:
        (B, 3, H, W) blurred prediction.
    """
    n = kernel.shape[-1]
    k = kernel.to(pred.device, pred.dtype).view(1, 1, n, n).expand(pred.shape[1], 1, n, n)
    return F.conv2d(F.pad(pred, (n // 2,) * 4, mode="replicate"), k, groups=pred.shape[1])


def future_l2_loss(outputs: torch.Tensor, clip: dict, offsets, warmup_frames: int, scale: int,
                   rel_threshold: float = 0.05, reject_edges: bool = False,
                   blur_kernel: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """Masked L2 between P_{k->t}(H_t) and I_k, normalized by the number of valid samples.

    Args:
        outputs (B, T, 3, H, W): model outputs over the clip (H_t depends only on frames <= t).
        clip: color (B,T,3,h,w), mv (B,T,2,h,w), depth (B,T,1,h,w), jitter (B,T,2). No HR needed.
        offsets: future offsets, e.g. (1, 2); every offset must be >= 1.
        warmup_frames: first frames without supervision (no history yet).
        scale, rel_threshold, reject_edges: see project_future / trace_to_past.
        blur_kernel (n, n) or None: if given, the targets are compared with P_{k->t}(K * H_t). The
            LR samples behave like a slightly blurred reference (docs/stage2_dev_findings.md §8),
            so modelling K in the forward operator makes the sharp image the optimum. None = off.
    Returns:
        loss: scalar; sum of squared errors over valid samples and channels / (3 * #valid).
        logs: {"l2": loss value, "valid_frac": fraction of traced samples kept by V_{k->t}}.
    Supervised frames: t in [warmup_frames, T - 1 - max(offsets)], so every target k = t + o is in
    the clip. Computed in float32 (outputs may come from autocast).
    """
    offsets = [int(o) for o in offsets]
    if not offsets or min(offsets) < 1:
        raise ValueError(f"future offsets must be >= 1 (hard rule 4), got {offsets}")
    T = outputs.shape[1]
    last_t = T - 1 - max(offsets)
    if last_t < warmup_frames:
        raise ValueError(f"clip of {T} frames too short for warmup {warmup_frames} and offsets {offsets}")
    sq_err, n_valid, n_total = outputs.new_zeros((), dtype=torch.float32), 0.0, 0
    for t in range(warmup_frames, last_t + 1):
        e, n, tot = future_sq_err(outputs[:, t], clip, t, offsets, scale, rel_threshold, reject_edges,
                                  blur_kernel)
        sq_err, n_valid, n_total = sq_err + e, n_valid + n, n_total + tot
    loss = sq_err / (3.0 * max(n_valid, 1.0))
    return loss, {"l2": float(loss.detach()), "valid_frac": n_valid / max(n_total, 1)}


def future_sq_err(pred_t: torch.Tensor, clip: dict, t: int, offsets, scale: int,
                  rel_threshold: float = 0.05, reject_edges: bool = False,
                  blur_kernel: torch.Tensor | None = None) -> tuple[torch.Tensor, float, int]:
    """Summed squared error of one prediction H_t against its future samples.  [Ours]

    Shared by the training loss (future_l2_loss) and the held-out probe loss Q (src/adapt/probe.py).
    Args:
        pred_t (B, 3, H, W): model output at clip frame t.
        clip: color / mv / depth / jitter with T > t + max(offsets).
        offsets, scale, rel_threshold, reject_edges, blur_kernel: as in future_l2_loss.
    Returns:
        sq_err: scalar tensor, sum over valid samples and channels of (P_{k->t}(K*H_t) - I_k)^2;
        n_valid: number of valid samples (float); n_total: number of traced samples.
    """
    pred_t = pred_t.float()
    if blur_kernel is not None:
        pred_t = blur_hr(pred_t, blur_kernel.float())
    sq_err, n_valid, n_total = pred_t.new_zeros(()), 0.0, 0
    for o in offsets:
        k = t + int(o)
        pred_lr, valid = project_future(pred_t, clip, t, k, scale, rel_threshold, reject_edges)
        sq_err = sq_err + (((pred_lr - clip["color"][:, k].float()) ** 2) * valid).sum()
        n_valid += float(valid.sum())
        n_total += valid.numel()
    return sq_err, n_valid, n_total


def anchor_penalty(model: torch.nn.Module, theta0: dict[str, torch.Tensor]) -> torch.Tensor:
    """||theta - theta_0||^2 over the trainable parameters recorded in theta0.

    Args:
        model: the network being adapted.
        theta0: {parameter name: detached copy of its pretrained value}.
    Returns: scalar (0 at the start of adaptation).
    """
    params = dict(model.named_parameters())
    total = None
    for name, p0 in theta0.items():
        d = ((params[name].float() - p0.float()) ** 2).sum()
        total = d if total is None else total + d
    return total if total is not None else torch.zeros(())
