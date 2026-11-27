"""Stage 1 losses.  [Mercier: L1 against the HR reference]"""
from __future__ import annotations

import torch


def l1_sequence_loss(outputs: torch.Tensor, hr: torch.Tensor, warmup_frames: int = 1) -> torch.Tensor:
    """Mean L1 over the frames of a clip, skipping the first `warmup_frames` (no history yet).

    Args:
        outputs, hr (B, T, 3, H, W)
    """
    return (outputs[:, warmup_frames:].float() - hr[:, warmup_frames:].float()).abs().mean()
