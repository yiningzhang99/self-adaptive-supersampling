"""Stage 1: supervised pretraining on source scenes.  [Mercier: L1 vs HR reference]"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import ClipDataset, make_windows, split_windows
from ..data.sources import make_source
from ..models.nss import NSSModel
from .base_trainer import BaseTrainer
from .losses import l1_sequence_loss


class SupervisedTrainer(BaseTrainer):
    """L1 between the output and the HR reference on every frame after warm-up."""

    def compute_loss(self, outputs, clip, aux):
        loss = l1_sequence_loss(outputs, clip["hr"], int(self.cfg.get("warmup_frames", 1)))
        return loss, {"l1": float(loss.detach())}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_stage1(cfg: dict, run_dir: str | Path) -> SupervisedTrainer:
    """Wire source data, 80/20 window split, loaders and model from the config."""
    tc = cfg["train"]
    seed_everything(int(tc["seed"]))
    source = make_source(cfg)
    windows = make_windows(source, cfg["splits"]["source_train"], cfg["dataset"].get("window_len"))
    train_w, val_w = split_windows(windows, float(cfg["splits"]["source_val_fraction"]), int(tc["seed"]))
    train_ds = ClipDataset(source, train_w, clip_len=int(tc["clip_len"]), crop_hr=int(tc["crop_hr"]),
                           samples_per_epoch=1000 * int(tc["batch_size"]), seed=int(tc["seed"]))
    # validation: one full-frame clip per window, deterministic
    val_ds = ClipDataset(source, val_w, clip_len=min(w.end - w.start for w in val_w), crop_hr=None,
                         random_crop=False) if val_w else None
    nw = int(tc.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=int(tc["batch_size"]), num_workers=nw, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=nw) if val_ds else None
    model = NSSModel.from_config(cfg)
    print(f"source windows: {len(train_w)} train / {len(val_w)} val; "
          f"model params: {sum(p.numel() for p in model.parameters()):,}")
    return SupervisedTrainer(model, train_loader, val_loader, tc, run_dir)
