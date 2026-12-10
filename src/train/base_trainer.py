"""Shared training loop for both stages (template method pattern).

    BaseTrainer.run()  -- shared: loop, AMP, gradient step, logging, validation, checkpoints
        |-- configure_optimizer()   overridable (Stage 2: frozen layers, small lr)
        |-- compute_loss(...)       ABSTRACT: each stage defines its supervision
        `-- validate()              shared: PSNR vs HR (+ bicubic) on a validation loader

Subclasses:
    SupervisedTrainer (src/train/stage1.py)  [Mercier]  L1 vs HR reference
    SelfAdaptTrainer  (src/adapt/adapt.py)   [Ours]     future-sample L2 + anchor, no HR
    OracleTrainer     (src/adapt/adapt.py)              Stage 1's L1 vs HR of the adaptation halves,
                                                        otherwise identical to SelfAdaptTrainer (upper bound)

HR references are only touched by compute_loss (Stage 1 / oracle) and by validate();
for Stage 2 on test scenes, validation must not use test HR (CLAUDE.md hard rule 2).
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from ..eval.baselines import bicubic_upsample
from ..eval.metrics import psnr
from ..models.nss import NSSModel

FRAME_KEYS = ("color", "depth", "mv", "jitter", "hr")


class BaseTrainer(ABC):
    # Checkpoint selection: validate() returns a dict with `val_key`; the best value (max or min
    # by `val_mode`) is saved as `<best_name>.pt`. Stage 1: val_psnr, max, best.pt.
    val_key, val_mode, best_name = "val_psnr", "max", "best"
    validate_at_start = False        # also validate (and possibly save best) before the first step

    def __init__(self, model: NSSModel, train_loader, val_loader, section: dict, run_dir: str | Path,
                 device: str | None = None):
        """
        Args:
            model: the NSS pipeline.
            train_loader / val_loader: DataLoaders of ClipDataset batches (val may be None).
            section: the stage's config section (cfg['train'] or cfg['adapt']): lr, amp,
                     log_every, val_every, warmup_frames, ...
            run_dir: where logs and checkpoints go (git-ignored).
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.cfg = section
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = bool(section.get("amp", True)) and self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.optimizer = self.configure_optimizer()
        self.step = 0
        self.best_val = -float("inf") if self.val_mode == "max" else float("inf")
        self.val_every = int(section.get("val_every", 1000))
        self.log_file = self.run_dir / "log.jsonl"

    # ------------------------------------------------------------------ hooks
    def configure_optimizer(self) -> torch.optim.Optimizer:
        """Adam over all trainable parameters. Stage 2 overrides (freezing, anchor)."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=float(self.cfg["lr"]))

    @abstractmethod
    def compute_loss(self, outputs: torch.Tensor, clip: dict, aux: list) -> tuple[torch.Tensor, dict]:
        """Return (scalar loss, dict of floats to log). outputs: (B,T,3,H,W)."""

    # ------------------------------------------------------------------ shared
    def to_device(self, clip: dict) -> dict:
        return {k: (v.to(self.device, non_blocking=True) if k in FRAME_KEYS else v) for k, v in clip.items()}

    def unroll(self, clip: dict):
        """Run the model over a clip under autocast. Returns outputs (B,T,3,H,W), aux list."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            outputs, _, aux = self.model(clip, return_aux=True)
        return outputs, aux

    def train_step(self, clip: dict) -> dict:
        self.model.train()
        clip = self.to_device(clip)
        outputs, aux = self.unroll(clip)
        loss, logs = self.compute_loss(outputs, clip, aux)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        logs["loss"] = float(loss.detach())
        return logs

    @torch.no_grad()
    def validate(self) -> dict:
        """PSNR of the model and of bicubic vs HR, over frames >= warmup_frames.

        Clips are streamed frame by frame (model.step): each frame is moved to the device only
        when used, and each output is scored and dropped. Unrolling a whole full-frame clip at
        once (30 frames at 1080p) needs more than 8 GB of GPU memory. Same scores as unrolling.
        """
        if self.val_loader is None:
            return {}
        self.model.eval()
        w = int(self.cfg.get("warmup_frames", 1))
        model_scores, bic_scores = [], []
        for clip in self.val_loader:
            state = None
            for t in range(clip["color"].shape[1]):
                frame = {k: clip[k][:, t].to(self.device, non_blocking=True)
                         for k in ("color", "depth", "mv", "jitter")}
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    out, state, _ = self.model.step(frame, state)
                if t < w:
                    continue
                hr = clip["hr"][:, t].to(self.device, non_blocking=True)
                model_scores.append(psnr(out, hr, reduce=False).flatten())
                bic_scores.append(psnr(bicubic_upsample(frame["color"]), hr, reduce=False).flatten())
        return {"val_psnr": float(torch.cat(model_scores).mean()),
                "val_psnr_bicubic": float(torch.cat(bic_scores).mean())}

    def save_checkpoint(self, name: str, extra: dict | None = None):
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "step": self.step, "best_val": self.best_val, **(extra or {})},
                   self.run_dir / f"{name}.pt")

    def load_checkpoint(self, path: str | Path, weights_only: bool = False):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        if not weights_only:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.step, self.best_val = ckpt["step"], ckpt.get("best_val", -float("inf"))

    def log(self, record: dict):
        record = {"step": self.step, **record}
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()),
              flush=True)

    def run(self, max_steps: int):
        """Train until `max_steps` total steps. Validates every `val_every` steps and at the end
        (and at step 0 if validate_at_start), keeping last.pt and <best_name>.pt (by val_key)."""
        log_every, val_every = int(self.cfg.get("log_every", 50)), self.val_every
        if self.step == 0 and self.validate_at_start:
            self._validate_and_save()
        t0, window = time.time(), []
        while self.step < max_steps:
            for clip in self.train_loader:
                logs = self.train_step(clip)
                self.step += 1
                window.append(logs)
                if self.step % log_every == 0:
                    avg = {k: sum(d[k] for d in window) / len(window) for k in window[0]}
                    avg["sec_per_step"] = (time.time() - t0) / log_every
                    self.log(avg)
                    window, t0 = [], time.time()
                if self.step % val_every == 0 or self.step >= max_steps:
                    self._validate_and_save()
                    t0 = time.time()
                if self.step >= max_steps:
                    break
        return self.best_val

    def _validate_and_save(self):
        val = self.validate()
        if val:
            self.log(val)
            v = val[self.val_key]
            if (v > self.best_val) if self.val_mode == "max" else (v < self.best_val):
                self.best_val = v
                self.save_checkpoint(self.best_name)
        self.save_checkpoint("last")
