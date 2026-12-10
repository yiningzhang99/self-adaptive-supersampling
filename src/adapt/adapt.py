"""Stage 2: reference-free adaptation to one target scene.  [Ours]

    target scene ── each segment [s, e) ──► adaptation frames [s, score_from)   (first half, scored_range)
                                             │  ClipDataset(with_hr=False): HR never loaded
                                             ▼
    pretrained θ0 ─► NSSModel ─► H_0 .. H_{L-1}        (causal: H_t sees only frames <= t)
                                             │
                  t in [warmup, L-1-max(offsets)], k = t + offset:
                      P_{k->t}(H_t), V_{k->t} = project_future(...)
                                             ▼
         L = Σ ||V ⊙ (P(H_t) − I_k)||² / #valid  +  λ ||θ − θ0||²  ──► Adam (small lr, optional freezing)
                                             ▼
                             runs/adapt/<run>/<scene>/last.pt
                                             ▼
       scripts/evaluate.py --method nss --checkpoint runs/adapt/<run>/{scene}/last.pt --frames second_half

One model per scene (offline adaptation on the scene's adaptation frames). Dev-scene scores come
from scripts/evaluate.py, the same code as the final scoring. Hyperparameters are tuned on the dev
scene only. Optional (cfg['adapt']['probe'], default off): part of the adaptation frames is held
out as probes, and every `eval_every` steps (and at step 0) the reference-free probe loss Q
(src/adapt/probe.py) is logged; the checkpoint with the lowest Q is kept as best_q.pt, and with
`save_steps` every evaluated step as step_<N>.pt. No HR is read for Q.

OracleTrainer is the reference-fine-tuned upper bound: identical data frames, crops, steps, lr,
freezing and anchor; only the data term is replaced by Stage 1's L1 against HR (first halves only,
which the protocol allows for normalization).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from ..data.dataset import ClipDataset, Window
from ..data.sources import FrameSource, make_source
from ..eval.runner import NSSMethod, scored_range
from ..train.base_trainer import BaseTrainer
from ..train.losses import l1_sequence_loss
from ..train.stage1 import seed_everything
from .losses import anchor_penalty, future_l2_loss
from .probe import probe_loss, split_probe


class SelfAdaptTrainer(BaseTrainer):
    """Future-sample L2 + anchor to the pretrained weights.  [Ours, proposal Eq. 1]

    The model passed in must already hold the pretrained weights: θ0 is recorded at construction.
    Section keys (cfg['adapt']): lr, steps, anchor_lambda, freeze_prefix, future_offsets,
    warmup_frames, rel_threshold, reject_edges, target_blur, amp, log_every; probe, eval_every,
    save_steps (probe loss Q, see src/adapt/probe.py).
    """
    uses_hr = False
    val_key, val_mode, best_name = "Q", "min", "best_q"     # checkpoint selection by the probe loss

    def __init__(self, model, train_loader, section: dict, run_dir, scale: int, device: str | None = None,
                 source=None, probe_items=None):
        self.scale = int(scale)
        self.frozen = freeze_parameters(model, section.get("freeze_prefix") or [])
        super().__init__(model, train_loader, None, section, run_dir, device)
        self.theta0 = {n: p.detach().clone() for n, p in self.model.named_parameters() if p.requires_grad}
        self.anchor_lambda = float(section.get("anchor_lambda", 0.0))
        self.blur_kernel = load_blur_kernel(section.get("target_blur"))
        self.source, self.probe_items = source, list(probe_items or [])
        eval_every = int(section.get("eval_every", 0) or 0)
        if self.probe_items and eval_every <= 0:
            raise ValueError("adapt.probe is set but adapt.eval_every is 0")
        # without probes: only last.pt, saved at the last step (run() always validates there); with probes:
        # Q at step 0 and every eval_every steps
        self.val_every = eval_every if self.probe_items else 10 ** 12
        self.validate_at_start = bool(self.probe_items)

    def validate(self) -> dict:
        """Probe loss Q (reference-free); {} when no probes are configured."""
        if not self.probe_items:
            return {}
        c = self.cfg
        return probe_loss(self.model, self.source, self.probe_items, c.get("future_offsets", (1, 2)), self.scale,
                          float(c.get("rel_threshold", 0.05)), bool(c.get("reject_edges", False)),
                          self.blur_kernel, self.device, self.use_amp)

    def _validate_and_save(self):
        super()._validate_and_save()
        if self.probe_items and self.cfg.get("save_steps"):
            self.save_checkpoint(f"step_{self.step}")

    def data_term(self, outputs, clip) -> tuple:
        """Future-sample L2. outputs (B,T,3,H,W). Refuses clips that carry HR (hard rule 2)."""
        if "hr" in clip:
            raise RuntimeError("self-adaptation must not see HR references (hard rule 2)")
        c = self.cfg
        clip = target_geometry(clip, c.get("target_variant", "correct"))
        return future_l2_loss(outputs, clip, c.get("future_offsets", (1, 2)), int(c.get("warmup_frames", 1)),
                              self.scale, float(c.get("rel_threshold", 0.05)), bool(c.get("reject_edges", False)),
                              self.blur_kernel)

    def compute_loss(self, outputs, clip, aux):
        data, logs = self.data_term(outputs, clip)
        anchor = anchor_penalty(self.model, self.theta0).to(data.device)
        logs["anchor"] = float(anchor.detach())
        return data + self.anchor_lambda * anchor, logs


class OracleTrainer(SelfAdaptTrainer):
    """Reference-fine-tuned upper bound: Stage 1's L1 vs HR, everything else as SelfAdaptTrainer."""
    uses_hr = True

    def data_term(self, outputs, clip):
        loss = l1_sequence_loss(outputs, clip["hr"], int(self.cfg.get("warmup_frames", 1)))
        return loss, {"l1": float(loss.detach())}


def load_blur_kernel(path) -> torch.Tensor | None:
    """Blur kernel K of the degradation-aware loss from cfg['adapt']['target_blur'].  [Ours]

    Args:
        path: None (switch off: plain P_{k->t}(H_t)) or a JSON file {"kernel": [[...]], ...}
              written by the kernel fit (fitted where HR is allowed, never on test scenes).
    Returns:
        (n, n) float tensor with n odd, or None.
    """
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        k = torch.tensor(json.load(f)["kernel"], dtype=torch.float32)
    if k.dim() != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0:
        raise ValueError(f"blur kernel must be square with odd size, got {tuple(k.shape)}")
    return k


def target_geometry(clip: dict, variant: str) -> dict:
    """Clip whose mv / jitter build the Stage 2 targets; wrong variants are a control experiment.  [Ours]

    Ablation switch only (cfg['adapt']['target_variant'], always "correct" in the method): the
    model input keeps the true clip; only the back-tracing of the future samples uses the variant
    (src/checks/dynamic_signal.VARIANTS: negated_mv, zero_mv, flip_mv_y, flip_jitter_y).
    Args:
        clip: batch dict on any device; mv (B,T,2,h,w), jitter (B,T,2).
        variant: "correct" or one of the dynamic-check variants.
    Returns:
        clip dict (the same object for "correct", else a shallow copy with mv / jitter replaced).
    """
    if variant == "correct":
        return clip
    from ..checks.dynamic_signal import apply_variant
    geo = apply_variant({"mv": clip["mv"].cpu(), "jitter": clip["jitter"].cpu()}, variant)
    return {**clip, "mv": geo["mv"].to(clip["mv"].device), "jitter": geo["jitter"].to(clip["jitter"].device)}


def freeze_parameters(model, prefixes) -> list[str]:
    """Set requires_grad=False on parameters whose name starts with any prefix; return their names."""
    frozen = []
    for name, p in model.named_parameters():
        if any(name.startswith(pre) for pre in prefixes):
            p.requires_grad_(False)
            frozen.append(name)
    if prefixes and not frozen:
        raise ValueError(f"freeze_prefix {prefixes} matches no parameter")
    return frozen


def adaptation_windows(source: FrameSource, scene: str, adapt_fraction: float) -> list[Window]:
    """The adaptation frames of a scene: the first part [s, score_from) of every segment.

    Uses the evaluation runner's scored_range, so adaptation and scoring split segments identically.
    """
    out = []
    for s, e in source.segments(scene):
        first_scored, _ = scored_range(s, e, "second_half", adapt_fraction)
        if first_scored > s:
            out.append(Window(scene, s, first_scored))
    return out


def build_adapt(cfg: dict, scene: str, checkpoint: str | Path, run_dir: str | Path,
                oracle: bool = False, device: str | None = None) -> SelfAdaptTrainer:
    """Wire one scene's adaptation frames, the pretrained model and the trainer.

    Args:
        cfg: full config; cfg['adapt'] holds the Stage 2 settings, cfg['splits']['test_adapt_fraction']
             the segment split.
        scene: target scene (dev or test).
        checkpoint: pretrained Stage 1 checkpoint; its architecture is read from the config.yaml next
                    to it (as the evaluation runner does).
        run_dir: output folder for this scene (last.pt, log.jsonl, config.yaml, adapt.yaml).
        oracle: reference fine-tuning (OracleTrainer) instead of self-adaptation.
    """
    ac = cfg["adapt"]
    seed_everything(int(ac.get("seed", 0)))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    source = make_source(cfg)
    trainer_cls = OracleTrainer if oracle else SelfAdaptTrainer
    windows = adaptation_windows(source, scene, float(cfg["splits"]["test_adapt_fraction"]))
    windows, probes = split_probe(windows, ac.get("probe"), ac.get("future_offsets", (1, 2)),
                                  int(ac.get("warmup_frames", 1)), int(ac["clip_len"]))
    ds = ClipDataset(source, windows, clip_len=int(ac["clip_len"]), crop_hr=int(ac["crop_hr"]),
                     with_hr=trainer_cls.uses_hr, samples_per_epoch=1000 * int(ac["batch_size"]),
                     seed=int(ac.get("seed", 0)))
    loader = DataLoader(ds, batch_size=int(ac["batch_size"]), num_workers=int(ac.get("num_workers", 0)),
                        drop_last=True)
    model = NSSMethod(checkpoint, cfg, device="cpu").model           # pretrained weights + architecture
    # architecture for the evaluation runner: the pretrained run's config.yaml, else the current config
    pre_cfg = Path(checkpoint).parent / "config.yaml"
    if pre_cfg.exists():
        shutil.copyfile(pre_cfg, run_dir / "config.yaml")
    else:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "adapt.yaml").write_text(yaml.safe_dump(
        {"scene": scene, "checkpoint": str(checkpoint), "oracle": oracle, "adapt": ac,
         "dataset": cfg["dataset"]["name"]}, sort_keys=False), encoding="utf-8")
    print(f"{'oracle' if oracle else 'self-adapt'} {scene}: {len(windows)} training windows, "
          f"{len(ds.starts)} clip starts, frames per window {[w.end - w.start for w in windows][:3]}..., "
          f"{len(probes)} probe items")
    return trainer_cls(model, loader, ac, run_dir, scale=source.conventions.scale, device=device,
                       source=source, probe_items=probes)
