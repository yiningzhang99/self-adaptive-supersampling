"""Evaluation runner: scores any method on any split with the same code (B2). Owner: B.

A *method* maps the frames of a segment, in order, to HR outputs (`Method.reset` at the start
of a segment, then `Method.step(frame)` once per frame). Bicubic, the pretrained NSS model,
Stage 2 adapted models and the reference-fine-tuned oracle all go through `evaluate`, so they
are scored identically.

Protocol (docs/tasks.md B2):
  * Recurrent methods run through the WHOLE segment from its first frame (the first half is
    LR input only, which is allowed) and are scored only on the frames selected by `frames`.
  * frames='second_half': frames with local index >= round(test_adapt_fraction * n) are scored;
    frames='full': all frames.
  * HR references are loaded ONLY for scored frames, so no method (and no adaptation code
    plugged in here) can see HR of the adaptation half.
  * Frames are processed one at a time (a 300-frame 1080p segment would need ~7.5 GB if stacked).
"""
from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path

import torch
import yaml

from ..data.sources import FrameSource
from ..models.nss import NSSModel, NSSState
from .baselines import bicubic_upsample
from .metrics import METRIC_SPACE, lpips, psnr, psnr_linear, ssim
from .temporal import TEMPORAL, TEMPORAL_METRICS, TemporalTracker

METRICS = {"psnr": psnr, "ssim": ssim, "lpips": lpips}
# Optional (B13): metrics=(..., "temporal") adds the temporal stability metrics TEMPORAL_METRICS
# (tdiff, twarp, twarp_ref; src/eval/temporal.py) on consecutive scored frames.
METRIC_CHOICES = tuple(METRICS) + (TEMPORAL,)
# Extra field, always computed (cheap): linear-RGB PSNR averaged over scenes, the way the paper's
# table was most likely computed (B3 / B8). For paper comparison only; the main table and Gap
# Closed use METRICS (sRGB).
PAPER_METRIC = "psnr_linear"
FRAME_SETS = ("full", "second_half")
INPUT_KEYS = ("color", "depth", "mv", "jitter")


def default_device() -> str:
    """cuda if available, else cpu (MPS lacks grid_sample border padding, used by the warp)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- methods
class Method(ABC):
    """Maps a segment's frames, in order, to HR outputs.

    recurrent: True if outputs depend on earlier frames. Non-recurrent methods are only run on
    scored frames (faster); recurrent ones on every frame from the segment start.
    """
    name: str = "method"
    recurrent: bool = False

    def reset(self, scene: str) -> None:
        """Called at the start of every segment (scene given for per-scene models)."""

    @abstractmethod
    def step(self, frame: dict) -> torch.Tensor:
        """frame: color (1,3,h,w), depth (1,1,h,w), mv (1,2,h,w), jitter (1,2) on the method's
        device. Returns the HR output (1,3,H,W)."""

    def aux(self) -> dict:
        """Extra per-frame outputs of the last step (e.g. NSS alpha / valid); {} if none."""
        return {}


class BicubicMethod(Method):
    name = "bicubic"

    def __init__(self, scale: int = 2):
        self.scale = scale

    def step(self, frame):
        return bicubic_upsample(frame["color"], self.scale)


class NSSMethod(Method):
    """The NSS model run recurrently over a segment (pretrained, adapted or oracle weights).

    checkpoint: path to a .pt saved by BaseTrainer; may contain '{scene}' for per-scene
    (adapted / oracle) checkpoints, resolved in reset(). The model architecture comes from
    config.yaml next to the checkpoint (written by scripts/train.py), else from `cfg`.
    """
    recurrent = True

    def __init__(self, checkpoint: str | Path, cfg: dict | None = None, device: str | None = None,
                 name: str | None = None):
        self.checkpoint = str(checkpoint)
        self.cfg = cfg
        self.device = device or default_device()
        self.name = name or "nss"
        self.model: NSSModel | None = None
        self._loaded: str | None = None
        self.state: NSSState | None = None
        self._aux: dict = {}
        if "{scene}" not in self.checkpoint:
            self._load(self.checkpoint)

    def _load(self, path: str):
        if path == self._loaded:
            return
        p = Path(path)
        run_cfg = p.parent / "config.yaml"
        cfg = yaml.safe_load(run_cfg.read_text(encoding="utf-8")) if run_cfg.exists() else self.cfg
        if cfg is None:
            raise FileNotFoundError(f"no config.yaml next to {p}; pass cfg")
        model = NSSModel.from_config(cfg)
        ckpt = torch.load(p, map_location="cpu")
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        self.model = model.to(self.device).eval()
        self._loaded = path

    def reset(self, scene):
        self._load(self.checkpoint.format(scene=scene))
        self.state = None

    @torch.no_grad()
    def step(self, frame):
        out, self.state, self._aux = self.model.step(frame, self.state)
        return out

    def aux(self):
        return self._aux


def make_method(name: str, cfg: dict, checkpoint: str | None = None, device: str | None = None) -> Method:
    """Build a method by name: 'bicubic' or 'nss' (needs checkpoint)."""
    if name == "bicubic":
        return BicubicMethod(cfg["dataset"]["scale"])
    if name == "nss":
        if not checkpoint:
            raise ValueError("--method nss needs --checkpoint")
        return NSSMethod(checkpoint, cfg, device)
    raise ValueError(f"unknown method {name}; choose bicubic or nss")


# ----------------------------------------------------------------------------- frame selection
def scored_range(start: int, end: int, frames: str, adapt_fraction: float) -> tuple[int, int]:
    """[first, end) of the scored frames of segment [start, end).

    'full' -> [start, end); 'second_half' -> [start + round(fraction * n), end).
    """
    if frames == "full":
        return start, end
    if frames == "second_half":
        return start + int(round(adapt_fraction * (end - start))), end
    raise ValueError(f"frames must be one of {FRAME_SETS}, got {frames}")


def run_segment(method: Method, source: FrameSource, scene: str, start: int, end: int,
                score_from: int, device: str = "cpu", with_frame: bool = False):
    """Stream one segment through a method.

    Yields (idx, out (1,3,H,W), hr (1,3,H,W) or None) for every frame the method is run on:
    all frames from `start` for recurrent methods, frames >= score_from otherwise. `hr` is
    loaded only for idx >= score_from. with_frame: also yield the input frame dict (4-tuple).
    """
    method.reset(scene)
    for idx in range(start if method.recurrent else score_from, end):
        scored = idx >= score_from
        f = source.load_frame(scene, idx, with_hr=scored)
        frame = {k: f[k].unsqueeze(0).to(device) for k in INPUT_KEYS}
        out = method.step(frame)
        hr = f["hr"].unsqueeze(0).to(device) if scored else None
        yield (idx, out, hr, frame) if with_frame else (idx, out, hr)


# ----------------------------------------------------------------------------- evaluation
def _mean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def check_range(row: dict, device: str = "cpu"):
    """Raise if a score is impossible (SSIM outside [-1, 1], negative LPIPS). Seen on MPS in long
    runs (a few frames with SSIM up to 1.7, not reproducible frame by frame): score on CPU."""
    bad = {m: row[m] for m in ("ssim", "lpips") if m in row and not math.isnan(row[m])
           and (row[m] < (-1 if m == "ssim" else 0) - 1e-6 or row[m] > (1 if m == "ssim" else math.inf) + 1e-6)}
    if bad:
        raise RuntimeError(f"impossible scores {bad} at {row['scene']} frame {row['frame']} on {device}; "
                           "rerun with --device cpu")


def evaluate(method: Method, source: FrameSource, scenes: list[str], frames: str = "second_half",
             adapt_fraction: float = 0.5, metrics=("psnr", "ssim", "lpips"), device: str | None = None,
             verbose: bool = True) -> dict:
    """Score a method on every segment of the given scenes.

    Args:
        method: any Method. source: FrameSource. scenes: scene names (e.g. cfg['splits']['test']).
        frames: 'second_half' | 'full'. adapt_fraction: cfg['splits']['test_adapt_fraction'].
        metrics: subset of METRIC_CHOICES; 'temporal' adds TEMPORAL_METRICS (B13).
        device: where frames go (default cuda / cpu).
    Returns:
        dict(method, frames, metric_space, metrics,
             scenes = {scene: {metric: mean over its scored frames, n_frames}},
             mean = {metric: mean over scenes},          # each scene weighs the same
             mean_frames = {metric: mean over all scored frames},
             paper = {psnr_linear: mean over scenes, scenes: {scene: psnr_linear}, note},
             per_frame = [{scene, segment, frame, local, metric..., psnr_linear}, ...])
        `paper` is linear-RGB PSNR, mean over scenes: only for comparing with the paper's table.
    """
    device = device or default_device()
    unknown = set(metrics) - set(METRIC_CHOICES)
    if unknown:
        raise ValueError(f"unknown metrics {unknown}")
    spatial = [m for m in metrics if m in METRICS]
    tracker = TemporalTracker(scale=0) if TEMPORAL in metrics else None
    metrics = spatial + (list(TEMPORAL_METRICS) if tracker else [])
    per_frame = []
    t0 = time.time()
    for scene in scenes:
        for seg, (s, e) in enumerate(source.segments(scene)):
            first, _ = scored_range(s, e, frames, adapt_fraction)
            if tracker:
                tracker.reset()
            for idx, out, hr, frame in run_segment(method, source, scene, s, e, first, device, with_frame=True):
                if hr is None:
                    continue
                row = {"scene": scene, "segment": seg, "frame": idx, "local": idx - s}
                row.update({m: float(METRICS[m](out, hr)) for m in spatial})
                check_range(row, device)
                row[PAPER_METRIC] = float(psnr_linear(out, hr))
                if tracker:
                    tracker.scale = out.shape[-1] // frame["color"].shape[-1]
                    row.update(tracker.update(idx, out, hr, frame))
                per_frame.append(row)
            if verbose:
                rows = [r for r in per_frame if r["scene"] == scene and r["segment"] == seg]
                print(f"  {scene} seg {seg} [{s},{e}) scored {first}..{e - 1}: "
                      + " ".join(f"{m} {_mean([r[m] for r in rows]):.4f}" for m in metrics)
                      + f"  ({time.time() - t0:.0f}s)", flush=True)
    by_scene = {}
    for scene in scenes:
        rows = [r for r in per_frame if r["scene"] == scene]
        by_scene[scene] = {"n_frames": len(rows), **{m: _mean([r[m] for r in rows]) for m in metrics}}
    return {
        "method": method.name,
        "frames": frames,
        "metric_space": METRIC_SPACE,
        "metrics": list(metrics),
        "scenes": by_scene,
        "mean": {m: _mean([v[m] for v in by_scene.values()]) for m in metrics},
        "mean_frames": {m: _mean([r[m] for r in per_frame]) for m in metrics},
        "paper": paper_comparison(per_frame, scenes),
        "per_frame": per_frame,
    }


def paper_comparison(per_frame: list[dict], scenes: list[str]) -> dict:
    """Linear-RGB PSNR averaged over scenes (each scene weighs the same), for the paper only.

    Args:
        per_frame: rows from `evaluate`, each with a PAPER_METRIC value. scenes: scene names.
    Returns:
        dict(psnr_linear = mean over scenes, scenes = {scene: mean over its frames}, note).
    """
    by_scene = {s: _mean([r[PAPER_METRIC] for r in per_frame if r["scene"] == s]) for s in scenes}
    return {PAPER_METRIC: _mean(list(by_scene.values())), "scenes": by_scene,
            "note": "linear-RGB PSNR, mean over scenes; paper comparison only (main table: sRGB)"}


def format_table(result: dict) -> str:
    """Per-scene + mean table of a result from `evaluate`."""
    ms = result["metrics"]
    f = lambda x: f"{x:>10.4f}" if math.isnan(x) or abs(x) >= 0.01 else f"{x:>10.2e}"  # noqa: E731
    lines = [f"{'scene':<26}{'frames':>7}" + "".join(f"{m:>10}" for m in ms)]
    for scene, v in result["scenes"].items():
        lines.append(f"{scene:<26}{v['n_frames']:>7}" + "".join(f(v[m]) for m in ms))
    n = sum(v["n_frames"] for v in result["scenes"].values())
    lines.append(f"{'mean (over scenes)':<26}{n:>7}" + "".join(f(result['mean'][m]) for m in ms))
    lines.append(f"{'mean (over frames)':<26}{n:>7}" + "".join(f(result['mean_frames'][m]) for m in ms))
    if "paper" in result:
        lines.append(f"paper comparison only: linear-RGB PSNR, mean over scenes = "
                     f"{result['paper'][PAPER_METRIC]:.4f}")
    return "\n".join(lines)


def save_result(result: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
