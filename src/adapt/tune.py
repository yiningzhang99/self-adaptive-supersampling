"""Stage 2 hyperparameter sweep on the dev scene(s) only.  [Ours]

    for every combination of the grid (keys of cfg['adapt']):
        build_adapt + run  on each adapt_dev scene      -> <out>/<tag>/<scene>/last.pt
        [--oracle: the same with OracleTrainer]          -> <out>/<tag>_oracle/<scene>/last.pt
        evaluate (second halves, same runner as the final scores)
    pretrained model evaluated once -> deltas and Gap Closed per setting -> <out>/summary.csv

Only cfg['splits']['adapt_dev'] is ever used (hard rule 2: no test references for tuning).
"""
from __future__ import annotations

import copy
import csv
import itertools
import re
from pathlib import Path

from ..data.sources import make_source
from ..eval.runner import NSSMethod, evaluate, save_result
from .adapt import build_adapt


def grid_combinations(grid: dict[str, list]) -> list[dict]:
    """Cartesian product of a grid {key: [values]} -> [{key: value}, ...] (grid order kept)."""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def setting_tag(setting: dict) -> str:
    """Folder-safe name of one setting, e.g. 'lr=1e-05_steps=200_freeze_prefix=recon.head';
    dicts become 'probe=segments_every-4', file paths their stem."""
    def fmt(v):
        if isinstance(v, dict):
            return "+".join(f"{k}-{fmt(x)}" for k, x in v.items()) or "none"
        if isinstance(v, (list, tuple)):
            return "+".join(str(x) for x in v) or "none"
        if isinstance(v, str) and ("/" in v or "\\" in v):
            return Path(v).stem                                   # file settings, e.g. target_blur
        return f"{v:g}" if isinstance(v, float) else str(v)
    tag = "_".join(f"{k}={fmt(v)}" for k, v in setting.items()) or "default"
    return re.sub(r"[^A-Za-z0-9._=+-]", "-", tag)               # folder-safe on every OS


def gap_closed(adapted: float, pretrained: float, oracle: float) -> float | None:
    """(adapted - pretrained) / (oracle - pretrained); None if the oracle gain is < 0.1 dB."""
    gain = oracle - pretrained
    return (adapted - pretrained) / gain if gain >= 0.1 else None


def tune(cfg: dict, checkpoint: str | Path, grid: dict[str, list], out_dir: str | Path,
         oracle: bool = False, metrics=("psnr", "ssim", "lpips"), device: str | None = None) -> list[dict]:
    """Run the sweep; return one summary row per setting (also written to <out_dir>/summary.csv).

    Args:
        cfg: full config (the grid overrides keys of cfg['adapt']).
        checkpoint: pretrained Stage 1 checkpoint (with its config.yaml next to it).
        grid: {adapt key: [values]}; unknown keys are refused.
        out_dir: sweep folder (git-ignored, under runs/).
        oracle: also run the oracle for every setting (same settings, HR) -> Gap Closed.
        metrics: metrics for the runner ('psnr' is required).
    Row: the setting, mean-over-scenes metrics of the adapted model, d_<metric> vs pretrained,
         psnr_linear / d_psnr_linear (the loss's space; reported next to the sRGB main metric),
         and with oracle: oracle_psnr, oracle_psnr_linear, gap_closed.
    """
    unknown = set(grid) - set(cfg["adapt"])
    if unknown:
        raise KeyError(f"not keys of cfg['adapt']: {sorted(unknown)}")
    out_dir = Path(out_dir)
    scenes = list(cfg["splits"]["adapt_dev"])
    fraction = float(cfg["splits"]["test_adapt_fraction"])
    source = make_source(cfg)

    def score(ckpt: str, name: str) -> dict:
        res = evaluate(NSSMethod(ckpt, cfg, device), source, scenes, "second_half", fraction,
                       metrics, device, verbose=False)
        save_result(res, out_dir / "eval" / f"{name}.json")
        return {**res["mean"], "psnr_linear": res["paper"]["psnr_linear"]}

    pre = score(str(checkpoint), "pretrained")
    print("pretrained (dev, second half): " + " ".join(f"{m} {pre[m]:.4f}" for m in metrics), flush=True)
    rows = []
    for setting in grid_combinations(grid):
        tag = setting_tag(setting)
        c = copy.deepcopy(cfg)
        c["adapt"].update(setting)
        runs = [(tag, False)] + ([(tag + "_oracle", True)] if oracle else [])
        means = {}
        for name, is_oracle in runs:
            for scene in scenes:
                build_adapt(c, scene, checkpoint, out_dir / name / scene, is_oracle, device).run(int(c["adapt"]["steps"]))
            means[is_oracle] = score(str(out_dir / name / "{scene}" / "last.pt"), name)
        row = {**{k: setting_tag({k: v}).split("=", 1)[1] for k, v in setting.items()},
               **{m: means[False][m] for m in metrics},
               **{f"d_{m}": means[False][m] - pre[m] for m in metrics},
               "psnr_linear": means[False]["psnr_linear"],          # loss space; main table stays sRGB
               "d_psnr_linear": means[False]["psnr_linear"] - pre["psnr_linear"]}
        if oracle:
            row["oracle_psnr"] = means[True]["psnr"]
            row["oracle_psnr_linear"] = means[True]["psnr_linear"]
            row["gap_closed"] = gap_closed(means[False]["psnr"], pre["psnr"], means[True]["psnr"])
        rows.append(row)
        print(f"{tag}: " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                     for k, v in row.items() if k not in setting), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows
