"""Memory / speed benchmark of one Stage 1 training step (forward + backward + Adam).

    python scripts/benchmark.py [--crop 128] [--sizes S M L] [--batches 4 8] [--clips 6 8] [--no-amp]

Uses random tensors of the training shape, so no data is needed. Run it on each GPU
(RTX 2060 / RTX 5070) and paste the table into the report / README.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.nss import NSSModel  # noqa: E402
from src.train.losses import l1_sequence_loss  # noqa: E402

SIZES = {"S": (16, 1), "M": (32, 3), "L": (64, 5)}       # Mercier f, m


def bench(size: str, batch: int, clip: int, crop: int, amp: bool, iters: int = 10) -> tuple[float, float]:
    f, m = SIZES[size]
    model = NSSModel(base_channels=f, num_blocks=m).cuda()
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    h = crop // 2
    data = {"color": torch.rand(batch, clip, 3, h, h), "depth": torch.rand(batch, clip, 1, h, h) + 1,
            "mv": torch.randn(batch, clip, 2, h, h), "jitter": torch.rand(batch, clip, 2) - 0.5}
    data = {k: v.cuda() for k, v in data.items()}
    hr = torch.rand(batch, clip, 3, crop, crop, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for i in range(iters + 3):
        if i == 3:                                            # warm-up excluded
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out, _ = model(data)
        loss = l1_sequence_loss(out, hr)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters, torch.cuda.max_memory_allocated() / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--sizes", nargs="+", default=["S", "M", "L"])
    ap.add_argument("--batches", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--clips", nargs="+", type=int, default=[6, 8])
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()
    amp = not args.no_amp
    print(f"GPU: {torch.cuda.get_device_name(0)}  crop {args.crop} HR  AMP {amp}")
    print(f"{'size':<5}{'batch':>6}{'clip':>6}{'s/step':>9}{'peak GB':>9}")
    for s in args.sizes:
        for b in args.batches:
            for c in args.clips:
                try:
                    sec, mem = bench(s, b, c, args.crop, amp)
                    print(f"{s:<5}{b:>6}{c:>6}{sec:>9.3f}{mem:>9.2f}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    print(f"{s:<5}{b:>6}{c:>6}{'OOM':>9}", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
