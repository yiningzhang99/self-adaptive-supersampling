"""Temporal neural supersampling model: the ONE pipeline used by both stages.

Stage 1 (supervised, src/train/) and Stage 2 (self-adaptation, src/adapt/) run this same
model with the same weights; only the loss differs. Simplified from Mercier et al.
(ICCV 2023); provenance of each step is tagged [Mercier], [Ours] or [Simplified].

Pipeline for one frame t (NSSModel.step). h, w = LR size; H, W = HR size (2x).

    frame t (from the dataset)                     state from frame t-1
    color (B,3,h,w)  depth (B,1,h,w)               hist_rgb  (B,3,H,W)   = output H_{t-1}
    mv    (B,2,h,w)  jitter (B,2)                  hist_feat (B,F,H,W)   recurrent features
          |                                        prev_depth (B,1,h,w)
          |                                              |
    (1) upsample_motion      mv -> mv_hr (B,2,H,W)       |               [Mercier*]
          |                                              |
    (2) warp_history         hist_rgb, hist_feat ---- warp with mv_hr --> warped_rgb, warped_feat
          |                                              |               [Mercier]
    (3) compute_validity     depth vs warped prev_depth -> valid (B,1,H,W)
          |                  switch: model.use_depth_mask                [Ours]
    (4) place_current        color + jitter -> placed (B,3,H,W), placed_mask (B,1,H,W)
          |                  switch: model.jitter_mode                   [Ours]
    (5) build_input          HR tensors --space-to-depth--> LR, concat with color, depth,
          |                  (jitter channels: switch model.jitter_channels) -> x (B,Cin,h,w)
    (6) reconstruct          ReconNet at LR -> depth-to-space -> alpha (B,1,H,W),
          |                  candidate (B,3,H,W), feat (B,F,H,W)         [Mercier, simplified]
    (7) blend                out = alpha * candidate + (1 - alpha) * warped_rgb   [Mercier]
          |
    output H_t (B,3,H,W)  ---- becomes hist_rgb of frame t+1; feat -> hist_feat; depth -> prev_depth

    * Mercier also compensates jitter in MVs and dilates MVs by depth. Canonical MVs already
      exclude jitter (src/data/conventions.py); dilation is omitted (no PSNR gain in their ablation).

NSSModel.forward(clip) runs step() over the T frames of a clip (frame 0 starts from
init_state, i.e. no valid history) and returns the stacked outputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import backward_warp, history_validity, place_samples, upsample_mv


# ----------------------------------------------------------------------------- state
@dataclass
class NSSState:
    """Recurrent state carried from frame t-1 to frame t.

    hist_rgb   (B, 3, H, W): previous output H_{t-1}
    hist_feat  (B, F, H, W): previous recurrent features
    prev_depth (B, 1, h, w): previous LR depth (for the depth test)
    has_history: False for the first frame of a sequence (history is a placeholder)
    """
    hist_rgb: torch.Tensor
    hist_feat: torch.Tensor
    prev_depth: torch.Tensor
    has_history: bool = True

    def detach(self) -> "NSSState":
        """Cut the gradient path through time (truncated backprop)."""
        return NSSState(self.hist_rgb.detach(), self.hist_feat.detach(),
                        self.prev_depth.detach(), self.has_history)


# ----------------------------------------------------------------------------- CNN
class ReconNet(nn.Module):
    """[Mercier, simplified] Plain 3x3 Conv-ReLU network running at LR resolution.

    head: Cin -> f ; body: m x (f -> f) ; tail: f -> scale^2 * (1 + 3 + F)
    Mercier's head/tail have jitter-conditioned weights (MLP); ours are plain convs
    because jitter enters through explicit placement (step 4).
    Module names (head/body/tail) are used for partial freezing in Stage 2.
    """

    def __init__(self, in_ch: int, out_ch: int, channels: int, num_blocks: int):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(in_ch, channels, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[m for _ in range(num_blocks)
                                    for m in (nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True))])
        self.tail = nn.Conv2d(channels, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(self.body(self.head(x)))


# ----------------------------------------------------------------------------- model
class NSSModel(nn.Module):
    HR_IN = 3 + 1 + 3 + 1     # warped_rgb, valid, placed, placed_mask (+ F recurrent channels)
    LR_IN = 3 + 1             # color, depth (+ 2 jitter channels if enabled)

    def __init__(self, scale: int = 2, base_channels: int = 32, num_blocks: int = 3,
                 recurrent_channels: int = 1, jitter_mode: str = "placement",
                 jitter_channels: bool = True, use_depth_mask: bool = True,
                 depth_rel_threshold: float = 0.05):
        super().__init__()
        if jitter_mode not in ("placement", "none"):
            raise ValueError(f"jitter_mode must be 'placement' or 'none', got {jitter_mode}")
        self.scale = scale
        self.feat_ch = recurrent_channels
        self.jitter_mode = jitter_mode
        self.jitter_channels = jitter_channels
        self.use_depth_mask = use_depth_mask
        self.depth_rel_threshold = depth_rel_threshold

        s2 = scale * scale
        in_ch = s2 * (self.HR_IN + self.feat_ch) + self.LR_IN + (2 if jitter_channels else 0)
        out_ch = s2 * (1 + 3 + self.feat_ch)
        self.recon = ReconNet(in_ch, out_ch, base_channels, num_blocks)

    @classmethod
    def from_config(cls, cfg: dict) -> "NSSModel":
        """Build from the full config dict (uses cfg['model'] and cfg['dataset']['scale'])."""
        return cls(scale=cfg["dataset"]["scale"], **cfg["model"])

    # ------------------------------------------------------------------ pipeline steps
    def init_state(self, frame: dict) -> NSSState:
        """Placeholder history for the first frame of a sequence.

        Input:  frame dict with color (B,3,h,w), depth (B,1,h,w).
        Output: NSSState with hist_rgb = bilinear upsample of color, zero features,
                prev_depth = current depth, has_history = False (step 3 marks all invalid).
        """
        color = frame["color"]
        b, _, h, w = color.shape
        hist_rgb = F.interpolate(color, scale_factor=self.scale, mode="bilinear", align_corners=False)
        hist_feat = color.new_zeros(b, self.feat_ch, h * self.scale, w * self.scale)
        return NSSState(hist_rgb, hist_feat, frame["depth"], has_history=False)

    def upsample_motion(self, mv: torch.Tensor) -> torch.Tensor:
        """(1) [Mercier*] LR motion vectors -> HR grid.

        Input:  mv (B,2,h,w) canonical MVs, LR pixels (current -> previous).
        Output: mv_hr (B,2,H,W) in HR pixels (nearest upsampling).
        """
        return upsample_mv(mv, self.scale)

    def warp_history(self, state: NSSState, mv_hr: torch.Tensor):
        """(2) [Mercier] Re-align the previous output and features to frame t (bilinear).

        Input:  state.hist_rgb (B,3,H,W), state.hist_feat (B,F,H,W); mv_hr (B,2,H,W).
        Output: warped_rgb (B,3,H,W), warped_feat (B,F,H,W),
                inside (B,1,H,W) 1 where the source position is inside the previous frame.
        """
        hist = torch.cat([state.hist_rgb, state.hist_feat], dim=1)
        warped, inside = backward_warp(hist, mv_hr, mode="bilinear")
        return warped[:, :3], warped[:, 3:], inside

    def compute_validity(self, frame: dict, state: NSSState, mv_hr: torch.Tensor,
                         inside: torch.Tensor) -> torch.Tensor:
        """(3) [Ours] Which warped history pixels can be trusted.

        Input:  frame['depth'] (B,1,h,w), state.prev_depth (B,1,h,w), mv_hr (B,2,H,W),
                inside (B,1,H,W) from step 2.
        Output: valid (B,1,H,W): 1 = trust history, 0 = disoccluded / out of frame / no history.
        Switch: use_depth_mask=False -> valid = inside (no depth test; closer to Mercier).
        """
        if not state.has_history:
            return torch.zeros_like(inside)
        if not self.use_depth_mask:
            return inside
        return history_validity(frame["depth"], state.prev_depth, mv_hr, self.scale,
                                self.depth_rel_threshold)

    def place_current(self, frame: dict):
        """(4) [Ours] Jitter-aware placement of the current LR samples on the HR grid.

        Input:  frame['color'] (B,3,h,w), frame['jitter'] (B,2).
        Output: placed (B,3,H,W) samples at the HR pixel they lie in (0 elsewhere),
                placed_mask (B,1,H,W).
        Switch: jitter_mode='none' -> both zero (ablation: no explicit sample positions).
        """
        placed, mask = place_samples(frame["color"], frame["jitter"], self.scale)
        if self.jitter_mode == "none":
            return torch.zeros_like(placed), torch.zeros_like(mask)
        return placed, mask

    def build_input(self, frame: dict, warped_rgb, warped_feat, valid, placed, placed_mask) -> torch.Tensor:
        """(5) Assemble the LR-resolution network input.

        HR tensors are folded to LR with space-to-depth (pixel_unshuffle), as in Mercier.
        Input:  warped_rgb (B,3,H,W), warped_feat (B,F,H,W), valid (B,1,H,W),
                placed (B,3,H,W), placed_mask (B,1,H,W); frame color (B,3,h,w),
                depth (B,1,h,w), jitter (B,2).
        Output: x (B, Cin, h, w), Cin = 4*(8+F) + 4 (+2 jitter channels).
        Depth is divided by its per-image mean so its scale does not depend on the scene.
        """
        hr = torch.cat([warped_rgb, warped_feat, valid, placed, placed_mask], dim=1)
        depth = frame["depth"]
        depth = depth / depth.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        parts = [F.pixel_unshuffle(hr, self.scale), frame["color"], depth]
        if self.jitter_channels:
            b, _, h, w = depth.shape
            parts.append(frame["jitter"].view(b, 2, 1, 1).expand(b, 2, h, w).to(depth.dtype))
        return torch.cat(parts, dim=1)

    def reconstruct(self, x: torch.Tensor, color: torch.Tensor):
        """(6) [Mercier, simplified] CNN at LR, then depth-to-space to HR.

        Input:  x (B,Cin,h,w); color (B,3,h,w) for the candidate's base.
        Output: alpha (B,1,H,W) in (0,1) (sigmoid), candidate (B,3,H,W), feat (B,F,H,W).
        [Simplified] The candidate is predicted as a residual over bilinear-upsampled color
        (faster convergence); Mercier predicts the candidate directly.
        """
        y = F.pixel_shuffle(self.recon(x), self.scale)
        alpha = torch.sigmoid(y[:, :1])
        base = F.interpolate(color, scale_factor=self.scale, mode="bilinear", align_corners=False)
        candidate = base + y[:, 1:4]
        feat = y[:, 4:]
        return alpha, candidate, feat

    @staticmethod
    def blend(alpha: torch.Tensor, candidate: torch.Tensor, warped_rgb: torch.Tensor) -> torch.Tensor:
        """(7) [Mercier] out = alpha * candidate + (1 - alpha) * warped history.

        alpha ~ 1: discard history (e.g. disocclusion); alpha ~ 0: keep accumulated history.
        """
        return alpha * candidate + (1.0 - alpha) * warped_rgb

    # ------------------------------------------------------------------ drivers
    def step(self, frame: dict, state: NSSState | None = None):
        """Run steps (1)-(7) for one frame.

        Input:  frame dict: color (B,3,h,w), depth (B,1,h,w), mv (B,2,h,w), jitter (B,2);
                state from the previous frame, or None for the first frame.
        Output: out (B,3,H,W) = H_t; new NSSState; aux dict (alpha, valid, placed_mask)
                for visualization and Stage 2.
        """
        if state is None:
            state = self.init_state(frame)
        mv_hr = self.upsample_motion(frame["mv"])                                   # (1)
        warped_rgb, warped_feat, inside = self.warp_history(state, mv_hr)           # (2)
        valid = self.compute_validity(frame, state, mv_hr, inside)                  # (3)
        placed, placed_mask = self.place_current(frame)                             # (4)
        x = self.build_input(frame, warped_rgb, warped_feat, valid, placed, placed_mask)  # (5)
        alpha, candidate, feat = self.reconstruct(x, frame["color"])                # (6)
        out = self.blend(alpha, candidate, warped_rgb)                              # (7)
        new_state = NSSState(out, feat, frame["depth"], has_history=True)
        return out, new_state, {"alpha": alpha, "valid": valid, "placed_mask": placed_mask}

    def forward(self, clip: dict, state: NSSState | None = None, return_aux: bool = False):
        """Run the pipeline over a clip.

        Input:  clip dict: color (B,T,3,h,w), depth (B,T,1,h,w), mv (B,T,2,h,w), jitter (B,T,2);
                optional initial state (None = start of a sequence).
        Output: outputs (B,T,3,H,W); final NSSState; (list of per-frame aux dicts if return_aux).
        """
        T = clip["color"].shape[1]
        outs, auxs = [], []
        for t in range(T):
            frame = {k: clip[k][:, t] for k in ("color", "depth", "mv", "jitter")}
            out, state, aux = self.step(frame, state)
            outs.append(out)
            if return_aux:
                auxs.append(aux)
        outputs = torch.stack(outs, dim=1)
        return (outputs, state, auxs) if return_aux else (outputs, state)
