"""Analytic mock renderer with exact ground truth.

Each scene is a continuous 2D world:
  * a textured background plane at constant depth, seen by a panning camera,
  * a textured foreground disc (closer) moving with its own velocity -> disocclusions.

Units: one world unit = one HR pixel. Screen HR coords: x_screen = x_world - cam(t).
LR frames are POINT-SAMPLED at the jittered sample positions (like a rasterizer); the HR
reference is a box filter over each HR pixel (n x n regular supersampling), i.e. the
"average colour over the pixel area" that our method assumes.

Everything is written in the canonical format of src/data/conventions.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .conventions import MOCK, halton_jitter

TWO_PI = 2.0 * np.pi


@dataclass
class MockSceneParams:
    name: str
    seed: int
    lr_h: int = 96
    lr_w: int = 128
    scale: int = 2
    num_frames: int = 64
    stationary: tuple = (0, 16)          # [start, end): camera AND object frozen
    cam_vel: tuple = (1.3, -0.7)         # HR px / frame after the stationary segment
    obj_vel: tuple = (-0.9, 0.6)
    obj_radius: float = 34.0
    bg_depth: float = 10.0
    obj_depth: float = 3.0
    # texture parameters are drawn from the seed
    tex: dict = field(default_factory=dict)


def _rng_tex(rng: np.random.Generator, n: int = 3) -> dict:
    # Frequencies in cycles / HR pixel. LR Nyquist = 0.25, HR Nyquist = 0.5:
    # mix of content below and above LR Nyquist, so temporal accumulation matters.
    # Mostly low/mid frequencies plus one weaker high-frequency component.
    freqs = rng.uniform(0.01, 0.12, size=(n, 2)) * rng.choice([-1, 1], size=(n, 2))
    freqs[-1] = rng.uniform(0.2, 0.35, size=2) * rng.choice([-1, 1], size=2)
    phases = rng.uniform(0, TWO_PI, size=(n, 3))
    amps = rng.uniform(0.1, 0.2, size=(n, 3))
    amps[-1] *= 0.3
    return dict(
        freqs=freqs, phases=phases, amps=amps,
        base=rng.uniform(0.3, 0.6, size=3),
        checker=rng.uniform(10.0, 24.0),               # checker period (HR px)
        checker_amp=rng.uniform(0.08, 0.16),
        checker_angle=rng.uniform(0, np.pi),
        line_period=rng.uniform(18.0, 30.0),           # thin lines, width < 1 HR px
        line_width=rng.uniform(0.4, 0.8),
        line_color=rng.uniform(0, 1, size=3),
    )


def _texture(u: torch.Tensor, v: torch.Tensor, tex: dict) -> torch.Tensor:
    """Continuous texture at world/local coords (u, v). Returns (..., 3) in [0, 1]."""
    T = lambda x: torch.as_tensor(x, dtype=u.dtype, device=u.device)  # noqa: E731
    out = T(tex["base"]).expand(*u.shape, 3).clone()
    for f, ph, a in zip(tex["freqs"], tex["phases"], tex["amps"]):
        arg = TWO_PI * (float(f[0]) * u + float(f[1]) * v)
        out += T(a) * torch.sin(arg[..., None] + T(ph))
    ca, sa = float(np.cos(tex["checker_angle"])), float(np.sin(tex["checker_angle"]))
    cu, cv = ca * u - sa * v, sa * u + ca * v
    chk = torch.remainder(torch.floor(cu / tex["checker"]) + torch.floor(cv / tex["checker"]), 2)
    out += tex["checker_amp"] * (chk[..., None] - 0.5)
    line = torch.remainder(u + 0.37 * v, tex["line_period"]) < tex["line_width"]
    out = torch.where(line[..., None], 0.5 * out + 0.5 * T(tex["line_color"]), out)
    return out.clamp(0.0, 1.0)


class MockScene:
    def __init__(self, p: MockSceneParams):
        self.p = p
        rng = np.random.default_rng(p.seed)
        self.bg_tex = _rng_tex(rng)
        self.obj_tex = _rng_tex(rng)
        hr_h, hr_w = p.lr_h * p.scale, p.lr_w * p.scale
        self.obj_c0 = np.array([rng.uniform(0.3, 0.7) * hr_w, rng.uniform(0.3, 0.7) * hr_h])
        self.cam0 = rng.uniform(0, 1000, size=2)

    # -- motion ---------------------------------------------------------------
    def _moving_time(self, t: float) -> float:
        """Number of 'moving' frames elapsed up to frame t.

        Frames in [s0, s1) share one pose; frame s1 is one step after it. Frames before 0
        are clamped to frame 0 (so frame 0 has zero motion vectors).
        """
        s0, s1 = self.p.stationary
        t = max(t, 0)
        if t < s0:
            return float(t)
        if t < s1:
            return float(s0)
        return float(t - (s1 - s0) + 1)

    def cam(self, t):
        return self.cam0 + np.array(self.p.cam_vel) * self._moving_time(t)

    def obj_center_world(self, t):
        return self.obj_c0 + self.cam0 + np.array(self.p.obj_vel) * self._moving_time(t)

    # -- rendering ------------------------------------------------------------
    def render_points(self, xs: torch.Tensor, ys: torch.Tensor, t: int):
        """Shade screen-space HR points (float64 tensors).

        Returns color (...,3), depth (...), mv_hr (...,2); mv_hr is canonical (cur -> prev)
        in HR pixels.
        """
        cam_t, cam_p = self.cam(t), self.cam(t - 1)
        oc_t, oc_p = self.obj_center_world(t), self.obj_center_world(t - 1)
        wx, wy = xs + cam_t[0], ys + cam_t[1]
        lu, lv = wx - oc_t[0], wy - oc_t[1]                        # object-local coords
        in_obj = (lu ** 2 + lv ** 2) < self.p.obj_radius ** 2

        color = torch.where(in_obj[..., None], _texture(lu, lv, self.obj_tex), _texture(wx, wy, self.bg_tex))
        depth = torch.where(in_obj, self.p.obj_depth, self.p.bg_depth).to(xs.dtype)
        mv_bg = torch.as_tensor(cam_t - cam_p, dtype=xs.dtype, device=xs.device)
        mv_obj = torch.as_tensor((oc_p - cam_p) - (oc_t - cam_t), dtype=xs.dtype, device=xs.device)
        mv = torch.where(in_obj[..., None], mv_obj, mv_bg)
        return color, depth, mv

    @torch.no_grad()
    def render_frame(self, t: int, hr_supersample: int = 8, device: str | None = None):
        """Render frame t. Returns numpy float32 arrays in canonical format."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kw = dict(dtype=torch.float64, device=device)
        p = self.p
        s = p.scale
        jit = halton_jitter(t, MOCK)                               # canonical (jx, jy)
        # LR point samples at jittered positions
        ii, jj = torch.meshgrid(torch.arange(p.lr_h, **kw), torch.arange(p.lr_w, **kw), indexing="ij")
        c, d, mv = self.render_points((jj + 0.5 + float(jit[0])) * s, (ii + 0.5 + float(jit[1])) * s, t)
        # HR reference: box filter over each HR pixel (n x n regular subsamples)
        n = hr_supersample
        H, W = p.lr_h * s, p.lr_w * s
        Y, X = torch.meshgrid(torch.arange(H, **kw), torch.arange(W, **kw), indexing="ij")
        acc = torch.zeros(H, W, 3, **kw)
        for oy in (np.arange(n) + 0.5) / n:
            for ox in (np.arange(n) + 0.5) / n:
                acc += self.render_points(X + ox, Y + oy, t)[0]
        f32 = lambda x: x.float().cpu().numpy()  # noqa: E731
        return dict(
            color=f32(c.permute(2, 0, 1)),
            depth=f32(d[None]),
            mv=f32((mv / s).permute(2, 0, 1)),
            jitter=jit,
            hr=f32((acc / (n * n)).permute(2, 0, 1)),
        )


# Four mock scenes: two "source", one "dev", one "test" with a deliberately different look.
def default_scene_params() -> list[MockSceneParams]:
    return [
        MockSceneParams("mock_scene_0", seed=0),
        MockSceneParams("mock_scene_1", seed=1, cam_vel=(-1.1, 0.4), obj_vel=(0.7, 0.9)),
        MockSceneParams("mock_scene_2", seed=2, cam_vel=(0.6, 1.2), obj_vel=(-1.4, -0.3)),
        MockSceneParams("mock_scene_3", seed=3, cam_vel=(-0.8, -1.0), obj_vel=(1.2, -0.5),
                        obj_radius=44.0),
    ]
