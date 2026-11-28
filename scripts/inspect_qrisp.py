"""A2 evidence: measure every QRISP data convention on the real files.

Each check compares candidate conventions on real frames and prints which one fits; the
chosen values are set in src/data/conventions.py (QRISP) and recorded with these numbers in
docs/data_conventions.md.

    python scripts/inspect_qrisp.py                 # all checks
    python scripts/inspect_qrisp.py mv depth        # a subset: files color jitter mv mv_jitter depth stops
"""
from __future__ import annotations

import argparse
import itertools
import struct
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.conventions import (QRISP, decode_packed_rgba, to_canonical_color,  # noqa: E402
                                  to_canonical_depth, to_canonical_jitter, to_canonical_mv)
from src.data.qrisp_io import (frame_path, list_segments, read_exr_rgba, read_json,  # noqa: E402
                               read_png_rgba)
from src.geometry.warp import backward_warp  # noqa: E402

COLOR, DEPTH, MV = "MipBiasMinus1", "DepthMipBiasMinus1", "MotionVectorsMipBiasMinus1"
# (scene, segment, frame) with a moving camera, used by the MV / depth / jitter checks
MOVING = [("ScifiFacility", 0, 15), ("ScifiFacility", 7, 12), ("TestSet/SeaPort", 0, 100),
          ("TestSet/AbandonedSchool", 1, 50), ("ScifiBaseStartStop", 3, 20)]


# --------------------------------------------------------------------------- helpers
def jitter_raw(sd, seg, t):
    j = read_json(frame_path(sd, "540p", "CameraData", seg, t, "json"))["jitter_offset"]
    return np.array([j["x"], j["y"]], np.float32)


def segment_cam(sd, seg, t):
    """Camera of frame t from the segment file CameraData/<seg>.json, as a per-frame-style dict
    (fov, near, far, camera_position, camera_rotation). The segment file is the reliable pose
    source (see check_camera)."""
    segj = read_json(Path(sd) / "CameraData" / f"{seg:04d}.json")
    return {"fov": segj["FOV"], "near": segj["nearClip"], "far": segj["farClip"],
            "camera_position": segj["position"][t], "camera_rotation": segj["rotation"][t]}


def warp(img, mv):
    """backward_warp on numpy arrays: img (C,h,w), mv (2,h,w) -> warped (C,h,w), inside (h,w) bool."""
    w, inside = backward_warp(torch.from_numpy(img)[None].float(), torch.from_numpy(mv)[None].float())
    return w[0].numpy(), inside[0, 0].numpy() > 0


def psnr(a, b, mask):
    return float(10 * np.log10(1.0 / ((a - b) ** 2)[:, mask].mean()))


def euler_to_matrix(e):
    """Unity camera rotation (Euler degrees, applied Z, then X, then Y) -> 3x3 camera-to-world."""
    x, y, z = np.radians([e["x"], e["y"], e["z"]])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return ry @ rx @ rz


def camera_flow(z, cam_cur, cam_prev):
    """Canonical MVs (prev_pos - cur_pos, LR px, y down) that static geometry at view depth z
    would have, from the two cameras (Unity: left-handed, +z forward, vertical FOV).

    Inputs: z (h, w) view depth of the current frame; cam_cur, cam_prev: per-frame JSON dicts.
    Output: (2, h, w).
    """
    h, w = z.shape
    th, asp = np.tan(np.radians(cam_cur["fov"]) / 2), w / h
    v, u = np.mgrid[0:h, 0:w] + 0.5
    p = np.stack([((u / w) * 2 - 1) * th * asp * z, (1 - (v / h) * 2) * th * z, z]).reshape(3, -1)
    pos = lambda c: np.array([c["camera_position"][k] for k in "xyz"])[:, None]  # noqa: E731
    world = euler_to_matrix(cam_cur["camera_rotation"]) @ p + pos(cam_cur)
    q = euler_to_matrix(cam_prev["camera_rotation"]).T @ (world - pos(cam_prev))
    u0 = (q[0] / (q[2] * th * asp) + 1) / 2 * w
    v0 = (1 - q[1] / (q[2] * th)) / 2 * h
    return np.stack([u0.reshape(h, w) - u, v0.reshape(h, w) - v])


def global_shift(n, j, iters=6):
    """Global sub-pixel d with j(p) ~= n(p + d) (Gauss-Newton). n, j: (h, w) gray -> d (2,)."""
    d = np.zeros(2)
    for _ in range(iters):
        nw, _ = warp(n[None], np.broadcast_to(d[:, None, None], (2,) + n.shape).astype(np.float32))
        gy, gx = np.gradient(nw[0])
        r, gx, gy = [a[4:-4, 4:-4].ravel() for a in ((j - nw[0]), gx, gy)]
        d += np.linalg.lstsq(np.stack([gx, gy], 1), r, rcond=None)[0]
    return d


# --------------------------------------------------------------------------- checks
def check_files(root):
    sd = root / "ScifiFacility"
    png = frame_path(sd, "540p", "Native", 0, 0, "png").read_bytes()
    chunks, i = [], 8
    while i < len(png):
        n = struct.unpack(">I", png[i:i + 4])[0]
        chunks.append(png[i + 4:i + 8].decode())
        i += 12 + n
    print("color PNG chunks:", sorted(set(chunks)), "(no sRGB / gAMA / iCCP chunk)")
    rgba = read_png_rgba(frame_path(sd, "540p", "Native", 0, 0, "png"))
    print(f"color PNG: {rgba.shape} {rgba.dtype}, alpha range {rgba[3].min()}..{rgba[3].max()} (not constant)")
    mv = read_exr_rgba(frame_path(sd, "540p", MV, 0, 15, "exr"))
    print(f"MV EXR: {mv.shape}; |R| max {np.abs(mv[0]).max():.4f}, |G| max {np.abs(mv[1]).max():.4f}, "
          f"B in [{mv[2].min()}, {mv[2].max()}], A in [{mv[3].min()}, {mv[3].max()}]")
    d = read_png_rgba(frame_path(sd, "540p", DEPTH, 0, 15, "png"))
    print("depth PNG distinct values per channel R,G,B,A:", [len(np.unique(c)) for c in d])


def check_color(root, out_dir):
    raw = read_png_rgba(frame_path(root / "TestSet/SeaPort", "540p", "Native", 0, 100, "png"))[:3]
    stored = raw.transpose(1, 2, 0)
    encoded_again = (np.clip(stored / 255.0, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "color_space_check.png"
    cv2.imwrite(str(out), np.concatenate([stored, encoded_again], 1)[:, :, ::-1])
    lin = to_canonical_color(read_png_rgba(frame_path(root / "TestSet/SeaPort", "540p", "Native", 0, 100, "png")), QRISP)
    print(f"stored code values: median {np.median(stored):.0f}/255; canonical linear median {np.median(lin):.3f}")
    print(f"wrote {out}: left = stored values shown as sRGB (natural), right = encoded once more "
          f"(washed out) -> stored values are display-encoded sRGB")


def check_jitter(root):
    raw, meas = [], []
    for scene in ("ScifiFacility", "TestSet/SeaPort", "SunTempleBush"):
        sd = root / scene
        for seg, n in list_segments(sd):
            for t in (3, n // 2, n - 2):
                gray = lambda m: read_png_rgba(frame_path(sd, "540p", m, seg, t, "png"))[:3].mean(0) / 255.0  # noqa: E731
                meas.append(global_shift(gray(COLOR), gray(COLOR + "Jittered")))
                raw.append(jitter_raw(sd, seg, t))
    raw, meas = np.array(raw), np.array(meas)
    for k, name in enumerate("xy"):
        slope, icpt = np.polyfit(raw[:, k], meas[:, k], 1)
        print(f"jitter {name}: measured image shift = {slope:+.3f} * stored {name} {icpt:+.3f}, "
              f"corr {np.corrcoef(raw[:, k], meas[:, k])[0, 1]:+.3f} (n = {len(raw)})")
    canon = np.stack([to_canonical_jitter(r, QRISP) for r in raw])
    print(f"|measured - to_canonical_jitter(stored)|: median {np.median(np.abs(meas - canon)):.3f} LR px")
    print(f"stored jitter range: x [{raw[:, 0].min():+.3f}, {raw[:, 0].max():+.3f}], "
          f"y [{raw[:, 1].min():+.3f}, {raw[:, 1].max():+.3f}]")


def check_mv(root):
    plain = replace(QRISP, mv_includes_jitter=False)                 # plain (non-jittered) MV folder
    variants = {}
    for order, y_down, c2p, units in itertools.product(("xy", "yx"), (False, True), (False, True),
                                                       ("uv", "ndc", "lr_pixels")):
        variants[(order, y_down, c2p, units)] = replace(plain, mv_channel_order=order, mv_y_down=y_down,
                                                        mv_cur_to_prev=c2p, mv_units=units)
    scores = {k: [] for k in variants}
    zero = []
    for scene, seg, t in MOVING:
        sd = root / scene
        cur = read_png_rgba(frame_path(sd, "540p", "Native", seg, t, "png"))[:3] / 255.0
        prev = read_png_rgba(frame_path(sd, "540p", "Native", seg, t - 1, "png"))[:3] / 255.0
        raw = read_exr_rgba(frame_path(sd, "540p", MV, seg, t, "exr"))[:2]
        zero.append(psnr(prev, cur, np.ones(cur.shape[1:], bool)))
        for k, conv in variants.items():
            w, inside = warp(prev, to_canonical_mv(raw, conv))
            scores[k].append(psnr(w, cur, inside))
    print(f"warp Native t-1 -> t with plain MVs, mean PSNR over {len(MOVING)} moving frames "
          f"(no warp: {np.mean(zero):.2f} dB):")
    ranked = sorted(scores, key=lambda k: -np.mean(scores[k]))
    for k in ranked[:5]:
        tag = "  <- QRISP" if k == ("xy", False, False, "uv") else ""
        print(f"  {np.mean(scores[k]):6.2f} dB  order={k[0]} y_down={k[1]} cur_to_prev={k[2]} units={k[3]}{tag}")


def check_mv_jitter(root):
    for scene, seg, t in MOVING[:3]:
        sd = root / scene
        jc = to_canonical_jitter(jitter_raw(sd, seg, t), QRISP)
        jp = to_canonical_jitter(jitter_raw(sd, seg, t - 1), QRISP)
        plain = to_canonical_mv(read_exr_rgba(frame_path(sd, "540p", MV, seg, t, "exr"))[:2],
                                replace(QRISP, mv_includes_jitter=False))
        raw_j = read_exr_rgba(frame_path(sd, "540p", MV + "Jittered", seg, t, "exr"))[:2]
        kept = to_canonical_mv(raw_j, replace(QRISP, mv_includes_jitter=False))
        removed = to_canonical_mv(raw_j, QRISP, jc, jp)
        print(f"{scene} seg{seg} t{t}: jittered-MV - plain-MV median ({np.median(kept[0] - plain[0]):+.3f}, "
              f"{np.median(kept[1] - plain[1]):+.3f}) px vs j_cur - j_prev ({jc[0] - jp[0]:+.3f}, {jc[1] - jp[1]:+.3f}); "
              f"after removing jitter: median |diff| {np.median(np.abs(removed - plain)):.4f} px")


def check_depth(root):
    d = read_png_rgba(frame_path(root / "ScifiFacility", "540p", DEPTH, 0, 15, "png"))
    for name, order in (("R most significant", [0, 1, 2, 3]), ("A most significant", [3, 2, 1, 0])):
        v = decode_packed_rgba(d[order])[0]
        print(f"packed depth, {name}: range [{v.min():.4f}, {v.max():.4f}], "
              f"mean |horizontal step| {np.abs(np.diff(v, axis=1)).mean():.5f}")
    print("view depth candidates -> reprojection error vs plain MVs (median px / fraction < 0.1 px):")
    cands = {
        "linear01: near + d (far - near)  [QRISP]": lambda d, n, f: n + d * (f - n),
        "linear01: d * far": lambda d, n, f: d * f,
        "nonlinear, 0 = near (paper)": lambda d, n, f: n * f / (f - d * (f - n)),
        "nonlinear reversed-Z, 1 = near": lambda d, n, f: n * f / (n + d * (f - n)),
    }
    for scene, seg, t in MOVING:
        sd = root / scene
        cam, cam0 = segment_cam(sd, seg, t), segment_cam(sd, seg, t - 1)
        packed = read_png_rgba(frame_path(sd, "540p", DEPTH, seg, t, "png"))
        dec = decode_packed_rgba(packed)[0]
        mv = to_canonical_mv(read_exr_rgba(frame_path(sd, "540p", MV, seg, t, "exr"))[:2],
                             replace(QRISP, mv_includes_jitter=False))
        canon = to_canonical_depth(packed, QRISP, cam["near"], cam["far"])[0]
        row = []
        for name, fn in cands.items():
            e = np.linalg.norm(camera_flow(fn(dec, cam["near"], cam["far"]), cam, cam0) - mv, axis=0)
            row.append(f"{np.median(e):.3f}/{np.mean(e < 0.1):.2f}")
        e_conv = np.median(np.linalg.norm(camera_flow(canon.astype(np.float64), cam, cam0) - mv, axis=0))
        print(f"  {scene} seg{seg} t{t} (near {cam['near']:.2f}, far {cam['far']:.0f}): " + " | ".join(row)
              + f"  [to_canonical_depth: {e_conv:.3f}]")
    print("  columns:", " | ".join(cands))
    dj = read_png_rgba(frame_path(root / "ScifiFacility", "540p", DEPTH + "Jittered", 0, 15, "png"))
    print(f"jittered depth folder uses the same packing: range [{decode_packed_rgba(dj).min():.4f}, "
          f"{decode_packed_rgba(dj).max():.4f}]")


def pose(cam):
    return tuple(cam["camera_position"][k] for k in "xyz") + tuple(cam["camera_rotation"][k] for k in "xyz")


def all_scenes(root):
    return [p.parent for p in sorted(root.glob("*/540p")) + sorted(root.glob("TestSet/*/540p"))]


def check_camera(root):
    """Segment file CameraData/<seg>.json vs per-frame 540p/CameraData/<seg>/<frame>.json."""
    for sd in all_scenes(root):
        bad = []
        for seg, n in list_segments(sd):
            segj = read_json(sd / "CameraData" / f"{seg:04d}.json")
            for t in range(n):
                fr = read_json(frame_path(sd, "540p", "CameraData", seg, t, "json"))
                if [fr["jitter_offset"]["x"], fr["jitter_offset"]["y"]] != [segj["jitterOffset"][t][k] for k in "xy"]:
                    raise AssertionError(f"{sd.name} seg{seg} t{t}: jitter differs between the JSON files")
                if pose(fr) != pose(segment_cam(sd, seg, t)):
                    bad.append((seg, t))
        print(f"{sd.name}: jitter identical in both files; pose differs on {len(bad)} frames")
        for seg, t in bad[:: max(1, len(bad) // 3)][:3]:
            z = to_canonical_depth(read_png_rgba(frame_path(sd, "540p", DEPTH, seg, t, "png")), QRISP,
                                   *(segment_cam(sd, seg, t)[k] for k in ("near", "far")))[0].astype(np.float64)
            mv = to_canonical_mv(read_exr_rgba(frame_path(sd, "540p", MV, seg, t, "exr"))[:2],
                                 replace(QRISP, mv_includes_jitter=False))
            fj = lambda k: read_json(frame_path(sd, "540p", "CameraData", seg, k, "json"))  # noqa: E731
            e_f = np.median(np.linalg.norm(camera_flow(z, fj(t), fj(t - 1)) - mv, axis=0)) if t else float("nan")
            e_s = np.median(np.linalg.norm(camera_flow(z, segment_cam(sd, seg, t), segment_cam(sd, seg, t - 1)) - mv,
                                           axis=0)) if t else float("nan")
            print(f"    seg{seg} t{t}: reprojection error with per-frame pose {e_f:.3f} px, segment pose {e_s:.3f} px")


def check_stops(root):
    for sd in all_scenes(root):
        scene = sd.relative_to(root).as_posix()
        segs = list_segments(sd)
        stops = []
        for seg, n in segs:
            poses = [pose(segment_cam(sd, seg, t)) for t in range(n)]
            t = 0
            while t < n:
                e = t + 1
                while e < n and poses[e] == poses[t]:
                    e += 1
                if e - t >= 2:
                    stops.append((seg, t, e))
                t = e
        lens = sorted({n for _, n in segs})
        print(f"{scene}: {len(segs)} segments of {lens} frames; static-camera ranges (seg, start, end): "
              f"{stops if stops else 'none'}")


CHECKS = {"files": check_files, "color": check_color, "jitter": check_jitter, "mv": check_mv,
          "mv_jitter": check_mv_jitter, "depth": check_depth, "camera": check_camera, "stops": check_stops}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("checks", nargs="*", help=" ".join(CHECKS))
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    bad = [c for c in args.checks if c not in CHECKS]
    if bad:
        ap.error(f"unknown checks {bad}; choose from {list(CHECKS)}")
    cfg = load_config(args.config)
    root = Path(cfg["paths"]["qrisp_root"])
    for name in args.checks or CHECKS:
        print(f"\n=== {name} ===")
        if name == "color":
            check_color(root, Path(cfg["paths"]["run_dir"]) / "checks")
        else:
            CHECKS[name](root)


if __name__ == "__main__":
    main()
