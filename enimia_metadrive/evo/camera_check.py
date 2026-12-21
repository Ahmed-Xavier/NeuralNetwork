"""Capture 8 camera frames along autonomous_challenge (raw & contrast-stretched, 8x upscaled).

Usage:
    python -m evo.camera_check
"""
from __future__ import annotations

import os
import sys
from typing import List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.env import make_evo_env, save_gray_png, stretch_contrast


def _sample_route_poses(env) -> List[Tuple[str, float, float, float]]:
    """Sample 8 poses along the actual MetaDrive lane graph (start, straights, corners, near finish)."""
    rn = env.current_map.road_network
    segs = []
    for u, nbrs in rn.graph.items():
        for v, lanes in nbrs.items():
            for lane in lanes:
                segs.append(lane)
    # Build ordered chain from the vehicle's current lane
    ordered = []
    seen = set()
    cur = env.agent.lane
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        ordered.append(cur)
        nxt = None
        for u, nbrs in rn.graph.items():
            for v, lanes in nbrs.items():
                if cur in lanes and v in rn.graph:
                    cand = next(iter(rn.graph[v].values()), [None])[0]
                    if cand is not None and id(cand) not in seen:
                        nxt = cand
                        break
            if nxt is not None:
                break
        cur = nxt
    if not ordered:
        ordered = segs

    lengths = [float(lane.length) for lane in ordered]
    total = sum(lengths)
    # Fractions covering start, straight, entering corner, mid-corner, tight corner, back straight, last corner, near finish
    fracs = [0.02, 0.08, 0.17, 0.23, 0.42, 0.62, 0.80, 0.94]
    labels = [
        "start",
        "straight",
        "corner_entry",
        "mid_corner",
        "tight_corner",
        "back_straight",
        "last_corner",
        "near_finish",
    ]
    poses = []
    for label, frac in zip(labels, fracs):
        target_s = frac * total
        acc = 0.0
        chosen_lane = ordered[-1]
        local_s = chosen_lane.length * 0.5
        for lane, L in zip(ordered, lengths):
            if acc + L >= target_s:
                chosen_lane = lane
                local_s = max(0.0, min(L, target_s - acc))
                break
            acc += L
        pos = chosen_lane.position(local_s, 0.0)
        hd = float(chosen_lane.heading_theta_at(local_s))
        poses.append((label, float(pos[0]), float(pos[1]), hd))
    return poses


def main() -> None:
    out_dir = os.path.join("evo", "runs", "camera_check")
    os.makedirs(out_dir, exist_ok=True)
    cfg = EvoConfig()
    env = make_evo_env(cfg)
    try:
        env.reset_evo(seed=0)
        cam = env.engine.get_sensor("rgb_camera")
        poses = _sample_route_poses(env)

        print(
            f"Camera config: {cfg.cam_w}x{cfg.cam_h} crop_top={cfg.crop_top} -> {cfg.cropped_w}x{cfg.cropped_h} | "
            f"offset={cfg.cam_offset} hpr={cfg.cam_hpr} fov={cfg.cam_fov} bkg={cfg.cam_bkg_color}"
        )
        print("-" * 92)
        for idx, (label, x, y, hd) in enumerate(poses):
            env.agent.set_position([x, y])
            env.agent.set_heading_theta(hd)
            # Step the scene graph/camera without advancing physics
            env.engine.graphicsEngine.renderFrame()
            rgb_full = cam.perceive(False)
            rgb_crop = rgb_full[cfg.crop_top :, :, :]
            raw_gray = (
                0.299 * rgb_crop[:, :, 0].astype(np.float32)
                + 0.587 * rgb_crop[:, :, 1].astype(np.float32)
                + 0.114 * rgb_crop[:, :, 2].astype(np.float32)
            ) / 255.0
            raw_gray = np.clip(raw_gray, 0.0, 1.0)
            stretched = stretch_contrast(raw_gray)

            raw_path = os.path.join(out_dir, f"cam_check_{idx}.png")
            st_path = os.path.join(out_dir, f"cam_check_{idx}_stretched.png")
            save_gray_png(raw_gray, raw_path, upscale=8)
            save_gray_png(stretched, st_path, upscale=8)

            print(
                f"[{idx}] {label:<13} pos=({x:6.2f},{y:6.2f}) hd={np.degrees(hd):6.1f}deg | "
                f"raw [{raw_gray.min()*255:5.1f}, {raw_gray.max()*255:5.1f}] mean={raw_gray.mean()*255:5.1f} | "
                f"saved {raw_path} & {st_path}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
