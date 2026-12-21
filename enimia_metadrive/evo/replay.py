"""Replay the best evolved policy in a single visible MetaDrive window.

Usage:
    python -m evo.replay
    python -m evo.replay --checkpoint evo/runs/<run>/best_checkpoint.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.env import _attach_flat_road_overlay, _make_evo_rgb_camera_class, _patch_msaa, action_to_metadrive, stretch_contrast
from evo.find_latest import find_latest_checkpoint
from evo.network import PolicyNetwork


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay best evolved ENIMIA car in a MetaDrive window.")
    ap.add_argument("--checkpoint", type=str, default="", help="Path to best_checkpoint.npz (default: newest run)")
    ap.add_argument("--episodes", type=int, default=1, help="Number of replay episodes")
    ap.add_argument("--max-steps", type=int, default=1500)
    args = ap.parse_args()

    ckpt_path = args.checkpoint or find_latest_checkpoint()
    if not ckpt_path or not os.path.isfile(ckpt_path):
        print("[ERROR] No checkpoint found in evo/runs/. Run evolution first.")
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path}", flush=True)
    data = np.load(ckpt_path)
    best_genome = data["best_genome"].astype(np.float32)
    best_fitness = float(data["best_fitness"])
    gen = int(data["generation"])
    print(f"Checkpoint gen={gen}, best_fitness={best_fitness:.2f} m, weights={len(best_genome):,}", flush=True)

    cfg = EvoConfig(max_steps=args.max_steps)
    net = PolicyNetwork(
        img_h=cfg.cropped_h,
        img_w=cfg.cropped_w,
        vec_dim=cfg.vec_input_dim,
        conv1_filters=cfg.conv1_filters,
        conv2_filters=cfg.conv2_filters,
        hidden_dim=cfg.hidden_dim,
    )
    net.set_genome(best_genome)

    _patch_msaa(cfg.msaa_samples)
    from world.env import EnimiaTrackEnv

    cam_cls = _make_evo_rgb_camera_class(cfg.cam_bkg_color)

    class ReplayEnv(EnimiaTrackEnv):
        def __init__(self) -> None:
            super().__init__(
                cfg.track,
                dict(
                    use_render=True,
                    manual_control=False,
                    image_observation=True,
                    stack_size=1,
                    norm_pixel=False,
                    camera_fov=cfg.cam_fov,
                    map_region_size=cfg.map_region_size,
                    show_terrain=cfg.show_terrain,
                    show_skybox=cfg.show_skybox,
                    show_interface=False,
                    show_logo=False,
                    show_fps=False,
                    window_size=(1024, 600),
                    sensors=dict(rgb_camera=(cam_cls, cfg.cam_w, cfg.cam_h)),
                    vehicle_config=dict(
                        vehicle_model="enimia",
                        image_source="rgb_camera",
                        lidar=dict(num_lasers=cfg.num_lasers, distance=cfg.lidar_distance),
                    ),
                    spawn_track_objects=cfg.spawn_track_objects,
                    horizon=cfg.max_steps,
                    log_level=50,
                ),
            )
            self._overlay = None
            self._prev_vx = 0.0
            self._prev_vy = 0.0
            self._prev_heading = 0.0
            self._lap_length = float(self.fb.get("lap_length", 180.0))

        def _apply_cam(self) -> None:
            cam = self.engine.sensors.get("rgb_camera") if self.engine is not None else None
            if cam is not None and self.agent is not None:
                cam.track(self.agent.origin, cfg.cam_offset, cfg.cam_hpr)
                lens = cam.get_lens()
                if lens is not None:
                    lens.setFov(cfg.cam_fov)
                    lens.setAspectRatio(cfg.cam_w / cfg.cam_h)

        def reset_replay(self):
            if self._overlay is not None:
                self._overlay.removeNode()
                self._overlay = None
            obs, _ = self.reset(seed=0)
            self._overlay = _attach_flat_road_overlay(self)
            self._apply_cam()
            self.engine.graphicsEngine.renderFrame()
            obs["image"][..., 0] = self.engine.get_sensor("rgb_camera").perceive(False)
            v = self.agent
            self._prev_vx, self._prev_vy = float(v.velocity[0]), float(v.velocity[1])
            self._prev_heading = float(v.heading_theta)
            return obs

        def extract_obs(self, obs):
            import math

            rgb = obs["image"][cfg.crop_top :, :, :, 0].astype(np.float32)
            raw_gray = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)
            gray = stretch_contrast(raw_gray) if cfg.contrast_stretch else raw_gray
            cloud, _ = self.engine.get_sensor("lidar").perceive(
                self.agent,
                physics_world=self.engine.physics_world.dynamic_world,
                num_lasers=cfg.num_lasers,
                distance=cfg.lidar_distance,
            )
            v = self.agent
            dt = max(1e-3, float(cfg.physics_steps_per_env_step))
            heading = float(v.heading_theta)
            dh = (heading - self._prev_heading + math.pi) % (2.0 * math.pi) - math.pi
            yaw_rate = dh / dt
            vx, vy = float(v.velocity[0]), float(v.velocity[1])
            ax, ay = (vx - self._prev_vx) / dt, (vy - self._prev_vy) / dt
            cos_h, sin_h = math.cos(heading), math.sin(heading)
            lon_a = ax * cos_h + ay * sin_h
            lat_a = -ax * sin_h + ay * cos_h
            self._prev_vx, self._prev_vy, self._prev_heading = vx, vy, heading
            speed_km_h = float(v.speed_km_h)
            max_steer = max(1e-3, float(getattr(v, "max_steering", 12.03)))
            steer_n = float(getattr(v, "steering", 0.0)) / max_steer
            vec = np.concatenate(
                [
                    np.asarray(cloud, dtype=np.float32),
                    np.asarray(
                        [
                            np.clip(yaw_rate / 3.0, -5.0, 5.0),
                            np.clip(lon_a / 10.0, -5.0, 5.0),
                            np.clip(lat_a / 10.0, -5.0, 5.0),
                            np.clip(speed_km_h / max(1.0, cfg.max_speed_km_h), -1.0, 2.0),
                            np.clip(steer_n, -2.0, 2.0),
                            float(v.position[0]) / 50.0,
                            float(v.position[1]) / 50.0,
                        ],
                        dtype=np.float32,
                    ),
                ]
            )
            progress_m = float(getattr(v.navigation, "route_completion", 0.0)) * self._lap_length
            return gray, vec, speed_km_h, progress_m

    env = ReplayEnv()
    try:
        for ep in range(1, args.episodes + 1):
            obs = env.reset_replay()
            gray, vec, speed_km_h, prog = env.extract_obs(obs)
            best_prog = prog
            for step in range(1, args.max_steps + 1):
                steer_out, target_frac, brake_out = net.forward(gray, vec)
                md_steer, md_accel = action_to_metadrive(
                    steer_out,
                    target_frac,
                    brake_out,
                    current_speed_km_h=speed_km_h,
                    max_speed_km_h=cfg.max_speed_km_h,
                    speed_kp=cfg.speed_kp,
                    brake_threshold=cfg.brake_threshold,
                )
                obs, _, terminated, truncated, info = env.step([md_steer, md_accel])
                gray, vec, speed_km_h, prog = env.extract_obs(obs)
                best_prog = max(best_prog, prog)
                if terminated or truncated:
                    reason = (
                        "lap_complete"
                        if info.get("arrive_dest")
                        else "out_of_road"
                        if info.get("out_of_road")
                        else "crash"
                        if info.get("crash")
                        else "max_steps"
                    )
                    print(f"Episode {ep}: progress={best_prog:.2f} m, steps={step}, reason={reason}", flush=True)
                    break
    except KeyboardInterrupt:
        print("\nReplay stopped by user.", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
