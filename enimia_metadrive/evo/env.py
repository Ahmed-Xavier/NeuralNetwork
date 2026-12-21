"""MetaDrive environment subclass, sensor extraction, and action mapping for evo."""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Tuple

import numpy as np

from evo.config import EvoConfig


def _patch_msaa(msaa_samples: int) -> None:
    """Disable/reduce MSAA in MetaDrive's simplepbr init (same pattern as viewer/app.py)."""
    import metadrive.engine.core.engine_core as ec

    if not getattr(ec, "_evo_msaa_patched", False):
        orig_init = ec.init
        ec.init = lambda **kw: orig_init(**{**kw, "msaa_samples": msaa_samples})
        ec._evo_msaa_patched = True


def _to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB (H, W, 3) to float32 grayscale (H, W) in [0, 1]."""
    arr = rgb.astype(np.float32, copy=False)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if rgb.dtype == np.uint8:
        gray *= 1.0 / 255.0
    return np.clip(gray, 0.0, 1.0).astype(np.float32, copy=False)


def stretch_contrast(gray: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0, min_span: float = 1e-3) -> np.ndarray:
    """Stretch grayscale image (H, W) in [0, 1] using robust percentiles.

    Shared between MetaDrive training and future real-car camera input.
    """
    arr = np.asarray(gray, dtype=np.float32)
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    span = hi - lo
    if span < min_span:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / span, 0.0, 1.0).astype(np.float32, copy=False)


def action_to_metadrive(
    steer: float,
    target_speed_frac: float,
    brake: float,
    current_speed_km_h: float,
    max_speed_km_h: float = 20.0,
    speed_kp: float = 0.08,
    brake_threshold: float = 0.5,
) -> Tuple[float, float]:
    """Map network outputs (steer, target_speed_frac, brake) to MetaDrive [steer, throttle_brake].

    Does not modify car/EnimiaVehicle or nn/. Enforces the max_speed_km_h cap in software.
    """
    steer_cmd = float(np.clip(steer, -1.0, 1.0))
    target_km_h = float(np.clip(target_speed_frac, 0.0, 1.0)) * float(max_speed_km_h)
    speed_err = target_km_h - float(current_speed_km_h)
    accel = float(np.clip(speed_kp * speed_error_val(speed_err), -1.0, 1.0))

    # Apply explicit brake output (smoothly slows or forces braking above threshold)
    brake_cmd = float(np.clip(brake, 0.0, 1.0))
    if brake_cmd > brake_threshold:
        accel = min(accel, -brake_cmd)
    else:
        accel = float(np.clip(accel - 0.5 * brake_cmd, -1.0, 1.0))

    # Hard cap: never apply positive throttle once at or above max_speed_km_h
    if current_speed_km_h >= max_speed_km_h and accel > 0.0:
        accel = 0.0

    return steer_cmd, accel


def speed_error_val(err: float) -> float:
    return err


def _make_evo_rgb_camera_class(bkg_color: Tuple[float, float, float]):
    """Create an RGBCamera subclass with a configurable background clear color."""
    from panda3d.core import Vec3
    from metadrive.component.sensors.rgb_camera import RGBCamera

    r, g, b = (float(bkg_color[0]), float(bkg_color[1]), float(bkg_color[2]))

    class EvoRGBCamera(RGBCamera):
        BKG_COLOR = Vec3(r, g, b)

    return EvoRGBCamera


def _build_ribbon_geom(name: str, left_pts, right_pts, z: float, rgba):
    """Build a flat unlit Panda3D triangle-strip mesh between left_pts and right_pts."""
    from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter

    vdata = GeomVertexData(name, GeomVertexFormat.getV3c4(), Geom.UHStatic)
    vdata.setNumRows(2 * len(left_pts))
    vertex = GeomVertexWriter(vdata, "vertex")
    color = GeomVertexWriter(vdata, "color")

    r, g, b, a = rgba
    for (lx, ly), (rx, ry) in zip(left_pts, right_pts):
        vertex.addData3f(float(lx), float(ly), z)
        color.addData4f(r, g, b, a)
        vertex.addData3f(float(rx), float(ry), z)
        color.addData4f(r, g, b, a)

    prim = GeomTriangles(Geom.UHStatic)
    for i in range(len(left_pts) - 1):
        i0 = 2 * i
        prim.addVertices(i0, i0 + 1, i0 + 2)
        prim.addVertices(i0 + 1, i0 + 3, i0 + 2)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _attach_flat_road_overlay(env) -> Any:
    """Draw road surface and lane edge lines from road_network when show_terrain=False.

    MetaDrive 0.5.0 only draws the road and lane lines inside its Terrain shader;
    this lightweight mesh keeps show_terrain=False (low RAM/VRAM) while making the
    road edges and lane lines clearly visible to the offscreen camera.
    """
    from panda3d.core import ColorAttrib, NodePath

    root = NodePath("evo_road_overlay")
    root.setShaderOff(10)
    root.setLightOff(10)
    root.setMaterialOff(10)
    root.setTwoSided(True)
    root.setAttrib(ColorAttrib.makeFlat((1, 1, 1, 1)), 1)

    road_root = root.attachNewNode("evo_roads")
    road_root.setAttrib(ColorAttrib.makeFlat((0.28, 0.28, 0.28, 1.0)), 10)
    lines_root = root.attachNewNode("evo_lines")
    lines_root.setAttrib(ColorAttrib.makeFlat((1.0, 1.0, 1.0, 1.0)), 10)

    rn = env.current_map.road_network
    line_half_w = 0.20
    for u, nbrs in rn.graph.items():
        for v, lanes in nbrs.items():
            for lane in lanes:
                length = float(lane.length)
                n = max(2, int(math.ceil(length / 1.5)) + 1)
                ss = np.linspace(0.0, length, n)
                hw = float(lane.width) * 0.5

                road_l = [lane.position(float(s), hw) for s in ss]
                road_r = [lane.position(float(s), -hw) for s in ss]
                road_root.attachNewNode(_build_ribbon_geom("evo_road", road_l, road_r, 0.01, (0.28, 0.28, 0.28, 1.0)))

                # Left and right solid white lane boundary lines
                for side in (hw - line_half_w, -hw + line_half_w):
                    ll = [lane.position(float(s), side + line_half_w) for s in ss]
                    rr = [lane.position(float(s), side - line_half_w) for s in ss]
                    lines_root.attachNewNode(_build_ribbon_geom("evo_line", ll, rr, 0.04, (1.0, 1.0, 1.0, 1.0)))

    root.reparentTo(env.engine.render)
    return root


def make_evo_env(cfg: EvoConfig):
    """Build a lightweight headless EnimiaTrackEnv with offscreen camera and 2D lidar."""
    _patch_msaa(cfg.msaa_samples)

    from world.env import EnimiaTrackEnv

    cam_cls = _make_evo_rgb_camera_class(cfg.cam_bkg_color)

    class EvoTrackEnv(EnimiaTrackEnv):
        """Thin subclass of EnimiaTrackEnv with evo sensor helpers."""

        def __init__(self, evo_cfg: EvoConfig):
            self.evo_cfg = evo_cfg
            super().__init__(
                evo_cfg.track,
                dict(
                    use_render=False,
                    manual_control=False,
                    image_observation=True,
                    stack_size=1,
                    norm_pixel=False,
                    camera_fov=evo_cfg.cam_fov,
                    map_region_size=evo_cfg.map_region_size,
                    show_terrain=evo_cfg.show_terrain,
                    show_skybox=evo_cfg.show_skybox,
                    sensors=dict(rgb_camera=(cam_cls, evo_cfg.cam_w, evo_cfg.cam_h)),
                    vehicle_config=dict(
                        vehicle_model="enimia",
                        image_source="rgb_camera",
                        lidar=dict(
                            num_lasers=evo_cfg.num_lasers,
                            distance=evo_cfg.lidar_distance,
                            gaussian_noise=0.0,
                            dropout_prob=0.0,
                        ),
                    ),
                    spawn_track_objects=evo_cfg.spawn_track_objects,
                    horizon=evo_cfg.max_steps,
                    log_level=50,
                ),
            )
            self._prev_vx = 0.0
            self._prev_vy = 0.0
            self._prev_heading = 0.0
            self._lap_length = float(self.fb.get("lap_length", 180.0))
            self._road_overlay = None

        def reset_sensors(self):
            super().reset_sensors()
            self._apply_camera_pose()

        def _ensure_road_overlay(self) -> None:
            if self.evo_cfg.show_terrain:
                return
            if self._road_overlay is None:
                self._road_overlay = _attach_flat_road_overlay(self)

        def _apply_camera_pose(self) -> None:
            cam = self.engine.sensors.get("rgb_camera") if self.engine is not None else None
            if cam is not None and self.agent is not None:
                c = self.evo_cfg
                cam.track(self.agent.origin, c.cam_offset, c.cam_hpr)
                lens = cam.get_lens()
                if lens is not None:
                    lens.setFov(c.cam_fov)
                    lens.setAspectRatio(c.cam_w / c.cam_h)

        @property
        def lap_length(self) -> float:
            return self._lap_length

        def reset_evo(self, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
            if self._road_overlay is not None:
                self._road_overlay.removeNode()
                self._road_overlay = None
            obs, info = self.reset(seed=seed)
            self._ensure_road_overlay()
            self._apply_camera_pose()
            # Re-render one frame after applying overlay + custom camera pose/FOV
            self.engine.graphicsEngine.renderFrame()
            cam = self.engine.get_sensor("rgb_camera")
            obs["image"][..., 0] = cam.perceive(False)
            v = self.agent
            vx, vy = float(v.velocity[0]), float(v.velocity[1])
            self._prev_vx = vx
            self._prev_vy = vy
            self._prev_heading = float(v.heading_theta)
            img, vec, tel = self.extract_obs(obs)
            tel["info"] = info
            return img, vec, tel

        def extract_raw_gray(self, obs: Dict[str, Any]) -> np.ndarray:
            """Cropped raw grayscale image (H, W) float32 in [0, 1]."""
            rgb = obs["image"][self.evo_cfg.crop_top :, :, :, 0]
            return _to_grayscale(rgb)

        def extract_obs(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
            c = self.evo_cfg
            # 1. Camera: crop sky/top rows, convert to grayscale in [0, 1]
            raw_gray = self.extract_raw_gray(obs)
            gray = stretch_contrast(raw_gray) if c.contrast_stretch else raw_gray

            # 2. 2D Lidar (normalized distances in [0, 1])
            lidar_sensor = self.engine.get_sensor("lidar")
            cloud, _ = lidar_sensor.perceive(
                self.agent,
                physics_world=self.engine.physics_world.dynamic_world,
                num_lasers=c.num_lasers,
                distance=c.lidar_distance,
            )
            lidar_arr = np.asarray(cloud, dtype=np.float32)

            # 3. IMU: yaw rate + longitudinal/lateral acceleration
            v = self.agent
            dt = max(1e-3, float(c.physics_steps_per_env_step))
            heading = float(v.heading_theta)
            d_heading = (heading - self._prev_heading + math.pi) % (2.0 * math.pi) - math.pi
            yaw_rate = d_heading / dt

            vx, vy = float(v.velocity[0]), float(v.velocity[1])
            ax_world = (vx - self._prev_vx) / dt
            ay_world = (vy - self._prev_vy) / dt
            cos_h, sin_h = math.cos(heading), math.sin(heading)
            lon_accel = ax_world * cos_h + ay_world * sin_h
            lat_accel = -ax_world * sin_h + ay_world * cos_h

            self._prev_vx, self._prev_vy, self._prev_heading = vx, vy, heading

            # 4. Encoders: speed (normalized by max_speed_km_h) and steering angle ([-1, 1])
            speed_km_h = float(v.speed_km_h)
            speed_norm = float(np.clip(speed_km_h / max(1.0, c.max_speed_km_h), -1.0, 2.0))
            max_steer = max(1e-3, float(getattr(v, "max_steering", 12.03)))
            steer_angle = float(getattr(v, "steering", 0.0)) / max_steer

            # 5. GPS: (x, y) scaled to ~[-1, 1] for autonomous_challenge
            x, y = float(v.position[0]), float(v.position[1])
            gps_x = x / 50.0
            gps_y = y / 50.0

            vec = np.concatenate(
                [
                    lidar_arr,
                    np.asarray(
                        [
                            np.clip(yaw_rate / 3.0, -5.0, 5.0),
                            np.clip(lon_accel / 10.0, -5.0, 5.0),
                            np.clip(lat_accel / 10.0, -5.0, 5.0),
                            speed_norm,
                            np.clip(steer_angle, -2.0, 2.0),
                            gps_x,
                            gps_y,
                        ],
                        dtype=np.float32,
                    ),
                ]
            )

            route_completion = float(getattr(v.navigation, "route_completion", 0.0))
            progress_m = route_completion * self._lap_length
            telemetry = {
                "x": x,
                "y": y,
                "heading": heading,
                "speed_km_h": speed_km_h,
                "steering_norm": steer_angle,
                "route_completion": route_completion,
                "progress_m": progress_m,
            }
            return gray, vec, telemetry

    return EvoTrackEnv(cfg)


def save_gray_png(gray: np.ndarray, path: str, upscale: int = 1) -> None:
    """Save a (H, W) float32 [0, 1] grayscale image as an 8-bit PNG (nearest-neighbour upscale)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    if upscale > 1:
        img_u8 = np.repeat(np.repeat(img_u8, upscale, axis=0), upscale, axis=1)
    try:
        import cv2

        cv2.imwrite(path, img_u8)
    except Exception:
        from matplotlib import image as mpimg

        mpimg.imsave(path, img_u8, cmap="gray", vmin=0, vmax=255)
