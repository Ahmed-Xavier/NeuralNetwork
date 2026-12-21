"""Configuration defaults for ENIMIA MetaDrive neuroevolution."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class EvoConfig:
    # Population / parallelism
    pop_size: int = 12
    track: str = "autonomous_challenge"
    seed: int = 42

    # Camera (rendered offscreen directly at cam_w x cam_h, then top rows cropped)
    cam_w: int = 64
    cam_h: int = 64
    crop_top: int = 16  # -> 64 x 48 (W x H)
    # Camera mounting (Panda3D vehicle frame: +Y forward, +Z up) and optics
    cam_offset: tuple[float, float, float] = (0.0, 0.8, 1.8)
    cam_hpr: tuple[float, float, float] = (0.0, -14.0, 0.0)
    cam_fov: float = 75.0
    # Background clear color (RGB in 0..1) when show_terrain/show_skybox are False
    cam_bkg_color: tuple[float, float, float] = (0.005, 0.015, 0.005)
    # Shared contrast stretch applied to camera input (training & future real car)
    contrast_stretch: bool = True

    # 2D lidar
    num_lasers: int = 36
    lidar_distance: float = 50.0

    # Vehicle control limits (Stage 1)
    max_speed_km_h: float = 20.0
    speed_kp: float = 0.08
    brake_threshold: float = 0.5

    # Episode termination
    max_steps: int = 1500
    no_progress_seconds: float = 5.0
    min_progress_m: float = 0.5
    physics_steps_per_env_step: float = 0.1  # MetaDrive default decision_repeat=5 * 0.02s

    # Network architecture
    conv1_filters: int = 4
    conv2_filters: int = 6
    hidden_dim: int = 16

    # Evolution / mutation
    generations: int = 50
    sigma_min: float = 0.005
    sigma_max: float = 0.25
    sigma_decay: float = 0.85
    stall_patience: int = 5
    sigma_max_floor: float = 0.02

    # Output / checkpoints (not committed)
    out_dir: str = "evo/runs/default"
    spawn_track_objects: bool = False  # Stage 1: clean track, no obstacles

    # Lightweight MetaDrive rendering settings (from speed test)
    map_region_size: int = 512
    show_terrain: bool = False
    show_skybox: bool = False
    msaa_samples: int = 0

    @property
    def cropped_h(self) -> int:
        return self.cam_h - self.crop_top

    @property
    def cropped_w(self) -> int:
        return self.cam_w

    @property
    def vec_input_dim(self) -> int:
        # lidar (num_lasers) + IMU (yaw_rate, lon_accel, lat_accel) + encoders (speed, steering) + GPS (x, y)
        return self.num_lasers + 3 + 2 + 2

    @property
    def no_progress_steps(self) -> int:
        return max(1, int(round(self.no_progress_seconds / self.physics_steps_per_env_step)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
