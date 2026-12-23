"""Camera-free centerline lap probe for the MetaDrive tracks.

Run with ``python -m evo.lap_probe --track silesia_ring``.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _register_local_assets():
    """Register ENIMIA files from this checkout without modifying site-packages."""
    import metadrive.engine.asset_loader as asset_loader
    from metadrive.engine.asset_loader import AssetLoader
    import metadrive.version as md_version
    import metadrive.engine.base_engine as base_engine
    import metadrive.engine.asset_loader as al
    from metadrive.component.vehicle import vehicle_type as vt
    from car.vehicle import EnimiaVehicle
    from world import objects
    from metadrive.component.block.base_block import BaseBlock

    AssetLoader.asset_path = Path(ROOT, "assets")
    asset_loader.asset_version = lambda: __import__("metadrive.version", fromlist=["VERSION"]).VERSION
    md_version.asset_version = lambda: md_version.VERSION
    base_engine.asset_version = lambda: md_version.VERSION
    al.AssetLoader.should_update_asset = classmethod(lambda cls: False)
    import car.vehicle as vehicle_module
    vehicle_module.register = lambda: None
    vt.vehicle_type["enimia"] = EnimiaVehicle
    vt.vehicle_class_to_type[EnimiaVehicle] = "enimia"
    objects.OUT = os.path.join(ROOT, "assets", "enimia_objects")
    objects.register_assets = lambda: None
    BaseBlock._construct_sidewalk = lambda self: None


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _build_blocks(track, mode):
    from world import tracks as T
    import numpy as np

    fb = T._ring_fit_blocks(track) if track["name"] == "silesia_ring" else T.fillet_blocks(track)
    if track["name"] == "silesia_ring" and mode == "min10":
        fb["first_length"] = max(fb["first_length"], 12.0)
    elif track["name"] == "silesia_ring" and mode == "fold":
        P = np.asarray(track["points"], dtype=float)[::2]
        seg = np.roll(P, -1, axis=0) - P
        hd = np.arctan2(seg[:, 1], seg[:, 0])
        turn = np.asarray([abs(T._wrap(hd[i] - hd[i - 1])) for i in range(len(P))])
        # Drop the shortest prefix satisfying both conditions: each dropped
        # vertex is individually under 3 degrees and the refitted first piece is >=12m.
        for k in range(1, len(P)):
            if np.any(turn[:k] >= math.radians(3)):
                break
            q = np.concatenate((P[:1], P[k:]))
            candidate = T.fillet_blocks(dict(points=[tuple(p) for p in q], closed=True, rmax=60.0))
            if candidate["first_length"] >= 12.0:
                candidate["approximation_points"] = q
                fb = candidate
                break
    return fb


def _lane_ends(env):
    blocks = env.engine.current_map.blocks
    ends = []
    for block in blocks:
        lane = block.get_socket(0).get_positive_lanes(env.engine.current_map.road_network)[-1]
        if block.ID == "I":
            # FirstPGBlock's socket has reversed road-node ordering; its actual
            # navigable exit lane is NODE_2 -> NODE_3.
            lane = block.block_network.graph[">>"][">>>"][-1]
        elif block.ID == "C":
            # Curve consists of a curved lane followed by an appended straight;
            # the outgoing socket is the latter and its start is the curve end.
            lane = block.get_socket(0).get_positive_lanes(env.engine.current_map.road_network)[-1]
        ends.append((np.asarray(lane.position(0, 0)[:2]), np.asarray(lane.position(lane.length, 0)[:2]),
                     math.degrees(lane.heading_theta_at(lane.length))))
    gaps = [float(np.linalg.norm(ends[i][1] - ends[i + 1][0])) for i in range(len(ends) - 1)]
    close_dist = float(np.linalg.norm(ends[-1][1] - ends[0][0]))
    close_heading = abs(math.degrees(_wrap(math.radians(ends[-1][2] - ends[0][2]))))
    return ends, gaps, close_dist, close_heading


def _describe_blocks(env):
    ends, gaps, close_dist, close_heading = _lane_ends(env)
    for i, (start, end, heading) in enumerate(ends[:4]):
        print(f"block {i} start={tuple(start)} end={tuple(end)} heading={heading:.3f} deg")
    print(f"gaps_m={gaps}")
    print(f"largest_gap_m={max(gaps, default=0.0):.6f}")
    print(f"closure_error_m={close_dist:.6f} closure_heading_deg={close_heading:.6f}")
    return close_dist, close_heading


def run(track_name: str, mode: str, max_steps: int | None = None):
    _register_local_assets()
    from world.env import EnimiaTrackEnv
    from world import tracks as T
    import numpy as np
    globals()["np"] = np

    track = {"silesia_ring": T.silesia_ring, "autonomous_challenge": T.autonomous_challenge}[track_name]()
    fb = _build_blocks(track, mode)
    def configured_env_config(t, **extra):
        T.single_direction_roads()
        cfg = dict(map_config=dict(type="pg_map_file", config=copy.deepcopy(fb["blocks"]),
                                   lane_width=t["width"], lane_num=1, exit_length=fb["first_length"],
                                   start_position=fb["start"]), traffic_density=0.0, accident_prob=0.0,
                    num_scenarios=1, log_level=50, vehicle_config=dict(vehicle_model="enimia"))
        cfg.update(extra)
        return cfg, fb
    T.env_config = configured_env_config
    from metadrive.component.map.pg_map import PGMap
    original_config_generate = PGMap._config_generate
    def configured_generate(self, blocks_config, parent_node_path, physics_world):
        blocks_config = copy.deepcopy(blocks_config)
        original_config_generate(self, blocks_config, parent_node_path, physics_world)
        # The builder's first block length is already the correct geometric
        # distance to the first arc; change only FirstPGBlock's exit length in
        # min10 mode, as requested, without shifting later blocks.
        if track_name == "silesia_ring" and mode == "min10":
            pass
    PGMap._config_generate = configured_generate
    env = EnimiaTrackEnv(track_name, config={"image_observation": False, "spawn_track_objects": False,
                                              "use_render": False, "horizon": max_steps or 12000})
    try:
        env.reset(seed=0)
        close_dist, close_heading = _describe_blocks(env)
        vehicle = env.vehicle
        limit = max_steps or (12000 if track_name == "silesia_ring" else 4000)
        reason = "max_steps"
        term_info = {}
        for step in range(1, limit + 1):
            lane = vehicle.lane
            lon, lat = lane.local_coordinates(vehicle.position)
            target = lane.position(lon + 4.0, 0.0)
            target_heading = math.atan2(float(target[1] - vehicle.position[1]), float(target[0] - vehicle.position[0]))
            heading_error = _wrap(target_heading - vehicle.heading_theta)
            steer = max(-1.0, min(1.0, 1.4 * heading_error - 0.035 * lat))
            speed_error = (17.0 - float(vehicle.speed_km_h)) / 17.0
            throttle = max(-1.0, min(1.0, 0.7 * speed_error))
            obs, reward, terminated, truncated, info = env.step(np.asarray([steer, throttle], dtype=np.float32))
            if step % 500 == 0:
                print(f"step={step} progress={vehicle.navigation.route_completion * fb['lap_length']:.2f} m "
                      f"position={tuple(float(x) for x in vehicle.position[:2])} lane={vehicle.lane_index} on_lane={vehicle.on_lane}")
            if info.get("out_of_road"):
                reason = "out_of_road"
            elif info.get("arrive_dest"):
                reason = "arrive_dest"
            elif info.get("crash"):
                reason = next((k for k, v in info.items() if k.startswith("crash") and v), "crash")
            elif terminated or truncated:
                reason = next((k for k, v in info.items() if k.startswith("crash") and v), "terminated")
            if terminated or truncated or info.get("arrive_dest") or info.get("out_of_road"):
                term_info = info
                break
        print(f"RESULT track={track_name} mode={mode} first_length={fb['first_length']:.6f} "
              f"lap_length={fb['lap_length']:.6f} arrive_dest={bool(term_info.get('arrive_dest'))} "
              f"route_completion={vehicle.navigation.route_completion:.6f} out_of_road={bool(term_info.get('out_of_road'))} "
              f"step={step} position={tuple(float(x) for x in vehicle.position[:2])} lane={vehicle.lane_index} "
              f"closure_error_m={close_dist:.6f} closure_heading_deg={close_heading:.6f}")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("silesia_ring", "autonomous_challenge"), default="silesia_ring")
    parser.add_argument("--first-straight", choices=("as-is", "min10", "fold"), default="as-is")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    run(args.track, args.first_straight, args.max_steps)


if __name__ == "__main__":
    main()
