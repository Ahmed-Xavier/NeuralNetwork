"""Persistent spawned worker process that owns one MetaDrive environment.

Created once at startup and reused across generations by resetting the env
instead of rebuilding MetaDrive.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.env import action_to_metadrive, make_evo_env, save_gray_png
from evo.network import PolicyNetwork


def _try_put_latest(q: Optional[mp.Queue], item: Any) -> None:
    """Non-blocking put for live viewer telemetry (never slows down workers)."""
    if q is None:
        return
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


def run_episode(
    env: Any,
    net: PolicyNetwork,
    cfg: EvoConfig,
    worker_id: int = 0,
    generation: int = 0,
    telemetry_queue: Optional[mp.Queue] = None,
    camera_queue: Optional[mp.Queue] = None,
    leader_id: Any = None,
    pause_event: Any = None,
    slow_ms: Any = None,
    save_samples_dir: Optional[str] = None,
    max_samples: int = 4,
) -> Dict[str, Any]:
    """Run one full episode on an existing EvoTrackEnv and return fitness + stats."""
    gray, vec, tel = env.reset_evo(seed=0)
    lap_len = env.lap_length
    best_progress = tel["progress_m"]
    steps_since_progress = 0
    saved = 0
    reason = "max_steps"

    sample_steps = {0, 25, 60, 120}
    if save_samples_dir and saved < max_samples:
        save_gray_png(gray, os.path.join(save_samples_dir, f"gen{generation:03d}_w{worker_id:02d}_step000.png"))
        saved += 1

    steps = 0
    max_speed_seen = tel["speed_km_h"]

    for step in range(1, cfg.max_steps + 1):
        if pause_event is not None:
            while pause_event.is_set():
                time.sleep(0.05)

        if slow_ms is not None:
            delay = int(slow_ms.value)
            if delay > 0:
                time.sleep(delay * 0.001)

        is_leader = camera_queue is not None and (leader_id is None or int(leader_id.value) == worker_id)
        if is_leader:
            (steer_out, target_frac, brake_out), acts = net.forward_with_activations(gray, vec)
        else:
            steer_out, target_frac, brake_out = net.forward(gray, vec)
            acts = None

        md_steer, md_accel = action_to_metadrive(
            steer_out,
            target_frac,
            brake_out,
            current_speed_km_h=tel["speed_km_h"],
            max_speed_km_h=cfg.max_speed_km_h,
            speed_kp=cfg.speed_kp,
            brake_threshold=cfg.brake_threshold,
        )
        obs, _, terminated, truncated, info = env.step([md_steer, md_accel])
        gray_next, vec_next, tel = env.extract_obs(obs)
        steps = step

        speed_km_h = tel["speed_km_h"]
        if speed_km_h > max_speed_seen:
            max_speed_seen = speed_km_h

        progress = tel["progress_m"]
        if progress > best_progress + cfg.min_progress_m and progress < lap_len * 1.1:
            best_progress = progress
            steps_since_progress = 0
        elif progress > best_progress:
            best_progress = progress
            steps_since_progress += 1
        else:
            steps_since_progress += 1

        if save_samples_dir and saved < max_samples and step in sample_steps:
            save_gray_png(
                gray_next,
                os.path.join(save_samples_dir, f"gen{generation:03d}_w{worker_id:02d}_step{step:03d}.png"),
            )
            saved += 1

        out_of_road = bool(info.get("out_of_road", False))
        crash = bool(info.get("crash", False))
        arrive = bool(info.get("arrive_dest", False))
        stalled = steps_since_progress >= cfg.no_progress_steps
        alive = not (terminated or truncated or stalled)

        _try_put_latest(
            telemetry_queue,
            (
                generation,
                worker_id,
                tel["x"],
                tel["y"],
                tel["heading"],
                speed_km_h,
                best_progress,
                alive,
            ),
        )
        # Only the current leader sends camera image + CNN/MLP activations
        if is_leader and acts is not None and (step % 2 == 0 or not alive):
            cam_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
            _try_put_latest(
                camera_queue,
                (
                    generation,
                    worker_id,
                    cam_u8,
                    acts["vec"].copy(),
                    acts["conv1"].copy(),
                    acts["conv2"].copy(),
                    acts["hidden"].copy(),
                    acts["outputs"],
                ),
            )

        gray, vec = gray_next, vec_next

        if arrive:
            best_progress = max(best_progress, lap_len)
            reason = "lap_complete"
            break
        if out_of_road:
            reason = "out_of_road"
            break
        if crash:
            reason = "crash"
            break
        if terminated:
            reason = "terminated"
            break
        if stalled:
            reason = "no_progress"
            break
        if truncated:
            reason = "max_steps"
            break

    return {
        "worker_id": worker_id,
        "generation": generation,
        "fitness": float(best_progress),
        "route_completion": float(best_progress / max(1e-3, lap_len)),
        "steps": steps,
        "max_speed_km_h": float(max_speed_seen),
        "reason": reason,
    }


def worker_loop(
    worker_id: int,
    cfg_dict: Dict[str, Any],
    cmd_queue: mp.Queue,
    result_queue: mp.Queue,
    telemetry_queue: Optional[mp.Queue] = None,
    camera_queue: Optional[mp.Queue] = None,
    leader_id: Any = None,
    pause_event: Any = None,
    slow_ms: Any = None,
) -> None:
    """Worker entrypoint: builds MetaDrive once, loops on (cmd, payload) messages."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    cfg = EvoConfig(**cfg_dict)
    net = PolicyNetwork(
        img_h=cfg.cropped_h,
        img_w=cfg.cropped_w,
        vec_dim=cfg.vec_input_dim,
        conv1_filters=cfg.conv1_filters,
        conv2_filters=cfg.conv2_filters,
        hidden_dim=cfg.hidden_dim,
    )
    env = None
    try:
        env = make_evo_env(cfg)
        env.reset_evo(seed=0)
        result_queue.put({"type": "ready", "worker_id": worker_id, "genome_size": net.genome_size})

        while True:
            msg = cmd_queue.get()
            if msg is None or msg.get("cmd") == "close":
                break
            if msg["cmd"] == "eval":
                genome = np.asarray(msg["genome"], dtype=np.float32)
                net.set_genome(genome)
                res = run_episode(
                    env=env,
                    net=net,
                    cfg=cfg,
                    worker_id=worker_id,
                    generation=int(msg.get("generation", 0)),
                    telemetry_queue=telemetry_queue,
                    camera_queue=camera_queue,
                    leader_id=leader_id,
                    pause_event=pause_event,
                    slow_ms=slow_ms,
                    save_samples_dir=msg.get("save_samples_dir"),
                    max_samples=int(msg.get("max_samples", 4)),
                )
                res["type"] = "result"
                result_queue.put(res)
    except Exception as exc:
        result_queue.put({"type": "error", "worker_id": worker_id, "error": repr(exc)})
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


class WorkerPool:
    """Manages persistent spawned MetaDrive worker processes reused across generations."""

    def __init__(
        self,
        cfg: EvoConfig,
        telemetry_queue: Optional[mp.Queue] = None,
        camera_queue: Optional[mp.Queue] = None,
        leader_id: Any = None,
        pause_event: Any = None,
        slow_ms: Any = None,
    ) -> None:
        self.cfg = cfg
        self.ctx = mp.get_context("spawn")
        self.cmd_queues = [self.ctx.Queue() for _ in range(cfg.pop_size)]
        self.result_queue: mp.Queue = self.ctx.Queue()
        self.telemetry_queue = telemetry_queue
        self.camera_queue = camera_queue
        self.leader_id = leader_id
        self.pause_event = pause_event
        self.slow_ms = slow_ms
        self.procs = []
        self.genome_size = 0

    def start(self, timeout_s: float = 180.0) -> None:
        cfg_dict = self.cfg.to_dict()
        for wid in range(self.cfg.pop_size):
            p = self.ctx.Process(
                target=worker_loop,
                args=(
                    wid,
                    cfg_dict,
                    self.cmd_queues[wid],
                    self.result_queue,
                    self.telemetry_queue,
                    self.camera_queue,
                    self.leader_id,
                    self.pause_event,
                    self.slow_ms,
                ),
                daemon=True,
            )
            p.start()
            self.procs.append(p)
            # Stagger worker startup to avoid memory allocation spikes
            # Each MetaDrive worker needs ~300-400MB for map/textures
            if wid < self.cfg.pop_size - 1:
                time.sleep(0.5)

        ready = 0
        while ready < self.cfg.pop_size:
            msg = self.result_queue.get(timeout=timeout_s)
            if msg["type"] == "error":
                raise RuntimeError(f"Worker {msg['worker_id']} failed to start: {msg['error']}")
            if msg["type"] == "ready":
                self.genome_size = int(msg["genome_size"])
                ready += 1

    def evaluate_population(
        self,
        population: list[np.ndarray],
        generation: int,
        save_samples_dir: Optional[str] = None,
        timeout_s: float = 300.0,
    ) -> list[Dict[str, Any]]:
        assert len(population) == self.cfg.pop_size
        for wid, genome in enumerate(population):
            self.cmd_queues[wid].put(
                {
                    "cmd": "eval",
                    "generation": generation,
                    "genome": genome,
                    "save_samples_dir": save_samples_dir if wid == 0 else None,
                    "max_samples": 4,
                }
            )

        results: list[Optional[Dict[str, Any]]] = [None] * self.cfg.pop_size
        received = 0
        while received < self.cfg.pop_size:
            msg = self.result_queue.get(timeout=timeout_s)
            if msg["type"] == "error":
                raise RuntimeError(f"Worker {msg['worker_id']} error: {msg['error']}")
            if msg["type"] == "result":
                results[int(msg["worker_id"])] = msg
                received += 1
        return [r for r in results if r is not None]

    def close(self) -> None:
        if self.pause_event is not None:
            try:
                self.pause_event.clear()
            except Exception:
                pass
        for q in self.cmd_queues:
            try:
                q.put_nowait({"cmd": "close"})
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)
            if p.is_alive():
                try:
                    p.terminate()
                    p.join(timeout=2.0)
                except Exception:
                    pass
            if p.is_alive():
                try:
                    p.kill()
                except Exception:
                    pass
        self.procs.clear()
