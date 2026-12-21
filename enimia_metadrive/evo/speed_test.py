"""Benchmark parallel MetaDrive workers with offscreen RGB camera and 2D lidar.

Usage:
    python -m evo.speed_test
    python -m evo.speed_test --workers 4 8 12 16 --steps 300 --out evo/speed_test_results.txt
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _query_gpu() -> Optional[Tuple[float, float, float, float]]:
    """Return (gpu_util_%, mem_util_%, mem_used_mb, mem_total_mb) via nvidia-smi, or None."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        line = out.strip().splitlines()[0]
        parts = [float(x.strip()) for x in line.split(",")]
        if len(parts) == 4:
            return parts[0], parts[1], parts[2], parts[3]
    except Exception:
        pass
    return None


def _worker_fn(
    worker_id: int,
    steps: int,
    barrier: mp.synchronize.Barrier,
    result_queue: mp.Queue,
    cam_w: int,
    cam_h: int,
    crop_top: int,
    num_lasers: int,
) -> None:
    """Run one MetaDrive env with camera + lidar for `steps` steps."""
    # Prevent numpy/OpenMP oversubscription across worker processes
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import numpy as np
    import metadrive.engine.core.engine_core as ec
    _orig_init = ec.init
    ec.init = lambda **kw: _orig_init(**{**kw, "msaa_samples": 0})

    from metadrive.component.sensors.rgb_camera import RGBCamera
    from world.env import EnimiaTrackEnv

    env = EnimiaTrackEnv(
        "autonomous_challenge",
        dict(
            use_render=False,
            manual_control=False,
            image_observation=True,
            stack_size=1,
            norm_pixel=False,
            map_region_size=512,
            show_terrain=False,
            show_skybox=False,
            sensors=dict(rgb_camera=(RGBCamera, cam_w, cam_h)),
            vehicle_config=dict(
                vehicle_model="enimia",
                image_source="rgb_camera",
                lidar=dict(num_lasers=num_lasers, distance=50),
            ),
            spawn_track_objects=False,
            horizon=1000,
            log_level=50,
        ),
    )

    try:
        obs, _ = env.reset(seed=0)
        lidar = env.engine.get_sensor("lidar")
        # Wait until all workers are initialized before starting the timed run
        barrier.wait()

        t0 = time.perf_counter()
        for i in range(steps):
            steer = 0.05 if (i % 40) < 20 else -0.05
            obs, _, terminated, truncated, _ = env.step([steer, 0.5])

            # Grayscale + top-crop (mirrors actual policy input preprocessing)
            rgb = obs["image"][crop_top:, :, :, 0]
            _gray = (
                0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            ).astype(np.float32)

            # 2D lidar scan
            _cloud, _objs = lidar.perceive(
                env.agent,
                physics_world=env.engine.physics_world.dynamic_world,
                num_lasers=num_lasers,
                distance=50,
            )

            if terminated or truncated:
                obs, _ = env.reset(seed=0)

        elapsed = time.perf_counter() - t0
        result_queue.put((worker_id, steps, elapsed, None))
    except Exception as exc:
        try:
            barrier.abort()
        except Exception:
            pass
        result_queue.put((worker_id, 0, 0.0, repr(exc)))
    finally:
        try:
            env.close()
        except Exception:
            pass


def benchmark_workers(
    n_workers: int,
    steps: int,
    cam_w: int = 64,
    cam_h: int = 64,
    crop_top: int = 16,
    num_lasers: int = 240,
) -> Dict[str, object]:
    """Spawn `n_workers` MetaDrive processes and measure throughput + CPU/GPU usage."""
    import psutil

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(n_workers + 1)
    result_queue: mp.Queue = ctx.Queue()

    procs = [
        ctx.Process(
            target=_worker_fn,
            args=(wid, steps, barrier, result_queue, cam_w, cam_h, crop_top, num_lasers),
            daemon=True,
        )
        for wid in range(n_workers)
    ]

    t_init_start = time.perf_counter()
    for p in procs:
        p.start()

    # Wait for all workers to finish env creation + reset
    barrier.wait(timeout=180.0)
    init_time = time.perf_counter() - t_init_start

    t_run_start = time.perf_counter()
    psutil.cpu_percent(interval=None)
    cpu_samples: List[float] = []
    gpu_samples: List[Tuple[float, float, float, float]] = []

    while any(p.is_alive() for p in procs):
        cpu_samples.append(psutil.cpu_percent(interval=0.5))
        g = _query_gpu()
        if g is not None:
            gpu_samples.append(g)

    wall_time = time.perf_counter() - t_run_start
    for p in procs:
        p.join(timeout=10.0)

    results = []
    errors = []
    for _ in range(n_workers):
        wid, done_steps, elapsed, err = result_queue.get(timeout=5.0)
        if err is not None:
            errors.append(f"worker {wid}: {err}")
        else:
            results.append((wid, done_steps, elapsed))

    if errors:
        raise RuntimeError("Worker errors: " + "; ".join(errors))

    per_worker_sps = [s / e for _, s, e in results]
    total_steps = sum(s for _, s, _ in results)
    total_sps = total_steps / wall_time if wall_time > 0 else 0.0

    summary: Dict[str, object] = {
        "workers": n_workers,
        "steps_per_worker": steps,
        "total_steps": total_steps,
        "init_time_s": init_time,
        "wall_time_s": wall_time,
        "mean_worker_sps": statistics.mean(per_worker_sps),
        "total_sps": total_sps,
        "cpu_avg_pct": statistics.mean(cpu_samples) if cpu_samples else float("nan"),
        "cpu_max_pct": max(cpu_samples) if cpu_samples else float("nan"),
        "gpu_avg_pct": statistics.mean(g[0] for g in gpu_samples) if gpu_samples else None,
        "gpu_max_pct": max(g[0] for g in gpu_samples) if gpu_samples else None,
        "gpu_mem_used_mb": max(g[2] for g in gpu_samples) if gpu_samples else None,
        "gpu_mem_total_mb": gpu_samples[0][3] if gpu_samples else None,
    }
    return summary


def format_report(rows: List[Dict[str, object]], cam_w: int, cam_h: int, crop_top: int, num_lasers: int) -> str:
    lines = [
        "ENIMIA MetaDrive Parallel Worker Speed Test",
        f"Camera: RGBCamera {cam_w}x{cam_h} -> cropped grayscale {cam_w}x{cam_h - crop_top} | Lidar: {num_lasers} lasers",
        f"CPU logical cores: {os.cpu_count()}",
        "-" * 105,
        f"{'Workers':>7} | {'Steps/W':>7} | {'Init(s)':>7} | {'Wall(s)':>7} | {'W steps/s':>9} | {'Total steps/s':>13} | {'CPU avg/max':>13} | {'GPU avg/max (VRAM)':>22}",
        "-" * 105,
    ]
    for r in rows:
        cpu_str = f"{r['cpu_avg_pct']:5.1f}/{r['cpu_max_pct']:5.1f}%"
        if r["gpu_avg_pct"] is not None:
            gpu_str = f"{r['gpu_avg_pct']:4.1f}/{r['gpu_max_pct']:4.1f}% ({r['gpu_mem_used_mb']:.0f}/{r['gpu_mem_total_mb']:.0f}MB)"
        else:
            gpu_str = "n/a"
        lines.append(
            f"{r['workers']:>7} | {r['steps_per_worker']:>7} | {r['init_time_s']:>7.2f} | {r['wall_time_s']:>7.2f} | "
            f"{r['mean_worker_sps']:>9.1f} | {r['total_sps']:>13.1f} | {cpu_str:>13} | {gpu_str:>22}"
        )
    lines.append("-" * 105)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark parallel MetaDrive workers with camera + lidar.")
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 8, 12, 16], help="Worker counts to test")
    parser.add_argument("--steps", type=int, default=300, help="Simulation steps per worker")
    parser.add_argument("--out", type=str, default=os.path.join("evo", "speed_test_results.txt"), help="Output text file")
    args = parser.parse_args()

    cam_w, cam_h, crop_top, num_lasers = 64, 64, 16, 240
    rows: List[Dict[str, object]] = []

    for n in args.workers:
        print(f"Running benchmark with {n} workers x {args.steps} steps...", flush=True)
        row = benchmark_workers(n, args.steps, cam_w=cam_w, cam_h=cam_h, crop_top=crop_top, num_lasers=num_lasers)
        rows.append(row)
        print(
            f"  -> {row['mean_worker_sps']:.1f} steps/s/worker, {row['total_sps']:.1f} total steps/s, "
            f"CPU avg {row['cpu_avg_pct']:.1f}%",
            flush=True,
        )

    report = format_report(rows, cam_w, cam_h, crop_top, num_lasers)
    print("\n" + report)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
