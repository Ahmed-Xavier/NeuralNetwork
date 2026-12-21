"""Console-only neuroevolution training loop (persistent spawned workers).

Usage:
    python -m evo.train
    python -m evo.train --pop-size 12 --generations 20 --out-dir evo/runs/exp1
    python -m evo.train --resume evo/runs/exp1/best_checkpoint.npz --generations 20
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from typing import Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.evolution import EvolutionState, next_population
from evo.network import PolicyNetwork
from evo.worker import WorkerPool


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Neuroevolution training for ENIMIA MetaDrive (no viewer).")
    ap.add_argument("--pop-size", type=int, default=12)
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigma-min", type=float, default=0.005)
    ap.add_argument("--sigma-max", type=float, default=0.25)
    ap.add_argument("--sigma-decay", type=float, default=0.85)
    ap.add_argument("--stall-patience", type=int, default=5)
    ap.add_argument("--num-lasers", type=int, default=36)
    ap.add_argument("--no-progress-seconds", type=float, default=5.0)
    ap.add_argument("--out-dir", type=str, default="evo/runs/default")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--save-samples", action="store_true", help="Save sample grayscale camera frames from gen 0")
    return ap


def train(
    cfg: EvoConfig,
    resume_path: str = "",
    save_samples: bool = False,
    telemetry_queue: Optional[mp.Queue] = None,
    camera_queue: Optional[mp.Queue] = None,
    stats_queue: Optional[mp.Queue] = None,
) -> EvolutionState:
    rng = np.random.default_rng(cfg.seed)
    net_info = PolicyNetwork(
        img_h=cfg.cropped_h,
        img_w=cfg.cropped_w,
        vec_dim=cfg.vec_input_dim,
        conv1_filters=cfg.conv1_filters,
        conv2_filters=cfg.conv2_filters,
        hidden_dim=cfg.hidden_dim,
    )
    print(net_info.describe(), flush=True)
    print(
        f"Config: pop_size={cfg.pop_size}, track={cfg.track}, max_speed={cfg.max_speed_km_h} km/h, "
        f"max_steps={cfg.max_steps}, no_progress={cfg.no_progress_seconds}s ({cfg.no_progress_steps} steps)",
        flush=True,
    )

    state = EvolutionState(cfg, out_dir=cfg.out_dir)
    state.prepare_output_dir()

    if resume_path:
        state.load_checkpoint(resume_path)
        print(
            f"Resumed from {resume_path}: next_gen={state.generation}, "
            f"best={state.best_fitness:.2f} m, sigma_max={state.sigma_max:.4f}",
            flush=True,
        )
        base_genome = state.best_genome
        population, sigmas = next_population(base_genome, cfg.pop_size, cfg.sigma_min, state.sigma_max, rng)
    else:
        population = [net_info.init_random(rng) for _ in range(cfg.pop_size)]
        sigmas = np.zeros(cfg.pop_size, dtype=np.float32)

    pool = WorkerPool(cfg, telemetry_queue=telemetry_queue, camera_queue=camera_queue)
    t_start = time.perf_counter()
    print(f"Starting {cfg.pop_size} persistent MetaDrive workers...", flush=True)
    pool.start()
    print(f"Workers ready in {time.perf_counter() - t_start:.2f}s (genome_size={pool.genome_size:,}).", flush=True)

    samples_dir = os.path.join(cfg.out_dir, "samples") if save_samples else None

    try:
        completed = 0
        while cfg.generations == 0 or completed < cfg.generations:
            gen_t0 = time.perf_counter()
            gen_idx = state.generation
            results = pool.evaluate_population(
                population,
                generation=gen_idx,
                save_samples_dir=samples_dir if gen_idx == 0 else None,
            )
            fitnesses = np.asarray([r["fitness"] for r in results], dtype=np.float32)
            max_spd = max(r["max_speed_km_h"] for r in results)
            avg_steps = float(np.mean([r["steps"] for r in results]))
            reasons: dict[str, int] = {}
            for r in results:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            reason_str = ", ".join(f"{k}:{v}" for k, v in sorted(reasons.items()))

            stats = state.update(population, fitnesses, sigmas)
            elapsed = time.perf_counter() - gen_t0
            star = " *NEW BEST*" if stats["improved"] > 0.5 else ""
            print(
                f"Gen {gen_idx:03d} | best={stats['best']:6.2f}m (gen={stats['gen_best']:6.2f}m) "
                f"| mean={stats['mean']:6.2f}m | sigma_max={stats['sigma_max']:.4f} "
                f"| spd_max={max_spd:4.1f}km/h | steps={avg_steps:5.0f} | {elapsed:5.2f}s "
                f"| {reason_str}{star}",
                flush=True,
            )
            if stats_queue is not None:
                try:
                    stats_queue.put_nowait(stats)
                except Exception:
                    pass

            population, sigmas = next_population(state.best_genome, cfg.pop_size, cfg.sigma_min, state.sigma_max, rng)
            completed += 1
    except KeyboardInterrupt:
        print("\nInterrupted by user; stopping all workers...", flush=True)
    finally:
        pool.close()
        print(f"Done.\n  History   : {os.path.abspath(state.history_path)}\n  Checkpoint: {os.path.abspath(state.checkpoint_path)}", flush=True)

    return state


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = EvoConfig(
        pop_size=args.pop_size,
        generations=args.generations,
        max_steps=args.max_steps,
        seed=args.seed,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        sigma_decay=args.sigma_decay,
        stall_patience=args.stall_patience,
        num_lasers=args.num_lasers,
        no_progress_seconds=args.no_progress_seconds,
        out_dir=args.out_dir,
    )
    train(cfg, resume_path=args.resume, save_samples=args.save_samples)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
