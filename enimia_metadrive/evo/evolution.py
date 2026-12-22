"""Elitist (1+lambda) evolution strategy with per-child log-uniform Gaussian mutation."""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from evo.config import EvoConfig


def sample_child_sigmas(
    n_children: int,
    sigma_min: float,
    sigma_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample mutation std devs log-uniformly between sigma_min and sigma_max."""
    if n_children <= 0:
        return np.empty(0, dtype=np.float32)
    s_min = max(1e-8, float(sigma_min))
    s_max = max(s_min, float(sigma_max))
    log_sigmas = rng.uniform(np.log(s_min), np.log(s_max), size=n_children)
    return np.exp(log_sigmas).astype(np.float32)


def mutate_genome(
    parent: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a Gaussian-mutated copy of parent genome (does not modify parent)."""
    noise = rng.normal(0.0, float(sigma), size=parent.shape).astype(np.float32)
    return (parent.astype(np.float32, copy=False) + noise).astype(np.float32)


def next_population(
    best_genome: np.ndarray,
    pop_size: int,
    sigma_min: float,
    sigma_max: float,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Build next generation: index 0 is exact elite copy, 1..pop_size-1 are mutated copies."""
    elite = best_genome.astype(np.float32, copy=True)
    n_children = max(0, pop_size - 1)
    child_sigmas = sample_child_sigmas(n_children, sigma_min, sigma_max, rng)
    population = [elite]
    for sigma in child_sigmas:
        population.append(mutate_genome(elite, float(sigma), rng))
    sigmas_all = np.concatenate([np.asarray([0.0], dtype=np.float32), child_sigmas])
    return population, sigmas_all


class EvolutionState:
    """Tracks best genome, sigma_max stall decay, history CSV, and checkpoints."""

    def __init__(self, cfg: EvoConfig, out_dir: Optional[str] = None) -> None:
        self.cfg = cfg
        # Sanitize out_dir: use provided out_dir or fall back to cfg.out_dir,
        # but strip any trailing garbage that could make the path invalid
        raw_out_dir = (out_dir or cfg.out_dir)
        self.out_dir = raw_out_dir.rstrip(' "\'') if raw_out_dir else (cfg.out_dir or "evo/runs/default")
        self.generation = 0
        self.best_fitness = -float("inf")
        self.best_genome: Optional[np.ndarray] = None
        self.sigma_max = float(cfg.sigma_max)
        self.stall_count = 0
        self.history_path = os.path.join(self.out_dir, "history.csv")
        self.checkpoint_path = os.path.join(self.out_dir, "best_checkpoint.npz")
        self.config_path = os.path.join(self.out_dir, "config.json")

    def prepare_output_dir(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)
        if not os.path.isfile(self.history_path):
            with open(self.history_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["generation", "best", "mean", "sigma_max", "best_child_sigma"])

    def update(
        self,
        population: List[np.ndarray],
        fitnesses: np.ndarray,
        sigmas: np.ndarray,
    ) -> Dict[str, float]:
        """Record generation results, update elite and sigma_max decay."""
        gen_best_idx = int(np.argmax(fitnesses))
        gen_best_fit = float(fitnesses[gen_best_idx])
        gen_mean_fit = float(np.mean(fitnesses))
        best_child_sigma = float(sigmas[gen_best_idx])

        improved = gen_best_fit > self.best_fitness + 1e-6
        if improved or self.best_genome is None:
            self.best_fitness = gen_best_fit
            self.best_genome = population[gen_best_idx].astype(np.float32, copy=True)
            self.stall_count = 0
        else:
            self.stall_count += 1
            if self.stall_count >= self.cfg.stall_patience:
                self.sigma_max = max(
                    self.cfg.sigma_max_floor,
                    self.cfg.sigma_min,
                    self.sigma_max * self.cfg.sigma_decay,
                )
                self.stall_count = 0

        self.save_checkpoint()
        self._append_history(self.generation, self.best_fitness, gen_mean_fit, self.sigma_max, best_child_sigma)

        stats = {
            "generation": float(self.generation),
            "gen_best": gen_best_fit,
            "best": self.best_fitness,
            "mean": gen_mean_fit,
            "sigma_max": self.sigma_max,
            "best_child_sigma": best_child_sigma,
            "improved": 1.0 if improved else 0.0,
        }
        self.generation += 1
        return stats

    def _append_history(
        self,
        generation: int,
        best: float,
        mean: float,
        sigma_max: float,
        best_child_sigma: float,
    ) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        with open(self.history_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [generation, f"{best:.6f}", f"{mean:.6f}", f"{sigma_max:.6f}", f"{best_child_sigma:.6f}"]
            )

    def save_checkpoint(self, path: Optional[str] = None) -> str:
        target = path or self.checkpoint_path
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        np.savez(
            target,
            best_genome=self.best_genome,
            best_fitness=np.asarray(self.best_fitness, dtype=np.float64),
            generation=np.asarray(self.generation, dtype=np.int64),
            sigma_max=np.asarray(self.sigma_max, dtype=np.float64),
            stall_count=np.asarray(self.stall_count, dtype=np.int64),
        )
        return target

    def load_checkpoint(self, path: str) -> None:
        data = np.load(path)
        self.best_genome = data["best_genome"].astype(np.float32)
        self.best_fitness = float(data["best_fitness"])
        self.generation = int(data["generation"]) + 1
        self.sigma_max = float(data["sigma_max"])
        self.stall_count = int(data["stall_count"])
