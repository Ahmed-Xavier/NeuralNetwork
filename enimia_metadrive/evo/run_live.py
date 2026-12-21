"""Launch ENIMIA neuroevolution training together with the browser live viewer.

Usage:
    python -m evo.run_live
    python -m evo.run_live --pop-size 12 --generations 50
    python -m evo.run_live --no-viewer --generations 50
    python -m evo.run_live --resume evo/runs/default/best_checkpoint.npz
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.evolution import EvolutionState, next_population
from evo.network import PolicyNetwork
from evo.train import build_arg_parser, train
from evo.viewer.app import run_viewer_server
from evo.viewer.publisher import SnapshotPublisher
from evo.viewer.snapshot import (
    build_snapshot,
    build_track_geometry,
    encode_weights,
    load_history_csv,
    vector_labels,
)
from evo.worker import WorkerPool


class LiveTelemetryBridge:
    """Drains non-blocking worker queues and publishes compact snapshots at ~15 Hz."""

    def __init__(
        self,
        cfg: EvoConfig,
        telemetry_queue: mp.Queue,
        camera_queue: mp.Queue,
        leader_id_val: Any,
        publisher: SnapshotPublisher,
        history_path: str,
        net_template: PolicyNetwork,
    ) -> None:
        self.cfg = cfg
        self.telemetry_queue = telemetry_queue
        self.camera_queue = camera_queue
        self.leader_id_val = leader_id_val
        self.publisher = publisher
        self.history_path = history_path
        self.net_template = net_template
        self.track = build_track_geometry(cfg.track)
        self.labels = vector_labels(cfg.num_lasers)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._track_sent = False
        self._last_weight_version = -1
        self._pending_weights: Optional[Dict[str, Any]] = None
        self._pending_weight_version = 0
        self._history_dirty = True
        self._lock = threading.Lock()

        self.cars: Dict[int, Dict[str, Any]] = {
            i: {"id": i, "x": 0.0, "y": -15.0, "heading": 0.0, "speed_kmh": 0.0, "alive": True, "score": 0.0}
            for i in range(cfg.pop_size)
        }
        self.generation = 0
        self.best_fitness = 0.0
        self.mean_fitness = 0.0
        self.sigma_max = float(cfg.sigma_max)
        self.leader_payload: Optional[Dict[str, Any]] = None

    def set_best_genome(self, genome: np.ndarray, version: int, best_fitness: float, mean_fitness: float, sigma_max: float) -> None:
        self.net_template.set_genome(genome)
        w = encode_weights(self.net_template)
        with self._lock:
            self._pending_weights = w
            self._pending_weight_version = int(version)
            self.best_fitness = float(best_fitness)
            self.mean_fitness = float(mean_fitness)
            self.sigma_max = float(sigma_max)
            self._history_dirty = True

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="evo-telemetry-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _drain_queues(self) -> None:
        # Drain up to 400 telemetry items per tick so bridge never lags
        for _ in range(400):
            try:
                gen, wid, x, y, hd, spd, score, alive = self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
            if gen > self.generation:
                self.generation = int(gen)
            self.cars[int(wid)] = {
                "id": int(wid),
                "x": float(x),
                "y": float(y),
                "heading": float(hd),
                "speed_kmh": float(spd),
                "alive": bool(alive),
                "score": float(score),
            }

        # Pick leader: highest-scoring alive car, else highest-scoring overall
        alive_cars = [c for c in self.cars.values() if c["alive"]]
        pool = alive_cars if alive_cars else list(self.cars.values())
        leader = max(pool, key=lambda c: c["score"])
        self.leader_id_val.value = int(leader["id"])

        # Drain camera queue keeping only the newest leader payload
        newest_cam = None
        for _ in range(20):
            try:
                newest_cam = self.camera_queue.get_nowait()
            except queue.Empty:
                break
        if newest_cam is not None:
            gen, wid, cam_u8, vec, c1, c2, hid, outs = newest_cam
            self.leader_payload = {
                "id": int(wid),
                "cam_u8": cam_u8,
                "vec": vec,
                "conv1": c1,
                "conv2": c2,
                "hidden": hid,
                "outputs": outs,
            }

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._drain_queues()
            cars_list = [self.cars[i] for i in range(self.cfg.pop_size)]
            lid = int(self.leader_id_val.value)

            with self._lock:
                weights = None
                wver = None
                if self._pending_weights is not None and self._pending_weight_version != self._last_weight_version:
                    weights = self._pending_weights
                    wver = self._pending_weight_version
                    self._last_weight_version = self._pending_weight_version
                send_history = self._history_dirty
                self._history_dirty = False
                best_f = self.best_fitness
                mean_f = self.mean_fitness
                sigma_m = self.sigma_max

            track = None
            if not self._track_sent:
                track = self.track
                self._track_sent = True

            history = load_history_csv(self.history_path) if send_history else None
            snap = build_snapshot(
                generation=self.generation,
                cars=cars_list,
                leader_id=lid,
                best_fitness=best_f,
                mean_fitness=mean_f,
                sigma_max=sigma_m,
                leader_payload=self.leader_payload,
                vec_labels=self.labels,
                track=track,
                weights=weights,
                weight_version=wver,
                history=history,
            )
            self.publisher.publish(snap)
            time.sleep(0.065)  # ~15 Hz


def _wait_for_viewer_and_open(url: str, open_browser: bool, timeout_s: float = 10.0) -> None:
    """Wait until the viewer HTTP server answers /config.json, then optionally open the browser."""
    import urllib.request
    import webbrowser

    deadline = time.perf_counter() + timeout_s
    ready = False
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url + "/config.json", timeout=0.5) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.15)
    if ready:
        print(f"Live viewer ready: {url}", flush=True)
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
    else:
        print(f"[WARNING] Viewer server did not respond within {timeout_s:.0f}s at {url}", flush=True)


def run_live(
    cfg: EvoConfig,
    resume_path: str = "",
    save_samples: bool = False,
    host: str = "127.0.0.1",
    ws_port: int = 8765,
    http_port: int = 8766,
    open_browser: bool = False,
) -> None:
    ctx = mp.get_context("spawn")
    telemetry_queue: mp.Queue = ctx.Queue(maxsize=256)
    camera_queue: mp.Queue = ctx.Queue(maxsize=2)
    leader_id_val = ctx.Value("i", 0)
    pause_event = ctx.Event()
    slow_ms = ctx.Value("i", 0)

    def _on_control(msg: dict[str, Any]) -> None:
        if "pause" in msg:
            if msg["pause"]:
                pause_event.set()
            else:
                pause_event.clear()
        if "slow_ms" in msg:
            slow_ms.value = max(0, min(500, int(msg["slow_ms"])))

    server_thread = threading.Thread(
        target=run_viewer_server,
        kwargs=dict(host=host, ws_port=ws_port, http_port=http_port, on_control=_on_control),
        daemon=True,
    )
    server_thread.start()
    _wait_for_viewer_and_open(f"http://{host}:{http_port}", open_browser=open_browser)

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

    state = EvolutionState(cfg, out_dir=cfg.out_dir)
    state.prepare_output_dir()

    weight_version = 1
    if resume_path:
        state.load_checkpoint(resume_path)
        print(
            f"Resumed from {resume_path}: next_gen={state.generation}, "
            f"best={state.best_fitness:.2f}m, sigma_max={state.sigma_max:.4f}",
            flush=True,
        )
        population, sigmas = next_population(state.best_genome, cfg.pop_size, cfg.sigma_min, state.sigma_max, rng)
    else:
        population = [net_info.init_random(rng) for _ in range(cfg.pop_size)]
        sigmas = np.zeros(cfg.pop_size, dtype=np.float32)

    publisher = SnapshotPublisher(url=f"ws://{host}:{ws_port}/publish")
    bridge = LiveTelemetryBridge(
        cfg=cfg,
        telemetry_queue=telemetry_queue,
        camera_queue=camera_queue,
        leader_id_val=leader_id_val,
        publisher=publisher,
        history_path=state.history_path,
        net_template=net_info,
    )
    bridge.set_best_genome(population[0], weight_version, max(0.0, state.best_fitness), 0.0, state.sigma_max)
    bridge.start()

    pool = WorkerPool(
        cfg,
        telemetry_queue=telemetry_queue,
        camera_queue=camera_queue,
        leader_id=leader_id_val,
        pause_event=pause_event,
        slow_ms=slow_ms,
    )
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
            if stats["improved"] > 0.5 or weight_version == 1:
                weight_version += 1
            bridge.set_best_genome(
                state.best_genome,
                version=weight_version,
                best_fitness=stats["best"],
                mean_fitness=stats["mean"],
                sigma_max=stats["sigma_max"],
            )

            elapsed = time.perf_counter() - gen_t0
            star = " *NEW BEST*" if stats["improved"] > 0.5 else ""
            print(
                f"Gen {gen_idx:03d} | best={stats['best']:6.2f}m (gen={stats['gen_best']:6.2f}m) "
                f"| mean={stats['mean']:6.2f}m | sigma_max={stats['sigma_max']:.4f} "
                f"| spd_max={max_spd:4.1f}km/h | steps={avg_steps:5.0f} | {elapsed:5.2f}s "
                f"| {reason_str}{star}",
                flush=True,
            )
            population, sigmas = next_population(state.best_genome, cfg.pop_size, cfg.sigma_min, state.sigma_max, rng)
            completed += 1
    except KeyboardInterrupt:
        print("\nInterrupted by user; stopping all workers and viewer server...", flush=True)
    finally:
        pool.close()
        bridge.stop()
        publisher.close()
        print(
            f"Done.\n  History   : {os.path.abspath(state.history_path)}\n  Checkpoint: {os.path.abspath(state.checkpoint_path)}",
            flush=True,
        )


def main() -> None:
    ap = build_arg_parser()
    ap.add_argument("--no-viewer", action="store_true", help="Run headless without starting the live viewer server")
    ap.add_argument("--open-browser", action="store_true", help="Open the live viewer URL in the default browser when ready")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=8765)
    ap.add_argument("--http-port", type=int, default=8766)
    args = ap.parse_args()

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
    if args.no_viewer:
        train(cfg, resume_path=args.resume, save_samples=args.save_samples)
    else:
        run_live(
            cfg,
            resume_path=args.resume,
            save_samples=args.save_samples,
            host=args.host,
            ws_port=args.ws_port,
            http_port=args.http_port,
            open_browser=args.open_browser,
        )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
