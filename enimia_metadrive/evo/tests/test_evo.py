"""Unit tests for evo: genome round-trip, mutation reproducibility, and end-to-end episode."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.env import action_to_metadrive, make_evo_env
from evo.evolution import EvolutionState, mutate_genome, next_population, sample_child_sigmas
from evo.network import PolicyNetwork
from evo.worker import run_episode


class TestNetworkAndGenome(unittest.TestCase):
    def test_genome_round_trip_and_size(self) -> None:
        cfg = EvoConfig()
        net = PolicyNetwork(
            img_h=cfg.cropped_h,
            img_w=cfg.cropped_w,
            vec_dim=cfg.vec_input_dim,
            conv1_filters=cfg.conv1_filters,
            conv2_filters=cfg.conv2_filters,
            hidden_dim=cfg.hidden_dim,
        )
        # Keep total weights in the low thousands
        self.assertGreater(net.genome_size, 500)
        self.assertLess(net.genome_size, 10000)

        rng = np.random.default_rng(123)
        g = rng.normal(0.0, 0.1, size=net.genome_size).astype(np.float32)
        net.set_genome(g)
        g_back = net.get_genome()
        np.testing.assert_array_equal(g, g_back)

        # Forward pass determinism and output bounds
        img = rng.uniform(0.0, 1.0, size=(cfg.cropped_h, cfg.cropped_w)).astype(np.float32)
        vec = rng.normal(0.0, 1.0, size=cfg.vec_input_dim).astype(np.float32)
        out1 = net.forward(img, vec)
        out2 = net.forward(img, vec)
        self.assertEqual(out1, out2)
        self.assertGreaterEqual(out1[0], -1.0)
        self.assertLessEqual(out1[0], 1.0)
        self.assertGreaterEqual(out1[1], 0.0)
        self.assertLessEqual(out1[1], 1.0)
        self.assertGreaterEqual(out1[2], 0.0)
        self.assertLessEqual(out1[2], 1.0)

    def test_wrong_genome_length_raises(self) -> None:
        net = PolicyNetwork()
        with self.assertRaises(ValueError):
            net.set_genome(np.zeros(10, dtype=np.float32))


class TestEvolution(unittest.TestCase):
    def test_mutation_reproducibility_with_seed(self) -> None:
        parent = np.linspace(-1.0, 1.0, 200, dtype=np.float32)

        rng1 = np.random.default_rng(7)
        pop1, sig1 = next_population(parent, pop_size=12, sigma_min=0.005, sigma_max=0.25, rng=rng1)

        rng2 = np.random.default_rng(7)
        pop2, sig2 = next_population(parent, pop_size=12, sigma_min=0.005, sigma_max=0.25, rng=rng2)

        np.testing.assert_array_equal(sig1, sig2)
        self.assertEqual(float(sig1[0]), 0.0)
        for a, b in zip(pop1, pop2):
            np.testing.assert_array_equal(a, b)
        # Elite is exact copy
        np.testing.assert_array_equal(pop1[0], parent)
        # Children differ from parent and have distinct sigmas in range
        self.assertFalse(np.allclose(pop1[1], parent))
        child_sigmas = sig1[1:]
        self.assertTrue(np.all(child_sigmas >= 0.005 - 1e-7))
        self.assertTrue(np.all(child_sigmas <= 0.25 + 1e-7))
        self.assertGreater(len(np.unique(child_sigmas)), 5)

    def test_checkpoint_and_sigma_decay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvoConfig(pop_size=4, out_dir=tmp, stall_patience=2, sigma_max=0.2, sigma_decay=0.5)
            st = EvolutionState(cfg, out_dir=tmp)
            st.prepare_output_dir()
            g = np.ones(10, dtype=np.float32)
            pop = [g, g + 1, g - 1, g + 2]
            sigs = np.array([0.0, 0.01, 0.02, 0.03], dtype=np.float32)

            st.update(pop, np.array([5.0, 1.0, 2.0, 3.0]), sigs)
            self.assertAlmostEqual(st.best_fitness, 5.0)
            self.assertAlmostEqual(st.sigma_max, 0.2)

            # Two stalled generations trigger decay
            st.update(pop, np.array([5.0, 1.0, 2.0, 3.0]), sigs)
            st.update(pop, np.array([4.0, 1.0, 2.0, 3.0]), sigs)
            self.assertAlmostEqual(st.sigma_max, 0.1)

            st2 = EvolutionState(cfg, out_dir=tmp)
            st2.load_checkpoint(st.checkpoint_path)
            self.assertEqual(st2.generation, 3)
            self.assertAlmostEqual(st2.best_fitness, 5.0)
            self.assertAlmostEqual(st2.sigma_max, 0.1)
            np.testing.assert_array_equal(st2.best_genome, g)

    def test_action_mapping_speed_cap_and_brake(self) -> None:
        steer, accel = action_to_metadrive(0.5, 1.0, 0.0, current_speed_km_h=20.5, max_speed_km_h=20.0)
        self.assertEqual(steer, 0.5)
        self.assertLessEqual(accel, 0.0)

        _, brake_accel = action_to_metadrive(0.0, 1.0, 0.9, current_speed_km_h=5.0, max_speed_km_h=20.0)
        self.assertLess(brake_accel, -0.5)


class TestEndToEndEpisode(unittest.TestCase):
    def test_one_episode_runs_end_to_end(self) -> None:
        cfg = EvoConfig(pop_size=1, max_steps=60, no_progress_seconds=3.0)
        net = PolicyNetwork(
            img_h=cfg.cropped_h,
            img_w=cfg.cropped_w,
            vec_dim=cfg.vec_input_dim,
            conv1_filters=cfg.conv1_filters,
            conv2_filters=cfg.conv2_filters,
            hidden_dim=cfg.hidden_dim,
        )
        rng = np.random.default_rng(0)
        net.init_random(rng)
        env = make_evo_env(cfg)
        try:
            res = run_episode(env, net, cfg, worker_id=0, generation=0)
            self.assertGreater(res["steps"], 0)
            self.assertTrue(np.isfinite(res["fitness"]))
            self.assertIn(
                res["reason"],
                {"lap_complete", "out_of_road", "crash", "terminated", "no_progress", "max_steps"},
            )
            # Reusing the same env via reset works cleanly
            res2 = run_episode(env, net, cfg, worker_id=0, generation=1)
            self.assertGreater(res2["steps"], 0)
        finally:
            env.close()

    def test_lane_lines_match_out_of_road_boundary(self) -> None:
        cfg = EvoConfig(pop_size=1, max_steps=100)
        env = make_evo_env(cfg)
        try:
            env.reset_evo(seed=0)
            lane = env.agent.lane
            hw = float(lane.width) * 0.5
            s = lane.length * 0.5
            hd = float(lane.heading_theta_at(s))
            # Drawn white line inner edge is hw - 2*0.20 = 2.60 m; outer edge is hw = 3.00 m
            cases = [
                (0.0, False),
                (hw - 0.50, False),
                (-(hw - 0.50), False),
                (hw - 0.40, True),
                (-(hw - 0.40), True),
                (hw, True),
                (-hw, True),
                (hw + 0.10, True),
                (-(hw + 0.10), True),
            ]
            for lat, expected_out in cases:
                env.reset_evo(seed=0)
                env.agent.set_position(lane.position(s, lat))
                env.agent.set_heading_theta(hd)
                env.agent.set_velocity([0.0, 0.0])
                _, _, terminated, _, info = env.step([0.0, 0.0])
                self.assertEqual(
                    bool(info.get("out_of_road", False)),
                    expected_out,
                    f"lat={lat:+.2f}m: out_of_road={info.get('out_of_road')} expected={expected_out}",
                )
                self.assertEqual(bool(terminated), expected_out)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
