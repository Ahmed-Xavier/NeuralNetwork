"""Tests for live PPO neural network visualizer extraction, transport, and integration."""
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from websockets.sync.server import serve

from nn.config import PPOConfig
from nn.environment import EnimiaRLEnv
from nn.evaluate import evaluate
from nn.train import train
from nn.visualizer.publisher import SnapshotPublisher
from nn.visualizer.server import SnapshotHub
from nn.visualizer.snapshot import (
    MAP_LABELS,
    VEHICLE_LABELS,
    WAYPOINT_LABELS,
    extract_snapshot,
)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestVisualizerExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = DummyVecEnv([lambda: EnimiaRLEnv(max_episode_steps=20)])
        cls.model = PPO(
            "MultiInputPolicy",
            cls.env,
            n_steps=8,
            batch_size=4,
            n_epochs=1,
            policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
            seed=7,
            device="cpu",
        )

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_architecture_activations_weights_and_labels(self):
        obs = self.env.reset()
        raw_obs = {k: v[0] for k, v in obs.items()}
        snap, digest = extract_snapshot(self.model, raw_obs, sequence=1, step=0)

        # Observation mapping & dimensions
        self.assertEqual(len(snap["input"]), 29)
        self.assertEqual(
            snap["input_labels"],
            MAP_LABELS + VEHICLE_LABELS + WAYPOINT_LABELS,
        )
        self.assertEqual(len(snap["observation_groups"]["vehicle"]), 11)
        self.assertEqual(len(snap["observation_groups"]["map_lookahead"]), 10)
        self.assertEqual(len(snap["observation_groups"]["waypoint_guidance"]), 8)

        # Actor & critic hidden dimensions
        self.assertEqual([len(h) for h in snap["actor_hidden"]], [128, 128])
        self.assertEqual([len(h) for h in snap["critic_hidden"]], [128, 128])
        self.assertEqual(len(snap["policy_mean"]), 2)
        self.assertEqual(len(snap["deterministic_action"]), 2)

        # Exact match with model.predict(..., deterministic=True)
        expected_action, _ = self.model.predict(raw_obs, deterministic=True)
        np.testing.assert_allclose(
            snap["deterministic_action"], expected_action, atol=1e-6
        )

        # Exact match with actual PyTorch weights
        self.assertTrue(snap["weights_changed"])
        w_actor_0 = np.asarray(snap["weights"]["actor"][0]["weight"])
        self.assertEqual(w_actor_0.shape, (128, 29))
        np.testing.assert_allclose(
            w_actor_0,
            self.model.policy.mlp_extractor.policy_net[0].weight.detach().numpy(),
            atol=1e-6,
        )

        # Weight caching when unchanged
        snap2, digest2 = extract_snapshot(
            self.model, raw_obs, sequence=2, step=1, weight_digest=digest
        )
        self.assertEqual(digest2, digest)
        self.assertFalse(snap2["weights_changed"])
        self.assertNotIn("weights", snap2)

        # JSON round-trip
        encoded = json.dumps(snap)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["sequence"], 1)

    def test_actor_and_critic_never_mixed(self):
        obs = self.env.reset()
        raw_obs = {k: v[0] for k, v in obs.items()}
        snap_before, _ = extract_snapshot(self.model, raw_obs, sequence=1, step=0)

        with torch.no_grad():
            self.model.policy.mlp_extractor.value_net[0].weight.add_(1.0)
        snap_after, digest_after = extract_snapshot(
            self.model, raw_obs, sequence=2, step=1
        )
        with torch.no_grad():
            self.model.policy.mlp_extractor.value_net[0].weight.sub_(1.0)

        np.testing.assert_allclose(
            snap_before["actor_hidden"][0], snap_after["actor_hidden"][0], atol=1e-6
        )
        np.testing.assert_allclose(
            snap_before["policy_mean"], snap_after["policy_mean"], atol=1e-6
        )
        self.assertNotAlmostEqual(
            snap_before["critic_value"], snap_after["critic_value"], places=4
        )
        self.assertTrue(snap_after["weights_changed"])
        self.assertIsNotNone(digest_after)


class TestVisualizerTransport(unittest.TestCase):
    def test_hub_latest_only_and_bounded_queue(self):
        hub = SnapshotHub()
        q_slow = hub.add_viewer()
        for i in range(10):
            hub.publish(json.dumps({"seq": i}))
        self.assertEqual(q_slow.qsize(), 1)
        self.assertEqual(json.loads(q_slow.get_nowait())["seq"], 9)

        # New viewer gets latest immediately (with cached weights/architecture merged) and can reconnect
        hub.publish(json.dumps({"seq": 10, "weights": {"actor": []}, "architecture": {"policy_class": "Test"}}))
        hub.publish(json.dumps({"seq": 11}))
        q_new = hub.add_viewer()
        merged = json.loads(q_new.get_nowait())
        self.assertEqual(merged["seq"], 11)
        self.assertIn("weights", merged)
        self.assertIn("architecture", merged)
        hub.remove_viewer(q_new)
        hub.remove_viewer(q_slow)

    def test_publisher_non_blocking_and_reconnects(self):
        # Publish when no server is running: must not block or crash
        port = _free_port()
        pub = SnapshotPublisher(url=f"ws://127.0.0.1:{port}/publish")
        t0 = time.perf_counter()
        for i in range(25):
            pub.publish({"sequence": i, "step": i})
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.2)
        self.assertEqual(pub.published, 25)
        self.assertGreaterEqual(pub.dropped, 1)

        # Now start a real WebSocket hub on that port and verify reconnection
        hub = SnapshotHub()
        viewer_q = hub.add_viewer()

        def handler(conn):
            if conn.request.path.startswith("/publish"):
                for msg in conn:
                    hub.publish(msg)

        with serve(handler, "127.0.0.1", port, max_size=4 * 1024 * 1024) as srv:
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                received = None
                for i in range(100, 140):
                    pub.publish({"sequence": i, "step": i})
                    try:
                        msg = json.loads(viewer_q.get(timeout=0.05))
                        received = msg
                        if msg["sequence"] >= 100:
                            break
                    except queue.Empty:
                        continue
                self.assertIsNotNone(received)
                self.assertGreaterEqual(received["sequence"], 100)
            finally:
                srv.shutdown()
                pub.close()


class TestVisualizerIntegration(unittest.TestCase):
    def test_train_and_evaluate_with_visualize_preserve_behavior(self):
        port = _free_port()
        hub = SnapshotHub()
        received = []

        def handler(conn):
            if conn.request.path.startswith("/publish"):
                for msg in conn:
                    received.append(json.loads(msg))
                    hub.publish(msg)

        with serve(handler, "127.0.0.1", port, max_size=4 * 1024 * 1024) as srv:
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = PPOConfig(
                        learning_rate=3e-4,
                        n_steps=8,
                        batch_size=4,
                        n_epochs=1,
                        gamma=0.99,
                        gae_lambda=0.95,
                        ent_coef=0.0,
                        net_arch=(16,),
                        n_envs=1,
                        max_episode_steps=16,
                    )
                    run = train(
                        total_timesteps=8,
                        seed=11,
                        output_dir=tmp,
                        run_name="vis_smoke",
                        n_envs=1,
                        save_freq=100,
                        eval_freq=100,
                        eval_episodes=1,
                        config=cfg,
                        device="cpu",
                        visualize=True,
                        visualize_fps=20.0,
                        visualize_url=f"ws://127.0.0.1:{port}/publish",
                    )
                    time.sleep(0.25)
                    train_count = len(received)
                    self.assertGreaterEqual(train_count, 1)
                    self.assertIn("weights", received[0])

                    model_path = run / "vis_smoke_final.zip"
                    res_plain = evaluate(model_path, seeds=(200,), max_episode_steps=12, visualize=False)
                    res_vis = evaluate(
                        model_path,
                        seeds=(200,),
                        max_episode_steps=12,
                        visualize=True,
                        visualize_fps=20.0,
                        visualize_url=f"ws://127.0.0.1:{port}/publish",
                    )
                    time.sleep(0.25)
                    self.assertEqual(res_plain, res_vis)
                    self.assertGreater(len(received), train_count)
                    eval_snaps = [s for s in received if s.get("phase") == "evaluation"]
                    self.assertGreaterEqual(len(eval_snaps), 1)
            finally:
                srv.shutdown()


if __name__ == "__main__":
    unittest.main()
