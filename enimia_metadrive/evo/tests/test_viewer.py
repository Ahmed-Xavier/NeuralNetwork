"""Unit tests for evo live viewer snapshot encoding and non-blocking publisher."""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evo.config import EvoConfig
from evo.network import PolicyNetwork
from evo.viewer.publisher import SnapshotPublisher
from evo.viewer.server import SnapshotHub
from evo.viewer.snapshot import (
    MAX_MESSAGE_BYTES,
    build_snapshot,
    build_track_geometry,
    encode_snapshot_json,
    encode_weights,
    vector_labels,
)


class TestEvoViewer(unittest.TestCase):
    def test_snapshot_encoding_under_limit(self) -> None:
        cfg = EvoConfig()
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

        img = rng.uniform(0.0, 1.0, size=(cfg.cropped_h, cfg.cropped_w)).astype(np.float32)
        vec = rng.normal(0.0, 1.0, size=cfg.vec_input_dim).astype(np.float32)
        outputs, acts = net.forward_with_activations(img, vec)
        cam_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        cars = [
            {"id": i, "x": float(i), "y": -15.0, "heading": 0.0, "speed_kmh": 12.3, "alive": i % 2 == 0, "score": float(10 + i)}
            for i in range(cfg.pop_size)
        ]
        track = build_track_geometry(cfg.track)
        weights = encode_weights(net)
        labels = vector_labels(cfg.num_lasers)
        self.assertEqual(len(labels), cfg.vec_input_dim)

        full_snap = build_snapshot(
            generation=1,
            cars=cars,
            leader_id=0,
            best_fitness=22.0,
            mean_fitness=15.5,
            sigma_max=0.25,
            leader_payload={
                "id": 0,
                "cam_u8": cam_u8,
                "vec": acts["vec"],
                "conv1": acts["conv1"],
                "conv2": acts["conv2"],
                "hidden": acts["hidden"],
                "outputs": outputs,
            },
            vec_labels=labels,
            track=track,
            weights=weights,
            weight_version=1,
            history=[{"generation": 0, "best": 12.0, "mean": 8.0, "sigma_max": 0.25}],
        )
        encoded_full = encode_snapshot_json(full_snap)
        self.assertLess(len(encoded_full.encode("utf-8")), MAX_MESSAGE_BYTES)

        # Verify base64 camera round-trip
        decoded = json.loads(encoded_full)
        cam_bytes = base64.b64decode(decoded["leader"]["camera"]["b64"])
        cam_back = np.frombuffer(cam_bytes, dtype=np.uint8).reshape(cfg.cropped_h, cfg.cropped_w)
        np.testing.assert_array_equal(cam_u8, cam_back)

        # Normal frame without track/weights/history is tiny
        lite_snap = build_snapshot(
            generation=1,
            cars=cars,
            leader_id=0,
            best_fitness=22.0,
            mean_fitness=15.5,
            sigma_max=0.25,
            leader_payload={
                "id": 0,
                "cam_u8": cam_u8,
                "vec": acts["vec"],
                "conv1": acts["conv1"],
                "conv2": acts["conv2"],
                "hidden": acts["hidden"],
                "outputs": outputs,
            },
            vec_labels=labels,
        )
        encoded_lite = encode_snapshot_json(lite_snap)
        self.assertLess(len(encoded_lite.encode("utf-8")), 50_000)

        # Hub caches track/weights/history for late-joining viewers
        hub = SnapshotHub()
        hub.publish(encoded_full)
        hub.publish(encoded_lite)
        vq = hub.add_viewer()
        initial = json.loads(vq.get_nowait())
        self.assertIn("track", initial)
        self.assertIn("weights", initial)
        self.assertIn("history", initial)
        hub.remove_viewer(vq)

    def test_publisher_never_blocks_without_viewer(self) -> None:
        # Use an unused localhost port with nothing listening
        pub = SnapshotPublisher(url="ws://127.0.0.1:18999/publish")
        try:
            t0 = time.perf_counter()
            for i in range(100):
                pub.publish({"type": "evo_snapshot", "generation": i, "cars": []})
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.25, f"publish() blocked for {elapsed:.3f}s")
            self.assertEqual(pub.published, 100)
            self.assertGreater(pub.dropped, 0)
        finally:
            pub.close()


if __name__ == "__main__":
    unittest.main()
