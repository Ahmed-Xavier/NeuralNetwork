"""Compact snapshot encoding for ENIMIA neuroevolution live viewer."""
from __future__ import annotations

import base64
import csv
import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

from evo.network import PolicyNetwork
from world import tracks as T

MAX_MESSAGE_BYTES = 4 * 1024 * 1024


def vector_labels(num_lasers: int = 36) -> List[str]:
    """Ordered labels for the 43-element non-camera input vector."""
    labels = [f"lidar_{i:02d}" for i in range(num_lasers)]
    labels.extend(
        [
            "yaw_rate",
            "lon_accel",
            "lat_accel",
            "speed_norm",
            "steering_norm",
            "gps_x",
            "gps_y",
        ]
    )
    return labels


def build_track_geometry(track_name: str = "autonomous_challenge") -> Dict[str, Any]:
    """Build top-down track centerline + inner/outer road boundaries from world/tracks.py."""
    if track_name == "silesia_ring":
        tr = T.silesia_ring()
    else:
        tr = T.autonomous_challenge()

    width = float(tr["width"])
    hw = width * 0.5
    pts = np.asarray(tr["points"], dtype=np.float64)
    closed = bool(tr.get("closed", True))
    rmax = float(tr.get("rmax", 9.0))

    # Build filleted centerline matching world/tracks.py corners
    n = len(pts)
    seg = [pts[(i + 1) % n] - pts[i] for i in range(n)]
    L = [float(np.linalg.norm(x)) for x in seg]
    hd = [math.atan2(x[1], x[0]) for x in seg]
    wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi
    turn = [wrap(hd[i] - hd[i - 1]) for i in range(n)]

    center: List[List[float]] = []
    for i in range(n):
        th = abs(turn[i])
        if th < math.radians(0.05):
            center.append([round(float(pts[i][0]), 2), round(float(pts[i][1]), 2)])
            continue
        tan_half = math.tan(th / 2.0)
        room = 0.45 * min(L[i - 1], L[i])
        r = min(rmax, room / tan_half)
        t = r * tan_half
        u_prev = seg[i - 1] / max(1e-9, L[i - 1])
        u_next = seg[i] / max(1e-9, L[i])
        p_in = pts[i] - t * u_prev
        p_out = pts[i] + t * u_next
        sign = 1.0 if turn[i] > 0 else -1.0
        n_in = np.array([-u_prev[1] * sign, u_prev[0] * sign])
        arc_center = p_in + r * n_in
        a0 = math.atan2(p_in[1] - arc_center[1], p_in[0] - arc_center[0])
        steps = max(6, int(math.ceil(abs(turn[i]) / math.radians(8))))
        for k in range(steps + 1):
            a = a0 + sign * th * (k / steps)
            px = arc_center[0] + r * math.cos(a)
            py = arc_center[1] + r * math.sin(a)
            center.append([round(float(px), 2), round(float(py), 2)])

    c_arr = np.asarray(center, dtype=np.float64)
    m = len(c_arr)
    outer: List[List[float]] = []
    inner: List[List[float]] = []
    for i in range(m):
        p_prev = c_arr[(i - 1) % m]
        p_next = c_arr[(i + 1) % m]
        tang = p_next - p_prev
        norm = max(1e-9, float(np.linalg.norm(tang)))
        tx, ty = tang[0] / norm, tang[1] / norm
        nx, ny = -ty, tx
        outer.append([round(float(c_arr[i, 0] + hw * nx), 2), round(float(c_arr[i, 1] + hw * ny), 2)])
        inner.append([round(float(c_arr[i, 0] - hw * nx), 2), round(float(c_arr[i, 1] - hw * ny), 2)])

    xs = np.concatenate([outer, inner])[:, 0]
    ys = np.concatenate([outer, inner])[:, 1]
    return {
        "name": tr["name"],
        "width": width,
        "closed": closed,
        "center": center,
        "outer": outer,
        "inner": inner,
        "bounds": {
            "min_x": round(float(xs.min()), 2),
            "max_x": round(float(xs.max()), 2),
            "min_y": round(float(ys.min()), 2),
            "max_y": round(float(ys.max()), 2),
        },
    }


def _round_list(arr: np.ndarray, decimals: int = 3) -> list:
    return np.round(np.asarray(arr, dtype=np.float32), decimals).tolist()


def encode_weights(net: PolicyNetwork, decimals: int = 3) -> Dict[str, Any]:
    """Serialize policy weights compactly for browser rendering (sent only on change)."""
    return {
        "c1_w": _round_list(net.params["c1_w"], decimals),
        "c2_w": _round_list(net.params["c2_w"], decimals),
        "fc1_w": _round_list(net.params["fc1_w"], decimals),
        "fc2_w": _round_list(net.params["fc2_w"], decimals),
        "conv_flat_dim": int(net.conv_flat_dim),
        "vec_dim": int(net.vec_dim),
        "hidden_dim": int(net.hidden_dim),
        "out_dim": int(net.out_dim),
        "genome_size": int(net.genome_size),
    }


def encode_camera_u8(cam_u8: np.ndarray) -> Dict[str, Any]:
    """Base64-encode a (H, W) uint8 grayscale frame."""
    arr = np.ascontiguousarray(cam_u8, dtype=np.uint8)
    return {
        "h": int(arr.shape[0]),
        "w": int(arr.shape[1]),
        "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def load_history_csv(history_path: str) -> List[Dict[str, float]]:
    """Read history.csv written by EvolutionState into JSON-serializable rows."""
    if not history_path or not os.path.isfile(history_path):
        return []
    rows: List[Dict[str, float]] = []
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    {
                        "generation": int(row["generation"]),
                        "best": round(float(row["best"]), 3),
                        "mean": round(float(row["mean"]), 3),
                        "sigma_max": round(float(row["sigma_max"]), 4),
                    }
                )
    except Exception:
        return []
    return rows


def build_snapshot(
    generation: int,
    cars: List[Dict[str, Any]],
    leader_id: int,
    best_fitness: float,
    mean_fitness: float,
    sigma_max: float,
    leader_payload: Optional[Dict[str, Any]] = None,
    vec_labels: Optional[List[str]] = None,
    track: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, Any]] = None,
    weight_version: Optional[int] = None,
    history: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Assemble one compact evolution snapshot dict."""
    alive_count = sum(1 for c in cars if c.get("alive"))
    snap: Dict[str, Any] = {
        "type": "evo_snapshot",
        "generation": int(generation),
        "pop_size": len(cars),
        "alive_count": int(alive_count),
        "best_fitness": round(float(best_fitness), 3),
        "mean_fitness": round(float(mean_fitness), 3),
        "sigma_max": round(float(sigma_max), 4),
        "leader_id": int(leader_id),
        "cars": [
            {
                "id": int(c["id"]),
                "x": round(float(c["x"]), 2),
                "y": round(float(c["y"]), 2),
                "heading": round(float(c["heading"]), 3),
                "speed_kmh": round(float(c["speed_kmh"]), 2),
                "alive": bool(c["alive"]),
                "score": round(float(c["score"]), 2),
            }
            for c in cars
        ],
    }
    if leader_payload is not None:
        cam_u8 = leader_payload["cam_u8"]
        snap["leader"] = {
            "id": int(leader_payload["id"]),
            "camera": encode_camera_u8(cam_u8),
            "conv1": _round_list(leader_payload["conv1"], 2),
            "conv2": _round_list(leader_payload["conv2"], 2),
            "hidden": _round_list(leader_payload["hidden"], 3),
            "vec": _round_list(leader_payload["vec"], 3),
            "vec_labels": vec_labels or vector_labels(max(0, len(leader_payload["vec"]) - 7)),
            "outputs": {
                "steer": round(float(leader_payload["outputs"][0]), 3),
                "target_speed": round(float(leader_payload["outputs"][1]), 3),
                "brake": round(float(leader_payload["outputs"][2]), 3),
            },
        }
    if track is not None:
        snap["track"] = track
    if weights is not None:
        snap["weights"] = weights
        snap["weight_version"] = int(weight_version or 0)
    if history is not None:
        snap["history"] = history
    return snap


def encode_snapshot_json(snapshot: Dict[str, Any]) -> str:
    """Serialize snapshot tightly with no extra whitespace."""
    return json.dumps(snapshot, separators=(",", ":"))
