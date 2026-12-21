"""Local WebSocket snapshot hub with one-slot viewer queues and cached track/weights/history."""
from __future__ import annotations

import json
import queue
import threading
from typing import Any, Callable, Optional


class SnapshotHub:
    def __init__(self, on_control: Optional[Callable[[dict[str, Any]], None]] = None) -> None:
        self.lock = threading.Lock()
        self.viewers: set[queue.Queue] = set()
        self.latest: Optional[str] = None
        self.latest_weights: Any = None
        self.latest_weight_version: Optional[int] = None
        self.latest_track: Any = None
        self.latest_history: Any = None
        self.on_control = on_control

    def publish(self, payload: str) -> None:
        try:
            data = json.loads(payload)
        except Exception:
            data = None
        with self.lock:
            clients = list(self.viewers)
            self.latest = payload
            if isinstance(data, dict):
                if "weights" in data:
                    self.latest_weights = data["weights"]
                    self.latest_weight_version = data.get("weight_version")
                if "track" in data:
                    self.latest_track = data["track"]
                if "history" in data:
                    self.latest_history = data["history"]
        for q in clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def handle_control(self, text: str) -> None:
        if self.on_control is None:
            return
        try:
            msg = json.loads(text)
            if isinstance(msg, dict) and msg.get("type") == "control":
                self.on_control(msg)
        except Exception:
            pass

    def add_viewer(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=1)
        with self.lock:
            self.viewers.add(q)
            if self.latest is not None:
                initial = self.latest
                if any(x is not None for x in (self.latest_weights, self.latest_track, self.latest_history)):
                    try:
                        data = json.loads(self.latest)
                        if isinstance(data, dict):
                            if "weights" not in data and self.latest_weights is not None:
                                data["weights"] = self.latest_weights
                                data["weight_version"] = self.latest_weight_version
                            if "track" not in data and self.latest_track is not None:
                                data["track"] = self.latest_track
                            if "history" not in data and self.latest_history is not None:
                                data["history"] = self.latest_history
                            initial = json.dumps(data, separators=(",", ":"))
                    except Exception:
                        pass
                q.put_nowait(initial)
        return q

    def remove_viewer(self, q: queue.Queue) -> None:
        with self.lock:
            self.viewers.discard(q)
