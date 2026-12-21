"""Local WebSocket snapshot hub with one-slot viewer queues and cached weights."""
import json
import queue
import threading


class SnapshotHub:
    def __init__(self):
        self.lock = threading.Lock()
        self.viewers = set()
        self.latest = None
        self.latest_weights = None
        self.latest_architecture = None

    def publish(self, payload):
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
                if "architecture" in data:
                    self.latest_architecture = data["architecture"]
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

    def add_viewer(self):
        q = queue.Queue(maxsize=1)
        with self.lock:
            self.viewers.add(q)
            if self.latest is not None:
                initial = self.latest
                if self.latest_weights is not None or self.latest_architecture is not None:
                    try:
                        data = json.loads(self.latest)
                        if isinstance(data, dict):
                            if "weights" not in data and self.latest_weights is not None:
                                data["weights"] = self.latest_weights
                            if "architecture" not in data and self.latest_architecture is not None:
                                data["architecture"] = self.latest_architecture
                            initial = json.dumps(data, separators=(",", ":"))
                    except Exception:
                        pass
                q.put_nowait(initial)
        return q

    def remove_viewer(self, q):
        with self.lock:
            self.viewers.discard(q)
