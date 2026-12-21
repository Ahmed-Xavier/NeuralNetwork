"""Latest-only asynchronous WebSocket publisher; publish() never waits on the viewer."""
from __future__ import annotations

import json
import queue
import threading
from typing import Any

from websockets.sync.client import connect


class SnapshotPublisher:
    def __init__(self, url: str = "ws://127.0.0.1:8765/publish") -> None:
        self.url = url
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._worker, name="enimia-evo-publisher", daemon=True
        )
        self._thread.start()
        self.published = 0
        self.dropped = 0

    def publish(self, snapshot: dict[str, Any] | str) -> None:
        try:
            self._queue.put_nowait(snapshot)
        except queue.Full:
            self.dropped += 1
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(snapshot)
            except queue.Full:
                self.dropped += 1
        self.published += 1

    def _worker(self) -> None:
        ws = None
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if ws is None:
                    ws = connect(
                        self.url,
                        open_timeout=0.25,
                        close_timeout=0.1,
                        ping_interval=None,
                        proxy=None,
                    )
                payload = item if isinstance(item, str) else json.dumps(item, separators=(",", ":"))
                ws.send(payload)
            except Exception:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
                ws = None
                self._stop.wait(0.1)
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def close(self, timeout: float = 0.3) -> None:
        self._stop.set()
        self._thread.join(timeout=timeout)
