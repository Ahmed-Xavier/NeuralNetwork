"""Serve the local interactive ENIMIA neuroevolution live viewer (localhost only)."""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from websockets.sync.server import serve

from evo.viewer.server import SnapshotHub


def run_viewer_server(
    host: str = "127.0.0.1",
    ws_port: int = 8765,
    http_port: int = 8766,
    on_control: Optional[Callable[[dict[str, Any]], None]] = None,
) -> None:
    hub = SnapshotHub(on_control=on_control)
    html = Path(__file__).with_name("index.html").read_bytes()
    cfg = json.dumps({"ws_port": ws_port}).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/config.json"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(cfg)))
                self.end_headers()
                self.wfile.write(cfg)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)

        def log_message(self, *args: Any) -> None:
            pass

    http = ThreadingHTTPServer((host, http_port), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    def websocket(connection: Any) -> None:
        path = connection.request.path
        if path.startswith("/publish"):
            try:
                for text in connection:
                    try:
                        hub.publish(text)
                    except Exception:
                        continue
            except Exception:
                pass
        elif path.startswith("/view"):
            q = hub.add_viewer()

            def _recv_controls() -> None:
                try:
                    for text in connection:
                        hub.handle_control(text)
                except Exception:
                    pass

            threading.Thread(target=_recv_controls, daemon=True).start()
            try:
                while True:
                    try:
                        connection.send(q.get(timeout=0.5))
                    except Exception as exc:
                        if isinstance(exc, KeyboardInterrupt):
                            raise
                        if q.empty():
                            continue
                        raise
            except Exception:
                pass
            finally:
                hub.remove_viewer(q)
        else:
            try:
                connection.close(1008, "Use /publish or /view")
            except Exception:
                pass

    print(
        f"ENIMIA Evo viewer: http://{host}:{http_port}  (publisher ws://{host}:{ws_port}/publish)",
        flush=True,
    )
    try:
        with serve(websocket, host, ws_port, max_size=4 * 1024 * 1024, max_queue=1, ping_interval=20) as server:
            server.serve_forever()
    finally:
        http.shutdown()
        http.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="ENIMIA Evo live viewer server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--http-port", type=int, default=8766)
    a = p.parse_args()
    run_viewer_server(host=a.host, ws_port=a.port, http_port=a.http_port)


if __name__ == "__main__":
    main()
