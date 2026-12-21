"""Serve the local interactive neural network viewer (localhost only by default)."""
import argparse,json,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from websockets.sync.server import serve
from nn.visualizer.server import SnapshotHub

def main():
    p=argparse.ArgumentParser();p.add_argument("--host",default="127.0.0.1");p.add_argument("--port",type=int,default=8765)
    p.add_argument("--http-port",type=int,default=8766);a=p.parse_args();hub=SnapshotHub()
    html=Path(__file__).with_name("index.html").read_bytes()
    cfg=json.dumps({"ws_port":a.port}).encode("utf-8")
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/config.json"):
                self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(cfg)));self.end_headers();self.wfile.write(cfg)
            else:
                self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Length",str(len(html)));self.end_headers();self.wfile.write(html)
        def log_message(self,*args):pass
    http=ThreadingHTTPServer((a.host,a.http_port),Handler)
    threading.Thread(target=http.serve_forever,daemon=True).start()
    def websocket(connection):
        path=connection.request.path
        if path.startswith("/publish"):
            try:
                for text in connection:
                    try:hub.publish(text)
                    except Exception:continue
            except Exception:pass
        elif path.startswith("/view"):
            q=hub.add_viewer()
            try:
                while True:
                    try:connection.send(q.get(timeout=.5))
                    except Exception as e:
                        if isinstance(e,KeyboardInterrupt): raise
                        if q.empty():continue
                        raise
            except Exception:pass
            finally:hub.remove_viewer(q)
        else:
            try:connection.close(1008,"Use /publish or /view")
            except Exception:pass
    print(f"ENIMIA visualizer: http://{a.host}:{a.http_port}  (publisher ws://{a.host}:{a.port}/publish)",flush=True)
    try:
        with serve(websocket,a.host,a.port,max_size=4*1024*1024,max_queue=1,ping_interval=20) as server:server.serve_forever()
    finally:http.shutdown();http.server_close()
if __name__=="__main__":main()
