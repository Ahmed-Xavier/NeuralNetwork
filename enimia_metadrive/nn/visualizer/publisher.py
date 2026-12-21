"""Latest-only asynchronous WebSocket publisher; publish() never waits on the viewer."""
import json,queue,threading,time
from websockets.sync.client import connect

class SnapshotPublisher:
    def __init__(self,url="ws://127.0.0.1:8765/publish"):
        self.url=url; self._queue=queue.Queue(maxsize=1); self._stop=threading.Event()
        self._thread=threading.Thread(target=self._worker,name="enimia-snapshot-publisher",daemon=True); self._thread.start()
        self.published=0; self.dropped=0
    def publish(self,snapshot):
        try:self._queue.put_nowait(snapshot)
        except queue.Full:
            self.dropped+=1
            try:self._queue.get_nowait()
            except queue.Empty:pass
            try:self._queue.put_nowait(snapshot)
            except queue.Full:self.dropped+=1
        self.published+=1
    def _worker(self):
        ws=None
        while not self._stop.is_set():
            try:item=self._queue.get(timeout=.2)
            except queue.Empty:continue
            try:
                if ws is None: ws=connect(self.url,open_timeout=.25,close_timeout=.1,ping_interval=None,proxy=None)
                ws.send(json.dumps(item,separators=(",",":")))
            except Exception:
                if ws is not None:
                    try:ws.close()
                    except Exception:pass
                ws=None
                # Drop this stale item; the next publisher call carries latest state.
                self._stop.wait(.1)
        if ws is not None:
            try:ws.close()
            except Exception:pass
    def close(self,timeout=.3):
        self._stop.set(); self._thread.join(timeout=timeout)
