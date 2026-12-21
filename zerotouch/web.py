"""Local IoT dashboard. Run: python -m zerotouch.web"""
import argparse
import asyncio
import copy
import json
import logging
import math
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from zerotouch.config import ROOT, load_config

log = logging.getLogger(__name__)
STATIC = Path(__file__).with_name("web_static")
ALERTS = {"fall_confirmed", "lying_detected", "lying_reminder", "help_requested"}


def now():
    return datetime.now(timezone.utc).isoformat()


class EventStore:
    """Separate schema: does not change the CLI event database."""
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute('''CREATE TABLE IF NOT EXISTS web_events (
            id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, room TEXT NOT NULL,
            type TEXT NOT NULL, source TEXT NOT NULL, confidence REAL,
            video_ts REAL, simulation INTEGER NOT NULL, snapshot TEXT,
            acknowledged_at TEXT, recovered_at TEXT)''')
        self.db.commit()

    def add(self, room, kind, source, confidence=None, video_ts=None, simulation=False, snapshot=None):
        with self.lock:
            cur = self.db.execute('''INSERT INTO web_events
                (timestamp,room,type,source,confidence,video_ts,simulation,snapshot)
                VALUES (?,?,?,?,?,?,?,?)''', (now(), room, kind, source, confidence, video_ts, int(simulation), snapshot))
            self.db.commit()
            return cur.lastrowid

    def recover(self, room, simulation):
        with self.lock:
            self.db.execute("UPDATE web_events SET recovered_at=? WHERE room=? AND simulation=? AND recovered_at IS NULL AND type IN ('fall_confirmed','lying_detected','lying_reminder')", (now(), room, int(simulation)))
            self.db.commit()

    def ack(self, event_id):
        with self.lock:
            cur = self.db.execute("UPDATE web_events SET acknowledged_at=COALESCE(acknowledged_at,?) WHERE id=? AND type IN ('fall_confirmed','lying_detected','lying_reminder','help_requested')", (now(), event_id))
            self.db.commit()
            return cur.rowcount > 0

    def list(self, limit=200, pending=False):
        with self.lock:
            where = "WHERE acknowledged_at IS NULL AND type IN ('fall_confirmed','lying_detected','lying_reminder','help_requested')" if pending else ""
            return [dict(r) for r in self.db.execute(f"SELECT * FROM web_events {where} ORDER BY id DESC LIMIT ?", (limit,))]

    def close(self):
        with self.lock:
            self.db.close()


class StartRequest(BaseModel):
    kind: str = Field(default="sim", pattern="^(sim|camera|video)$")
    source: str = Field(default="0", max_length=2048)
    mode: str = Field(default="both", pattern="^(both|model|posture)$")
    rotate: str = Field(default="none", pattern="^(none|cw|ccw|180)$")
    notify: bool = False


class Monitor:
    def __init__(self, cfg, data_dir):
        self.cfg = cfg
        self.data = Path(data_dir)
        self.data.mkdir(parents=True, exist_ok=True)
        self.store = EventStore(self.data / "dashboard.db")
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.jpeg = {False: None, True: None}
        self.mqtt = None
        self.state = dict(running=False, status="idle", room=cfg["room_id"], kind=None,
                          mode=cfg["alarm"]["mode"], simulation=False, person=False,
                          fsm="NORMAL", posture="unknown", posture_state="normal", score=None, fps=0, infer_ms=0,
                          last_frame=None, error=None, mqtt="disabled", device="unknown",
                          device_seen=None, model_active=False, notify=False)

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def snapshot(self):
        with self.lock:
            state = copy.deepcopy(self.state)
        if state["running"] and state["last_frame"] and time.time() - state["last_frame"] > 5:
            state["status"] = "camera_offline"
            state["person"], state["score"] = False, None
        if state["mqtt"] != "online":
            state["device"] = "unknown"
        state["pending"] = self.store.list(1000, pending=True)
        return state

    def start_mqtt(self):
        n = self.cfg["notify"]
        if not n.get("mqtt_host"):
            return
        try:
            from zerotouch.mqtt import MqttPublisher
            client = MqttPublisher._default("zerotouch-web-" + str(time.time_ns()))
            if n.get("mqtt_username"):
                client.username_pw_set(n["mqtt_username"], n.get("mqtt_password") or None)
            base = f'{n["mqtt_topic_prefix"]}/{self.cfg["room_id"]}'

            def connected(c, userdata, flags, rc, *args):
                ok = not getattr(rc, "is_failure", rc != 0)
                self.update(mqtt="online" if ok else "offline")
                if ok:
                    c.subscribe([(base + "/device/status", 1), (base + "/help", 1), (base + "/ack", 1)])

            def message(c, userdata, msg):
                text = msg.payload.decode("utf-8", errors="replace")
                if msg.topic.endswith("/device/status"):
                    self.update(device=text if text in ("online", "offline") else "unknown", device_seen=now())
                elif not msg.retain and msg.topic.endswith("/help"):
                    try:
                        payload = json.loads(text)
                        if payload.get("event") == "help_requested":
                            self.store.add(self.cfg["room_id"], "help_requested", "esp32")
                    except (ValueError, AttributeError):
                        log.warning("Invalid help message")
                elif not msg.retain and msg.topic.endswith("/ack"):
                    # A physical mute ACK has no incident ID. Never mark caregiver acceptance.
                    self.update(last_device_ack=now())

            client.on_connect = connected
            client.on_disconnect = lambda *args: self.update(mqtt="offline", device="unknown")
            client.on_message = message
            client.reconnect_delay_set(1, 30)
            self.update(mqtt="connecting")
            client.connect_async(n["mqtt_host"], n["mqtt_port"], 30)
            client.loop_start()
            self.mqtt = client
        except Exception:
            log.exception("MQTT monitor unavailable")
            self.update(mqtt="offline")

    def start(self, request):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise HTTPException(409, "Nguồn đang chạy hoặc đang dừng. Vui lòng đợi.")
            path = None
            if request.kind == "video":
                path = (Path(ROOT) / "video" / request.source).resolve()
                if path.parent != (Path(ROOT) / "video").resolve() or not path.is_file():
                    raise HTTPException(400, "Chọn video có sẵn trong thư mục video/.")
            if request.kind == "camera" and not (request.source.isdigit() or request.source.startswith(("http://", "https://", "rtsp://", "rtmp://"))):
                raise HTTPException(400, "Nguồn camera phải là chỉ số webcam hoặc URL luồng.")
            self.stop_event.clear()
            self.jpeg = {False: None, True: None}
            self.update(running=True, status="connecting", error=None, kind=request.kind,
                        mode=request.mode, simulation=request.kind == "sim", person=False,
                        fsm="NORMAL", score=None, posture="unknown", posture_state="normal", fps=0, last_frame=None,
                        notify=request.notify and request.kind != "sim", model_active=False)
            self.thread = threading.Thread(target=self._run, args=(request, path), daemon=True)
            self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.update(status="stopping")

    def _run(self, request, path):
        source = engine = notifier = None
        try:
            import cv2
            from zerotouch.engine import CoreEngine
            from zerotouch.models.stub import StubClassifier
            from zerotouch.notify import build_notifier
            from zerotouch.runner import build_engine, NOTIFY_TYPES
            from zerotouch.sim import SimPose
            from zerotouch.sources import CameraSource, FileSource, SyntheticSource
            from zerotouch.viz import draw_pose
            cfg = copy.deepcopy(self.cfg)
            cfg["alarm"]["mode"] = request.mode
            sim = request.kind == "sim"
            if sim:
                source = SyntheticSource(duration=3600)
                engine = CoreEngine(cfg, SimPose(), StubClassifier())
            else:
                engine = build_engine(cfg)
                source = FileSource(str(path), rotate=request.rotate) if path else CameraSource(request.source, rotate=request.rotate)
            notifier = build_notifier(cfg, str(self.data / "snapshots"), "all" if request.notify and not sim else "console")
            self.update(model_active=engine.use_model)
            started = time.monotonic()
            last_tick = started
            while not self.stop_event.is_set():
                frame = source.read()
                if frame is None:
                    if source.ended:
                        self.update(status="ended")
                        break
                    self.update(status="camera_offline", person=False, score=None)
                    continue
                if not source.live and self.stop_event.wait(max(0, started + frame.ts - time.monotonic())):
                    break
                if not engine.wants(frame.ts):
                    continue
                t0 = time.perf_counter()
                result = engine.process(frame.image, frame.ts, frame.idx)
                infer = (time.perf_counter() - t0) * 1000
                tick = time.monotonic()
                fps = 1 / max(tick - last_tick, 0.001)
                last_tick = tick
                score = result.p_fall
                score = float(score) if score is not None and math.isfinite(float(score)) else None
                annotated = draw_pose(frame.image, result.det17, color=(100, 220, 50))
                images = {}
                for overlay, image in ((False, frame.image), (True, annotated)):
                    h, w = image.shape[:2]
                    if w > 960:
                        image = cv2.resize(image, (960, int(h * 960 / w)))
                    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        images[overlay] = encoded.tobytes()
                with self.lock:
                    self.jpeg.update(images)
                self.update(status="live", last_frame=time.time(), person=result.pose is not None,
                            posture=result.posture_stable, posture_state=result.posture_state, fsm=result.fsm_state, score=score,
                            fps=round(min(fps, 120), 1), infer_ms=round(infer, 1), video_ts=round(frame.ts, 1))
                for event in result.events:
                    snapshot = None
                    if event.is_alert:
                        name = f"{time.time_ns()}.jpg"
                        folder = self.data / "snapshots"
                        folder.mkdir(exist_ok=True)
                        if cv2.imwrite(str(folder / name), annotated):
                            snapshot = name
                    self.store.add(cfg["room_id"], event.type, event.source, event.confidence,
                                   event.ts, sim, snapshot)
                    if event.type in ("recovered", "lying_cleared"):
                        self.store.recover(cfg["room_id"], sim)
                    if event.type in NOTIFY_TYPES:
                        notifier.dispatch(event, frame.image if event.is_alert else None)
        except Exception:
            log.exception("Dashboard pipeline failed")
            self.update(status="error", error="Không mở được nguồn hoặc mô hình. Xem terminal để biết chi tiết.")
        finally:
            for obj in (source, getattr(engine, "backend", None), notifier):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        log.exception("Pipeline cleanup")
            with self.lock:
                if self.stop_event.is_set():
                    self.state["status"] = "stopped"
                self.state.update(running=False, person=False, score=None, fps=0)

    def close(self):
        self.stop()
        if self.thread:
            self.thread.join(8)
        if self.mqtt:
            self.mqtt.disconnect()
            self.mqtt.loop_stop()
        if not self.thread or not self.thread.is_alive():
            self.store.close()


def create_app(cfg=None, data_dir=None, mqtt=True):
    monitor = Monitor(cfg or load_config(), data_dir or Path(ROOT) / "logs" / "web")

    @asynccontextmanager
    async def lifespan(app):
        if mqtt:
            monitor.start_mqtt()
        yield
        await asyncio.to_thread(monitor.close)

    app = FastAPI(title="ZeroTouch Care", lifespan=lifespan)
    app.state.monitor = monitor

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Origin không hợp lệ"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state():
        return monitor.snapshot()

    @app.get("/api/events")
    def events():
        return monitor.store.list(1000)

    @app.post("/api/events/{event_id}/ack")
    def acknowledge(event_id: int):
        if not monitor.store.ack(event_id):
            raise HTTPException(404, "Không tìm thấy cảnh báo")
        return {"ok": True}

    @app.post("/api/start", status_code=202)
    def start(body: StartRequest):
        monitor.start(body)
        return {"ok": True}

    @app.post("/api/stop", status_code=202)
    def stop():
        monitor.stop()
        return {"ok": True}

    @app.get("/api/videos")
    def videos():
        from zerotouch.sources import list_videos
        return [Path(p).name for p in list_videos(str(Path(ROOT) / "video"))]

    @app.get("/api/config")
    def config():
        c = monitor.cfg
        return {"room": c["room_id"], "backend": c["pose"]["backend"], "target_fps": c["timebase"]["target_fps"],
                "alarm": {k: c["alarm"][k] for k in ("confidence_threshold", "persistence_seconds", "stillness_seconds", "dedupe_seconds")},
                "lying_confirm_seconds": c["posture"]["lying_confirm_seconds"]}

    @app.get("/api/frame")
    def frame(pose: bool = True):
        with monitor.lock:
            image = monitor.jpeg[pose]
        if image is None:
            return Response(status_code=204)
        return Response(image, media_type="image/jpeg")

    @app.get("/api/snapshots/{name}")
    def snapshot(name: str):
        path = (monitor.data / "snapshots" / name).resolve()
        if path.parent != (monitor.data / "snapshots").resolve() or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin and urlsplit(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                await ws.send_json(await asyncio.to_thread(monitor.snapshot))
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            pass

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    parser = argparse.ArgumentParser(description="ZeroTouch Care local web dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
