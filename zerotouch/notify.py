"""Gửi cảnh báo: console, âm thanh, MQTT, Telegram + ảnh hiện trường; AlertGate chống gửi trùng khi hai bộ phát hiện cùng báo."""
import logging
import os
import threading
import time
from datetime import datetime, timezone

import cv2
from zerotouch.mqtt import MqttPublisher as MqttSink

log = logging.getLogger("zerotouch.notify")

TITLES = {
    "fall_confirmed": "CANH BAO: PHAT HIEN TE NGA (model BiLSTM) tai {room}!",
    "lying_detected": "CANH BAO: nguoi chuyen tu the {from_posture} sang nam tai {room}!",
    "lying_reminder": "Nguoi van nam tren san tai {room} ({secs:.0f}s).",
    "recovered": "Nguoi da dung day tai {room}.",
    "lying_cleared": "Nguoi da dung day tai {room}.",
    "imminent": "Canh bao som: nguy co nga tai {room}.",
    "impact": "Phat hien va cham tai {room}, dang xac nhan...",
}


def build_payload(event, room_id, snapshot=None, severity=None):
    return {
        "event": event.type, "source": event.source, "room_id": room_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "video_ts": round(event.ts, 3),
        "confidence": None if event.confidence is None else round(float(event.confidence), 3),
        "angle": None if event.angle is None else round(float(event.angle), 1),
        "from_posture": event.from_posture, "lying_seconds": round(float(event.lying_seconds), 1),
        "severity": severity, "snapshot": snapshot,
        "message": TITLES.get(event.type, event.type).format(room=room_id, secs=event.lying_seconds,
                                                              from_posture=event.from_posture or "khong ro"),
    }


class ConsoleSink:
    def send(self, p):
        log.warning("[CANH BAO] %s | nguon=%s | goc=%s | %s", p["message"], p["source"], p["angle"], p["timestamp"])


class SoundSink:
    def send(self, p):
        if p["event"] in ("fall_confirmed", "lying_detected", "lying_reminder"):
            threading.Thread(target=self._beep, daemon=True).start()

    @staticmethod
    def _beep():
        try:
            import winsound
            for _ in range(3):
                winsound.Beep(1200, 300)
                time.sleep(0.1)
        except ImportError:
            print("\a\a\a", end="", flush=True)


class TelegramSink:
    def __init__(self, token, chat_id):
        self.token, self.chat_id = token, chat_id

    def send(self, p):
        threading.Thread(target=self._send, args=(p,), daemon=True).start()

    def _send(self, p):
        import requests
        base = f"https://api.telegram.org/bot{self.token}"
        text = ("\u2705 " if p["event"] in ("recovered", "lying_cleared") else "\u26a0\ufe0f ") + p["message"]
        try:
            if p.get("snapshot") and os.path.isfile(p["snapshot"]):
                with open(p["snapshot"], "rb") as f:
                    requests.post(f"{base}/sendPhoto", data={"chat_id": self.chat_id, "caption": text}, files={"photo": f}, timeout=15)
            else:
                requests.post(f"{base}/sendMessage", data={"chat_id": self.chat_id, "text": text}, timeout=15)
        except Exception as exc:
            log.error("Telegram lỗi gửi: %s", exc)


class AlertGate:
    """Chống gửi trùng: BiLSTM và luật tư thế có thể cùng báo một cú ngã. Cảnh báo đầu tiên trong `dedupe_seconds`
    (tính theo mốc thời gian video) được gửi; các cảnh báo sau vẫn được GHI LOG nhưng không gửi ra ngoài."""

    def __init__(self, dedupe_seconds=30.0):
        self.dedupe = dedupe_seconds
        self._last = -1e12

    def allow(self, event):
        if event.type not in ("fall_confirmed", "lying_detected"):
            return True                      # nhắc lại / đã dậy / cảnh báo sớm: luôn cho qua (không tính vào dedupe)
        if event.ts - self._last < self.dedupe:
            return False
        self._last = event.ts
        return True


class Notifier:
    def __init__(self, sinks, room_id, snapshot_dir=None, dedupe_seconds=30.0):
        self.sinks, self.room_id, self.snapshot_dir = sinks, room_id, snapshot_dir
        self.gate = AlertGate(dedupe_seconds)

    def _snapshot(self, frame):
        if frame is None or not self.snapshot_dir:
            return None
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(self.snapshot_dir, datetime.now().strftime("fall_%Y%m%d_%H%M%S_%f.jpg"))
        return path if cv2.imwrite(path, frame) else None

    def dispatch(self, event, frame=None, severity=None):
        """Trả về (payload, đã_gửi). Luôn tạo payload để ghi log; chỉ gửi ra các kênh nếu qua AlertGate."""
        allowed = self.gate.allow(event)
        snap = self._snapshot(frame) if (allowed and event.type in ("fall_confirmed", "lying_detected")) else None
        payload = build_payload(event, self.room_id, snap, severity)
        payload["sent"] = allowed
        if not allowed:
            log.info("Bỏ qua gửi trùng: %s (%s)", event.type, event.source)
            return payload, False
        for s in self.sinks:
            try:
                s.send(payload)
            except Exception as exc:
                log.error("Kênh %s lỗi: %s", type(s).__name__, exc)
        return payload, True

    def close(self):
        for s in self.sinks:
            if hasattr(s, "close"):
                s.close()


def build_notifier(cfg, snapshot_dir, kind="all"):
    n = cfg["notify"]
    sinks = [ConsoleSink()]
    if kind == "all":
        if n["sound"]:
            sinks.append(SoundSink())
        if n["mqtt_host"]:
            m = MqttSink(n["mqtt_host"], n["mqtt_port"], n["mqtt_topic_prefix"], cfg["room_id"],
                         n["mqtt_username"] or None, n["mqtt_password"] or None)
            m.start()
            sinks.append(m)
        if n["telegram_bot_token"] and n["telegram_chat_id"]:
            sinks.append(TelegramSink(n["telegram_bot_token"], n["telegram_chat_id"]))
    return Notifier(sinks, cfg["room_id"], snapshot_dir, cfg["alarm"]["dedupe_seconds"])
