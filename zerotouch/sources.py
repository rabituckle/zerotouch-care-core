"""Nguồn video thống nhất: VIDEO QUAY SẴN (FileSource) và CAMERA ĐIỆN THOẠI / webcam / RTSP (CameraSource).

Mọi nguồn trả về `Frame(image, ts, idx)` với `ts` là thời gian tính bằng giây:
  - FileSource: ts = chỉ số frame / fps của file (không phụ thuộc tốc độ xử lý của máy)
  - CameraSource: ts = thời điểm nhận frame (time.monotonic), thread nền luôn giữ frame MỚI NHẤT
    nên không bị trễ tích lũy khi suy luận chậm hơn camera; tự kết nối lại khi mất luồng.
Cách dùng: `frame = src.read()`; None + `src.ended` = hết video; None + camera = chưa có frame mới."""
import logging
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("zerotouch.sources")

# Giảm trễ cho luồng trực tiếp. KHÔNG áp dụng cho file (có thể làm rơi frame cuối).
LIVE_FFMPEG_OPTIONS = "fflags;nobuffer|flags;low_delay"
_FFMPEG_ENV_LOCK = threading.Lock()
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
_ROTATIONS = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


@dataclass
class Frame:
    image: np.ndarray
    ts: float
    idx: int


def _rotate(img, mode):
    code = _ROTATIONS.get(mode)
    return img if code is None else cv2.rotate(img, code)


def is_live_source(source):
    text = str(source).lower()
    return text.isdigit() or text.startswith(("http://", "https://", "rtsp://", "rtmp://"))


class FileSource:
    live = False

    def __init__(self, path, rotate="none", loop=False):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Không thấy video: {path}")
        self.path, self.rotate, self.loop = path, rotate, loop
        with _FFMPEG_ENV_LOCK:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            self._cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
        if not self._cap.isOpened():
            raise IOError(f"Không mở được video: {path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.dropped = self.reconnects = 0
        self.ended = False
        self._idx = 0
        log.info("Mở video %s: %dx%d, %.2f fps, %d frame", path, *self.size, self.fps, self.frame_count)

    def read(self, timeout=None):
        ok, img = self._cap.read()
        if not ok and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._idx = 0
            ok, img = self._cap.read()
        if not ok or img is None:
            self.ended = True
            return None
        frame = Frame(_rotate(img, self.rotate), self._idx / self.fps, self._idx)
        self._idx += 1
        return frame

    def close(self):
        self._cap.release()


class CameraSource:
    """IP Webcam (http://IP:8080/video), webcam (chỉ số 0,1..), RTSP. Thread nền giữ frame mới nhất."""
    live = True

    def __init__(self, url, rotate="none", reconnect_delay=1.0):
        self.source = int(url) if str(url).isdigit() else url
        self.rotate, self.reconnect_delay = rotate, reconnect_delay
        self.name = "cam"
        self.fps, self.frame_count, self.size = None, None, None
        self.dropped = self.reconnects = 0
        self.ended = False
        self._cond = threading.Condition()
        self._frame = None
        self._id = 0
        self._ts = 0.0
        self._returned = 0
        self._running = True
        self._cap = None
        self._open()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _open(self):
        if isinstance(self.source, int):
            self._cap = cv2.VideoCapture(self.source)
        else:
            with _FFMPEG_ENV_LOCK:
                prev = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                try:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = LIVE_FFMPEG_OPTIONS
                    self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                finally:
                    if prev is None:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    else:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _reader(self):
        failures = 0
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self._reconnect()
                continue
            ok, img = self._cap.read()
            if not ok or img is None:
                failures += 1
                if failures >= 30:
                    failures = 0
                    self._reconnect()
                else:
                    time.sleep(0.02)
                continue
            failures = 0
            with self._cond:
                self._frame, self._ts = img, time.monotonic()
                self._id += 1
                self._cond.notify_all()

    def _reconnect(self):
        if self._cap is not None:
            self._cap.release()
        time.sleep(self.reconnect_delay)
        if self._running:
            self.reconnects += 1
            log.warning("Mất luồng, kết nối lại lần %d: %s", self.reconnects, self.source)
            self._open()

    def read(self, timeout=2.0):
        with self._cond:
            self._cond.wait_for(lambda: self._id != self._returned or not self._running, timeout)
            if self._frame is None or self._id == self._returned:
                return None
            if self._returned:
                self.dropped += self._id - self._returned - 1
            img, ts, idx = self._frame, self._ts, self._id
            self._returned = self._id
        if self.size is None:
            self.size = (img.shape[1], img.shape[0])
        return Frame(_rotate(img, self.rotate), ts, idx)

    def close(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._cap is not None:
            self._cap.release()


class SyntheticSource:
    """Khung đen theo THỜI GIAN ẢO (nhanh, lặp lại được) - dùng với chế độ mô phỏng."""
    live = False

    def __init__(self, width=640, height=480, fps=15.0, duration=60.0, realtime=False):
        self.size, self.fps, self.duration, self.realtime = (width, height), float(fps), duration, realtime
        self.frame_count = int(duration * fps)
        self.name = "sim"
        self.dropped = self.reconnects = 0
        self.ended = False
        self._idx = 0
        self._start = time.monotonic()

    def read(self, timeout=None):
        if self._idx >= self.frame_count:
            self.ended = True
            return None
        ts = self._idx / self.fps
        if self.realtime:
            delay = self._start + ts - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        img = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        cv2.putText(img, "SIMULATION", (10, self.size[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 2)
        frame = Frame(img, ts, self._idx)
        self._idx += 1
        return frame

    def close(self):
        pass


def list_videos(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(VIDEO_EXTS))
