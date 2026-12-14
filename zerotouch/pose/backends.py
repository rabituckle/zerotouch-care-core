"""Hai backend pose: MediaPipe (33 điểm, cho model BiLSTM) và YOLO-Pose (17 điểm COCO).

Cả hai trả về PoseResult hoặc None (không thấy người). `native` giữ nguyên định dạng của backend để ghi log
và chạy lại (replay) chính xác: MediaPipe (33,4) toạ độ 0-1; YOLO (17,4) toạ độ pixel."""
import logging
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger("zerotouch.pose")
MODEL_FILES = {0: "pose_landmarker_lite.task", 1: "pose_landmarker_full.task", 2: "pose_landmarker_heavy.task"}


@dataclass
class PoseResult:
    native: np.ndarray            # (N,4)
    fmt: str                      # "mediapipe" | "coco"
    bbox: Optional[np.ndarray] = None
    box_conf: Optional[float] = None
    n_persons: int = 1


class MediaPipeBackend:
    fmt = "mediapipe"

    def __init__(self, model_dir, complexity=1, det_conf=0.5, track_conf=0.5):
        import mediapipe as mp
        self._mp = mp
        path = os.path.join(model_dir, MODEL_FILES.get(complexity, MODEL_FILES[1]))
        if not os.path.isfile(path):
            lite = os.path.join(model_dir, MODEL_FILES[0])
            if not os.path.isfile(lite):
                raise FileNotFoundError(f"Không thấy model MediaPipe: {path} (copy thư mục models/ từ repo gốc)")
            log.warning("%s không có, dùng bản lite", os.path.basename(path))
            path = lite
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=det_conf, min_tracking_confidence=track_conf)
        self._pl = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
        self._last_ms = -1
        self.params = {"backend": "mediapipe", "model": os.path.basename(path), "det_conf": det_conf,
                       "track_conf": track_conf}
        log.info("MediaPipe PoseLandmarker: %s", self.params)

    def estimate(self, frame_bgr, ts):
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        ms = max(int(ts * 1000), self._last_ms + 1)            # MediaPipe yêu cầu mốc thời gian tăng dần
        self._last_ms = ms
        res = self._pl.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ms)
        if not res.pose_landmarks:
            return None
        lm = res.pose_landmarks[0]
        native = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)
        return PoseResult(native, "mediapipe")

    def close(self):
        try:
            self._pl.close()
        except Exception:
            pass


class YoloBackend:
    fmt = "coco"

    def __init__(self, model="yolov8n-pose.pt", imgsz=640, conf=0.25, device=None):
        from ultralytics import YOLO
        self._model = YOLO(model)
        self.imgsz, self.conf, self.device = imgsz, conf, device or "cpu"
        self.params = {"backend": "yolo_pose", "model": model, "imgsz": imgsz, "conf": conf}
        log.info("YOLO-Pose: %s", self.params)

    def estimate(self, frame_bgr, ts):
        res = self._model.predict(source=frame_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            return None
        xy = res.keypoints.xy.cpu().numpy()
        kc = res.keypoints.conf
        kc = np.ones(xy.shape[:2]) if kc is None else kc.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) == len(xy) else None
        bconf = res.boxes.conf.cpu().numpy() if boxes is not None and getattr(res.boxes, "conf", None) is not None else None
        if boxes is not None:                                   # người lớn nhất khung hình
            i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        else:
            i = 0
        native = np.concatenate([xy[i], np.zeros((17, 1)), kc[i][:, None]], axis=1).astype(np.float32)
        return PoseResult(native, "coco", None if boxes is None else boxes[i],
                          None if bconf is None else float(bconf[i]), n_persons=len(xy))

    def close(self):
        pass


def make_backend(cfg_pose, model_dir):
    name = cfg_pose["backend"]
    if name == "mediapipe":
        return MediaPipeBackend(model_dir, cfg_pose["model_complexity"], cfg_pose["min_detection_confidence"],
                                cfg_pose["min_tracking_confidence"])
    if name == "yolo_pose":
        return YoloBackend(cfg_pose["yolo_model"], cfg_pose["yolo_imgsz"], cfg_pose["yolo_conf"])
    raise ValueError(f"pose.backend không hợp lệ: {name}")
