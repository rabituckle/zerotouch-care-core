"""CoreEngine: keypoint/ảnh -> đặc trưng -> BiLSTM + FSM  VÀ  luật đứng/ngồi/nằm -> sự kiện.

Hai cổng vào:
  process(frame, ts, idx)                    ảnh BGR (tự lấy mẫu về 15 fps theo thời gian, chạy pose)
  process_pose(pose, ts, idx, frame_size)     đã có keypoint (dùng cho replay/mô phỏng, KHÔNG lấy mẫu lại)
Engine không làm I/O (hiển thị, ghi file, gửi thông báo): việc đó thuộc về runner."""
import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from zerotouch.alarm.fsm import AlarmFSM, FallState
from zerotouch.alarm.severity import SeverityAssessor
from zerotouch.features.calibration import BaselineCalibrator
from zerotouch.features.extractor import FeatureExtractor
from zerotouch.features.window import SlidingWindow
from zerotouch.pose.convert import to_det17
from zerotouch.pose.smoothing import KeypointSmoother
from zerotouch.posture import PostureAlert, PostureResult
from zerotouch.timebase import TickSampler

log = logging.getLogger("zerotouch.engine")
ALERT_TYPES = ("fall_confirmed", "lying_detected", "lying_reminder")
STATE_EVENT = {FallState.IMMINENT: "imminent", FallState.IMPACT_DETECTED: "impact",
               FallState.FALL_CONFIRMED: "fall_confirmed", FallState.RECOVERED: "recovered"}


@dataclass
class Event:
    type: str                       # imminent | impact | fall_confirmed | recovered | lying_detected | lying_reminder | lying_cleared
    source: str                     # "model" | "posture"
    ts: float
    confidence: Optional[float] = None
    from_posture: Optional[str] = None
    angle: Optional[float] = None
    lying_seconds: float = 0.0
    details: dict = field(default_factory=dict)

    @property
    def is_alert(self):
        return self.type in ALERT_TYPES


@dataclass
class TickResult:
    ts: float
    idx: int
    pose: Optional[object] = None           # PoseResult
    det17: Optional[dict] = None
    features: Optional[np.ndarray] = None   # (15,) thô, trước chuẩn hoá
    p_fall: Optional[float] = None
    p_smooth: float = 0.0
    fsm_state: str = "NORMAL"
    window_fill: int = 0
    model_active: bool = False
    posture_raw: PostureResult = field(default_factory=PostureResult)
    posture_stable: str = "unknown"
    posture_state: str = "normal"
    events: List[Event] = field(default_factory=list)
    severity: Optional[tuple] = None        # (event_ref_ts, severity, meta) khi vừa chốt mức độ


class CoreEngine:
    def __init__(self, cfg, backend=None, classifier=None):
        self.cfg = cfg
        tb, alarm, feat, pose_cfg = cfg["timebase"], cfg["alarm"], cfg["features"], cfg["pose"]
        self.mode = alarm["mode"]
        if self.mode not in ("model", "posture", "both"):
            raise ValueError(f"alarm.mode không hợp lệ: {self.mode}")
        self.backend, self.classifier = backend, classifier
        self.fmt = backend.fmt if backend is not None else ("mediapipe" if pose_cfg["backend"] == "mediapipe" else "coco")
        self.fps = float(tb["target_fps"])
        self.max_dt = float(tb["max_dt_seconds"])
        self.sampler = TickSampler(self.fps)

        want_model = self.mode in ("model", "both")
        self.use_model = want_model and classifier is not None and self.fmt == "mediapipe"
        if want_model and not self.use_model:
            why = "chưa nạp model" if classifier is None else f"backend pose '{self.fmt}' không tương thích với model BiLSTM (cần mediapipe)"
            log.warning("Tắt nhánh BiLSTM: %s. Chỉ chạy luật tư thế.", why)
        self.use_posture = self.mode in ("posture", "both") or not self.use_model

        self.extractor = FeatureExtractor(keypoint_format="mediapipe",
                                          confidence_threshold=pose_cfg["keypoint_confidence_threshold"])
        self.window = SlidingWindow(window_size=feat["window_size"], num_features=FeatureExtractor.NUM_FEATURES)
        sm = pose_cfg["smoothing"]
        self.smoother = KeypointSmoother(33, self.fps, sm["min_cutoff"], sm["beta"], sm["d_cutoff"]) if sm["enabled"] and self.fmt == "mediapipe" else None
        cal = feat["calibration"]
        self.calibrator = BaselineCalibrator(cal["indices"], max(2, int(cal["warmup_seconds"] * self.fps)), cal["k"], cal["min_std"]) if cal["enabled"] else None
        self.fsm = AlarmFSM(alarm["confidence_threshold"], alarm["warning_threshold"], alarm["persistence_seconds"],
                            alarm["cooldown_seconds"], alarm["stillness_seconds"], alarm["recovered_hold_seconds"],
                            alarm["ema_alpha"], self.fps, alarm["lost_counts_as_still"], alarm["lost_hold_seconds"],
                            alarm.get("upright_grace_seconds", 0.5))
        self.upright_deg = float(alarm["upright_torso_deg"])
        p = cfg["posture"]
        self.posture = PostureAlert(
            lying_angle=p["lying_angle_deg"], standing_ratio=p["stand_ratio"], sitting_ratio=p["sit_ratio"],
            knee_ratio=p["knee_ratio"], knee_sit_ratio=p["knee_sit_ratio"], kp_conf_min=p["kp_conf_min"],
            smooth_seconds=p["smooth_seconds"], lying_confirm_seconds=p["lying_confirm_seconds"],
            recover_seconds=p["recover_seconds"], reminder_seconds=p["reminder_seconds"], lost_seconds=p["lost_seconds"],
            prior_upright_seconds=p["prior_upright_seconds"], alert_if_lying_at_start=p["alert_if_lying_at_start"])
        sv = alarm["severity"]
        self.severity = SeverityAssessor(sv["motion_threshold"], sv["history_frames"], sv["severe_seconds"],
                                         sv["minor_seconds"], sv["assessment_timeout_seconds"]) if sv["enabled"] and self.use_model else None
        self.reset()

    def params(self):
        return {"mode": self.mode, "use_model": self.use_model, "use_posture": self.use_posture, "fmt": self.fmt,
                "fps": self.fps, "fsm": self.fsm.params(), "posture": self.posture.params(),
                "classifier": getattr(self.classifier, "params", None)}

    def reset(self):
        self.sampler.reset()
        self.window.reset()
        self.fsm.reset()
        self.posture.reset()
        for obj in (self.smoother, self.calibrator, self.severity):
            if obj is not None:
                obj.reset()
        self._prev_kp = None
        self._prev_vel = float("nan")
        self._last_ts = None
        self._last_person_ts = None
        self._fsm_prev = FallState.NORMAL

    # ---------------------------------------------------------------- cổng vào
    def wants(self, ts):
        """True nếu frame ở thời điểm `ts` thuộc nhịp lấy mẫu (để runner bỏ qua việc chạy pose ở các frame thừa)."""
        return self.sampler.accept(ts)

    def process(self, frame, ts, idx):
        if self.backend is None:
            raise RuntimeError("CoreEngine không có backend pose; dùng process_pose()")
        h, w = frame.shape[:2]
        pose = self.backend.estimate(frame, ts)
        return self.process_pose(pose, ts, idx, (w, h))

    @staticmethod
    def _quantize(pose):
        """Làm tròn đúng độ chính xác ghi trong keypoints.csv để `replay` cho kết quả GIỐNG HỆT lần chạy gốc."""
        if pose is None:
            return None
        q = np.asarray(pose.native, dtype=np.float64).copy()
        q[:, :3] = np.round(q[:, :3], 5)
        q[:, 3] = np.round(q[:, 3], 4)
        bbox = None if pose.bbox is None else np.round(np.asarray(pose.bbox, dtype=np.float64), 1)
        bc = None if pose.box_conf is None else round(float(pose.box_conf), 3)
        return type(pose)(q.astype(np.float32), pose.fmt, bbox, bc, pose.n_persons)

    def process_pose(self, pose, ts, idx, frame_size):
        w, h = frame_size
        ts = round(float(ts), 4)
        pose = self._quantize(pose)
        dt = None if self._last_ts is None else ts - self._last_ts
        self._last_ts = ts
        res = TickResult(ts=ts, idx=idx, pose=pose)

        det17 = None if pose is None else to_det17(pose.native, pose.fmt, w, h, pose.bbox, pose.box_conf)
        res.det17 = det17
        if pose is not None:
            self._last_person_ts = ts

        # --- nhánh luật đứng / ngồi / nằm
        if self.use_posture:
            pe = self.posture.update(det17, ts)
            res.posture_raw, res.posture_stable, res.posture_state = self.posture.raw, self.posture.posture, self.posture.state
            if pe is not None:
                res.events.append(Event(pe.type, "posture", ts, None, pe.from_posture, pe.angle, pe.lying_seconds))

        # --- nhánh BiLSTM
        if self.use_model:
            self._model_tick(pose, ts, dt, res)
        res.fsm_state = self.fsm.state.name
        res.p_smooth = self.fsm.smoothed
        res.window_fill = self.window.current_size
        return res

    # ---------------------------------------------------------------- nhánh model
    def _model_tick(self, pose, ts, dt, res):
        kp = None if pose is None else pose.native
        if kp is not None and self.smoother is not None:
            kp = self.smoother.smooth(kp)
        sev_kp = kp
        if kp is None:
            self._prev_kp, self._prev_vel = None, float("nan")
            if self._last_person_ts is not None and ts - self._last_person_ts > 3.0:
                self.window.reset()                                  # mất người quá lâu: bắt đầu cửa sổ mới
            self.fsm.no_person(ts)
        else:
            use_dt = dt if (dt is not None and 0 < dt <= self.max_dt) else 1.0 / self.fps
            prev = self._prev_kp if (dt is not None and dt <= self.max_dt) else None
            feats = self.extractor.extract(kp, prev_keypoints=prev, dt=use_dt, prev_velocity=self._prev_vel)
            self._prev_vel = float(feats[3])                         # giữ NaN như lúc huấn luyện (extract_sequence)
            self._prev_kp = kp
            feats = np.nan_to_num(feats, nan=0.0)
            if self.calibrator is not None:
                self.calibrator.observe(feats)
                feats = self.calibrator.apply(feats)
            self.window.push(feats)
            res.features = feats.copy()
            if self.window.is_ready:
                res.p_fall = self.classifier.predict(self.window.get_array())
                res.model_active = True
                self.fsm.update(ts, res.p_fall, bool(feats[0] < self.upright_deg))

        state = self.fsm.state
        if state != self._fsm_prev:
            name = STATE_EVENT.get(state)
            if name:
                res.events.append(Event(name, "model", ts, self.fsm.smoothed if name != "fall_confirmed" else self.fsm.peak))
            self._fsm_prev = state
        if self.severity is not None:
            if any(e.type == "fall_confirmed" for e in res.events):
                self.severity.start(ts, ts)
            done = self.severity.update(ts, sev_kp, state)
            if done is not None:
                res.severity = done
