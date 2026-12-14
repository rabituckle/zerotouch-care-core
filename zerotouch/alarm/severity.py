"""Đánh giá mức độ sau ngã (SEVERE / MODERATE / MINOR) theo thời gian bất động, dùng MotionMonitor của repo gốc."""
from zerotouch.alarm.motion_monitor import MotionMonitor, classify_severity
from zerotouch.alarm.fsm import FallState


class SeverityAssessor:
    def __init__(self, motion_threshold=0.003, history_frames=15, severe_seconds=5.0, minor_seconds=1.5,
                 assessment_timeout_seconds=10.0):
        self.monitor = MotionMonitor(history_frames=history_frames, motion_threshold=motion_threshold)
        self.severe, self.minor, self.timeout = severe_seconds, minor_seconds, assessment_timeout_seconds
        self.active = False
        self.event_id = None
        self._t_fall = self._last_ts = None
        self._still = 0.0

    def start(self, ts, event_id):
        self.active, self.event_id, self._t_fall, self._last_ts, self._still = True, event_id, ts, ts, 0.0

    def update(self, ts, keypoints_native, fsm_state):
        """Gọi mỗi mẫu. Trả về (event_id, severity, metadata) khi đã chốt, ngược lại None."""
        self.monitor.update(keypoints_native)
        if not self.active:
            return None
        dt = max(ts - self._last_ts, 0.0)
        self._last_ts = ts
        # mất người (keypoints None) sau ngã: coi như vẫn bất động
        if keypoints_native is None or self.monitor.is_still:
            self._still += dt
        else:
            self._still = 0.0
        elapsed = ts - self._t_fall
        recovered = fsm_state == FallState.RECOVERED
        if recovered or self._still >= self.severe or elapsed >= self.timeout:
            sev = classify_severity(self._still, recovered, self.severe, self.minor)
            meta = {"still_seconds": round(self._still, 2), "elapsed_seconds": round(elapsed, 2),
                    "recovered": recovered, "motion_score": round(self.monitor.motion_score, 5)}
            self.active = False
            return self.event_id, sev, meta
        return None

    def reset(self):
        self.monitor.reset()
        self.active = False
