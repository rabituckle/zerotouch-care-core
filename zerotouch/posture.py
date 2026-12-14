"""Luật hình học đứng / ngồi / nằm + cảnh báo khi người CHUYỂN từ đứng/ngồi sang nằm (không dùng luật tốc độ).

Chạy song song với BiLSTM; dùng chung cho cả hai backend pose (đã quy về COCO-17 pixel)."""
import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

LYING, STANDING, SITTING, UPRIGHT, UNKNOWN = "lying", "standing", "sitting", "upright", "unknown"
NON_LYING = (STANDING, SITTING, UPRIGHT)
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
L_KNEE, R_KNEE, L_ANK, R_ANK = 13, 14, 15, 16


@dataclass
class PostureResult:
    label: str = UNKNOWN
    angle: Optional[float] = None
    ratio_ha: Optional[float] = None     # (cổ chân - hông) / chiều dài thân
    ratio_hk: Optional[float] = None     # (đầu gối - hông) / chiều dài thân


class PostureClassifier:
    def __init__(self, lying_angle=60.0, standing_ratio=1.5, sitting_ratio=1.25, knee_ratio=0.6,
                 knee_sit_ratio=0.3, kp_conf_min=0.3, min_torso_px=8.0):
        self.lying_angle, self.standing_ratio, self.sitting_ratio = lying_angle, standing_ratio, sitting_ratio
        self.knee_ratio, self.knee_sit_ratio = knee_ratio, knee_sit_ratio
        self.kp_conf_min, self.min_torso_px = kp_conf_min, min_torso_px

    def params(self):
        return dict(self.__dict__)

    def classify(self, det):
        if det is None:
            return PostureResult(UNKNOWN)
        kp = np.asarray(det["keypoints"], dtype=float)
        conf = det.get("confidence")

        def pts(ids):
            out = []
            for i in ids:
                if conf is not None and conf[i] < self.kp_conf_min:
                    continue
                if kp[i][0] > 0 or kp[i][1] > 0:
                    out.append(kp[i])
            return out

        sh, hp = pts((L_SH, R_SH)), pts((L_HIP, R_HIP))
        length = angle = None
        if sh and hp:
            ms, mh = np.mean(sh, axis=0), np.mean(hp, axis=0)
            dx, dy = ms - mh
            length = math.hypot(dx, dy)
            if length >= self.min_torso_px:
                angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
            else:
                length = None
        if angle is None:                                   # dự phòng bằng bbox
            bbox = det.get("bbox")
            if bbox is not None and bbox[3] - bbox[1] > 0 and (bbox[2] - bbox[0]) / (bbox[3] - bbox[1]) >= 1.3:
                return PostureResult(LYING)
            return PostureResult(UNKNOWN)
        if angle >= self.lying_angle:
            return PostureResult(LYING, angle)

        hip_y = mh[1]
        ank, kn = pts((L_ANK, R_ANK)), pts((L_KNEE, R_KNEE))
        ratio_ha = (np.mean(ank, axis=0)[1] - hip_y) / length if ank else None
        ratio_hk = (np.mean(kn, axis=0)[1] - hip_y) / length if kn else None
        label = UPRIGHT
        if ratio_ha is not None:
            if ratio_ha >= self.standing_ratio:
                label = STANDING
            elif ratio_ha <= self.sitting_ratio:
                label = SITTING
            elif ratio_hk is not None:
                label = STANDING if ratio_hk >= self.knee_ratio else SITTING
        elif ratio_hk is not None:
            if ratio_hk >= self.knee_ratio:
                label = STANDING
            elif ratio_hk <= self.knee_sit_ratio:
                label = SITTING
        return PostureResult(label, angle,
                             None if ratio_ha is None else float(ratio_ha),
                             None if ratio_hk is None else float(ratio_hk))


class PostureSmoother:
    """Bỏ phiếu theo thời gian (giây) trong cửa sổ trượt -> nhãn ổn định, không nhấp nháy.
    Frame không thấy người không bỏ phiếu cho nhãn nào; thiếu dữ liệu -> unknown."""

    def __init__(self, window=1.0, min_known_fraction=0.3):
        self.window, self.min_known_fraction = window, min_known_fraction
        self.current = UNKNOWN
        self._buf = deque()
        self._last_t = None

    def update(self, label, now):
        w = self.window * 0.25 if self._last_t is None else min(max(now - self._last_t, 1e-3), self.window)
        self._last_t = now
        self._buf.append((now, label, w))
        while self._buf and self._buf[0][0] < now - self.window:
            self._buf.popleft()
        scores, total = {}, 0.0
        for _, lab, wt in self._buf:
            total += wt
            if lab != UNKNOWN:
                scores[lab] = scores.get(lab, 0.0) + wt
        known = sum(scores.values())
        if not scores or known < self.min_known_fraction * total:
            self.current = UNKNOWN
            return self.current
        best = max(scores.values())
        leaders = [k for k, v in scores.items() if abs(v - best) < 1e-9]
        self.current = self.current if self.current in leaders else leaders[0]
        return self.current


NORMAL, ALERTED = "normal", "alerted"


@dataclass
class PostureEvent:
    type: str                       # lying_detected | lying_reminder | lying_cleared
    timestamp: float
    angle: Optional[float] = None
    from_posture: Optional[str] = None
    lying_seconds: float = 0.0


class PostureAlert:
    def __init__(self, lying_angle=60.0, standing_ratio=1.5, sitting_ratio=1.25, knee_ratio=0.6,
                 knee_sit_ratio=0.3, kp_conf_min=0.3, smooth_seconds=1.0, lying_confirm_seconds=2.0,
                 recover_seconds=2.0, reminder_seconds=60.0, lost_seconds=3.0,
                 prior_upright_seconds=10.0, alert_if_lying_at_start=False):
        self.classifier = PostureClassifier(lying_angle, standing_ratio, sitting_ratio, knee_ratio,
                                            knee_sit_ratio, kp_conf_min)
        self.smooth_seconds = smooth_seconds
        self.lying_confirm_seconds = lying_confirm_seconds
        self.recover_seconds = recover_seconds
        self.reminder_seconds = reminder_seconds
        self.lost_seconds = lost_seconds
        self.prior_upright_seconds = prior_upright_seconds
        self.alert_if_lying_at_start = alert_if_lying_at_start
        self.reset()

    def params(self):
        return {**self.classifier.params(), "smooth_seconds": self.smooth_seconds,
                "lying_confirm_seconds": self.lying_confirm_seconds,
                "recover_seconds": self.recover_seconds, "reminder_seconds": self.reminder_seconds,
                "lost_seconds": self.lost_seconds, "prior_upright_seconds": self.prior_upright_seconds,
                "alert_if_lying_at_start": self.alert_if_lying_at_start}

    def reset(self):
        self.smoother = PostureSmoother(self.smooth_seconds)
        self.state = NORMAL
        self.raw = PostureResult(UNKNOWN)
        self.posture = UNKNOWN              # nhãn ổn định
        self._last_nonlying_ts = None
        self._last_nonlying_label = None
        self._lying_since = None
        self._from = None
        self._nonlying_since = None
        self._unknown_since = None
        self._alert_ts = None
        self._last_reminder = None

    @property
    def angle(self):
        return self.raw.angle

    @property
    def is_fallen(self):
        return self.state == ALERTED

    def update(self, det, now):
        """det: dict một người (hoặc None). now: giây. Trả về FallEvent hoặc None."""
        self.raw = self.classifier.classify(det)
        self.posture = stable = self.smoother.update(self.raw.label, now)

        if stable in NON_LYING:
            self._last_nonlying_ts, self._last_nonlying_label = now, stable
            self._lying_since = None
            self._unknown_since = None
            if self._nonlying_since is None:
                self._nonlying_since = now
        elif stable == LYING:
            self._nonlying_since = None
            self._unknown_since = None
            if self._lying_since is None:
                self._lying_since = now
                recent = (self._last_nonlying_ts is not None
                          and now - self._last_nonlying_ts <= self.prior_upright_seconds)
                self._from = self._last_nonlying_label if recent else None
        else:                                        # unknown: giữ nguyên đợt đang chờ, trừ khi mất quá lâu
            self._nonlying_since = None
            if self._unknown_since is None:
                self._unknown_since = now
            if (self.state == NORMAL and self._lying_since is not None
                    and now - self._unknown_since > self.lost_seconds):
                self._lying_since = self._from = None

        if self.state == NORMAL:
            if (stable == LYING and self._lying_since is not None
                    and now - self._lying_since >= self.lying_confirm_seconds
                    and (self._from is not None or self.alert_if_lying_at_start)):
                self.state = ALERTED
                self._alert_ts = self._last_reminder = now
                return PostureEvent("lying_detected", now, self.raw.angle, self._from or UNKNOWN,
                                 now - self._lying_since)
            return None

        if self._nonlying_since is not None and now - self._nonlying_since >= self.recover_seconds:
            lying = now - self._alert_ts
            self.state = NORMAL
            self._lying_since = self._from = None
            self._alert_ts = self._last_reminder = None
            return PostureEvent("lying_cleared", now, self.raw.angle, lying_seconds=lying)
        if now - self._last_reminder >= self.reminder_seconds:
            self._last_reminder = now
            return PostureEvent("lying_reminder", now, self.raw.angle, lying_seconds=now - self._alert_ts)
        return None

