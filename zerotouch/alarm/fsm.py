"""Máy trạng thái cảnh báo THEO THỜI GIAN (giây, lấy từ mốc thời gian của nguồn video).

Cùng ngữ nghĩa với AlarmDetector của repo gốc (NORMAL -> IMMINENT -> IMPACT_DETECTED -> FALL_CONFIRMED -> RECOVERED)
nhưng mọi bộ đếm là giây chứ không phải số frame, và cooldown dùng mốc thời gian của video chứ không phải đồng hồ máy:
nhờ vậy chạy video nhanh/chậm hơn thời gian thật, hoặc camera có fps thất thường, đều cho kết quả nhất quán."""
from enum import Enum


class FallState(Enum):
    NORMAL = 0
    IMPACT_DETECTED = 1
    FALL_CONFIRMED = 2
    RECOVERED = 3
    IMMINENT = 4


class AlarmFSM:
    def __init__(self, confidence_threshold=0.75, warning_threshold=0.55, persistence_seconds=0.67,
                 cooldown_seconds=30.0, stillness_seconds=5.0, recovered_hold_seconds=2.0, ema_alpha=0.3,
                 ref_fps=15.0, lost_counts_as_still=True, lost_hold_seconds=1.5, upright_grace_seconds=0.5):
        self.conf_thr = confidence_threshold
        self.warn_thr = min(warning_threshold, confidence_threshold)
        self.persistence_seconds, self.cooldown_seconds = persistence_seconds, cooldown_seconds
        self.stillness_seconds, self.hold_seconds = stillness_seconds, recovered_hold_seconds
        self.alpha, self.ref_fps, self.lost_counts_as_still = ema_alpha, ref_fps, lost_counts_as_still
        self.lost_hold_seconds = lost_hold_seconds
        self.upright_grace_seconds = upright_grace_seconds
        self.reset()

    def params(self):
        return {k: getattr(self, k) for k in ("conf_thr", "warn_thr", "persistence_seconds", "cooldown_seconds",
                                              "stillness_seconds", "hold_seconds", "alpha", "ref_fps",
                                              "lost_counts_as_still", "lost_hold_seconds", "upright_grace_seconds")}

    def reset(self):
        self.state = FallState.NORMAL
        self.smoothed = 0.0
        self.peak = 0.0
        self._persist = self._still = self._hold = 0.0
        self._upright = 0.0
        self._last_ts = None
        self._last_alarm = -1e12
        self.cooldown_active = False
        self._lost_since = None

    def _dt(self, ts):
        dt = 1.0 / self.ref_fps if self._last_ts is None else max(ts - self._last_ts, 0.0)
        self._last_ts = ts
        return dt

    def _ema(self, p, dt):
        # alpha cho 1 mẫu ở ref_fps -> quy đổi theo dt thật để không phụ thuộc nhịp lấy mẫu
        a = 1.0 - (1.0 - self.alpha) ** (dt * self.ref_fps) if dt > 0 else self.alpha
        self.smoothed = a * p + (1.0 - a) * self.smoothed

    def update(self, ts, p_fall, upright):
        dt = self._dt(ts)
        self._lost_since = None
        self._ema(p_fall, dt)
        cand = self.smoothed >= self.conf_thr
        st = self.state
        if st in (FallState.NORMAL, FallState.IMMINENT):
            if ts - self._last_alarm < self.cooldown_seconds:
                # trong thời gian cooldown sau một cảnh báo xác nhận: không phát hiện mới (tránh báo lặp/nhấp nháy)
                self._persist, self.state = 0.0, FallState.NORMAL
                self.cooldown_active = True
                return self.state
            self.cooldown_active = False
            if cand:
                self._persist += dt
                if self._persist >= self.persistence_seconds - 1e-9:
                    self.state, self._still, self.peak = FallState.IMPACT_DETECTED, 0.0, self.smoothed
                else:
                    self.state = FallState.IMMINENT
            elif self.smoothed >= self.warn_thr:
                self.state = FallState.IMMINENT
            else:
                self._persist, self.state = 0.0, FallState.NORMAL
        elif st == FallState.IMPACT_DETECTED:
            self.peak = max(self.peak, self.smoothed)
            if upright:
                self._upright += dt
                if self._upright > self.upright_grace_seconds:
                    self.state, self._persist, self._still, self._upright = FallState.NORMAL, 0.0, 0.0, 0.0
            else:
                self._upright = 0.0
                self._still += dt
                self._maybe_confirm(ts)
        elif st == FallState.FALL_CONFIRMED:
            if upright:
                self.state, self._persist, self._still, self._hold = FallState.RECOVERED, 0.0, 0.0, 0.0
        elif st == FallState.RECOVERED:
            self._hold += dt
            if self._hold >= self.hold_seconds:
                self.state, self._persist, self.smoothed = FallState.NORMAL, 0.0, 0.0
        return self.state

    def no_person(self, ts):
        """Frame không thấy người. Sau va chạm (hoặc ngay giữa cú ngã) mất người thường là do người đang nằm/che khuất
        -> vẫn tính là bất động; mất người ngắn khi đang nghi ngã thì giữ đà thay vì tụt xác suất ngay."""
        dt = self._dt(ts)
        if self._lost_since is None:
            self._lost_since = ts
        st = self.state
        if st in (FallState.NORMAL, FallState.IMMINENT):
            if ts - self._last_alarm < self.cooldown_seconds:
                self._persist, self.state, self.cooldown_active = 0.0, FallState.NORMAL, True
                return self.state
            if (self.lost_counts_as_still and ts - self._lost_since <= self.lost_hold_seconds
                    and self.smoothed >= self.conf_thr):
                self._persist += dt
                if self._persist >= self.persistence_seconds - 1e-9:
                    self.state, self._still, self.peak = FallState.IMPACT_DETECTED, 0.0, self.smoothed
                else:
                    self.state = FallState.IMMINENT
            else:
                self._ema(0.0, dt)
                if self.smoothed < self.warn_thr:
                    self._persist, self.state = 0.0, FallState.NORMAL
        elif st == FallState.IMPACT_DETECTED and self.lost_counts_as_still:
            self._upright = 0.0
            self._still += dt
            self._maybe_confirm(ts)
        elif st == FallState.RECOVERED:
            self._hold += dt
            if self._hold >= self.hold_seconds:
                self.state, self._persist, self.smoothed = FallState.NORMAL, 0.0, 0.0
        return self.state

    def _maybe_confirm(self, ts):
        if self._still >= self.stillness_seconds - 1e-9:
            self.state, self._last_alarm = FallState.FALL_CONFIRMED, ts
