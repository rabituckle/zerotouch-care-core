"""Lưu ảnh keyframe để debug: mỗi keyframe là frame gốc + khung xương + nhãn + đặc trưng.

Lưu khi: frame đầu tiên | đổi nhãn tư thế ổn định | sự kiện cảnh báo | định kỳ mỗi N giây.
logs/<run>/keyframes/kf_<số>_f<frame>_t<giây>_<lý do>.jpg  và  keyframes.csv (mục lục)."""
import csv
import logging
import os
import re

import cv2

from zerotouch.viz import draw_pose, draw_text_block

log = logging.getLogger("zerotouch.keyframes")
COLUMNS = ["n", "frame_idx", "ts", "reason", "file", "raw_posture", "stable_posture", "fsm_state", "p_fall",
           "torso_angle", "hip_ankle_ratio", "hip_knee_ratio", "n_persons"]


def _slug(text):
    return re.sub(r"[^A-Za-z0-9+_.-]+", "-", text.replace("->", "_to_"))[:70].strip("-")


class KeyframeWriter:
    def __init__(self, run_dir, every_seconds=5.0, max_frames=300, max_width=960, quality=85):
        self.dir = os.path.join(run_dir, "keyframes")
        os.makedirs(self.dir, exist_ok=True)
        self.every, self.max_frames, self.max_width, self.quality = every_seconds, int(max_frames), max_width, quality
        self.n = 0
        self._last_periodic = None
        self._f = open(os.path.join(run_dir, "keyframes.csv"), "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(COLUMNS)

    def consider(self, frame, det, ts, idx, reasons, raw, stable, state, n_persons, p_fall=None):
        """Lưu keyframe nếu có lý do. Trả về tên file (hoặc None)."""
        reasons = list(reasons)
        if self.n == 0:
            reasons.insert(0, "first_frame")
        if self.every > 0 and (self._last_periodic is None or ts - self._last_periodic >= self.every):
            if not reasons:
                reasons.append("periodic")
            self._last_periodic = ts
        if not reasons:
            return None
        is_event = any(r.startswith("event:") for r in reasons)
        if self.n >= self.max_frames and not is_event:
            return None

        self.n += 1
        name = f"kf_{self.n:04d}_f{idx}_t{ts:07.2f}_{_slug('+'.join(reasons))}.jpg"
        img = draw_pose(frame, det)
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        color = (0, 0, 255) if state in ("FALL_CONFIRMED", "alerted") else (255, 255, 255)
        draw_text_block(img, [f"KEYFRAME #{self.n}: {', '.join(reasons)}",
                              f"t={ts:.2f}s  frame={idx}  persons={n_persons}",
                              f"raw={raw.label}  stable={stable}  fsm={state}  p_fall={f(p_fall, '.2f')}",
                              f"angle={f(raw.angle, '.0f')}  hip-ankle={f(raw.ratio_ha, '.2f')}  hip-knee={f(raw.ratio_hk, '.2f')}"],
                        color=color)
        if img.shape[1] > self.max_width:
            scale = self.max_width / img.shape[1]
            img = cv2.resize(img, (self.max_width, int(img.shape[0] * scale)))
        cv2.imwrite(os.path.join(self.dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        self._w.writerow([self.n, idx, f"{ts:.4f}", "+".join(reasons), name, raw.label, stable, state,
                          "" if p_fall is None else f"{p_fall:.3f}",
                          "" if raw.angle is None else f"{raw.angle:.1f}",
                          "" if raw.ratio_ha is None else f"{raw.ratio_ha:.2f}",
                          "" if raw.ratio_hk is None else f"{raw.ratio_hk:.2f}", n_persons])
        self._f.flush()
        log.debug("keyframe %s", name)
        return name

    def close(self):
        self._f.close()
