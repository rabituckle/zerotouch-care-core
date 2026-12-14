"""Người giả bằng keypoint MediaPipe-33 (toạ độ 0-1) để kiểm tra cả nhánh BiLSTM lẫn luật tư thế không cần camera.

Kịch bản (lặp): đứng -> ngồi -> đứng -> NGÃ NHANH -> nằm -> dậy -> ngồi -> nằm chậm -> dậy. Có seed, nhiễu keypoint,
xác suất mất người và mất chân để mô phỏng dữ liệu thật. `ground_truth_rows` ghi đáp án cùng định dạng file nhãn."""
import numpy as np

from zerotouch.pose.backends import PoseResult

W, H = 640, 480
L = 0.2  # chiều dài thân (theo chiều cao khung hình)
# offset so với trung điểm hông, đơn vị = chiều dài thân L (x phải, y xuống); chỉ số MediaPipe-33
STAND = {0: (0, -1.25), 2: (-0.08, -1.3), 5: (0.08, -1.3), 7: (-0.15, -1.28), 8: (0.15, -1.28),
         11: (-0.3, -1), 12: (0.3, -1), 13: (-0.38, -0.5), 14: (0.38, -0.5), 15: (-0.4, -0.05), 16: (0.4, -0.05),
         23: (-0.25, 0), 24: (0.25, 0), 25: (-0.25, 0.95), 26: (0.25, 0.95), 27: (-0.25, 1.9), 28: (0.25, 1.9)}
SIT = {**STAND, 25: (0.9, 0.1), 26: (1.0, 0.1), 27: (0.95, 1.05), 28: (1.05, 1.05)}
# (tên, giây, nhãn đáp án, (s0, s1), (a0, a1)); s: 0 đứng .. 1 ngồi; a: góc nghiêng thân (độ)
SCENARIO = [
    ("stand", 6.0, "standing", (0, 0), (0, 0)),
    ("sit_down", 1.0, "transition", (0, 1), (0, 0)),
    ("sit", 5.0, "sitting", (1, 1), (0, 0)),
    ("stand_up", 1.0, "transition", (1, 0), (0, 0)),
    ("stand", 4.0, "standing", (0, 0), (0, 0)),
    ("fall", 0.5, "transition", (0, 0), (0, 90)),
    ("lie", 12.0, "lying", (0, 0), (90, 90)),
    ("get_up", 2.0, "transition", (0, 0), (90, 0)),
    ("stand", 9.0, "standing", (0, 0), (0, 0)),
    ("sit_down", 1.0, "transition", (0, 1), (0, 0)),
    ("sit", 4.0, "sitting", (1, 1), (0, 0)),
    ("lie_down_slow", 3.0, "transition", (1, 1), (0, 90)),
    ("lie", 12.0, "lying", (1, 1), (90, 90)),
    ("get_up", 2.0, "transition", (1, 0), (90, 0)),
    ("stand", 4.0, "standing", (0, 0), (0, 0)),
]
CYCLE = sum(s[1] for s in SCENARIO)


def _segment_at(t):
    p = t % CYCLE
    for name, dur, label, s, a in SCENARIO:
        if p < dur:
            f = p / dur if dur else 0.0
            return label, s[0] + (s[1] - s[0]) * f, a[0] + (a[1] - a[0]) * f
        p -= dur
    return "standing", 0.0, 0.0


def ground_truth_rows(duration):
    rows, t = [], 0.0
    while t < duration:
        for name, dur, label, s, a in SCENARIO:
            if t >= duration:
                break
            start, end = t, min(t + dur, duration)
            if rows and rows[-1][2] == label and abs(rows[-1][1] - start) < 1e-9:
                rows[-1] = (rows[-1][0], end, label)
            else:
                rows.append((start, end, label))
            t += dur
    return [(round(a, 3), round(b, 3), c) for a, b, c in rows]


class SimPose:
    """Sinh PoseResult MediaPipe-33 theo thời gian `ts` (giây)."""
    fmt = "mediapipe"

    def __init__(self, noise_px=0.0, dropout=0.0, leg_dropout=0.0, seed=0):
        self.noise_px, self.dropout, self.leg_dropout, self.seed = noise_px, dropout, leg_dropout, seed
        self.rng = np.random.RandomState(seed)
        self.params = {"backend": "sim", "noise_px": noise_px, "dropout": dropout, "leg_dropout": leg_dropout,
                       "seed": seed, "cycle_seconds": CYCLE, "segments": [[s[0], s[1], s[2]] for s in SCENARIO]}

    def estimate(self, frame, ts):
        _, s, a = _segment_at(ts)
        rad = np.radians(a)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        hip = np.array([W / 2, (0.55 + 0.28 * a / 90.0 + 0.05 * s) * H])
        px = np.zeros((33, 2))
        vis = np.zeros(33)
        for i in STAND:
            off = (1 - s) * np.array(STAND[i]) + s * np.array(SIT[i])
            px[i] = hip + rot @ off * (L * H)
            vis[i] = 0.9
        # các điểm còn lại (bàn tay, gót, ngón chân...) bám theo khớp gần nhất để mean_visibility giống dữ liệu thật
        for i, near in ((1, 2), (3, 2), (4, 5), (6, 5), (9, 0), (10, 0), (17, 15), (19, 15), (21, 15), (18, 16),
                        (20, 16), (22, 16), (29, 27), (31, 27), (30, 28), (32, 28)):
            px[i], vis[i] = px[near], 0.85
        if self.noise_px:
            px = px + self.rng.normal(0, self.noise_px, px.shape)
        if self.leg_dropout and self.rng.rand() < self.leg_dropout:
            vis[[25, 26, 27, 28, 29, 30, 31, 32]] = 0.1
        if self.dropout and self.rng.rand() < self.dropout:
            return None
        native = np.zeros((33, 4), dtype=np.float32)
        native[:, 0], native[:, 1], native[:, 3] = px[:, 0] / W, px[:, 1] / H, vis
        return PoseResult(native, "mediapipe", n_persons=1)

    def close(self):
        pass
