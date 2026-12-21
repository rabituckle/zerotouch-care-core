"""Ghi log đầy đủ cho mỗi lần chạy, cùng MỘT định dạng cho mọi chế độ (video / camera / sim / replay).

logs/runs/<run_id>/
  meta.json        tham số, phiên bản, nguồn video (sha256), cấu hình, kết quả tóm tắt
  run.log          log văn bản (console + file)
  frames.csv       một dòng / mẫu 15 fps: P(fall), trạng thái FSM, nhãn tư thế thô/ổn định, sự kiện, ảnh keyframe
  features.csv     15 đặc trưng THÔ của từng mẫu (trước chuẩn hoá z-score) - để gỡ lỗi model
  keypoints.csv    keypoint GỐC của backend (MediaPipe-33 / COCO-17) - đầu vào của `replay`
  events.jsonl     sự kiện: đổi tư thế, cảnh báo (kèm payload đã gửi, tên ảnh keyframe)
  keyframes/       ảnh keyframe có vẽ khung xương + nhãn; keyframes.csv là mục lục
  ground_truth.csv (chỉ ở chế độ sim) đáp án để so với video thật có file .labels.csv
"""
import csv
import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

FRAME_COLUMNS = [
    "frame_idx", "ts", "wall_time", "dt_ms", "infer_ms", "n_persons", "box_conf",
    "torso_angle", "hip_ankle_ratio", "hip_knee_ratio", "raw_posture", "stable_posture", "posture_state",
    "p_fall", "p_smooth", "fsm_state", "window_fill", "event", "keyframe", "dropped_total",
]
FEATURE_COLUMNS = ["frame_idx", "ts"] + [f"f{i:02d}" for i in range(15)]
KP_COLUMNS = (["frame_idx", "ts", "has_person", "fmt", "width", "height", "x1", "y1", "x2", "y2", "box_conf"]
              + [f"k{i}_{c}" for i in range(33) for c in ("x", "y", "z", "v")])

logger = logging.getLogger("zerotouch")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")[:60] or "run"


def sha256_of(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        remaining = limit
        while True:
            chunk = f.read(1 << 20)
            if not chunk or (remaining is not None and remaining <= 0):
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def environment_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("cv2", "numpy", "ultralytics", "torch", "paho"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        info["git_commit"] = subprocess.check_output(
            ["git", "-C", root, "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=3
        ).decode().strip()
    except Exception:
        info["git_commit"] = None
    return info


class RunLog:
    def __init__(self, base_dir, mode, name, meta=None, level="INFO", save_keypoints=True, console=True):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{stamp}_{mode}_{_safe(name)}"
        self.dir = os.path.join(base_dir, self.run_id)
        n = 1
        while os.path.exists(self.dir):               # tránh trùng khi chạy nhiều video trong 1 giây
            n += 1
            self.dir = os.path.join(base_dir, f"{self.run_id}_{n}")
        os.makedirs(self.dir)
        self.mode, self.save_keypoints = mode, save_keypoints
        self.started = time.time()
        self.meta = {
            "run_id": os.path.basename(self.dir), "mode": mode, "name": name,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": environment_info(), **(meta or {}),
        }
        self._frames_f = open(os.path.join(self.dir, "frames.csv"), "w", newline="", encoding="utf-8")
        self._frames = csv.DictWriter(self._frames_f, FRAME_COLUMNS)
        self._frames.writeheader()
        self._kp_f = self._kp = None
        if save_keypoints:
            self._kp_f = open(os.path.join(self.dir, "keypoints.csv"), "w", newline="", encoding="utf-8")
            self._kp = csv.writer(self._kp_f)
            self._kp.writerow(KP_COLUMNS)
        self._feat_f = open(os.path.join(self.dir, "features.csv"), "w", newline="", encoding="utf-8")
        self._feat = csv.writer(self._feat_f)
        self._feat.writerow(FEATURE_COLUMNS)
        self._events_f = open(os.path.join(self.dir, "events.jsonl"), "w", encoding="utf-8")
        self.counts = {"frames": 0, "frames_with_person": 0}
        self._handlers = []
        self._setup_logging(level, console)
        self._write_meta()
        logger.info("Run %s -> %s", self.meta["run_id"], self.dir)

    # -- logging văn bản -----------------------------------------------
    def _setup_logging(self, level, console):
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
        fh = logging.FileHandler(os.path.join(self.dir, "run.log"), encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        self._handlers.append(fh)
        if console:
            sh = logging.StreamHandler()
            sh.setLevel(getattr(logging, str(level).upper(), logging.INFO))
            sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
            logger.addHandler(sh)
            self._handlers.append(sh)

    # -- ghi dữ liệu --------------------------------------------------------
    def log_frame(self, row):
        self._frames.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in FRAME_COLUMNS})
        self.counts["frames"] += 1
        if (row.get("n_persons") or 0) > 0:
            self.counts["frames_with_person"] += 1
        if self.counts["frames"] % 50 == 0:
            self._frames_f.flush()

    def log_keypoints(self, idx, ts, pose, size):
        """Ghi keypoint GỐC của backend để replay lại chính xác. pose=None -> không thấy người."""
        if self._kp is None:
            return
        w, h = size
        if pose is None:
            self._kp.writerow([idx, f"{ts:.4f}", 0, "", w, h] + [""] * (len(KP_COLUMNS) - 6))
        else:
            bb = ["", "", "", ""] if pose.bbox is None else [f"{float(v):.1f}" for v in pose.bbox]
            row = [idx, f"{ts:.4f}", 1, pose.fmt, w, h] + bb + ["" if pose.box_conf is None else f"{pose.box_conf:.3f}"]
            n = len(pose.native)
            for i in range(33):
                if i < n:
                    x, y, z, v = pose.native[i]
                    row += [f"{x:.5f}", f"{y:.5f}", f"{z:.5f}", f"{v:.4f}"]
                else:
                    row += ["", "", "", ""]
            self._kp.writerow(row)
        if self.counts["frames"] % 50 == 0:
            self._kp_f.flush()

    def log_features(self, idx, ts, feats):
        if feats is not None:
            self._feat.writerow([idx, f"{ts:.4f}"] + [f"{float(v):.6g}" for v in feats])

    def log_event(self, event):
        self.counts[event.get("type", "event")] = self.counts.get(event.get("type", "event"), 0) + 1
        self._events_f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._events_f.flush()

    def flush(self):
        for f in (self._frames_f, self._kp_f, self._feat_f, self._events_f):
            if f:
                f.flush()

    def update_meta(self, **kw):
        self.meta.update(kw)
        self._write_meta()

    def _write_meta(self):
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2, default=str)

    def close(self, **summary):
        elapsed = time.time() - self.started
        self.meta.update(ended_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         elapsed_seconds=round(elapsed, 2), summary={**self.counts, **summary})
        self._write_meta()
        logger.info("Kết thúc: %s | %.1fs | %s", self.meta["run_id"], elapsed, self.counts)
        for f in (self._frames_f, self._kp_f, self._feat_f, self._events_f):
            if f:
                f.close()
        for h in list(self._handlers):
            logger.removeHandler(h)
            h.close()
        self._handlers.clear()
