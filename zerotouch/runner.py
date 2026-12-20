"""Runner: nguồn video -> CoreEngine -> (ghi log, keyframe, thông báo, cửa sổ live). Dùng chung cho video / camera / dataset / sim / replay."""
import copy
import logging
import os
import statistics
import sys
import time

import cv2

from zerotouch import evaluation
from zerotouch.alarm.eventlog import EventLogger
from zerotouch.config import ROOT
from zerotouch.engine import CoreEngine
from zerotouch.keyframes import KeyframeWriter
from zerotouch.models.classifier import FallClassifier
from zerotouch.models.stub import StubClassifier
from zerotouch.notify import build_notifier
from zerotouch.pose.backends import make_backend
from zerotouch.runlog import RunLog
from zerotouch.viz import draw_pose, draw_text_block

log = logging.getLogger("zerotouch.runner")
NOTIFY_TYPES = ("fall_confirmed", "lying_detected", "lying_reminder", "recovered", "lying_cleared")
FSM_COLOR = {"NORMAL": (0, 255, 0), "IMMINENT": (0, 220, 255), "IMPACT_DETECTED": (0, 140, 255),
             "FALL_CONFIRMED": (0, 0, 255), "RECOVERED": (255, 200, 0)}


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def build_engine(cfg, need_pose=True, stub=False):
    backend = make_backend(cfg["pose"], _abs(cfg["pose"]["model_dir"])) if need_pose else None
    classifier = None
    if cfg["alarm"]["mode"] in ("model", "both"):
        if stub:
            classifier = StubClassifier()
        else:
            m = cfg["model"]
            try:
                classifier = FallClassifier(_abs(m["dir"]), m["folds"], m["normalize"], m["num_layers"], m["bidirectional"])
            except FileNotFoundError as exc:
                log.warning("%s -> chạy chỉ với luật tư thế. Copy thư mục models/ từ repo gốc để bật BiLSTM.", exc)
    return CoreEngine(cfg, backend, classifier)


def _safe_cfg(cfg):
    out = copy.deepcopy(dict(cfg))
    for k in ("telegram_bot_token", "mqtt_password", "discord_webhook_url"):
        if out.get("notify", {}).get(k):
            out["notify"][k] = "***"
    return out


def _fit(img, max_w=1400, max_h=860):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, max(1.0, 1000 / w))
    return img if scale >= 1.0 else cv2.resize(img, (int(w * scale), int(h * scale)))


class _Writer:
    def __init__(self, path_noext, fps):
        self.p, self.fps, self.w, self.path = path_noext, max(fps, 1.0), None, None

    def write(self, frame):
        if self.w is None:
            h, w = frame.shape[:2]
            for ext, code in ((".mp4", "mp4v"), (".avi", "MJPG")):
                wr = cv2.VideoWriter(self.p + ext, cv2.VideoWriter_fourcc(*code), self.fps, (w, h))
                if wr.isOpened():
                    self.w, self.path = wr, self.p + ext
                    break
            if self.w is None:
                self.write = lambda f: None
                return
        self.w.write(frame)

    def close(self):
        if self.w:
            self.w.release()


def render(frame, res, engine, fps, infer_ms):
    """Vẽ khung xương (màu theo trạng thái FSM) + chú thích lên BẢN SAO của frame."""
    alarm = res.fsm_state in ("FALL_CONFIRMED",) or res.posture_state == "alerted"
    color = (0, 0, 255) if alarm else FSM_COLOR.get(res.fsm_state, (0, 255, 0))
    img = draw_pose(frame, res.det17, color=color)
    f = lambda v, fmt: "-" if v is None else format(v, fmt)
    lines = [f"t={res.ts:.1f}s   FPS {fps:.1f}   {infer_ms:.0f}ms",
             f"FSM: {res.fsm_state}",
             f"Fall p={f(res.p_fall, '.2f')}   smooth={res.p_smooth:.2f}",
             f"Posture: {res.posture_stable}   angle={f(res.posture_raw.angle, '.0f')}",
             f"Raw: {res.posture_raw.label}   win={res.window_fill}"]
    scale = min(3.0, max(0.9, img.shape[1] / 530))
    thickness = max(2, round(scale * 2))
    max_width = max(1, img.shape[1] - 24)
    text_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] for line in lines)
    if text_width > max_width:
        scale *= max_width / text_width
    draw_text_block(img, lines, color=color, origin=(12, 12), scale=scale, thickness=thickness)
    if alarm:
        cv2.putText(img, "CANH BAO: NGA / NAM!", (10, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    return img


def run_source(cfg, mode, name, source, engine, *, args, show=False, save_video=False, notify_kind="console",
               speed=1.0, max_seconds=0, labels_path=None, gt_rows=None, meta_extra=None, use_event_db=False,
               replay_kp=None):
    """Chạy một nguồn tới hết. Trả về (thư mục log, báo cáo | None, thống kê)."""
    lg = cfg["logging"]
    meta = {"config": _safe_cfg(cfg), "overrides": cfg.get("_overrides", {}), "engine": engine.params(),
            "source": {"live": source.live, "fps": source.fps, "frame_count": source.frame_count, "size": source.size},
            "pose": getattr(engine.backend, "params", None), **(meta_extra or {})}
    runlog = RunLog(_abs(lg["run_dir"]), mode, name, meta, lg["level"], save_keypoints=lg["save_keypoints"])
    if gt_rows is not None:
        labels_path = os.path.join(runlog.dir, "ground_truth.csv")
        with open(labels_path, "w", encoding="utf-8") as f:
            f.write("start,end,label\n" + "".join(f"{a},{b},{c}\n" for a, b, c in gt_rows))
    runlog.update_meta(labels=labels_path)

    snap_dir = os.path.join(runlog.dir, "snapshots")
    notifier = build_notifier(cfg, snap_dir, notify_kind)
    db = EventLogger(_abs(lg["event_db"])) if use_event_db else None
    kf = KeyframeWriter(runlog.dir, lg["keyframe_every_seconds"], lg["max_keyframes"]) if (lg["keyframes"] and mode != "replay") else None
    writer = _Writer(os.path.join(runlog.dir, "annotated"), (source.fps or 15.0)) if save_video else None

    if show and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        log.warning("Không có màn hình (DISPLAY) -> chạy không cửa sổ")
        show = False
    window = "ZeroTouch Care - " + name
    pace = show and not source.live and speed > 0
    ts0 = wall0 = None
    paused = quit_all = False
    prev = {"posture": None, "fsm": None, "ts": None}
    db_ids = {}
    start = time.monotonic()
    last_report = last_wait = start
    n_ticks, infer_sum, fps, intervals = 0, 0.0, 0.0, []
    if show:
        log.info("Phím: q thoát | n clip kế | space tạm dừng | . bước 1 mẫu (khi tạm dừng)")

    def handle(frame, res, infer_ms, size):
        nonlocal n_ticks, infer_sum
        n_ticks += 1
        infer_sum += infer_ms
        dt_ms = None if prev["ts"] is None else (res.ts - prev["ts"]) * 1000.0
        prev["ts"] = res.ts
        if dt_ms is not None:
            intervals.append(dt_ms)
        reasons = []
        if prev["posture"] is not None and res.posture_stable != prev["posture"] and engine.use_posture:
            reasons.append(f"posture:{prev['posture']}->{res.posture_stable}")
        if prev["fsm"] is not None and res.fsm_state != prev["fsm"] and engine.use_model:
            reasons.append(f"fsm:{prev['fsm']}->{res.fsm_state}")
        for e in res.events:
            reasons.append(f"event:{e.type}")
        if prev["posture"] != res.posture_stable:
            log.info("t=%.2fs tư thế: %s -> %s", res.ts, prev["posture"], res.posture_stable)
        if prev["fsm"] is not None and res.fsm_state != prev["fsm"]:
            log.info("t=%.2fs FSM: %s -> %s (p=%.2f)", res.ts, prev["fsm"], res.fsm_state, res.p_smooth)
        prev["posture"], prev["fsm"] = res.posture_stable, res.fsm_state

        keyframe = None
        if kf is not None and frame is not None:
            keyframe = kf.consider(frame, res.det17, res.ts, res.idx, reasons, res.posture_raw, res.posture_stable,
                                   res.fsm_state, 1 if res.pose is not None else 0, res.p_fall)
        runlog.log_frame({
            "frame_idx": res.idx, "ts": f"{res.ts:.4f}", "wall_time": _now(), "dt_ms": None if dt_ms is None else f"{dt_ms:.1f}",
            "infer_ms": f"{infer_ms:.1f}", "n_persons": 0 if res.pose is None else res.pose.n_persons,
            "box_conf": None if res.pose is None or res.pose.box_conf is None else f"{res.pose.box_conf:.3f}",
            "torso_angle": None if res.posture_raw.angle is None else f"{res.posture_raw.angle:.1f}",
            "hip_ankle_ratio": None if res.posture_raw.ratio_ha is None else f"{res.posture_raw.ratio_ha:.2f}",
            "hip_knee_ratio": None if res.posture_raw.ratio_hk is None else f"{res.posture_raw.ratio_hk:.2f}",
            "raw_posture": res.posture_raw.label, "stable_posture": res.posture_stable, "posture_state": res.posture_state,
            "p_fall": None if res.p_fall is None else f"{res.p_fall:.4f}", "p_smooth": f"{res.p_smooth:.4f}",
            "fsm_state": res.fsm_state, "window_fill": res.window_fill,
            "event": "|".join(e.type for e in res.events), "keyframe": keyframe or "", "dropped_total": source.dropped})
        runlog.log_keypoints(res.idx, res.ts, res.pose, size)
        runlog.log_features(res.idx, res.ts, res.features)

        for e in res.events:
            payload, sent = None, False
            if e.type in NOTIFY_TYPES:
                payload, sent = notifier.dispatch(e, frame if e.is_alert else None)
                if db is not None and sent and e.is_alert:
                    db_ids[e.source] = db.log_event("CRITICAL", e.confidence if e.confidence is not None else 1.0,
                                                    cfg["room_id"], metadata={"source": e.source, "from_posture": e.from_posture})
            log.warning("t=%.2fs SỰ KIỆN %s [%s]%s", res.ts, e.type, e.source, f" -> keyframe {keyframe}" if keyframe else "")
            runlog.log_event({"type": e.type, "source": e.source, "ts": round(e.ts, 4), "frame_idx": res.idx,
                              "confidence": e.confidence, "from_posture": e.from_posture, "angle": e.angle,
                              "lying_seconds": round(e.lying_seconds, 2), "keyframe": keyframe, "payload": payload})
        if res.severity is not None:
            _, sev, smeta = res.severity
            log.warning("t=%.2fs mức độ sau ngã: %s %s", res.ts, sev, smeta)
            runlog.log_event({"type": "severity", "source": "model", "ts": round(res.ts, 4), "severity": sev, **smeta})
            if db is not None and "model" in db_ids:
                db.update_severity(db_ids["model"], sev)
                db.update_metadata(db_ids["model"], smeta)

    try:
        if replay_kp is not None:                                   # replay: keypoint đã có sẵn, không đọc ảnh
            for idx, ts, pose, size in replay_kp:
                t0 = time.perf_counter()
                res = engine.process_pose(pose, ts, idx, size)
                handle(None, res, (time.perf_counter() - t0) * 1000, size)
        else:
            while True:
                now = time.monotonic()
                if max_seconds and now - start >= max_seconds:
                    break
                fr = source.read()
                if fr is None:
                    if source.ended:
                        break
                    if now - last_wait > 5:
                        log.warning("Đang chờ tín hiệu camera...")
                        last_wait = now
                    continue
                if not engine.wants(fr.ts):
                    continue
                t0 = time.perf_counter()
                res = engine.process(fr.image, fr.ts, fr.idx)
                infer_ms = (time.perf_counter() - t0) * 1000
                el = max(time.monotonic() - now, 1e-3)
                fps = 1.0 / el if not fps else 0.9 * fps + 0.1 / el
                handle(fr.image, res, infer_ms, (fr.image.shape[1], fr.image.shape[0]))
                if show or writer:
                    shown = render(fr.image, res, engine, fps, infer_ms)
                    if writer:
                        writer.write(shown)
                    if show:
                        if pace and ts0 is None:
                            ts0, wall0 = res.ts, time.monotonic()
                        delay = 1 if not pace else max(1, int((wall0 + (res.ts - ts0) / speed - time.monotonic()) * 1000))
                        try:
                            img = _fit(shown)
                            if paused:
                                cv2.putText(img, "PAUSED", (img.shape[1] - 130, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                            cv2.imshow(window, img)
                            key = cv2.waitKey(min(delay, 1000)) & 0xFF
                            t_pause = time.monotonic()
                            if key == ord(" "):
                                paused = not paused
                            while True:
                                if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                                    quit_all = True
                                    break
                                if key == ord("n") or not paused:
                                    break
                                key = cv2.waitKey(50) & 0xFF
                                if key == ord(" "):
                                    paused = False
                                elif key == ord("."):
                                    break
                            if pace and wall0 is not None:
                                wall0 += time.monotonic() - t_pause
                            if quit_all or key == ord("n"):
                                break
                        except cv2.error:
                            log.warning("Không mở được cửa sổ (OpenCV headless?) -> tắt hiển thị")
                            show = False
                if source.live and time.monotonic() - last_report >= 5 and n_ticks:
                    jit = ""
                    if len(intervals) >= 5:
                        q = statistics.quantiles(intervals, n=20)
                        jit = f" | dt giữa mẫu: TB {statistics.median(intervals):.0f}, p95 {q[18]:.0f}, max {max(intervals):.0f} ms"
                    log.info("[stats] %d mẫu | infer TB %.0f ms | bỏ %d frame | nối lại %d lần%s", n_ticks,
                             infer_sum / n_ticks, source.dropped, source.reconnects, jit)
                    intervals.clear()
                    n_ticks, infer_sum, last_report = 0, 0.0, time.monotonic()
    except KeyboardInterrupt:
        log.info("Đã dừng (Ctrl+C)")
        quit_all = True
    finally:
        source.close()
        if writer:
            writer.close()
            runlog.update_meta(annotated_video=writer.path)
        if kf:
            kf.close()
            runlog.update_meta(keyframes_saved=kf.n)
        notifier.close()
        if db is not None:
            db.close()
        if show:
            cv2.destroyAllWindows()
        if engine.backend is not None and hasattr(engine.backend, "close"):
            pass  # backend dùng chung giữa nhiều clip; đóng ở nơi tạo ra nó

    runlog.flush()
    report = None
    if labels_path and os.path.isfile(labels_path):
        report = evaluation.evaluate_run(runlog.dir, labels_path, runlog.meta)
        for line in evaluation.format_report(report, name).splitlines():
            log.info(line)
    counts = dict(runlog.counts)
    last_ts = prev["ts"]
    runlog.close(evaluated=report is not None, last_ts=last_ts)
    return runlog.dir, report, {**counts, "last_ts": None if last_ts is None else round(last_ts, 2), "quit": quit_all,
                                "keyframes": kf.n if kf else 0}


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
