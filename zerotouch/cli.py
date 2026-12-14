"""Dòng lệnh ZeroTouch Care Core.

  python -m zerotouch video                      # video trong video/ (mở cửa sổ live như camera)
  python -m zerotouch video --file a.mp4 --headless
  python -m zerotouch camera                     # camera điện thoại (source.stream_url) / --source 0 / rtsp://...
  python -m zerotouch dataset --root <CAUCAFall> --subject 9 --action fs fr fl
  python -m zerotouch sim --duration 90          # người giả (bộ phân loại stub) - kiểm tra đường ống
  python -m zerotouch replay --run logs/runs/<run> --set alarm.confidence_threshold=0.6
  python -m zerotouch evaluate --run logs/runs/<run> --labels video/a.labels.csv
  python -m zerotouch doctor                     # kiểm tra môi trường và model
Ghi đè cấu hình: --set khóa.con=giá_trị (lặp lại được), hoặc sửa config/config.yaml / .env."""
import argparse
import csv
import logging
import os
import sys

import numpy as np

from zerotouch import evaluation
from zerotouch.config import ROOT, load_config
from zerotouch.datasets import caucafall
from zerotouch.pose.backends import PoseResult
from zerotouch.runlog import sha256_of
from zerotouch.runner import _abs, build_engine, run_source
from zerotouch.sources import CameraSource, FileSource, SyntheticSource, list_videos

log = logging.getLogger("zerotouch.cli")


def build_parser():
    p = argparse.ArgumentParser(prog="zerotouch", description="ZeroTouch Care - lõi phát hiện ngã")
    sub = p.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="đường dẫn config.yaml khác")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="ghi đè cấu hình, ví dụ alarm.mode=posture")
    common.add_argument("--alerts", choices=["console", "all"], help="kênh cảnh báo (mặc định: camera/video/dataset = all, sim/replay = console)")
    common.add_argument("--speed", type=float, default=1.0, help="tốc độ phát khi có cửa sổ và nguồn là file (0 = nhanh hết cỡ)")

    v = sub.add_parser("video", parents=[common], help="video quay sẵn trong thư mục video/")
    v.add_argument("--dir")
    v.add_argument("--file")
    v.add_argument("--labels")
    v.add_argument("--rotate", choices=["none", "cw", "ccw", "180"], default="none")
    v.add_argument("--headless", action="store_true")
    v.add_argument("--no-save-video", action="store_true")

    d = sub.add_parser("dataset", parents=[common], help="clip trong dataset CAUCAFall")
    d.add_argument("--root")
    d.add_argument("--subject", nargs="+")
    d.add_argument("--action", nargs="+", help="fb ff fl fr fs h k puo sd w | falls | adl | all")
    d.add_argument("--list", action="store_true")
    d.add_argument("--headless", action="store_true")
    d.add_argument("--no-save-video", action="store_true")

    c = sub.add_parser("camera", parents=[common], help="camera điện thoại (IP Webcam) / webcam / RTSP")
    c.add_argument("--source")
    c.add_argument("--rotate", choices=["none", "cw", "ccw", "180"])
    c.add_argument("--headless", action="store_true")
    c.add_argument("--save-video", action="store_true")
    c.add_argument("--max-seconds", type=float, default=0)
    c.add_argument("--event-db", action="store_true", help="ghi cảnh báo vào SQLite (logging.event_db)")

    s = sub.add_parser("sim", parents=[common], help="người giả, thời gian ảo")
    s.add_argument("--duration", type=float, default=90.0)
    s.add_argument("--fps", type=float, default=15.0)
    s.add_argument("--noise", type=float, default=0.0)
    s.add_argument("--dropout", type=float, default=0.0)
    s.add_argument("--leg-dropout", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--real-model", action="store_true", help="dùng BiLSTM thật (xác suất trên người giả KHÔNG có ý nghĩa)")
    s.add_argument("--show", action="store_true")
    s.add_argument("--realtime", action="store_true")

    r = sub.add_parser("replay", parents=[common], help="chạy lại từ keypoints.csv (không cần pose/camera)")
    r.add_argument("--run")
    r.add_argument("--keypoints")
    r.add_argument("--labels")

    e = sub.add_parser("evaluate", parents=[common], help="chấm một lần chạy với file nhãn")
    e.add_argument("--run", required=True)
    e.add_argument("--labels", required=True)
    e.add_argument("--margin", type=float, default=1.0)
    e.add_argument("--tolerance", type=float, default=3.0)

    sub.add_parser("doctor", parents=[common], help="kiểm tra môi trường và model")
    return p


def _name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def run_video(cfg, args):
    vdir = _abs(args.dir or cfg["source"]["video_dir"])
    if args.file:
        path = args.file if os.path.isfile(args.file) else os.path.join(vdir, args.file)
        videos = [path]
    else:
        os.makedirs(vdir, exist_ok=True)
        videos = list_videos(vdir)
    if not videos:
        sys.exit(f"Thư mục '{vdir}' chưa có video. Hãy copy video vào đó rồi chạy lại.")
    engine = build_engine(cfg)
    results = []
    try:
        for path in videos:
            engine.reset()
            labels = args.labels if (args.file and args.labels) else next(
                (os.path.splitext(path)[0] + e for e in (".labels.csv", ".labels.txt") if os.path.isfile(os.path.splitext(path)[0] + e)), None)
            log.info("=== Video %s | nhãn: %s ===", path, labels or "không có")
            src = FileSource(path, args.rotate)
            meta = {"video": {"path": os.path.abspath(path), "bytes": os.path.getsize(path), "sha256": sha256_of(path)}}
            d, rep, c = run_source(cfg, "video", _name_of(path), src, engine, args=args, show=not args.headless,
                                   save_video=not args.no_save_video, notify_kind=args.alerts or "all", speed=args.speed,
                                   labels_path=labels, meta_extra=meta)
            results.append((_name_of(path), d, rep, c))
            if c["quit"]:
                break
    finally:
        _close(engine)
    print("\n=== Tóm tắt ===")
    for name, d, rep, c in results:
        extra = "" if not rep else f" | any: đúng {rep['alerts']['any']['true_positive']}/{rep['alerts']['any']['expected']}, thừa {rep['alerts']['any']['false_alarms']}"
        print(f"{name}: {c['frames']} mẫu, keyframe {c['keyframes']}{extra} | {d}")


def run_dataset(cfg, args):
    root = args.root or cfg["source"]["caucafall_dir"]
    if not root:
        sys.exit("Cần --root <thư mục CAUCAFall> (hoặc source.caucafall_dir / ZT_CAUCAFALL_DIR)")
    try:
        root = caucafall.find_root(root)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    if args.list:
        print(f"Dataset: {root}\nsubject  " + "  ".join(f"{c:>3}" for c in caucafall.ACTIONS))
        for sid, have in caucafall.list_clips(root).items():
            print(f"{sid:>7}  " + "  ".join(f"{'ok' if have[c] else '--':>3}" for c in caucafall.ACTIONS))
        print("\n" + ", ".join(f"{c}={v[0]}" for c, v in caucafall.ACTIONS.items()))
        return
    if not args.subject or not args.action:
        sys.exit("Cần --subject và --action, ví dụ: --subject 9 --action fs fr (xem --list)")
    try:
        subs = caucafall.parse_subjects(args.subject, caucafall.subjects(root))
        codes = caucafall.parse_actions(args.action)
        clips = [caucafall.resolve_clip(root, s, c) for s in subs for c in codes]
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc))
    engine = build_engine(cfg)
    results = []
    try:
        for clip in clips:
            engine.reset()
            name = f"S{clip.subject}_{clip.code}"
            log.info("=== Dataset: Subject.%d | %s (%s) ===", clip.subject, clip.action_name, clip.code)
            meta = {"dataset": {"name": "CAUCAFall", "subject": clip.subject, "action_code": clip.code,
                                "action_name": clip.action_name, "expected_fall": clip.expected_fall, "video": clip.video,
                                "video_sha256": sha256_of(clip.video)}}
            d, _, c = run_source(cfg, "dataset", name, FileSource(clip.video), engine, args=args, show=not args.headless,
                                 save_video=not args.no_save_video, notify_kind=args.alerts or "all", speed=args.speed,
                                 meta_extra=meta)
            results.append((clip, d, c))
            if c["quit"]:
                break
    finally:
        _close(engine)
    print("\n=== Tóm tắt (kỳ vọng suy ra từ tên hành động, không phải nhãn từng frame) ===")
    for clip, d, c in results:
        m, p = c.get("fall_confirmed", 0), c.get("lying_detected", 0)
        ok = ((m + p) > 0) == clip.expected_fall
        print(f"S{clip.subject} {clip.code:<3} {clip.action_name:<15} dài {c['last_ts']}s | báo model {m} | báo tư thế {p} | "
              f"kỳ vọng {'có' if clip.expected_fall else 'không'} -> {'ĐÚNG' if ok else 'LỆCH'} | keyframe {c['keyframes']} | {d}")


def run_camera(cfg, args):
    url = args.source or cfg["source"]["stream_url"]
    rotate = args.rotate or cfg["source"]["rotate"]
    engine = build_engine(cfg)
    try:
        src = CameraSource(url, rotate) if not os.path.isfile(str(url)) else FileSource(url, rotate)
        log.info("Camera: %s | phòng %s", url, cfg["room_id"])
        run_source(cfg, "camera", "cam", src, engine, args=args, show=not args.headless, save_video=args.save_video,
                   notify_kind=args.alerts or "all", speed=args.speed, max_seconds=args.max_seconds,
                   meta_extra={"camera": {"source": str(url), "rotate": rotate}}, use_event_db=args.event_db)
    finally:
        _close(engine)


def run_sim(cfg, args):
    from zerotouch.sim import SimPose, ground_truth_rows
    engine = build_engine(cfg, need_pose=False, stub=not args.real_model)
    engine.backend = SimPose(args.noise, args.dropout, args.leg_dropout, args.seed)
    src = SyntheticSource(fps=args.fps, duration=args.duration, realtime=args.realtime)
    run_source(cfg, "sim", f"seed{args.seed}", src, engine, args=args, show=args.show, notify_kind=args.alerts or "console",
               speed=args.speed, gt_rows=ground_truth_rows(args.duration),
               meta_extra={"sim": engine.backend.params, "stub_classifier": not args.real_model})


def _read_keypoints(path):
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx, ts, size = int(r["frame_idx"]), float(r["ts"]), (int(r["width"]), int(r["height"]))
            if r["has_person"] != "1":
                yield idx, ts, None, size
                continue
            fmt = r["fmt"]
            n = 33 if fmt == "mediapipe" else 17
            nat = np.array([[float(r[f"k{i}_{c}"]) for c in ("x", "y", "z", "v")] for i in range(n)], dtype=np.float32)
            bbox = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) if r["x1"] != "" else None
            bc = float(r["box_conf"]) if r["box_conf"] != "" else None
            yield idx, ts, PoseResult(nat, fmt, bbox, bc), size


def run_replay(cfg, args):
    kp = args.keypoints or (os.path.join(args.run, "keypoints.csv") if args.run else None)
    if not kp or not os.path.isfile(kp):
        sys.exit("Cần --run <thư mục log> hoặc --keypoints <file>; keypoints.csv phải tồn tại")
    rows = list(_read_keypoints(kp))
    fmt = next((r[2].fmt for r in rows if r[2] is not None), "mediapipe")
    cfg["pose"]["backend"] = "mediapipe" if fmt == "mediapipe" else "yolo_pose"
    stub = False
    if args.run and os.path.isfile(os.path.join(args.run, "meta.json")):
        import json
        with open(os.path.join(args.run, "meta.json"), encoding="utf-8") as f:
            stub = bool(json.load(f).get("stub_classifier"))
    engine = build_engine(cfg, need_pose=False, stub=stub)
    labels = args.labels or (os.path.join(args.run, "ground_truth.csv") if args.run and os.path.isfile(os.path.join(args.run, "ground_truth.csv")) else None)

    class _Src:
        live, fps, frame_count, size, dropped, reconnects, ended = False, None, len(rows), None, 0, 0, True

        def close(self):
            pass

    run_source(cfg, "replay", os.path.basename(os.path.dirname(os.path.abspath(kp))), _Src(), engine, args=args,
               notify_kind="console", labels_path=labels, meta_extra={"replay_of": os.path.abspath(kp), "stub_classifier": stub},
               replay_kp=iter(rows))


def run_evaluate(cfg, args):
    rep = evaluation.evaluate_run(args.run, args.labels, margin=args.margin, tolerance=args.tolerance)
    print(evaluation.format_report(rep, args.run))


def run_doctor(cfg, args):
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            print(f"[OK ] {name}: {fn()}")
        except Exception as exc:
            ok = False
            print(f"[LỖI] {name}: {exc}")

    check("opencv", lambda: __import__("cv2").__version__)
    check("numpy", lambda: np.__version__)
    check("mediapipe", lambda: __import__("mediapipe").__version__)
    for mod in ("ultralytics", "paho", "requests"):
        try:
            print(f"[OK ] {mod}: {__import__(mod).__version__}")
        except Exception:
            print(f"[--  ] {mod}: chưa cài (tuỳ chọn)")
    mdir = _abs(cfg["pose"]["model_dir"])
    for f in ("pose_landmarker_lite.task", "pose_landmarker_full.task"):
        print(("[OK ] " if os.path.isfile(os.path.join(mdir, f)) else "[LỖI] ") + f"model pose {f}")
    for fold in cfg["model"]["folds"]:
        d = os.path.join(_abs(cfg["model"]["dir"]), f"fold_{fold}")
        have = all(os.path.isfile(os.path.join(d, x)) for x in ("best_model.pth", "norm_mean.npy", "norm_std.npy"))
        print(("[OK ] " if have else "[LỖI] ") + f"BiLSTM fold_{fold}: {d}")
        ok &= have
    print("Sẵn sàng." if ok else "Còn thiếu: copy thư mục models/ từ repo gốc vào thư mục dự án.")


def _close(engine):
    if engine.backend is not None and hasattr(engine.backend, "close"):
        engine.backend.close()


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
    except (KeyError, ValueError) as exc:
        sys.exit(str(exc))
    {"video": run_video, "dataset": run_dataset, "camera": run_camera, "sim": run_sim, "replay": run_replay,
     "evaluate": run_evaluate, "doctor": run_doctor}[args.mode](cfg, args)
    return 0
