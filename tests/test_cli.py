"""Kiểm thử các chế độ chạy đầu-cuối: sim, replay, video, camera, dataset, cửa sổ live, keyframe, SQLite."""
import contextlib
import csv
import glob
import io
import json
import os
import sqlite3
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

import _helpers as H
from test_sources import FakeCap, make_video
from zerotouch import cli, evaluation
from zerotouch.datasets import caucafall
from zerotouch.sim import SimPose, ground_truth_rows


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def last_run(d):
    return sorted(glob.glob(os.path.join(d, "*")))[-1]


def sim(*extra, duration="90"):
    d = tempfile.mkdtemp()
    cli.main(["sim", "--duration", duration, "--set", f"logging.run_dir={d}", "--set", "logging.level=ERROR", *extra])
    return last_run(d)


class SimModeTest(unittest.TestCase):
    def test_logs_schema_and_report(self):
        run = sim()
        for n in ("meta.json", "run.log", "frames.csv", "features.csv", "keypoints.csv", "events.jsonl",
                  "ground_truth.csv", "report.json", "keyframes.csv"):
            self.assertTrue(os.path.isfile(os.path.join(run, n)), n)
        from zerotouch.runlog import FRAME_COLUMNS, KP_COLUMNS
        self.assertEqual(list(rows(os.path.join(run, "frames.csv"))[0]), FRAME_COLUMNS)
        self.assertEqual(list(rows(os.path.join(run, "keypoints.csv"))[0]), KP_COLUMNS)
        meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
        self.assertTrue(meta["stub_classifier"])
        self.assertIn("fsm", meta["engine"])
        rep = json.load(open(os.path.join(run, "report.json"), encoding="utf-8"))
        a = rep["alerts"]
        n = a["posture"]["expected"]
        self.assertEqual(n, 3)                                                           # 90 s = 3 lần nằm sau khi đứng/ngồi
        self.assertEqual((a["posture"]["true_positive"], a["posture"]["missed"], a["posture"]["false_alarms"]), (n, 0, 0))
        self.assertGreaterEqual(a["model"]["true_positive"], 2)                          # model có cooldown 30s nên cú thứ 3 có thể trễ
        self.assertEqual(a["model"]["false_alarms"], 0)
        self.assertEqual((a["any"]["true_positive"], a["any"]["false_alarms"]), (n, 0))  # hai nguồn không bị đếm trùng
        self.assertEqual(rep["posture"]["accuracy_strict"], 1.0)

    def test_reproducible_by_seed(self):
        a = rows(os.path.join(sim("--noise", "3", "--dropout", "0.05", "--seed", "7"), "keypoints.csv"))
        b = rows(os.path.join(sim("--noise", "3", "--dropout", "0.05", "--seed", "7"), "keypoints.csv"))
        c = rows(os.path.join(sim("--noise", "3", "--dropout", "0.05", "--seed", "8"), "keypoints.csv"))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_replay_reproduces_decisions_exactly(self):
        run = sim("--noise", "3", "--dropout", "0.05", "--leg-dropout", "0.1", "--seed", "3", duration="100")
        d = tempfile.mkdtemp()
        cli.main(["replay", "--run", run, "--set", f"logging.run_dir={d}", "--set", "logging.level=ERROR"])
        cols = ("frame_idx", "ts", "raw_posture", "stable_posture", "posture_state", "p_fall", "p_smooth", "fsm_state",
                "event", "torso_angle", "hip_ankle_ratio")
        o, r = rows(os.path.join(run, "frames.csv")), rows(os.path.join(last_run(d), "frames.csv"))
        self.assertEqual([[x[c] for c in cols] for x in o], [[x[c] for c in cols] for x in r])
        self.assertEqual(rows(os.path.join(run, "features.csv")), rows(os.path.join(last_run(d), "features.csv")))

    def test_replay_with_changed_threshold_changes_result(self):
        run = sim()
        d = tempfile.mkdtemp()
        cli.main(["replay", "--run", run, "--set", f"logging.run_dir={d}", "--set", "logging.level=ERROR",
                  "--set", "posture.lying_confirm_seconds=60"])
        rep = json.load(open(os.path.join(last_run(d), "report.json"), encoding="utf-8"))
        self.assertEqual(rep["alerts"]["posture"]["true_positive"], 0)

    def test_keyframes_cover_changes_events_and_are_indexed(self):
        run = sim()
        idx = rows(os.path.join(run, "keyframes.csv"))
        reasons = " ".join(r["reason"] for r in idx)
        for needle in ("first_frame", "posture:standing->sitting", "event:lying_detected", "event:fall_confirmed", "fsm:", "periodic"):
            self.assertIn(needle, reasons)
        for r in idx:
            self.assertTrue(os.path.isfile(os.path.join(run, "keyframes", r["file"])))
        linked = [f["keyframe"] for f in rows(os.path.join(run, "frames.csv")) if f["keyframe"]]
        self.assertEqual(linked, [r["file"] for r in idx])

    def test_keyframe_cap_keeps_alert_keyframes(self):
        run = sim("--set", "logging.max_keyframes=3")
        idx = rows(os.path.join(run, "keyframes.csv"))
        self.assertLessEqual(len([r for r in idx if "event:" not in r["reason"]]), 3)
        self.assertGreaterEqual(sum("event:lying_detected" in r["reason"] for r in idx), 2)

    def test_alarm_mode_posture_has_no_model_events(self):
        run = sim("--set", "alarm.mode=posture")
        types = {e["type"] for e in map(json.loads, open(os.path.join(run, "events.jsonl"), encoding="utf-8"))}
        self.assertIn("lying_detected", types)
        self.assertNotIn("fall_confirmed", types)

    def test_bad_override_exits_with_message(self):
        with self.assertRaises(SystemExit) as cm:
            cli.main(["sim", "--set", "alarm.nonexistent=1"])
        self.assertIn("alarm.nonexistent", str(cm.exception))


def dataset_tree(frames=600, fps=15.0):
    outer = tempfile.mkdtemp()
    root = os.path.join(outer, "Dataset CAUCAFall", "CAUCAFall")
    for sid, acts in ((9, {"Fall sitting": "FallSittingS9", "Walk": "WalkS9"}), (1, {"Walk": "WalkS1"})):
        for folder, stem in acts.items():
            d = os.path.join(root, f"Subject.{sid}", folder)
            os.makedirs(d)
            w = cv2.VideoWriter(os.path.join(d, stem + ".avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480))
            for _ in range(frames):
                w.write(np.zeros((480, 640, 3), dtype=np.uint8))
            w.release()
            cv2.imwrite(os.path.join(d, "cams900001.png"), np.zeros((8, 8, 3), np.uint8))
            open(os.path.join(d, "cams900001.txt"), "w").write("0 0.5 0.5 0.2 0.4\n")
    return outer


def sim_engine_builder(cfg, need_pose=True, stub=False):
    from zerotouch.models.stub import StubClassifier
    from zerotouch.engine import CoreEngine
    return CoreEngine(cfg, SimPose(), StubClassifier())


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outer = dataset_tree(frames=5)

    def test_resolver(self):
        root = caucafall.find_root(self.outer)
        self.assertEqual(list(caucafall.subjects(root)), [1, 9])
        clip = caucafall.resolve_clip(root, 9, "fs")
        self.assertTrue(clip.video.endswith("FallSittingS9.avi") and clip.expected_fall)
        self.assertFalse(caucafall.resolve_clip(root, 9, "w").expected_fall)
        self.assertEqual(caucafall.parse_actions(["fs", "fr", "Fall left", "puo"]), ["fs", "fr", "fl", "puo"])
        self.assertEqual(caucafall.parse_actions(["falls"]), ["fb", "ff", "fl", "fr", "fs"])
        with self.assertRaises(ValueError):
            caucafall.parse_actions(["zz"])
        with self.assertRaises(FileNotFoundError) as cm:
            caucafall.resolve_clip(root, 1, "fs")
        self.assertIn("Fall sitting", str(cm.exception))

    def test_dataset_mode_runs_clips_and_summarises(self):
        outer, d, out = dataset_tree(), tempfile.mkdtemp(), io.StringIO()
        with mock.patch.object(cli, "build_engine", sim_engine_builder), contextlib.redirect_stdout(out):
            cli.main(["dataset", "--root", outer, "--subject", "9", "--action", "fs", "w", "--headless", "--no-save-video",
                      "--alerts", "console", "--set", f"logging.run_dir={d}", "--set", "logging.level=ERROR"])
        runs = sorted(glob.glob(os.path.join(d, "*")))
        self.assertEqual(len(runs), 2)
        meta = json.load(open(os.path.join(runs[0], "meta.json"), encoding="utf-8"))
        self.assertEqual((meta["mode"], meta["dataset"]["subject"], meta["dataset"]["action_code"]), ("dataset", 9, "fs"))
        self.assertGreaterEqual(meta["summary"]["lying_detected"], 1)
        self.assertIn("ĐÚNG", [l for l in out.getvalue().splitlines() if l.startswith("S9 fs")][0])

    def test_list_and_bad_args(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["dataset", "--root", self.outer, "--list"])
        self.assertIn("Fall sitting", out.getvalue())
        for argv in (["dataset", "--root", self.outer], ["dataset", "--root", self.outer, "--subject", "5", "--action", "fs"]):
            with self.assertRaises(SystemExit):
                cli.main(argv + ["--headless"])


class RealMediaPipeTest(unittest.TestCase):
    """Chạy MediaPipe THẬT trên khung đen (không có người) để kiểm tra tích hợp video/camera với backend thật."""

    @unittest.skipUnless(H.HAVE_MODELS, "cần models/ của repo gốc")
    def test_video_mode_with_real_backend_no_person(self):
        vdir, d = tempfile.mkdtemp(), tempfile.mkdtemp()
        make_video_path = os.path.join(vdir, "black.avi")
        w = cv2.VideoWriter(make_video_path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
        for _ in range(90):
            w.write(np.zeros((120, 160, 3), dtype=np.uint8))
        w.release()
        cli.main(["video", "--dir", vdir, "--headless", "--no-save-video", "--alerts", "console",
                  "--set", f"logging.run_dir={d}", "--set", "logging.level=ERROR"])
        run = last_run(d)
        fr = rows(os.path.join(run, "frames.csv"))
        self.assertAlmostEqual(len(fr), 45, delta=3)                 # 3 s ở 30 fps -> lấy mẫu về 15 fps
        self.assertTrue(all(r["n_persons"] == "0" for r in fr))
        meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
        self.assertEqual(len(meta["video"]["sha256"]), 64)
        self.assertEqual(meta["pose"]["backend"], "mediapipe")

    @unittest.skipUnless(H.HAVE_MODELS, "cần models/ của repo gốc")
    def test_camera_mode_with_fake_phone_stream(self):
        from zerotouch import sources
        d = tempfile.mkdtemp()
        with mock.patch.object(sources.cv2, "VideoCapture", FakeCap):
            cli.main(["camera", "--source", "http://fake/video", "--headless", "--max-seconds", "1.5", "--alerts", "console",
                      "--set", f"logging.run_dir={d}", "--set", "logging.level=ERROR"])
        run = last_run(d)
        self.assertGreater(len(rows(os.path.join(run, "frames.csv"))), 5)
        meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
        self.assertEqual((meta["mode"], meta["camera"]["source"]), ("camera", "http://fake/video"))


class FakeGui:
    def __init__(self, keys=None, real_wait=False):
        self.keys, self.real_wait, self.shown = dict(keys or {}), real_wait, 0

    def namedWindow(self, *a, **k): pass
    def destroyAllWindows(self): pass
    def getWindowProperty(self, *a): return 1.0
    def imshow(self, n, img): self.shown += 1

    def waitKey(self, ms=0):
        if self.real_wait:
            time.sleep(ms / 1000.0)
        return self.keys.pop(self.shown, -1)


def run_gui(argv, gui):
    with mock.patch.dict(os.environ, {"DISPLAY": ":0"}), mock.patch.object(cli, "build_engine", sim_engine_builder), \
            mock.patch.multiple(cv2, imshow=gui.imshow, waitKey=gui.waitKey, namedWindow=gui.namedWindow,
                                destroyAllWindows=gui.destroyAllWindows, getWindowProperty=gui.getWindowProperty):
        cli.main(argv)


class GuiTest(unittest.TestCase):
    def argv(self, outer, *extra):
        return ["dataset", "--root", outer, "--subject", "9", "--no-save-video", "--alerts", "console",
                "--set", f"logging.run_dir={tempfile.mkdtemp()}", "--set", "logging.level=ERROR", *extra]

    def test_window_by_default_all_ticks_shown_and_headless_disables(self):
        outer = dataset_tree(frames=60, fps=15)
        g = FakeGui()
        run_gui(self.argv(outer, "--action", "fs", "--speed", "0"), g)
        self.assertEqual(g.shown, 60)
        g2 = FakeGui()
        run_gui(self.argv(outer, "--action", "fs", "--headless"), g2)
        self.assertEqual(g2.shown, 0)

    def test_playback_paced_to_video_time(self):
        outer = dataset_tree(frames=45, fps=15)                     # clip dài 3 giây
        g, t0 = FakeGui(real_wait=True), time.time()
        run_gui(self.argv(outer, "--action", "fs", "--speed", "1"), g)
        self.assertGreater(time.time() - t0, 2.3)
        g2, t0 = FakeGui(real_wait=True), time.time()
        run_gui(self.argv(outer, "--action", "fs", "--speed", "10"), g2)
        self.assertLess(time.time() - t0, 1.5)

    def test_n_skips_clip_and_q_quits_all(self):
        outer = dataset_tree(frames=60, fps=15)
        d = tempfile.mkdtemp()
        g = FakeGui({5: ord("n")})
        argv = self.argv(outer, "--action", "fs", "w", "--speed", "0")
        argv[argv.index("--set") + 1] = f"logging.run_dir={d}"
        run_gui(argv, g)
        self.assertEqual(len(glob.glob(os.path.join(d, "*"))), 2)
        self.assertEqual(g.shown, 5 + 60)
        d2 = tempfile.mkdtemp()
        g = FakeGui({5: ord("q")})
        argv = self.argv(outer, "--action", "fs", "w", "--speed", "0")
        argv[argv.index("--set") + 1] = f"logging.run_dir={d2}"
        run_gui(argv, g)
        self.assertEqual(len(glob.glob(os.path.join(d2, "*"))), 1)

    def test_no_display_falls_back_to_headless(self):
        if not __import__("sys").platform.startswith("linux"):
            self.skipTest("chỉ Linux")
        outer, g = dataset_tree(frames=20, fps=15), FakeGui()
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(cli, "build_engine", sim_engine_builder), \
                mock.patch.multiple(cv2, imshow=g.imshow, waitKey=g.waitKey):
            cli.main(self.argv(outer, "--action", "fs"))
        self.assertEqual(g.shown, 0)


class EventDbTest(unittest.TestCase):
    def test_camera_style_run_writes_sqlite_with_severity(self):
        from zerotouch.runner import run_source
        from zerotouch.sources import SyntheticSource
        from zerotouch.config import load_config
        d = tempfile.mkdtemp()
        db = os.path.join(d, "events.db")
        cfg = load_config(overrides=[f"logging.run_dir={d}/runs", f"logging.event_db={db}", "logging.level=ERROR"])
        eng = sim_engine_builder(cfg)
        run_source(cfg, "sim", "db", SyntheticSource(fps=15, duration=60), eng, args=None, notify_kind="console", use_event_db=True)
        con = sqlite3.connect(db)
        evs = con.execute("select severity, metadata from events").fetchall()
        self.assertGreaterEqual(len(evs), 1)
        self.assertTrue(any("source" in (m or "") for _, m in evs))


class EvaluationTest(unittest.TestCase):
    def test_labels_parsing(self):
        p = os.path.join(tempfile.mkdtemp(), "x.labels.csv")
        open(p, "w", encoding="utf-8").write("start,end,label\n0:00,0:10,đứng\n0:10,0:15,\n0:15,0:25,nam\n# note\n")
        self.assertEqual(evaluation.load_labels(p), [(0.0, 10.0, "standing"), (10.0, 15.0, "transition"), (15.0, 25.0, "lying")])

    def test_missed_and_false_alarm_counted_per_source(self):
        labels = [(0, 10, "standing"), (10, 20, "lying"), (20, 40, "standing")]
        frames = [{"ts": t / 10, "stable_posture": "standing", "event": ""} for t in range(400)]
        frames[300]["event"] = "fall_confirmed"
        frames[120]["event"] = "lying_detected"
        rep = evaluation.evaluate(frames, labels)
        self.assertEqual((rep["alerts"]["model"]["missed"], rep["alerts"]["model"]["false_alarms"]), (1, 1))
        self.assertEqual((rep["alerts"]["posture"]["true_positive"], rep["alerts"]["posture"]["false_alarms"]), (1, 0))


class DoctorTest(unittest.TestCase):
    def test_doctor_runs(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["doctor"])
        self.assertIn("opencv", out.getvalue())


if __name__ == "__main__":
    unittest.main()
