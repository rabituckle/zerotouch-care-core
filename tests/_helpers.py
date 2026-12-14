import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from zerotouch.config import load_config
from zerotouch.engine import CoreEngine
from zerotouch.models.stub import StubClassifier
from zerotouch.pose.backends import PoseResult
from zerotouch.sim import SimPose

MODEL_DIR = os.path.join(ROOT, "models", "run5_stride2_aug")
HAVE_MODELS = os.path.isfile(os.path.join(MODEL_DIR, "fold_0", "best_model.pth")) and \
    os.path.isfile(os.path.join(ROOT, "models", "pose_landmarker_lite.task"))
SIZE = (640, 480)


def make_engine(over=(), classifier="stub", backend=None):
    cfg = load_config(overrides=list(over))
    clf = StubClassifier() if classifier == "stub" else classifier
    return CoreEngine(cfg, backend, clf)


def drive(engine, sim, duration, fps=15.0, lost=lambda t: False, via_wants=False, start=0.0):
    """Cho engine chạy qua kịch bản người giả; trả về (danh sách (t, event), các TickResult)."""
    out, ticks = [], []
    for i in range(int(duration * fps)):
        t = start + i / fps
        if via_wants and not engine.wants(t):
            continue
        pose = None if lost(t) else sim.estimate(None, t)
        res = engine.process_pose(pose, t, i, SIZE)
        ticks.append(res)
        out += [(round(t, 2), e.type, e.source) for e in res.events]
    return out, ticks


def to_coco(pose):
    """PoseResult MediaPipe-33 (0-1) -> PoseResult COCO-17 pixel, như YOLO-Pose trả về."""
    from zerotouch.pose.convert import COCO_FROM_MP
    sel = pose.native[COCO_FROM_MP]
    nat = np.zeros((17, 4), dtype=np.float32)
    nat[:, 0], nat[:, 1], nat[:, 3] = sel[:, 0] * SIZE[0], sel[:, 1] * SIZE[1], sel[:, 3]
    return PoseResult(nat, "coco")
