import os
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

import _helpers  # noqa: F401
from zerotouch import sources
from zerotouch.sources import CameraSource, FileSource, SyntheticSource


def make_video(frames=20, fps=10.0, size=(64, 48)):
    p = os.path.join(tempfile.mkdtemp(), "t.avi")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for _ in range(frames):
        w.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    w.release()
    return p


class FileSourceTest(unittest.TestCase):
    def test_all_frames_with_video_timestamps(self):
        s = FileSource(make_video())
        got = []
        while (f := s.read()) is not None:
            got.append(f)
        self.assertEqual(len(got), 20)
        self.assertAlmostEqual(got[-1].ts, 1.9, places=3)
        self.assertTrue(s.ended)
        s.close()

    def test_rotation_and_missing_file(self):
        s = FileSource(make_video(size=(64, 48)), rotate="cw")
        self.assertEqual(s.read().image.shape[:2], (64, 48))
        with self.assertRaises(FileNotFoundError):
            FileSource("/không/tồn/tại.mp4")

    def test_ffmpeg_live_options_not_applied_to_files(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = sources.LIVE_FFMPEG_OPTIONS
        FileSource(make_video())
        self.assertNotIn("OPENCV_FFMPEG_CAPTURE_OPTIONS", os.environ)


class FakeCap:
    instances, fail_after = [], None

    def __init__(self, *a, **k):
        self.n, self.opened = 0, True
        FakeCap.instances.append(self)

    def isOpened(self): return self.opened
    def set(self, *a): return True
    def get(self, *a): return 30.0
    def release(self): self.opened = False

    def read(self):
        time.sleep(0.005)
        if FakeCap.fail_after is not None and self.n >= FakeCap.fail_after:
            return False, None
        self.n += 1
        return True, np.full((4, 6, 3), self.n % 250, dtype=np.uint8)


class CameraSourceTest(unittest.TestCase):
    def setUp(self):
        FakeCap.instances, FakeCap.fail_after = [], None
        p = mock.patch.object(sources.cv2, "VideoCapture", FakeCap)
        p.start()
        self.addCleanup(p.stop)

    def test_slow_consumer_always_gets_latest_frame(self):
        s = CameraSource("http://fake/video")
        self.addCleanup(s.close)
        s.read()
        time.sleep(0.3)
        f = s.read()
        self.assertLessEqual(FakeCap.instances[0].n - int(f.image[0, 0, 0]), 5)
        self.assertGreater(s.dropped, 10)

    def test_timestamps_are_monotonic_wall_time(self):
        s = CameraSource("http://fake/video")
        self.addCleanup(s.close)
        a, b = s.read(), s.read()
        self.assertGreater(b.ts, a.ts)

    def test_reconnects_when_stream_dies(self):
        s = CameraSource("http://fake/video", reconnect_delay=0.05)
        self.addCleanup(s.close)
        s.read()
        FakeCap.fail_after = 0
        deadline = time.time() + 4
        while s.reconnects == 0 and time.time() < deadline:
            time.sleep(0.05)
        self.assertGreaterEqual(s.reconnects, 1)

    def test_no_frame_returns_none_not_ended(self):
        FakeCap.fail_after = 0
        s = CameraSource("http://fake/video")
        self.addCleanup(s.close)
        self.assertIsNone(s.read(timeout=0.2))
        self.assertFalse(s.ended)

    def test_rotate(self):
        s = CameraSource("http://fake/video", rotate="cw")
        self.addCleanup(s.close)
        self.assertEqual(s.read().image.shape[:2], (6, 4))


class SyntheticTest(unittest.TestCase):
    def test_virtual_time_is_fast_and_exact(self):
        s = SyntheticSource(fps=15, duration=4)
        t0, n = time.time(), 0
        while (f := s.read()) is not None:
            n += 1
        self.assertEqual(n, 60)
        self.assertLess(time.time() - t0, 1.0)


if __name__ == "__main__":
    unittest.main()
