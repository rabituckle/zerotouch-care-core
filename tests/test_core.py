import unittest

import numpy as np

import _helpers as H
from zerotouch.alarm.fsm import AlarmFSM, FallState
from zerotouch.sim import SimPose, ground_truth_rows
from zerotouch.timebase import TickSampler


class TickSamplerTest(unittest.TestCase):
    def test_any_source_fps_gives_about_15_fps(self):
        for fps in (60, 30, 29.97, 25, 19, 15):
            s = TickSampler(15)
            n = sum(s.accept(i / fps) for i in range(int(fps * 10)))
            self.assertAlmostEqual(n / 10, 15, delta=1.2, msg=fps)

    def test_stall_does_not_burst(self):
        s = TickSampler(15)
        acc = [t for t in (0, 0.04, 0.08, 2.0, 2.04, 2.08, 2.12) if s.accept(t)]
        self.assertEqual(acc[:3], [0, 0.08, 2.0])


class FsmTest(unittest.TestCase):
    def run_fsm(self, profile, fps=15, upright=lambda t: False, **kw):
        f, t, out, prev = AlarmFSM(**kw), 0.0, [], None
        for dur, p in profile:
            for _ in range(int(dur * fps)):
                s = f.update(t, p, upright(t))
                if s != prev:
                    out.append((round(t, 2), s.name))
                    prev = s
                t += 1 / fps
        return out

    def test_confirmation_time_independent_of_fps(self):
        times = [self.run_fsm([(3, 0.05), (10, 0.95)], fps=fps)[-1][0] for fps in (30, 15, 10, 5)]
        self.assertEqual(self.run_fsm([(3, 0.05), (10, 0.95)])[-1][1], "FALL_CONFIRMED")
        self.assertLess(max(times) - min(times), 0.3)

    def test_brief_spike_is_not_an_alarm(self):
        self.assertNotIn("FALL_CONFIRMED", [s for _, s in self.run_fsm([(3, 0.05), (0.3, 0.95), (5, 0.05)])])

    def test_recovery_after_confirmation(self):
        out = [s for _, s in self.run_fsm([(3, .05), (10, .95), (6, .05)], upright=lambda t: t >= 13.5)]
        self.assertEqual(out[-3:], ["FALL_CONFIRMED", "RECOVERED", "NORMAL"])

    def test_cooldown_suppresses_without_flapping(self):
        out = self.run_fsm([(3, .05), (10, .95), (2, .05), (10, .95)], upright=lambda t: 13 <= t < 15, cooldown_seconds=30)
        self.assertEqual([s for _, s in out].count("FALL_CONFIRMED"), 1)
        self.assertLessEqual(len(out), 8)             # không nhấp nháy IMMINENT <-> NORMAL

    def test_person_lost_after_impact_counts_as_still(self):
        f, t = AlarmFSM(), 0.0
        for _ in range(45):
            f.update(t, 0.05, True); t += 1 / 15
        for _ in range(15):
            f.update(t, 0.95, False); t += 1 / 15
        self.assertEqual(f.state, FallState.IMPACT_DETECTED)
        for _ in range(15 * 7):
            f.no_person(t); t += 1 / 15
        self.assertEqual(f.state, FallState.FALL_CONFIRMED)
        g = AlarmFSM(lost_counts_as_still=False)
        g.state = FallState.IMPACT_DETECTED
        for i in range(15 * 7):
            g.no_person(i / 15)
        self.assertEqual(g.state, FallState.IMPACT_DETECTED)


class EngineTest(unittest.TestCase):
    def test_both_detectors_fire_and_clear(self):
        eng = H.make_engine()
        ev, _ = H.drive(eng, SimPose(), 40)
        types = [(t, s) for _, t, s in ev]
        for needed in (("fall_confirmed", "model"), ("lying_detected", "posture"), ("recovered", "model"), ("lying_cleared", "posture")):
            self.assertIn(needed, types)
        first = {k: next(t for t, e, s in ev if e == k) for k in ("lying_detected", "fall_confirmed")}
        self.assertLess(first["lying_detected"], first["fall_confirmed"])      # luật tư thế phản ứng sớm hơn

    def test_mode_selects_detectors(self):
        ev_m, _ = H.drive(H.make_engine(["alarm.mode=model"]), SimPose(), 30)
        self.assertTrue(ev_m and all(s == "model" for _, _, s in ev_m))
        ev_p, _ = H.drive(H.make_engine(["alarm.mode=posture"]), SimPose(), 30)
        self.assertTrue(ev_p and all(s == "posture" for _, _, s in ev_p))

    def test_resampling_makes_30fps_and_15fps_inputs_agree(self):
        a, _ = H.drive(H.make_engine(), SimPose(), 30, fps=15)
        b, ticks = H.drive(H.make_engine(), SimPose(), 30, fps=30, via_wants=True)
        self.assertAlmostEqual(len(ticks), 30 * 15, delta=20)
        for kind in ("lying_detected", "fall_confirmed"):
            ta = next(t for t, e, _ in a if e == kind)
            tb = next(t for t, e, _ in b if e == kind)
            self.assertAlmostEqual(ta, tb, delta=0.3)

    def test_features_use_real_dt_not_nominal(self):
        """Cùng chuyển động nhưng lấy mẫu thưa gấp đôi: vận tốc thật phải tính theo dt thật."""
        a = H.make_engine()
        _, t15 = H.drive(a, SimPose(), 20, fps=15)
        b = H.make_engine()
        _, t7 = H.drive(b, SimPose(), 20, fps=7.5)
        v15 = max(abs(r.features[3]) for r in t15 if r.features is not None and r.ts < 18)
        v7 = max(abs(r.features[3]) for r in t7 if r.features is not None and r.ts < 18)
        self.assertAlmostEqual(v15, v7, delta=max(v15, v7) * 0.6)     # cùng bậc độ lớn (không lệch gấp đôi)

    def test_person_lost_after_fall_still_confirms(self):
        ev, _ = H.drive(H.make_engine(["alarm.mode=model"]), SimPose(), 40, lost=lambda t: 18.2 <= t < 40)
        self.assertIn("fall_confirmed", [e for _, e, _ in ev])

    def test_yolo_format_disables_bilstm_but_keeps_posture(self):
        eng = H.make_engine(["pose.backend=yolo_pose"])
        self.assertFalse(eng.use_model)
        sim, out = SimPose(), []
        for i in range(30 * 15):
            t = i / 15
            res = eng.process_pose(H.to_coco(sim.estimate(None, t)), t, i, H.SIZE)
            out += [e.type for e in res.events]
        self.assertIn("lying_detected", out)
        self.assertNotIn("fall_confirmed", out)

    def test_dropouts_and_noise_do_not_break_detection(self):
        ev, _ = H.drive(H.make_engine(), SimPose(noise_px=3, dropout=0.05, leg_dropout=0.1, seed=4), 40)
        types = [e for _, e, _ in ev]
        self.assertIn("lying_detected", types)
        self.assertNotIn("lying_detected", [e for t, e, _ in ev if t < 15])        # không báo nhầm lúc đứng/ngồi

    def test_ground_truth_rows_cover_duration(self):
        rows = ground_truth_rows(100)
        self.assertEqual(rows[0][0], 0.0)
        self.assertEqual(rows[-1][1], 100)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(rows, rows[1:])))


if __name__ == "__main__":
    unittest.main()
