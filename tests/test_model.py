import os
import unittest

import numpy as np

import _helpers as H
from zerotouch.models.classifier import FallClassifier
from zerotouch.models.numpy_lstm import NumpyBiLSTM, _lstm_direction

CKPT = os.path.join(H.MODEL_DIR, "fold_0", "best_model.pth")


def ref_logits(sd, x):
    """Cài đặt tham chiếu viết độc lập bằng vòng lặp thuần (công thức LSTM của PyTorch: cổng i, f, g, o)."""
    sig = lambda v: 1 / (1 + np.exp(-v))

    def run(x, w_ih, w_hh, b_ih, b_hh, rev):
        Hn = w_hh.shape[1]
        h, c, out = np.zeros(Hn), np.zeros(Hn), np.zeros((len(x), Hn))
        for t in (range(len(x) - 1, -1, -1) if rev else range(len(x))):
            g = w_ih @ x[t] + b_ih + w_hh @ h + b_hh
            i, f, gg, o = sig(g[:Hn]), sig(g[Hn:2 * Hn]), np.tanh(g[2 * Hn:3 * Hn]), sig(g[3 * Hn:])
            c = f * c + i * gg
            h = o * np.tanh(c)
            out[t] = h
        return out, h

    x = x.astype(np.float64)
    hs = []
    for layer in range(2):
        outs = []
        hs = []
        for suf, rev in (("", False), ("_reverse", True)):
            o, h = run(x, sd[f"lstm.weight_ih_l{layer}{suf}"], sd[f"lstm.weight_hh_l{layer}{suf}"],
                       sd[f"lstm.bias_ih_l{layer}{suf}"], sd[f"lstm.bias_hh_l{layer}{suf}"], rev)
            outs.append(o)
            hs.append(h)
        x = np.concatenate(outs, 1)
    return np.concatenate(hs) @ sd["fc.weight"].T + sd["fc.bias"]


@unittest.skipUnless(H.HAVE_MODELS, "cần thư mục models/ của repo gốc")
class NumpyBiLSTMTest(unittest.TestCase):
    def test_matches_independent_reference_loop(self):
        m = NumpyBiLSTM(CKPT)
        rng = np.random.RandomState(1)
        for _ in range(5):
            x = rng.randn(30, 15).astype(np.float32) * rng.uniform(0.3, 3)
            np.testing.assert_allclose(m.logits(x), ref_logits(m.sd, x), atol=1e-4)

    def test_probabilities_are_valid_and_deterministic(self):
        m = NumpyBiLSTM(CKPT)
        x = np.random.RandomState(2).randn(30, 15).astype(np.float32)
        p = m.predict_proba(x)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
        np.testing.assert_array_equal(p, m.predict_proba(x))

    def test_architecture_read_from_checkpoint(self):
        m = NumpyBiLSTM(CKPT)
        self.assertEqual((m.input_size, m.hidden), (15, 128))


@unittest.skipUnless(H.HAVE_MODELS, "cần thư mục models/ của repo gốc")
class ClassifierTest(unittest.TestCase):
    def test_zscore_is_applied_exactly_like_training(self):
        c = FallClassifier(H.MODEL_DIR, folds=[0], normalize=True)
        net, mean, std = c.members[0]
        x = np.random.RandomState(3).randn(30, 15).astype(np.float32) * 5 + 2
        manual = float(net.predict_proba((x - mean) / (std + 1e-8))[1])
        self.assertAlmostEqual(c.predict(x), manual, places=6)

    def test_normalize_flag_changes_output(self):
        x = np.random.RandomState(4).randn(30, 15).astype(np.float32) * 20
        a = FallClassifier(H.MODEL_DIR, folds=[0], normalize=True).predict(x)
        b = FallClassifier(H.MODEL_DIR, folds=[0], normalize=False).predict(x)
        self.assertNotAlmostEqual(a, b, places=3)

    @unittest.skipUnless(os.path.isfile(os.path.join(H.MODEL_DIR, "fold_1", "best_model.pth")),
                         "cần thêm fold_1 trong models/")
    def test_multiple_folds_average(self):
        x = np.random.RandomState(5).randn(30, 15).astype(np.float32)
        singles = [FallClassifier(H.MODEL_DIR, folds=[f]).predict(x) for f in (0, 1)]
        both = FallClassifier(H.MODEL_DIR, folds=[0, 1]).predict(x)
        self.assertAlmostEqual(both, float(np.mean(singles)), places=5)

    def test_ensemble_averages_member_predictions(self):
        x = np.random.RandomState(5).randn(30, 15).astype(np.float32)
        clf = FallClassifier(H.MODEL_DIR, folds=[0, 0], normalize=True)
        net0, mean0, std0 = clf.members[0]
        net1, mean1, std1 = clf.members[1]
        clf.members[1] = (net1, mean1 + 1.0, std1)
        p0 = float(net0.predict_proba((x - mean0) / (std0 + 1e-8))[1])
        p1 = float(net1.predict_proba((x - (mean1 + 1.0)) / (std1 + 1e-8))[1])
        self.assertNotAlmostEqual(p0, p1, places=4)
        self.assertAlmostEqual(clf.predict(x), float(np.mean([p0, p1])), places=6)

    def test_missing_checkpoint_has_helpful_error(self):
        with self.assertRaises(FileNotFoundError) as cm:
            FallClassifier("/nonexistent", folds=[0])
        self.assertIn("models", str(cm.exception))

    def test_real_pipeline_runs_end_to_end_with_real_weights(self):
        """Chỉ kiểm tra ĐƯỜNG ỐNG (không kiểm tra độ chính xác: bộ xương giả nằm ngoài phân phối huấn luyện)."""
        from zerotouch.sim import SimPose
        eng = H.make_engine(["alarm.mode=model"], classifier=FallClassifier(H.MODEL_DIR, folds=[0]))
        _, ticks = H.drive(eng, SimPose(), 12)
        probs = [r.p_fall for r in ticks if r.p_fall is not None]
        self.assertGreater(len(probs), 100)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        self.assertEqual(ticks[28].p_fall is None, True)     # cửa sổ 30 mẫu chưa đầy -> chưa dự đoán
        self.assertIsNotNone(ticks[29].p_fall)


if __name__ == "__main__":
    unittest.main()
