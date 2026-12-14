"""Bộ phân loại ngã: trung bình xác suất của các fold BiLSTM đã chọn, kèm chuẩn hoá z-score đúng như lúc huấn luyện.

QUAN TRỌNG: model được huấn luyện trên đặc trưng đã chuẩn hoá (x - mean) / std với mean/std của tập train mỗi fold
(file norm_mean.npy / norm_std.npy). Demo của repo gốc không áp bước này khi suy luận nên đưa đặc trưng thô vào model
-> xác suất sai. Lớp này luôn áp chuẩn hoá (tắt bằng model.normalize=false chỉ để so sánh/gỡ lỗi)."""
import logging
import os

import numpy as np

from zerotouch.models.numpy_lstm import NumpyBiLSTM

log = logging.getLogger("zerotouch.model")


class FallClassifier:
    def __init__(self, model_dir, folds=(0,), normalize=True, num_layers=2, bidirectional=True):
        self.normalize = normalize
        self.members = []
        for f in folds:
            d = os.path.join(model_dir, f"fold_{f}")
            ckpt = os.path.join(d, "best_model.pth")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"Không thấy checkpoint: {ckpt} (copy thư mục models/ từ repo gốc)")
            mean = std = None
            if normalize:
                mean = np.load(os.path.join(d, "norm_mean.npy")).reshape(-1).astype(np.float32)
                std = np.load(os.path.join(d, "norm_std.npy")).reshape(-1).astype(np.float32)
            self.members.append((NumpyBiLSTM(ckpt, num_layers, bidirectional), mean, std))
        self.input_size = self.members[0][0].input_size
        self.params = {"dir": model_dir, "folds": list(folds), "normalize": normalize, "backend": "numpy"}
        log.info("FallClassifier: %s", self.params)

    def predict(self, seq):
        """seq: (T, 15) đặc trưng THÔ (đã nan_to_num) -> P(fall) trung bình các fold."""
        seq = np.asarray(seq, dtype=np.float32)
        probs = []
        for net, mean, std in self.members:
            x = (seq - mean) / (std + 1e-8) if self.normalize else seq
            probs.append(float(net.predict_proba(x)[1]))
        return float(np.mean(probs))
