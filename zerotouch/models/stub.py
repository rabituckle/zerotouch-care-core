"""Bộ phân loại GIẢ (chỉ để kiểm tra đường ống ở chế độ `sim`). KHÔNG phải model thật.

BiLSTM thật được huấn luyện trên keypoint MediaPipe thật; bộ xương giả hoàn hảo (không nhiễu, vận tốc đúng bằng 0)
nằm ngoài phân phối nên xác suất của nó không có ý nghĩa. Stub trả P(fall) tăng theo độ nghiêng thân trung bình
gần đây (đặc trưng 0) để các tầng FSM / ghi log / thông báo được chạy đủ."""
import numpy as np


class StubClassifier:
    params = {"stub": True}

    def predict(self, seq):
        incl = float(np.mean(np.asarray(seq)[-4:, 0]))
        return float(np.clip((incl - 30.0) / 40.0, 0.0, 1.0))
