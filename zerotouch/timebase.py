"""Lấy mẫu theo THỜI GIAN về nhịp cố định (mặc định 15 fps).

Mô hình BiLSTM được huấn luyện trên đặc trưng ở ~15 fps (preprocess lấy 1 frame cách `round(src_fps/15)`).
Điện thoại/webcam có fps thay đổi, file video thường 25-30 fps; nếu đưa nguyên vào thì vận tốc/gia tốc
(đặc trưng 3, 4) và cửa sổ 30 mẫu = 2 giây đều lệch. TickSampler chọn frame theo mốc thời gian."""


class TickSampler:
    def __init__(self, fps=15.0):
        self.period = 1.0 / float(fps)
        self._t0 = None
        self._k = 0

    def reset(self):
        self._t0, self._k = None, 0

    def accept(self, ts):
        """True nếu frame ở thời điểm `ts` (giây) nên được xử lý."""
        if self._t0 is None:
            self._t0, self._k = ts, 1
            return True
        if ts >= self._t0 + (self._k - 0.25) * self.period:
            # nếu trễ nhiều chu kỳ (camera đứng hình rồi chạy lại), nhảy thẳng tới mốc hiện tại, không bắn dồn
            self._k = max(self._k + 1, int(round((ts - self._t0) / self.period)) + 1)
            return True
        return False
