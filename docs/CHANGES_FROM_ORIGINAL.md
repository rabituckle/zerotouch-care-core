# Khác biệt so với repo gốc (egi03/ai-fall-detection-system) và lý do

## Lỗi/sai lệch tìm thấy khi đọc code

| # | Vấn đề ở repo gốc | Vị trí | Cách xử lý ở bản lõi |
|---|---|---|---|
| 1 | **Suy luận không chuẩn hoá đặc trưng.** Huấn luyện/đánh giá chuẩn hoá z-score bằng `norm_mean/norm_std` của từng fold (`src/training/dataset.py`, `scripts/v3_sequence_level_auc.py`...) nhưng `scripts/demo.py`, `src/webapp/pipeline.py` và `FallClassifier` không đọc hai file này. | `grep norm_mean src scripts/demo.py` chỉ ra các file train/eval | `FallClassifier` luôn áp `(x - mean) / (std + 1e-8)`; có test và cờ `model.normalize` để so sánh A/B trên cùng video |
| 2 | **dt cố định `1/15` cho mọi nguồn.** Vận tốc/gia tốc (đặc trưng 3, 4) và cửa sổ 30 mẫu "= 2 giây" chỉ đúng nếu nguồn đúng 15 fps. | `scripts/demo.py` | `TickSampler` lấy mẫu về 15 fps theo timestamp; dt thật được dùng khi tính đặc trưng |
| 3 | **FSM đếm frame và dùng đồng hồ máy.** `persistence_frames`, `stillness_frames`, `recovered_hold` tính theo số frame; cooldown dùng `time.monotonic()`. Chạy file nhanh/chậm hơn thời gian thật hoặc camera giật → kết quả khác. | `src/alarm/detector.py` | `AlarmFSM` tính theo giây của nguồn; test cho thấy thời điểm xác nhận gần như không đổi ở 5/10/15/30 fps |
| 4 | Mất người (hay xảy ra khi người nằm) không được tính trong FSM: bộ đếm đứng im. | `demo.py` | `no_person()`: sau va chạm vẫn tính bất động; mất người ngắn khi đang nghi ngã giữ đà |
| 5 | Chỉ dùng fold_0 trong demo; không có lựa chọn ensemble. | `demo.py` | `model.folds: [0]` mặc định như gốc; chọn nhiều fold bằng cấu hình (chưa kiểm chứng) |
| 6 | Không có file LICENSE dù README có huy hiệu giấy phép. | gốc repo | Ghi chú trong README |

Các điểm 1-3 là kết luận từ **đọc code**; chưa kiểm chứng ảnh hưởng thực tế lên độ chính xác bằng video thật. Thử trên bộ xương mô phỏng không có ý nghĩa vì bộ xương giả nằm ngoài phân phối huấn luyện (xác suất của model trên đó dao động rất lớn giữa các fold, cả khi có và không chuẩn hoá).

## Giữ nguyên (để tương thích với model đã huấn luyện)

Công thức 15 đặc trưng (`features/extractor.py`), `SlidingWindow`, `BaselineCalibrator`, `KeypointSmoother`, `MotionMonitor`, kiến trúc BiLSTM (2 lớp, 128 ẩn, hai chiều, trạng thái ẩn cuối ghép lại), ngữ nghĩa các trạng thái FSM (NORMAL → IMMINENT → IMPACT → CONFIRMED → RECOVERED), `EventLogger` SQLite.

## Thay đổi cấu trúc

- Suy luận BiLSTM bằng numpy đọc trực tiếp `.pth` (không cần torch); `scripts/verify_numpy_backend.py` đối chiếu với torch.
- Cấu hình một file YAML + `--set` + `.env`, thay cho nhiều tham số rải rác.
- Nguồn video thống nhất (`FileSource`, `CameraSource`, `SyntheticSource`) với mốc thời gian chuẩn.
- Thêm: luật đứng/ngồi/nằm, `AlertGate`, MQTT/Telegram, log đầy đủ + keyframe + replay + evaluate, dataset CAUCAFall.

## Đã loại khỏi lõi (còn trong repo gốc)

Huấn luyện và xử lý dữ liệu (`src/training`, `src/data_processing`, `scripts/train*`), ST-GCN, Transformer-LSTM, RTMPose, Integrated Gradients, VLM (Gemini), webapp FastAPI, phân tích ablation. Nếu cần đưa lại phần huấn luyện vào lõi (kèm chuẩn hoá và lấy mẫu thời gian thống nhất), hãy báo.
