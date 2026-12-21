# ZeroTouch Care Web / IoT

## Khởi động

Tại thư mục gốc repo, dùng Python 3.10–3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m zerotouch.web
# Hoặc: .\start-web.ps1
```

Mở http://127.0.0.1:8000. Không cần Node.js hoặc bước build frontend.

## Sử dụng

1. Chọn Mô phỏng và bấm Bắt đầu để thử mà không cần camera. Bộ xương và điểm mô hình trong chế độ này là giả lập; core FSM và luật tư thế vẫn chạy thật. Khoảng giây 17 bắt đầu tình huống ngã. Mô phỏng không gửi cảnh báo ra MQTT/Telegram/âm thanh.
2. Với webcam, chọn Camera và nhập `0`; camera điện thoại dùng URL HTTP, IP camera dùng RTSP. Hỗ trợ xoay hình.
3. Với video, đặt file vào `video/`, tải lại trang rồi chọn video. Video được phát theo timestamp gốc, kết thúc sẽ dừng phiên. Video không có trong repo.
4. Chọn Model, Posture hoặc Both. Khi thiếu checkpoint, core hiện có có thể chuyển sang luật tư thế; dashboard hiển thị BiLSTM chưa hoạt động.
5. Chỉ bật “Gửi cảnh báo qua kênh đã cấu hình” khi muốn sử dụng notifier hiện tại (MQTT/Telegram/âm thanh theo config). Discord vẫn cần `tools/discord_subscriber.py` chạy riêng như README gốc.
6. Cảnh báo được giữ tới khi bấm Đã tiếp nhận. Hành động này chỉ ghi thời điểm tiếp nhận tại máy chủ; không tắt còi và không tự xác nhận người đã phục hồi. Không ghi danh tính người tiếp nhận vì phiên hiện chưa có đăng nhập.

## Dữ liệu và kiến trúc

- `zerotouch/web.py`: FastAPI, worker nền sử dụng CoreEngine và các nguồn hiện có. Chỉ một worker pipeline chạy tại một thời điểm; không chạy Uvicorn nhiều workers.
- `zerotouch/web_static/`: HTML/CSS/JavaScript cùng origin, không CDN, bố cục desktop/mobile dựa trên mẫu SVG. WebSocket cập nhật trạng thái 2 lần/giây, khung JPEG được lấy riêng (tối đa khoảng 6 lần/giây); FPS trên giao diện là tốc độ xử lý core, không phải nhịp truyền ảnh.
- `logs/web/dashboard.db`: bảng `web_events` riêng với thời điểm tiếp nhận và phục hồi. Không thay đổi DB/CLI cũ. Chỉ ghi sự kiện do phiên web và nút Help MQTT trong lúc web chạy; không tự nhập log CLI cũ.
- `logs/web/snapshots/`: ảnh tại thời điểm cảnh báo; chưa che mặt. Lịch sử mô phỏng được đánh dấu riêng và có thể lọc.
- Lịch sử/CSV hiển thị tối đa 1.000 sự kiện gần nhất; cảnh báo chưa tiếp nhận có truy vấn riêng, tối đa 1.000.
- Ngưỡng đọc từ `config/config.yaml` và `.env` khi máy chủ khởi động; không công khai token/mật khẩu qua API.
- Trang Tổng quan chỉ đếm sự kiện. Đánh giá precision/recall/F1 vẫn dùng công cụ evaluate có nhãn của core.

## MQTT / ESP32

Dashboard subscribe đúng phòng theo cấu hình: `<prefix>/<room>/device/status`, `/help`, `/ack`. Broker bật theo `notify.mqtt_host` trong config hoặc `.env`. Nếu broker không chạy, dashboard vẫn hoạt động với camera/mô phỏng và hiển thị chưa kết nối. ESP32 Online là trạng thái MQTT firmware công bố, không đảm bảo còi đang kêu. Khi mất kết nối broker, trạng thái thiết bị chuyển thành chưa xác định.

Nút Help tạo cảnh báo có thể tiếp nhận trên web. ACK nút tắt còi chỉ hiện thời điểm nút được bấm, không tự tiếp nhận vì payload firmware chưa có ID sự kiện. Chưa hỗ trợ lệnh tắt còi từ web. Phản hồi gửi Discord chưa được telemetry về dashboard.

## Phạm vi chạy

Mặc định bind loopback và không có xác thực người dùng. Bản này phục vụ demo cục bộ. Muốn xem trên điện thoại cùng mạng, chạy `python -m zerotouch.web --host 0.0.0.0` và cấu hình firewall phù hợp trong mạng tin cậy. Không triển khai công khai khi chưa bổ sung đăng nhập, HTTPS và kiểm soát truy cập. Camera được mở trên máy chủ Python, không phải camera trình duyệt điện thoại.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
node --check zerotouch/web_static/app.js
```

Kiểm thử bao gồm lưu cảnh báo qua lần mở lại DB, tiếp nhận độc lập với phục hồi, trạng thái stale, kiểm tra đầu vào, WebSocket và worker mô phỏng thật.

Kết quả kiểm tra tại máy triển khai:

- Bộ web: 4 passed. Đã kiểm tra trong trình duyệt desktop và viewport 390×844, hình ảnh pose, tiếp nhận, ảnh sự kiện và giữ lịch sử sau khởi động lại.
- Backend thật: MediaPipe và BiLSTM fold_0 nạp thành công, xử lý được khung ảnh đầu vào.
- Bộ test cũ chưa xanh toàn bộ: `test_notify.py` import `DiscordSink` đã bị bỏ khỏi core trước thay đổi web. Khi bỏ qua file này: 54 passed, 1 skipped, 2 failed (thiếu fold_1 và kiểm tra timestamp camera trên Windows). Đây không phải kết quả xác nhận mọi chức năng core đã đạt.
- Chưa kiểm thử trực tiếp camera vật lý, broker và ESP32 trên máy này. Dashboard hiện báo MQTT chưa cấu hình; cần cấu hình môi trường theo README để thử thiết bị.

Tham khảo API nền tảng: [FastAPI WebSocket](https://fastapi.tiangolo.com/advanced/websockets/), [FastAPI responses](https://fastapi.tiangolo.com/advanced/custom-response/).
