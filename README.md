# ZeroTouch Care — Giám sát và cảnh báo té ngã

ZeroTouch Care là project demo giám sát một người qua video. Pipeline nhận hình ảnh từ video, camera điện thoại/webcam/IP camera hoặc mô phỏng; chạy nhận diện tư thế và BiLSTM; ghi sự kiện; rồi phát cảnh báo qua các kênh đã cấu hình. MQTT là luồng sự kiện cho Discord subscriber và mạch ESP32-WROOM.

## Lời cảm ơn

Xin cảm ơn tác giả dự án [egi03/ai-fall-detection-system](https://github.com/egi03/ai-fall-detection-system) vì đã cung cấp lõi pipeline nhận diện tư thế và phân loại té ngã (BiLSTM + FSM) làm nền tảng phát triển cho ZeroTouch Care.

## Tính năng

- Web dashboard responsive: giám sát, nguồn camera/video/mô phỏng, lớp pose, tiếp nhận cảnh báo, lịch sử SQLite, xuất CSV và trạng thái MQTT/ESP32. Xem [hướng dẫn web](docs/WEB_DASHBOARD.md).

- Nhận video từ file, camera điện thoại Android, webcam USB, camera IP/RTSP và dataset CAUCAFall.
- Ước lượng pose bằng MediaPipe hoặc YOLO Pose. BiLSTM dùng keypoint MediaPipe; luật tư thế có thể chạy với cả hai backend.
- Chạy hai nhánh phát hiện song song:
  - BiLSTM + FSM: `NORMAL → IMMINENT → IMPACT_DETECTED → FALL_CONFIRMED → RECOVERED`.
  - Luật hình học tư thế: phát hiện chuyển từ đứng/ngồi sang nằm, nhắc lại và nhận biết đứng dậy.
- Chống gửi trùng giữa các nhánh; ghi keypoint, đặc trưng, trạng thái FSM, sự kiện và keyframe để xem lại.
- Cảnh báo Console, âm thanh máy tính, MQTT, Telegram; Discord nhận sự kiện thông qua MQTT subscriber.
- ESP32-WROOM nhận cảnh báo té ngã để bật còi/LED; nút riêng tắt còi và gọi trợ giúp lên Discord.
- Chạy mô phỏng, đánh giá một run, chạy lại từ keypoint đã ghi, hoặc đánh giá hàng loạt video theo nhãn trong tên file.

## Luồng tổng thể

```text
Điện thoại / webcam / file video
              │
              ▼
        Python ZeroTouch
        ├─ MediaPipe / YOLO Pose
        ├─ BiLSTM + AlarmFSM
        ├─ luật tư thế
        └─ AlertGate + event logs
              │
              ├─ Console / âm thanh / Telegram
              └─ MQTT broker (Mosquitto)
                    ├─ Discord subscriber ──► Discord webhook
                    └─ ESP32-WROOM ──► còi + LED + nút tắt còi
                              └─ nút trợ giúp ──► MQTT /help ──► Discord
```

Camera không gửi trực tiếp lên Discord hoặc ESP32. Máy tính chạy Python xử lý ảnh và publish sự kiện lên broker. Discord subscriber và ESP32 cùng nhận sự kiện MQTT.

## Yêu cầu

- Windows 10/11 (các lệnh ví dụ dùng PowerShell/CMD), Python 3.10–3.12.
- Repo giữ sẵn model pose Lite/Full và bộ BiLSTM tối thiểu dùng theo cấu hình mặc định: `models/pose_landmarker_{lite,full}.task` và `models/run5_stride2_aug/fold_0/{best_model.pth,norm_mean.npy,norm_std.npy}`. Model Heavy, fold bổ sung và training artifacts không nằm trong repo.
- Docker Desktop nếu chạy Mosquitto bằng `docker compose`.
- Camera trực tiếp: điện thoại Android có app phát luồng camera, webcam USB hoặc camera IP.
- Mạch: ESP32-WROOM DevKit, còi buzzer chủ động 5V, transistor NPN, LED, điện trở và hai nút nhấn.

BiLSTM suy luận bằng NumPy, không yêu cầu PyTorch. Nếu không có model checkpoint, project có thể chạy nhánh luật tư thế; `python -m zerotouch doctor` sẽ báo tình trạng model.

## Clone repo và chuẩn bị lần đầu

Repo có quyền riêng tư. Người nhận cần được cấp quyền GitHub trước khi clone. Video demo, log chạy, snapshot và kết quả CSV không được lưu trong Git để tránh tải dữ liệu nặng. Người dùng tự đưa video vào `video/`; log và CSV sẽ được tạo lại khi chạy. `.env` hiện được giữ trong repo riêng này để người nhận có cấu hình dùng chung; chỉ chia sẻ repo với người được phép xem các giá trị trong file đó.

```powershell
git clone https://github.com/rabituckle/zerotouch-care-core.git
cd zerotouch-care-core

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# .env đã có sẵn trong repo; chỉ tạo từ mẫu nếu thiếu
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

python -m zerotouch doctor
```

Nếu `doctor` báo thiếu model, kiểm tra Git đã checkout các file tối thiểu nêu trên; nếu chỉ muốn demo luật tư thế thì đặt `--set alarm.mode=posture`. Không cần chép thư mục logs, video hoặc toàn bộ model-training artifacts để cài Python.

Chuẩn bị tùy theo demo:

| Demo | Cần chuẩn bị thêm |
|---|---|
| `sim` | Không cần video hoặc camera. |
| `video` / `evaluate_video_batch.py` | Chép clip vào `video/`. Batch đánh dấu tên có `Fall` là ngã, tên khác là không ngã. |
| Android qua USB | Cài ADB/Android Platform Tools, bật USB debugging và dùng app phát camera; chạy `adb forward tcp:8080 tcp:8080`. |
| Android qua Wi-Fi | Cài app camera stream, điện thoại và máy tính cùng mạng; cập nhật URL/IP theo app. |
| Webcam / RTSP | Cắm webcam hoặc chuẩn bị URL RTSP và thông tin camera. |
| Dataset CAUCAFall | Lấy dataset riêng, giải nén rồi truyền thư mục vào `--root`; dataset không nằm trong repo. |
| MQTT / Discord | Cài Docker Desktop, cấu hình webhook trong `.env`, khởi động broker và Discord subscriber. |
| ESP32-WROOM | Cài Arduino IDE, ESP32 board package, PubSubClient và ArduinoJson; nhập Wi-Fi và IP máy tính chạy broker vào sketch. |

## Cài đặt Python

Mở terminal ở thư mục gốc project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m zerotouch doctor
```

Nếu PowerShell chặn kích hoạt môi trường ảo, cho phép tạm trong cửa sổ hiện tại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Mở `.env` để cấu hình các giá trị dùng thường xuyên. Vì `.env` được theo dõi trong repo riêng này, thay đổi cục bộ sẽ hiện trong `git status`. Các tham số đầy đủ nằm trong `config/config.yaml`; ghi đè từng lần chạy bằng `--set key=value`.

## Chạy demo

Các lệnh dưới đây dùng `python -m zerotouch <chế độ>`. Video và dataset mở cửa sổ mặc định; nhấn `q` để thoát, `n` để sang clip tiếp theo, `space` để tạm dừng và `.` để tiến một mẫu khi đang tạm dừng. Thêm `--headless` khi chế độ hỗ trợ để chạy không cửa sổ.

### 1. Video quay sẵn

Đặt video ở `https://drive.google.com/drive/folders/1KAz1zWrJ1U4rm_J8pRBJi1W134jHsq-V?usp=sharing` vào `video/`:

```powershell
# Chạy lần lượt mọi video trong video/
python -m zerotouch video

# Chạy riêng một clip
python -m zerotouch video --file "Subject.3-Fall right.avi"

# Chạy không cửa sổ; --speed 0 xử lý nhanh nhất
python -m zerotouch video --file "Subject.3-Fall right.avi" --headless --speed 0

# Chỉ ghi log Console, không phát MQTT/Telegram/Discord
python -m zerotouch video --file "clip.avi" --alerts console

# Đánh giá clip với file nhãn start,end,label cạnh video
python -m zerotouch video --file "clip.avi" --labels "clip.labels.csv" --headless
```

### 2. Đánh giá toàn bộ video theo nhãn tên file

`tools/evaluate_video_batch.py` chạy các clip trong thư mục, coi tên chứa `Fall` là clip ngã và các tên khác là clip không ngã. Cảnh báo được đánh giá theo `fall_confirmed` hoặc `lying_detected`. Kết quả CSV phân loại từng clip là bắt đúng, bỏ sót hoặc báo nhầm; mỗi lần chạy cũng tạo log riêng trong `logs/runs/`.

```powershell
python tools\evaluate_video_batch.py --video-dir video

# Đường dẫn CSV tùy chọn
python tools\evaluate_video_batch.py --video-dir video --output logs\evaluations\ket_qua.csv
```

CSV mặc định được tạo dưới `logs/evaluations/`. Batch chỉ dùng Console, không gửi cảnh báo lên MQTT/Discord. Video cần có nhãn trong tên file theo quy ước `Fall`/không `Fall`.

### 3. Camera điện thoại qua USB

Một cách phổ biến là dùng Android Debug Bridge (`adb`) để chuyển tiếp cổng. Bật USB debugging, nối điện thoại với máy tính, khởi động server camera trong app rồi chạy:

```powershell
adb devices
adb forward tcp:8080 tcp:8080
python -m zerotouch camera --source "http://127.0.0.1:8080/video" --rotate cw
```

Nếu luồng camera có hướng đúng thì bỏ `--rotate cw`. Nếu app phát luồng qua cổng hoặc đường dẫn khác, thay URL cho khớp app.

### 4. Camera điện thoại qua Wi-Fi, webcam hoặc RTSP

```powershell
# IP Webcam trên Android: thay IP bằng IP hiển thị trong app
python -m zerotouch camera --source "http://192.168.1.50:8080/video" --rotate cw

# Webcam mặc định
python -m zerotouch camera --source 0

# Camera IP RTSP: thay thông tin đăng nhập, IP và path theo thiết bị
python -m zerotouch camera --source "rtsp://USER:PASS@192.168.1.60:554/stream1"

# Camera giới hạn thời gian; tùy chọn lưu video và event vào SQLite
python -m zerotouch camera --source 0 --max-seconds 300 --save-video --event-db
```

### 5. Dataset CAUCAFall

```powershell
# Liệt kê dữ liệu
python -m zerotouch dataset --root "C:\duong-dan\CAUCAFall" --list

# Một số hành động của Subject 9
python -m zerotouch dataset --root "C:\duong-dan\CAUCAFall" --subject 9 --action fs fr fl h puo

# Chạy nhóm fall, không gửi ra kênh ngoài
python -m zerotouch dataset --root "C:\duong-dan\CAUCAFall" --subject 9 --action falls --alerts console
```

Mã hành động: `fb` Fall backwards, `ff` Fall forward, `fl` Fall left, `fr` Fall right, `fs` Fall sitting; `h` Hop, `k` Kneel, `puo` Pick up object, `sd` Sit down, `w` Walk. Có thể dùng `falls`, `adl` hoặc `all`.

### 6. Mô phỏng

Mô phỏng không cần camera, dùng để xem pipeline và kênh cảnh báo. `sim` mặc định không gửi ra mọi kênh; thêm `--alerts all` nếu muốn:

```powershell
python -m zerotouch sim --duration 40
python -m zerotouch sim --duration 40 --alerts all --set notify.mqtt_host=localhost
python -m zerotouch sim --duration 40 --realtime --show
```

Các cờ mô phỏng khác: `--fps` đặt nhịp mô phỏng, `--noise` thêm nhiễu pose, `--dropout`/`--leg-dropout` mô phỏng mất keypoint, `--seed` cố định dữ liệu ngẫu nhiên. `--real-model` chạy BiLSTM thật trên dữ liệu giả; xác suất đó không đại diện độ chính xác trên người thật.

### 7. Replay và evaluate một run

`replay` chạy lại quyết định từ `keypoints.csv`, không cần suy luận pose lại. Có thể thay ngưỡng để so kết quả. `evaluate` so run với file nhãn theo từng khoảng thời gian.

```powershell
$run = (Get-ChildItem .\logs\runs | Sort-Object Name | Select-Object -Last 1).FullName
python -m zerotouch replay --run $run --set alarm.confidence_threshold=0.6
python -m zerotouch evaluate --run $run --labels video\clip.labels.csv
```

### 8. Kiểm tra môi trường

```powershell
python -m zerotouch doctor
```

## Kết nối MQTT, Discord và ESP32

### MQTT và Discord

1. Điền webhook Discord vào `.env` (`ZT_DISCORD_WEBHOOK_URL=...`).
2. Khởi động broker và subscriber trong hai terminal:

```powershell
docker compose up -d broker
python tools\discord_subscriber.py --host localhost
```

3. Chạy video/camera với MQTT bật:

```powershell
python -m zerotouch video --file "Subject.3-Fall right.avi" --alerts all --set notify.mqtt_host=localhost
```

Hoặc đặt `ZT_MQTT_HOST=localhost` trong `.env` rồi chạy pipeline. Discord subscriber nghe `zerotouch/+/fall` và `zerotouch/+/help`; nó chuyển cảnh báo fall và yêu cầu trợ giúp lên webhook.

Khởi động Discord subscriber và ESP32 trước sự kiện: topic cảnh báo té ngã không retained, nên thiết bị vừa kết nối sau khi sự kiện đã publish sẽ không nhận lại sự kiện cũ. Nút gọi trợ giúp ESP32 vẫn hoạt động khi pipeline camera không chạy, miễn là broker và Discord subscriber còn hoạt động.

Có thể theo dõi sự kiện MQTT bằng subscriber đơn giản:

```powershell
python tools\alert_subscriber.py --host localhost
```

Python trên cùng máy dùng `localhost`; ESP32 phải dùng **địa chỉ IPv4 LAN của máy tính** chạy broker, không dùng `localhost`. Xem IP bằng `ipconfig`. ESP32 và broker cần cùng mạng hoặc có thể định tuyến tới nhau; Windows Firewall phải cho phép TCP `1883`.

### Sketch ESP32-WROOM

Sketch và sơ đồ lắp chi tiết: [firmware/esp32_wroom_alarm/README.md](firmware/esp32_wroom_alarm/README.md), code: [esp32_wroom_alarm.ino](firmware/esp32_wroom_alarm/esp32_wroom_alarm.ino).

Trong Arduino IDE:

1. Cài board **esp32 by Espressif Systems** qua Boards Manager.
2. Cài thư viện **PubSubClient** và **ArduinoJson** qua Library Manager.
3. Mở `.ino`; sửa `WIFI_SSID`, `WIFI_PASSWORD`, `MQTT_HOST` thành IP máy tính, và `ROOM_ID`.
4. Chọn **ESP32 Dev Module**, COM port của board, rồi Upload.
5. Mở Serial Monitor `115200 baud`; đợi thông báo subscribe topic.

Nút trợ giúp GPIO33 gửi `help_requested` lên `<prefix>/<room>/help`; nó hoạt động không cần pipeline camera, nhưng broker và Discord subscriber phải chạy. Nút GPIO26 tắt còi cục bộ; firmware publish ACK lên `<prefix>/<room>/ack`, nhưng server hiện chưa xử lý ACK này.

Để thử riêng nút trợ giúp, bật broker, chạy Discord subscriber như trên, cấp nguồn ESP32 rồi bấm nút GPIO33. Không cần khởi động camera hoặc lệnh `zerotouch`.

## Cấu hình phát hiện

Một số cài đặt hiện tại trong `config/config.yaml`:

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `alarm.mode` | `both` | Chạy model và luật tư thế song song |
| `alarm.confidence_threshold` | `0.75` | Ngưỡng xác suất model để tích lũy xác nhận |
| `alarm.persistence_seconds` | `0.67` | Thời gian vượt ngưỡng trước `IMPACT_DETECTED` |
| `alarm.stillness_seconds` | `2.0` | Thời gian model cần xác nhận sau impact |
| `alarm.upright_grace_seconds` | `0.5` | Chịu tư thế đứng thoáng qua trong lúc xác nhận |
| `posture.lying_confirm_seconds` | `1.5` | Thời gian nằm ổn định trước khi luật tư thế báo |
| `alarm.dedupe_seconds` | `30` | Chặn hai detector gửi trùng một cảnh báo |

Thay cấu hình cho một lần chạy:

```powershell
python -m zerotouch video --file clip.avi --set alarm.mode=posture
python -m zerotouch video --file clip.avi --set alarm.mode=model --set alarm.stillness_seconds=1.5
```

`impact` là trạng thái trung gian, không phải cảnh báo đã xác nhận. Cảnh báo model là `fall_confirmed`; nhánh tư thế có `lying_detected`. Thay các ngưỡng làm đổi độ nhạy và nguy cơ báo nhầm.

## Cấu trúc source chính

| Đường dẫn | Vai trò |
|---|---|
| `zerotouch/cli.py` | CLI cho video, camera, dataset, sim, replay, evaluate, doctor |
| `zerotouch/sources.py` | Đọc file video, camera trực tiếp và lấy mẫu theo timestamp |
| `zerotouch/engine.py` | Ghép pose, đặc trưng, model, FSM, luật tư thế và sự kiện |
| `zerotouch/pose/` | Backend MediaPipe/YOLO, chuyển keypoint, làm mượt |
| `zerotouch/features/` | Trích xuất, chuẩn hóa và lưu cửa sổ đặc trưng cho BiLSTM |
| `zerotouch/models/` | Nạp model/checkpoint BiLSTM bằng NumPy và classifier giả cho demo |
| `zerotouch/alarm/fsm.py` | FSM cảnh báo té ngã theo thời gian video |
| `zerotouch/posture.py` | Phân lớp tư thế và phát hiện nằm/đứng dậy |
| `zerotouch/notify.py` | AlertGate, Console, âm thanh, MQTT và Telegram |
| `zerotouch/mqtt.py` | MQTT publisher, trạng thái kết nối và LWT |
| `tools/discord_subscriber.py` | Subscribe MQTT rồi POST sự kiện lên Discord webhook |
| `tools/alert_subscriber.py` | Subscriber console để theo dõi sự kiện MQTT |
| `tools/evaluate_video_batch.py` | Chạy batch video và xuất CSV đúng/bỏ sót/báo nhầm theo tên file |
| `firmware/esp32_wroom_alarm/` | Arduino sketch và sơ đồ lắp mạch ESP32-WROOM |
| `config/config.yaml`, `.env` | Cấu hình mặc định và cấu hình riêng của máy |

## Log đầu ra

Mỗi nguồn tạo thư mục trong `logs/runs/<timestamp>_<mode>_<name>/`:

- `run.log`: sự kiện, chuyển trạng thái và cảnh báo trong lần chạy.
- `events.jsonl`: sự kiện phát hiện cùng payload; `impact`/`imminent` được ghi để debug, cảnh báo xác nhận có loại riêng.
- `frames.csv`: trạng thái theo mẫu, pose, góc thân, xác suất và trạng thái FSM.
- `keypoints.csv`, `features.csv`: dữ liệu phục vụ replay và phân tích.
- `keyframes/`, `snapshots/`: ảnh chọn lọc và ảnh tại thời điểm cảnh báo.
- `meta.json`: cấu hình, thông tin nguồn và tham số engine; token/webhook được che trong meta.

Lịch sử sự kiện sản phẩm có thể ghi vào `logs/events.db` khi bật tùy chọn event DB cho camera.

## Lưu ý thiết kế mạch

- Dùng ESP32-WROOM DevKit chạy Wi-Fi **2.4 GHz**; ESP32 không kết nối Wi-Fi 5 GHz.
- Dùng buzzer **chủ động piezo 5V, hai chân**. Không nối trực tiếp buzzer 5V vào GPIO.
- Điều khiển buzzer qua NPN 2N2222/S8050: GPIO25 qua 1 kΩ tới base; thêm 10 kΩ từ base xuống GND; emitter xuống GND; collector nối cực âm buzzer; cực dương buzzer lên 5V/VIN.
- Cực dương LED qua điện trở 330 Ω tới GPIO27 (đỏ) hoặc GPIO14 (xanh); cực âm xuống GND.
- Nút mute GPIO26 và nút help GPIO33 nối xuống GND; firmware dùng `INPUT_PULLUP`, không cần điện trở ngoài.
- Các phần dùng chung mass GND. Nếu dùng nguồn 5V riêng cho buzzer, nối chung GND nhưng tránh cấp ngược 5V vào VIN khi USB đang cấp board.
- Kiểm tra sơ đồ chân B/C/E của transistor mua thực tế; thứ tự chân thay đổi theo loại/nhà sản xuất.
- Mạch mất kết nối broker thì LED xanh nhấp nháy; cảnh báo MQTT không đến thiết bị khi broker/Wi-Fi mất. Nút help được giữ tạm trong RAM và gửi khi kết nối lại, không được lưu qua lần mất điện.
- Firmware tắt còi sau 30 giây hoặc ngay khi bấm mute; LED đỏ còn sáng đến sự kiện `recovered`/`lying_cleared`.

## Giới hạn và quyền riêng tư

- Hệ thống xử lý một người trong khung hình. Kết quả pose phụ thuộc ánh sáng, góc camera, che khuất và khoảng cách.
- Luật tư thế dùng hình học 2D; nằm trên giường/nệm có thể bị coi là nằm. Cần kiểm tra trên góc đặt camera thực tế.
- Chất lượng BiLSTM phụ thuộc checkpoint và dữ liệu. AUC trong tài liệu repo gốc không đảm bảo độ chính xác trên camera triển khai.
- Camera điện thoại qua USB dùng ADB; camera Wi-Fi/RTSP cần mạng phù hợp và có thể có độ trễ.
- MQTT cấu hình mẫu dùng anonymous, không TLS; phù hợp demo trong mạng tin cậy, không nên mở broker trực tiếp ra Internet.
- Ảnh snapshot và video/log có thể chứa dữ liệu riêng tư; đặt quyền truy cập và thời hạn lưu phù hợp.
- Webhook Discord là bí mật. Không commit `.env` hoặc ghi URL webhook vào log chia sẻ.

