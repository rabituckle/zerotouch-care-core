# Thư mục video quay sẵn

Copy video (`.mp4 .avi .mov .mkv .webm .m4v`) vào đây rồi chạy `python -m zerotouch video`.

File nhãn (tuỳ chọn, để chấm điểm) đặt cạnh video: `<tên>.labels.csv`

```csv
start,end,label
0,12,standing
12,13.5,transition
13.5,30,sitting
30,31,transition
31,45,lying
```
Thời gian tính bằng giây hoặc `mm:ss`; nhãn `standing / sitting / lying` (hoặc `dung / ngoi / nam`); đoạn chuyển tiếp ghi `transition`.
Có file nhãn thì chương trình tự in báo cáo (ma trận nhầm lẫn, cảnh báo đúng/bỏ sót/thừa theo từng nguồn: BiLSTM, luật tư thế, bất kỳ).
