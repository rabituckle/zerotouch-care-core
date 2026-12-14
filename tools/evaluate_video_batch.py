"""Chạy toàn bộ video trong một thư mục và đối chiếu cảnh báo với nhãn trong tên file.

Mặc định: tên file có từ ``Fall`` là video ngã; các tên còn lại là video không ngã.
Ví dụ: python tools/evaluate_video_batch.py --video-dir video
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zerotouch.cli import _close
from zerotouch.config import ROOT as PROJECT_ROOT, load_config
from zerotouch.runner import _abs, build_engine, run_source
from zerotouch.sources import FileSource, list_videos

CONFIRMED_EVENTS = {"fall_confirmed", "lying_detected"}


def expected_fall(filename):
    return bool(re.search(r"fall", filename, re.IGNORECASE))


def read_events(run_dir):
    path = os.path.join(run_dir, "events.jsonl")
    events = []
    if not os.path.isfile(path):
        return events
    with open(path, encoding="utf-8") as source:
        for line in source:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") in CONFIRMED_EVENTS:
                events.append(event)
    return events


def outcome(expected, detected):
    if expected and detected:
        return "ĐÚNG - có cảnh báo"
    if expected:
        return "BỎ SÓT - video ngã"
    if detected:
        return "BÁO NHẦM - video không ngã"
    return "ĐÚNG - không cảnh báo"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", default="video", help="thư mục video (mặc định: video/)")
    parser.add_argument("--config", help="file config YAML tùy chọn")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="ghi đè cấu hình; dùng lặp lại được")
    parser.add_argument("--rotate", choices=("none", "cw", "ccw", "180"), default="none")
    parser.add_argument("--output", help="đường dẫn CSV kết quả; mặc định logs/evaluations/video_batch_<time>.csv")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config, args.set)
    video_dir = _abs(args.video_dir)
    videos = list_videos(video_dir)
    if not videos:
        parser.error(f"không tìm thấy video trong {video_dir}")

    # Batch đánh giá không phát âm thanh, MQTT, Telegram hoặc Discord.
    cfg["notify"]["sound"] = False
    engine = build_engine(cfg)
    rows = []
    try:
        for index, path in enumerate(videos, 1):
            name = os.path.splitext(os.path.basename(path))[0]
            expected = expected_fall(name)
            logging.info("[%d/%d] %s | nhãn theo tên: %s", index, len(videos), os.path.basename(path),
                         "có ngã" if expected else "không ngã")
            engine.reset()
            source = FileSource(path, args.rotate)
            run_dir, _, stats = run_source(
                cfg, "video_batch", name, source, engine, args=SimpleNamespace(), show=False,
                save_video=False, notify_kind="console", speed=0,
                meta_extra={"video": {"path": os.path.abspath(path), "label_from_filename": expected}},
            )
            events = read_events(run_dir)
            detected = bool(events)
            rows.append({
                "video": os.path.basename(path),
                "nhan_theo_ten": "co nga" if expected else "khong nga",
                "ket_qua": outcome(expected, detected),
                "co_canh_bao": detected,
                "su_kien_canh_bao": ";".join(e["type"] for e in events),
                "thoi_diem_giay": ";".join(str(e.get("ts", "")) for e in events),
                "thoi_luong_video_giay": stats.get("last_ts", ""),
                "thu_muc_log": os.path.relpath(run_dir, PROJECT_ROOT),
            })
            if stats.get("quit"):
                logging.warning("Đã dừng theo yêu cầu; ghi CSV cho %d video đã xử lý.", len(rows))
                break
    finally:
        _close(engine)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or os.path.join("logs", "evaluations", f"video_batch_{stamp}.csv")
    output = _abs(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    columns = list(rows[0])
    with open(output, "w", newline="", encoding="utf-8-sig") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    counts = {key: sum(row["ket_qua"] == key for row in rows) for key in
              ("ĐÚNG - có cảnh báo", "BỎ SÓT - video ngã", "BÁO NHẦM - video không ngã", "ĐÚNG - không cảnh báo")}
    positives = sum(row["nhan_theo_ten"] == "co nga" for row in rows)
    negatives = len(rows) - positives
    print("\n=== Kết quả batch ===")
    print(f"Tổng video: {len(rows)} | video ngã theo tên: {positives} | video không ngã: {negatives}")
    for label, count in counts.items():
        print(f"{label}: {count}")
    print(f"CSV: {output}")


if __name__ == "__main__":
    main()
