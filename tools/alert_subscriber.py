"""Máy nhận cảnh báo: lắng nghe MQTT và báo (in ra + kêu bíp) mỗi khi có sự kiện ngã.
Chạy trên bất kỳ máy nào cùng mạng với broker:
    python tools/alert_subscriber.py --host 192.168.1.10
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--prefix", default="zerotouch")
    args = p.parse_args()

    import paho.mqtt.client as mqtt
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        client = mqtt.Client()

    def on_connect(c, userdata, flags, rc, *a):
        print(f"Đã kết nối {args.host}:{args.port}, đang chờ cảnh báo...")
        c.subscribe([(f"{args.prefix}/+/fall", 1), (f"{args.prefix}/+/status", 1)])

    def on_message(c, userdata, msg):
        text = msg.payload.decode("utf-8", "replace")
        if msg.topic.endswith("/status"):
            print(f"[status] {msg.topic}: {text}")
            return
        try:
            data = json.loads(text)
        except ValueError:
            print(text)
            return
        print(f"[{data.get('event')}] {data.get('message')} | {data.get('timestamp')}")
        if data.get("event") in ("fall_confirmed", "lying_detected", "lying_reminder"):
            print("\a\a\a", end="", flush=True)

    client.on_connect, client.on_message = on_connect, on_message
    client.connect(args.host, args.port, 30)
    client.loop_forever()


if __name__ == "__main__":
    main()
