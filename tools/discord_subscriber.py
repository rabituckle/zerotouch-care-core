"""Subscribe to ZeroTouch MQTT events and forward them to a Discord webhook.

    python tools/discord_subscriber.py --host localhost
    Set ZT_DISCORD_WEBHOOK_URL in the environment (or project .env).
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import requests

log = logging.getLogger("zerotouch.discord_subscriber")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def send_to_discord(webhook_url, payload):
    event = payload.get("event")
    if event == "help_requested":
        icon = "🆘"
    elif event in ("recovered", "lying_cleared"):
        icon = "✅"
    else:
        icon = "⚠️"
    body = {"content": f"{icon} {payload.get('message', payload.get('event', 'ZeroTouch event'))}"[:1900],
            "username": "ZeroTouch Care"}
    snapshot = payload.get("snapshot")
    try:
        if snapshot and os.path.isfile(snapshot):
            with open(snapshot, "rb") as image:
                response = requests.post(webhook_url,
                                        data={"payload_json": json.dumps(body, ensure_ascii=False)},
                                        files={"file": image}, timeout=15)
        else:
            response = requests.post(webhook_url, json=body, timeout=15)
        if response.status_code >= 400:
            log.error("Discord returned %s: %s", response.status_code, response.text[:200])
    except Exception:
        log.exception("Failed to forward MQTT event to Discord")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--prefix", default="zerotouch")
    parser.add_argument("--webhook", default=os.getenv("ZT_DISCORD_WEBHOOK_URL", ""))
    args = parser.parse_args()
    if not args.webhook:
        from zerotouch.config import load_config
        args.webhook = load_config()["notify"].get("discord_webhook_url", "")
    if not args.webhook:
        parser.error("set ZT_DISCORD_WEBHOOK_URL or pass --webhook")

    import paho.mqtt.client as mqtt
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="zerotouch-discord")
    except AttributeError:
        client = mqtt.Client(client_id="zerotouch-discord")

    def on_connect(c, userdata, flags, reason_code, *extra):
        c.subscribe([(f"{args.prefix}/+/fall", 1), (f"{args.prefix}/+/help", 1)])
        log.info("Listening for %s/+/fall and %s/+/help on %s:%s",
                 args.prefix, args.prefix, args.host, args.port)

    def on_message(client, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            log.warning("Ignoring invalid JSON on %s", message.topic)
            return
        log.info("Received MQTT event topic=%s event=%s room=%s",
                 message.topic, payload.get("event"), payload.get("room_id"))
        send_to_discord(args.webhook, payload)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client.on_connect, client.on_message = on_connect, on_message
    client.connect(args.host, args.port, keepalive=30)
    client.loop_forever()


if __name__ == "__main__":
    main()
