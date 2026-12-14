"""MQTT transport for ZeroTouch Care events."""
import json
import logging
import threading

log = logging.getLogger("zerotouch.mqtt")


class MqttPublisher:
    """Publish events to ``<prefix>/<room>/fall`` and retained device status."""

    def __init__(self, host, port=1883, prefix="zerotouch", room_id="room1", username=None, password=None,
                 client_factory=None):
        self.host, self.port = host, port
        self.event_topic = f"{prefix}/{room_id}/fall"
        self.status_topic = f"{prefix}/{room_id}/status"
        self.connected = threading.Event()
        self._c = (client_factory or self._default)(f"zerotouch-{room_id}")
        if username:
            self._c.username_pw_set(username, password or None)
        self._c.will_set(self.status_topic, "offline", qos=1, retain=True)
        self._c.on_connect, self._c.on_disconnect = self._on_connect, self._on_disconnect
        self._c.reconnect_delay_set(min_delay=1, max_delay=30)

    @staticmethod
    def _default(cid):
        import paho.mqtt.client as mqtt
        try:
            return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
        except AttributeError:
            return mqtt.Client(client_id=cid)

    def _on_connect(self, client, userdata, flags, rc, *args):
        failure = getattr(rc, "is_failure", None)
        if (not failure) if failure is not None else rc == 0:
            self.connected.set()
            client.publish(self.status_topic, "online", qos=1, retain=True)
            log.info("MQTT connected to %s:%s", self.host, self.port)
        else:
            log.error("MQTT connection failed: %s", rc)

    def _on_disconnect(self, client, userdata, *args):
        self.connected.clear()
        log.warning("MQTT disconnected; reconnecting")

    def start(self):
        self._c.connect_async(self.host, self.port, keepalive=30)
        self._c.loop_start()

    def send(self, payload):
        self._c.publish(self.event_topic, json.dumps(payload, ensure_ascii=False), qos=1)

    def close(self):
        try:
            self._c.publish(self.status_topic, "offline", qos=1, retain=True).wait_for_publish(1.0)
        except Exception:
            pass
        self._c.loop_stop()
        self._c.disconnect()
