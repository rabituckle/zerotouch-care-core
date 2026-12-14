import json
import os
import tempfile
import unittest

import numpy as np

import _helpers  # noqa: F401
from zerotouch.engine import Event
from unittest import mock

from zerotouch.config import load_config
from zerotouch.notify import AlertGate, DiscordSink, MqttSink, Notifier, build_notifier


class Rec:
    def __init__(self): self.payloads = []
    def send(self, p): self.payloads.append(p)


class Broken:
    def send(self, p): raise RuntimeError("boom")


class FakeClient:
    def __init__(self, cid): self.published, self.will = [], None
    def username_pw_set(self, *a): pass
    def will_set(self, topic, payload, qos=0, retain=False): self.will = (topic, payload, retain)
    def reconnect_delay_set(self, **k): pass
    def connect_async(self, *a, **k): pass
    def loop_start(self): pass
    def loop_stop(self): pass
    def disconnect(self): pass

    def publish(self, topic, payload, qos=0, retain=False):
        self.published.append((topic, payload, qos, retain))
        class R:
            def wait_for_publish(self, t=None): return True
        return R()


class NotifierTest(unittest.TestCase):
    def test_duplicate_alert_from_two_detectors_is_sent_once_but_both_payloads_exist(self):
        rec = Rec()
        n = Notifier([rec], "r1", dedupe_seconds=30)
        a, sent_a = n.dispatch(Event("lying_detected", "posture", 20.0, from_posture="standing"))
        b, sent_b = n.dispatch(Event("fall_confirmed", "model", 24.0, confidence=0.9))
        self.assertEqual((sent_a, sent_b), (True, False))
        self.assertEqual(len(rec.payloads), 1)
        self.assertFalse(b["sent"])
        _, sent_c = n.dispatch(Event("fall_confirmed", "model", 80.0))          # cú ngã khác, sau 30s
        self.assertTrue(sent_c)

    def test_failing_sink_does_not_block_others(self):
        rec = Rec()
        Notifier([Broken(), rec], "r1").dispatch(Event("fall_confirmed", "model", 1.0))
        self.assertEqual(len(rec.payloads), 1)

    def test_snapshot_only_for_sent_alerts(self):
        d = tempfile.mkdtemp()
        n = Notifier([Rec()], "r1", d)
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        p1, _ = n.dispatch(Event("fall_confirmed", "model", 1.0), frame)
        p2, _ = n.dispatch(Event("lying_detected", "posture", 2.0), frame)      # bị gate chặn -> không lưu ảnh
        p3, _ = n.dispatch(Event("recovered", "model", 9.0), frame)
        self.assertTrue(os.path.isfile(p1["snapshot"]))
        self.assertIsNone(p2["snapshot"])
        self.assertIsNone(p3["snapshot"])

    def test_payload_fields(self):
        p, _ = Notifier([], "room9").dispatch(Event("lying_detected", "posture", 3.0, angle=88.0, from_posture="sitting"))
        self.assertEqual((p["room_id"], p["source"], p["from_posture"]), ("room9", "posture", "sitting"))
        self.assertIn("sitting", p["message"])


class MqttSinkTest(unittest.TestCase):
    def test_topics_will_and_json(self):
        holder = {}
        def factory(cid):
            holder["c"] = FakeClient(cid)
            return holder["c"]
        m = MqttSink("broker", 1883, "zt", "r1", client_factory=factory)
        self.assertEqual(holder["c"].will, ("zt/r1/status", "offline", True))
        m.start()
        m.send({"event": "fall_confirmed", "message": "Té ngã"})
        topic, payload, qos, _ = holder["c"].published[-1]
        self.assertEqual((topic, qos), ("zt/r1/fall", 1))
        self.assertEqual(json.loads(payload)["message"], "Té ngã")

    def test_on_connect_for_both_paho_versions(self):
        holder = {}
        m = MqttSink("b", client_factory=lambda cid: holder.setdefault("c", FakeClient(cid)))
        m._on_connect(holder["c"], None, {}, 0)
        self.assertTrue(m.connected.is_set())
        class RC: is_failure = False
        m2 = MqttSink("b", client_factory=lambda cid: FakeClient(cid))
        m2._on_connect(m2._c, None, {}, RC(), None)
        self.assertTrue(m2.connected.is_set())


class FakeResp:
    def __init__(self, code=204): self.status_code, self.text = code, ""


class DiscordSinkTest(unittest.TestCase):
    payload = {"event": "fall_confirmed", "message": "CANH BAO: te nga", "snapshot": None}

    def test_text_message_is_json_post(self):
        with mock.patch("requests.post", return_value=FakeResp()) as post:
            DiscordSink("https://discord.com/api/webhooks/1/abc")._send(dict(self.payload))
        args, kw = post.call_args
        self.assertEqual(args[0], "https://discord.com/api/webhooks/1/abc")
        self.assertIn("CANH BAO", kw["json"]["content"])

    def test_snapshot_is_uploaded_as_file(self):
        img = os.path.join(tempfile.mkdtemp(), "s.jpg")
        import cv2
        cv2.imwrite(img, np.zeros((8, 8, 3), np.uint8))
        with mock.patch("requests.post", return_value=FakeResp()) as post:
            DiscordSink("https://x/y")._send({**self.payload, "snapshot": img})
        kw = post.call_args[1]
        self.assertIn("file", kw["files"])
        self.assertIn("CANH BAO", json.loads(kw["data"]["payload_json"])["content"])

    def test_errors_do_not_raise(self):
        with mock.patch("requests.post", side_effect=RuntimeError("mạng lỗi")):
            DiscordSink("https://x/y")._send(dict(self.payload))
        with mock.patch("requests.post", return_value=FakeResp(429)):
            DiscordSink("https://x/y")._send(dict(self.payload))
        with mock.patch("requests.post", return_value=FakeResp(404)):
            DiscordSink("https://x/y")._send(dict(self.payload))

    def test_sink_added_only_when_configured_and_secret_masked(self):
        cfg = load_config(overrides=["notify.sound=false"])
        self.assertFalse(any(isinstance(s, DiscordSink) for s in build_notifier(cfg, None, "all").sinks))
        cfg = load_config(overrides=["notify.sound=false", "notify.discord_webhook_url=https://discord.com/api/webhooks/1/abc"])
        self.assertTrue(any(isinstance(s, DiscordSink) for s in build_notifier(cfg, None, "all").sinks))
        self.assertFalse(any(isinstance(s, DiscordSink) for s in build_notifier(cfg, None, "console").sinks))
        from zerotouch.runner import _safe_cfg
        self.assertEqual(_safe_cfg(cfg)["notify"]["discord_webhook_url"], "***")


class GateTest(unittest.TestCase):
    def test_reminders_and_recovery_always_pass(self):
        g = AlertGate(30)
        self.assertTrue(g.allow(Event("lying_detected", "posture", 1.0)))
        self.assertTrue(g.allow(Event("lying_reminder", "posture", 2.0)))
        self.assertTrue(g.allow(Event("recovered", "model", 3.0)))


if __name__ == "__main__":
    unittest.main()
