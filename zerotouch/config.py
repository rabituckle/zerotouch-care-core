"""Nạp cấu hình: config.yaml -> biến môi trường ZT_* -> --set khóa.con=giá_trị.

Giá trị được ép về cùng kiểu với giá trị mặc định trong YAML (bool/int/float/list/str)."""
import copy
import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "config", "config.yaml")


def _load_dotenv(path):
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _coerce(raw, like):
    if isinstance(like, bool):
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(like, int):
        return int(float(raw))
    if isinstance(like, float):
        return float(raw)
    if isinstance(like, list):
        text = str(raw).strip().strip("[]")
        items = [x.strip() for x in text.split(",") if x.strip()]
        sample = like[0] if like else ""
        return [_coerce(x, sample) for x in items]
    return str(raw)


class Config(dict):
    """dict lồng nhau có truy cập theo đường dẫn chấm: cfg.get_path('alarm.mode')."""

    def get_path(self, path, default=None):
        cur = self
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set_path(self, path, raw):
        parts = path.split(".")
        cur = self
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                raise KeyError(f"Không có mục cấu hình '{path}'")
            cur = cur[part]
        if parts[-1] not in cur:
            raise KeyError(f"Không có tham số cấu hình '{path}'")
        cur[parts[-1]] = _coerce(raw, cur[parts[-1]])
        return cur[parts[-1]]

    def copy(self):
        return Config(copy.deepcopy(dict(self)))


# Biến môi trường -> đường dẫn cấu hình
ENV_MAP = {
    "ZT_STREAM_URL": "source.stream_url", "ZT_ROTATE": "source.rotate", "ZT_ROOM_ID": "room_id",
    "ZT_CAUCAFALL_DIR": "source.caucafall_dir", "ZT_VIDEO_DIR": "source.video_dir",
    "ZT_MQTT_HOST": "notify.mqtt_host", "ZT_MQTT_PORT": "notify.mqtt_port",
    "ZT_TELEGRAM_BOT_TOKEN": "notify.telegram_bot_token", "ZT_TELEGRAM_CHAT_ID": "notify.telegram_chat_id", "ZT_DISCORD_WEBHOOK_URL": "notify.discord_webhook_url",
    "ZT_ALARM_MODE": "alarm.mode", "ZT_POSE_BACKEND": "pose.backend", "ZT_MODEL_DIR": "model.dir",
}


def load_config(path=None, overrides=()):
    _load_dotenv(os.path.join(ROOT, ".env"))
    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        cfg = Config(yaml.safe_load(f))
    for env, dotted in ENV_MAP.items():
        if os.getenv(env):
            cfg.set_path(dotted, os.environ[env])
    applied = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set phải có dạng khóa.con=giá_trị: {item}")
        key, value = item.split("=", 1)
        applied[key.strip()] = cfg.set_path(key.strip(), value)
    cfg["_overrides"] = applied
    return cfg
