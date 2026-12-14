"""Chọn clip trong dataset CAUCAFall theo (subject, hành động) để đưa vào đầu pipeline như một nguồn video.

Cấu trúc: <root>/Subject.<N>/<Tên hành động>/ gồm 1 file .avi + các ảnh PNG đã tách frame (+ .txt nhãn).
Pipeline dùng file .avi (có fps và mốc thời gian), không dùng chuỗi ảnh PNG."""
import glob
import logging
import os
import re
from dataclasses import dataclass

log = logging.getLogger("zerotouch.dataset")

# mã -> (tên thư mục hành động, có phải ngã)
ACTIONS = {
    "fb": ("Fall backwards", True), "ff": ("Fall forward", True), "fl": ("Fall left", True),
    "fr": ("Fall right", True), "fs": ("Fall sitting", True),
    "h": ("Hop", False), "k": ("Kneel", False), "puo": ("Pick up object", False),
    "sd": ("Sit down", False), "w": ("Walk", False),
}
GROUPS = {"all": list(ACTIONS), "falls": [k for k, v in ACTIONS.items() if v[1]],
          "adl": [k for k, v in ACTIONS.items() if not v[1]]}


def _norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


_NAME_TO_CODE = {_norm(v[0]): k for k, v in ACTIONS.items()}
_SUBJECT_RE = re.compile(r"^subject[\s._-]*(\d+)$", re.I)


@dataclass
class ClipInfo:
    subject: int
    code: str
    action_name: str
    expected_fall: bool
    folder: str
    video: str
    png_frames: int


def _expand_action(token):
    t = _norm(token)
    if t in GROUPS:
        return GROUPS[t]
    if t in ACTIONS:
        return [t]
    if t in _NAME_TO_CODE:
        return [_NAME_TO_CODE[t]]
    return None


def parse_actions(values):
    """['fs','fr'] / ['Fall sitting'] / ['falls'] / ['all'] / ['fs,fr'] -> danh sách mã (giữ thứ tự, bỏ trùng)."""
    out = []
    for v in values:
        codes = _expand_action(v)                       # cả chuỗi, ví dụ "Fall left"
        if codes is None:                               # hoặc nhiều mã cách nhau bằng dấu phẩy/khoảng trắng
            codes = []
            for tok in re.split(r"[,\s]+", str(v).strip()):
                if tok:
                    sub = _expand_action(tok)
                    if sub is None:
                        raise ValueError(f"Hành động không hợp lệ: '{tok}'. Hợp lệ: {', '.join(ACTIONS)} | all, falls, adl")
                    codes += sub
        out += [c for c in codes if c not in out]
    return out


def find_root(root):
    """Tìm thư mục chứa các Subject.N, cho phép trỏ vào thư mục ngoài (dataset hay bị lồng 2-3 lớp)."""
    root = os.path.abspath(root)
    level = [root]
    for _ in range(4):
        nxt = []
        for d in level:
            try:
                kids = sorted(os.listdir(d))
            except OSError:
                continue
            if any(_SUBJECT_RE.match(k) and os.path.isdir(os.path.join(d, k)) for k in kids):
                return d
            nxt += [os.path.join(d, k) for k in kids if os.path.isdir(os.path.join(d, k))]
        level = nxt
    raise FileNotFoundError(f"Không thấy thư mục Subject.N trong '{root}' (đặt --root hoặc CAUCAFALL_DIR)")


def subjects(root):
    out = {}
    for k in os.listdir(root):
        m = _SUBJECT_RE.match(k)
        if m and os.path.isdir(os.path.join(root, k)):
            out[int(m.group(1))] = os.path.join(root, k)
    return dict(sorted(out.items()))


def parse_subjects(values, available):
    out = []
    for v in values:
        for tok in re.split(r"[,\s]+", str(v).strip()):
            if not tok:
                continue
            if tok.lower() == "all":
                out += [s for s in available if s not in out]
            elif tok.isdigit():
                if int(tok) not in available:
                    raise ValueError(f"Không có Subject.{tok}. Có: {sorted(available)}")
                if int(tok) not in out:
                    out.append(int(tok))
            else:
                raise ValueError(f"Subject không hợp lệ: '{tok}'")
    return out


def resolve_clip(root, subject, code):
    subs = subjects(root)
    if subject not in subs:
        raise FileNotFoundError(f"Không có Subject.{subject} trong {root}")
    name, expected = ACTIONS[code]
    folder = next((os.path.join(subs[subject], d) for d in sorted(os.listdir(subs[subject]))
                   if os.path.isdir(os.path.join(subs[subject], d)) and _norm(d) == _norm(name)), None)
    if folder is None:
        raise FileNotFoundError(f"Subject.{subject} không có thư mục '{name}' (có: {sorted(os.listdir(subs[subject]))})")
    videos = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(".avi"))
    if not videos:
        raise FileNotFoundError(f"Không có file .avi trong {folder}")
    if len(videos) > 1:
        log.warning("%s có %d file .avi, dùng %s", folder, len(videos), os.path.basename(videos[0]))
    pngs = sum(1 for p in os.listdir(folder) if p.lower().endswith(".png"))
    return ClipInfo(subject, code, name, expected, folder, videos[0], pngs)


def list_clips(root):
    """{subject: {code: True/False}} - clip nào có sẵn file .avi."""
    out = {}
    for sid, path in subjects(root).items():
        have = {}
        for code, (name, _) in ACTIONS.items():
            d = next((os.path.join(path, x) for x in os.listdir(path) if _norm(x) == _norm(name)), None)
            have[code] = bool(d and any(f.lower().endswith(".avi") for f in os.listdir(d)))
        out[sid] = have
    return out
