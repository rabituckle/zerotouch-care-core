"""So kết quả một lần chạy (frames.csv) với đáp án (labels CSV: start,end,label) - DÙNG CHUNG cho
video thật và chế độ mô phỏng, nên hai kết quả so sánh trực tiếp được với nhau.

File nhãn: mỗi dòng `start,end,label` (giây hoặc mm:ss). label: standing/sitting/lying
(hoặc dung/ngoi/nam). Đoạn chuyển tiếp ghi `transition` hoặc bỏ trống (không chấm).
Cảnh báo kỳ vọng: mỗi đoạn `lying` đứng ngay sau đoạn đứng/ngồi (cách nhau <= max_gap giây)."""
import csv
import json
import os
import re

CLASSES = ("standing", "sitting", "lying")
PRED_LABELS = ("standing", "sitting", "upright", "lying", "unknown")
ALIASES = {
    "standing": "standing", "stand": "standing", "dung": "standing", "đứng": "standing",
    "sitting": "sitting", "sit": "sitting", "ngoi": "sitting", "ngồi": "sitting",
    "lying": "lying", "lie": "lying", "nam": "lying", "nằm": "lying",
    "transition": "transition", "trans": "transition", "": "transition",
}


def parse_time(text):
    text = str(text).strip()
    if ":" in text:
        parts = [float(x) for x in text.split(":")]
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        return sec
    return float(text)


def load_labels(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [x for x in re.split(r"[,\t;]+|\s{2,}", line) if x != ""] if re.search(r"[,\t;]", line) \
                else line.split()
            if len(parts) < 2:
                continue
            try:
                start = parse_time(parts[0])
                end = parse_time(parts[1])
            except ValueError:
                continue                                # dòng tiêu đề
            label = ALIASES.get(parts[2].strip().lower() if len(parts) > 2 else "")
            if label is None:
                raise ValueError(f"Nhãn không hợp lệ '{parts[2]}' trong {path}")
            rows.append((start, end, label))
    return sorted(rows)


def load_frames(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ts"] = float(r["ts"])
    return rows


def expected_alerts(labels, max_gap=10.0):
    """Các đoạn `lying` được kỳ vọng sinh cảnh báo (trước đó đã đứng/ngồi trong vòng max_gap giây)."""
    out = []
    for i, (start, end, label) in enumerate(labels):
        if label != "lying":
            continue
        prev = next((s for s in reversed(labels[:i]) if s[2] in ("standing", "sitting")), None)
        if prev is not None and start - prev[1] <= max_gap:
            out.append({"start": start, "end": end, "from": prev[2]})
    return out


def _segment_at(labels, ts):
    for seg in labels:
        if seg[0] <= ts < seg[1]:
            return seg
    return None


def evaluate(frames, labels, margin=1.0, tolerance=3.0, confirm=2.0, smooth=1.0, max_gap=10.0, model_delay=8.0, dedupe=30.0):
    # ---- nhãn tư thế ----
    conf = {g: {p: 0 for p in PRED_LABELS} for g in CLASSES}
    for fr in frames:
        seg = _segment_at(labels, fr["ts"])
        if seg is None or seg[2] not in CLASSES:
            continue
        if fr["ts"] - seg[0] < margin or seg[1] - fr["ts"] < margin:
            continue
        pred = fr["stable_posture"] if fr["stable_posture"] in PRED_LABELS else "unknown"
        conf[seg[2]][pred] += 1
    n = sum(sum(r.values()) for r in conf.values())
    strict = sum(conf[c][c] for c in CLASSES)
    lenient = strict + conf["standing"]["upright"] + conf["sitting"]["upright"]
    tp = conf["lying"]["lying"]
    fn = sum(v for k, v in conf["lying"].items() if k != "lying")
    fp = conf["standing"]["lying"] + conf["sitting"]["lying"]
    tn = n - tp - fn - fp
    div = lambda a, b: None if b == 0 else round(a / b, 3)
    posture = {
        "frames_scored": n, "margin_s": margin, "confusion": conf,
        "accuracy_strict": div(strict, n), "accuracy_upright_ok": div(lenient, n),
        "lying_vs_not": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": div(tp, tp + fp),
                         "recall": div(tp, tp + fn), "accuracy": div(tp + tn, n)},
    }
    # ---- cảnh báo (tách theo nguồn phát hiện) ----
    expected = expected_alerts(labels, max_gap)
    kinds = {"model": ("fall_confirmed",), "posture": ("lying_detected",), "any": ("fall_confirmed", "lying_detected")}
    delay_allow = {"model": model_delay, "posture": smooth / 2 + confirm, "any": max(model_delay, smooth / 2 + confirm)}
    alerts = {}
    for src, types in kinds.items():
        detected = [fr["ts"] for fr in frames if any(t in (fr.get("event") or "").split("|") for t in types)]
        if src == "any":                           # như AlertGate: hai nguồn cùng báo một cú ngã chỉ tính một lần
            kept = []
            for t in sorted(detected):
                if not kept or t - kept[-1] >= dedupe:
                    kept.append(t)
            detected = kept
        used, matches = set(), []
        for exp in expected:
            lo, hi = exp["start"] - 0.5, exp["start"] + delay_allow[src] + tolerance
            hit = next((i for i, t in enumerate(detected) if i not in used and lo <= t <= hi), None)
            if hit is not None:
                used.add(hit)
            matches.append({**exp, "detected_at": None if hit is None else detected[hit],
                            "delay_s": None if hit is None else round(detected[hit] - exp["start"], 2)})
        extra = [round(t, 2) for i, t in enumerate(detected) if i not in used]
        delays = [m["delay_s"] for m in matches if m["delay_s"] is not None]
        alerts[src] = {"expected": len(expected), "detected_total": len(detected), "true_positive": len(delays),
                       "missed": len(expected) - len(delays), "false_alarms": len(extra), "false_alarm_times": extra,
                       "mean_delay_s": None if not delays else round(sum(delays) / len(delays), 2), "matches": matches}
    return {"posture": posture, "alerts": alerts}


def format_report(rep, title=""):
    p = rep["posture"]
    lines = [f"=== Báo cáo {title} ==="]
    lines.append(f"Nhãn tư thế (luật): {p['frames_scored']} mẫu được chấm (bỏ {p['margin_s']}s quanh ranh giới đoạn)")
    lines.append(f"  độ chính xác chặt: {p['accuracy_strict']} | coi 'upright' là đúng: {p['accuracy_upright_ok']}")
    lines.append("  gt \\ dự đoán  " + "  ".join(f"{k[:6]:>6}" for k in PRED_LABELS))
    for g in CLASSES:
        lines.append(f"  {g:<12}  " + "  ".join(f"{p['confusion'][g][k]:>6}" for k in PRED_LABELS))
    b = p["lying_vs_not"]
    lines.append(f"  nằm vs không nằm: precision={b['precision']} recall={b['recall']} (tp={b['tp']} fp={b['fp']} fn={b['fn']})")
    names = {"model": "BiLSTM+FSM (fall_confirmed)", "posture": "Luật tư thế (lying_detected)", "any": "Bất kỳ nguồn nào"}
    for src, a in rep["alerts"].items():
        lines.append(f"Cảnh báo - {names[src]}: kỳ vọng {a['expected']} | đúng {a['true_positive']} | bỏ sót {a['missed']} | "
                     f"thừa {a['false_alarms']} | trễ TB {a['mean_delay_s']} s")
        if src != "any":
            for m in a["matches"]:
                lines.append(f"    nằm từ {m['start']:.1f}s (sau {m['from']}): "
                             + ("BỎ SÓT" if m["detected_at"] is None else f"báo lúc {m['detected_at']:.1f}s (trễ {m['delay_s']}s)"))
            if a["false_alarm_times"]:
                lines.append(f"    báo thừa lúc: {a['false_alarm_times']}")
    return "\n".join(lines)


def evaluate_run(run_dir, labels_path, meta=None, margin=1.0, tolerance=3.0):
    meta = meta or {}
    if not meta:
        mp = os.path.join(run_dir, "meta.json")
        if os.path.isfile(mp):
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
    eng = meta.get("engine", {})
    post, fsm = eng.get("posture", {}), eng.get("fsm", {})
    rep = evaluate(load_frames(os.path.join(run_dir, "frames.csv")), load_labels(labels_path),
                   margin=margin, tolerance=tolerance, confirm=post.get("lying_confirm_seconds", 2.0),
                   smooth=post.get("smooth_seconds", 1.0),
                   model_delay=fsm.get("persistence_seconds", 0.67) + fsm.get("stillness_seconds", 5.0) + 2.0)
    rep["labels"] = labels_path
    with open(os.path.join(run_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep
