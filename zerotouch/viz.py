"""Vẽ khung xương, hộp bao và chú thích lên ảnh (dùng cho keyframe và video đầu ra)."""
import cv2
import numpy as np

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def draw_pose(frame, det, kp_conf_min=0.3, color=(0, 255, 0)):
    """Trả về BẢN SAO của frame có vẽ người (det=None thì không vẽ gì)."""
    img = frame.copy()
    if det is None:
        return img
    kp, conf = np.asarray(det["keypoints"]), det.get("confidence")
    ok = lambda i: (conf is None or conf[i] >= kp_conf_min) and (kp[i][0] > 0 or kp[i][1] > 0)
    bbox = det.get("bbox")
    if bbox is not None:
        cv2.rectangle(img, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (255, 120, 0), 2)
    for a, b in SKELETON:
        if ok(a) and ok(b):
            cv2.line(img, (int(kp[a][0]), int(kp[a][1])), (int(kp[b][0]), int(kp[b][1])), color, 2)
    for i in range(17):
        if ok(i):
            c = 1.0 if conf is None else float(conf[i])
            pc = (0, 220, 255) if c >= 0.6 else (0, 120, 255)
            cv2.circle(img, (int(kp[i][0]), int(kp[i][1])), 4, pc, -1)
    return img


def draw_text_block(img, lines, color=(255, 255, 255), origin=(8, 8), scale=0.55, thickness=1):
    """Chữ trên nền tối để dễ đọc trên mọi cảnh. Chỉ dùng ASCII (font của OpenCV)."""
    y = origin[1]
    for text in lines:
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.rectangle(img, (origin[0] - 4, y - 2), (origin[0] + w + 4, y + h + base + 2), (0, 0, 0), -1)
        cv2.putText(img, text, (origin[0], y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        y += h + base + 6
    return img
