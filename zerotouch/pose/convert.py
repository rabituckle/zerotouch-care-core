"""Chuyển keypoint gốc của từng backend sang dạng COCO-17 (pixel) dùng cho luật tư thế và vẽ hình."""
import numpy as np

# chỉ số COCO-17 -> chỉ số MediaPipe-33
COCO_FROM_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def to_det17(native, fmt, width, height, bbox=None, box_conf=None):
    """native: (N,4) [x,y,z,vis] (MediaPipe, toạ độ 0-1) hoặc (17,4) [x,y,0,conf] (pixel). Trả về dict det."""
    native = np.asarray(native, dtype=float)
    if fmt == "mediapipe":
        sel = native[COCO_FROM_MP]
        kp = np.stack([sel[:, 0] * width, sel[:, 1] * height], axis=1)
        conf = sel[:, 3].copy()
    else:
        kp, conf = native[:17, :2].copy(), native[:17, 3].copy()
    if bbox is None:
        ok = conf > 0.3
        if ok.any():
            pts = kp[ok]
            bbox = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
    return {"keypoints": kp, "confidence": conf, "bbox": bbox, "box_conf": box_conf}
