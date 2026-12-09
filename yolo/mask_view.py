"""
mask_view.py - Mask of the tracked object, shown in its own window.

YOLO only gives a box, not the object's outline. To get a mask, the pixels inside
the box are split into object and background with GrabCut:
  * everything outside the (slightly enlarged) box is marked as background,
  * GrabCut learns a colour model for object and background and labels each pixel.
This works for any object (the balls and the buds case) without per-object colour
settings. To keep it fast, only the box area is processed, at most MAX_SIDE pixels
wide, with 2 GrabCut iterations (about 5-15 ms).
"""

import cv2
import numpy as np

MASK_WIN = "Tracked object mask"
MAX_SIDE = 120          # GrabCut input is scaled down to at most this size
PAD = 0.15              # box enlarged by 15% so the whole object is inside it


def object_mask(frame, det):
    """Return a full-frame uint8 mask (255 = object) for detection `det`, or None."""
    if det is None:
        return None
    H, W = frame.shape[:2]
    (cx, cy), (bw, bh), _ = det.rect
    pw, ph = bw * (1 + 2 * PAD), bh * (1 + 2 * PAD)
    x0, y0 = max(0, int(cx - pw / 2)), max(0, int(cy - ph / 2))
    x1, y1 = min(W, int(cx + pw / 2)), min(H, int(cy + ph / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    roi = frame[y0:y1, x0:x1]
    k = min(1.0, MAX_SIDE / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else roi
    sh, sw = small.shape[:2]

    # Rectangle = the real box inside the padded area (outside it is sure background).
    rx, ry = int((cx - bw / 2 - x0) * k), int((cy - bh / 2 - y0) * k)
    rect = (max(1, rx), max(1, ry), max(2, min(sw - 2, int(bw * k))), max(2, min(sh - 2, int(bh * k))))
    gc = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Clean up: remove specks, keep the largest blob, fill its holes.
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m[:] = 0
    if cnts:
        cv2.drawContours(m, [max(cnts, key=cv2.contourArea)], -1, 255, -1)

    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return full


def mask_view(frame, det, mask, label=""):
    """Side-by-side picture for the mask window: binary mask | object cut-out."""
    H, W = frame.shape[:2]
    if mask is None:
        left = np.zeros((H, W, 3), np.uint8)
        right = (frame * 0.25).astype(np.uint8)
        text = "no target"
    else:
        left = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        right = (frame * 0.25).astype(np.uint8)
        right[mask > 0] = frame[mask > 0]
        box = cv2.boxPoints(det.rect).astype(int)
        cv2.polylines(left, [box], True, (0, 160, 255), 1)
        area = int(np.count_nonzero(mask))
        fill = area / max(det.rect[1][0] * det.rect[1][1], 1)
        text = f"mask {area} px  fills {fill * 100:.0f}% of box"
    view = np.hstack([left, right])
    cv2.putText(view, f"{label}  {text}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(view, "mask", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(view, "cut-out", (W + 8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return view
