"""
make_test_video.py - Generate a synthetic test clip: an orange ping-pong ball or a black/white
mini soccer ball moving
on a cluttered background with noise and occasional dropouts.

Usage:  py -3.11 tools/make_test_video.py recordings/synthetic.mp4 [--ball orange|soccer] [--speed 1.0]
        py -3.11 tools/make_test_video.py recordings/photo_soccer.mp4 --photo recordings/snap_00.jpg --circle 301,266,67

--photo mode cuts the REAL ball out of a webcam photo (circle x,y,r) and moves it
across the same room (ball painted out with cv2.inpaint). This gives a realistic
clip that learned detectors such as YOLO recognise, unlike the cartoon balls.

Useful as a known-answer test before you have real footage, and for
regression-testing changes (the ground truth path is deterministic).
"""

import argparse
import math
import os

import cv2
import numpy as np


def draw_ball(f, x, y, kind, angle=0.0):
    """Draw a simple ping-pong ball or a rotating black/white soccer ball."""
    if kind == "orange":
        cv2.circle(f, (x, y), 22, (20, 120, 245), -1)                   # BGR orange
        cv2.circle(f, (x - 7, y - 7), 6, (120, 200, 255), -1)           # highlight
        return
    r = 46
    cv2.circle(f, (x, y), r, (235, 235, 235), -1)                       # white ball
    cv2.circle(f, (x, y), 7, (20, 20, 20), -1)                          # centre black patch (~30% black overall, like a real ball)
    for k in range(5):                                                  # ring of black patches
        a = angle + k * 2 * math.pi / 5
        cv2.circle(f, (int(x + 0.68 * r * math.cos(a)), int(y + 0.68 * r * math.sin(a))), 6, (20, 20, 20), -1)
    cv2.circle(f, (x, y), r, (60, 60, 60), 1)


def photo_assets(path, circle, W, H):
    """Return (background WxH, ball patch, circular alpha mask) from a webcam photo."""
    img = cv2.imread(path)
    x, y, r = circle
    hole = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(hole, (x, y), int(r * 1.2), 255, -1)
    bg = cv2.inpaint(img, hole, 7, cv2.INPAINT_TELEA)              # paint the ball out of the room
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)
    patch = img[y - r:y + r, x - r:x + r].copy()
    mask = np.zeros((2 * r, 2 * r), np.uint8)
    cv2.circle(mask, (r, r), r - 1, 255, -1)
    return bg, patch, mask


def paste(f, patch, mask, cx, cy, angle_deg):
    """Paste the rotated ball patch centred at (cx, cy)."""
    r = patch.shape[0] // 2
    M = cv2.getRotationMatrix2D((r, r), angle_deg, 1.0)
    p = cv2.warpAffine(patch, M, patch.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
    x0, y0 = int(cx) - r, int(cy) - r
    if x0 < 0 or y0 < 0 or x0 + 2 * r > f.shape[1] or y0 + 2 * r > f.shape[0]:
        return
    roi = f[y0:y0 + 2 * r, x0:x0 + 2 * r]
    roi[mask > 0] = p[mask > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--speed", type=float, default=1.0, help="motion speed multiplier")
    ap.add_argument("--ball", choices=["orange", "soccer"], default="orange")
    ap.add_argument("--photo", help="webcam photo containing the real ball")
    ap.add_argument("--circle", help="ball circle in the photo: x,y,r")
    args = ap.parse_args()

    W, H, FPS = 1066, 800, 30
    rng = np.random.default_rng(0)
    bg = rng.integers(40, 120, (H, W, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (51, 51), 0)
    if args.photo:
        bg, patch, mask = photo_assets(args.photo, [int(v) for v in args.circle.split(",")], W, H)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    for i in range(int(args.seconds * FPS)):
        t = i / FPS * args.speed
        # Lissajous path. Amplitude stays inside the virtual camera's reach:
        # with --sim crop 0.6 the view can shift +/-0.2 of the frame each way.
        x = W / 2 + 0.17 * W * math.sin(0.9 * t)
        y = H / 2 + 0.17 * H * math.sin(1.3 * t + 0.6)
        f = bg.copy()
        hidden = 150 <= i < 156  # brief occlusion to test Kalman bridging
        if not hidden:
            if args.photo:
                paste(f, patch, mask, x, y, math.degrees(t * 0.8))
            else:
                draw_ball(f, int(x), int(y), args.ball, angle=t * 2.0)
        noise = rng.normal(0, 6, f.shape).astype(np.int16)
        f = np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(f)
    vw.release()
    print("Saved", args.out)


if __name__ == "__main__":
    main()
