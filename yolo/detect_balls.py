"""
detect_balls.py - Basic live detection of the two balls with the custom-trained YOLO model.

No rig, no tracking: it just shows what the model finds, so detection can be
checked on its own before it is plugged into the pan-tilt tracker.

Usage (from the project folder):
  py -3.11 yolo/detect_balls.py                    # webcam 0
  py -3.11 yolo/detect_balls.py --source clip.mp4  # video file
  py -3.11 yolo/detect_balls.py --source photo.jpg # single image

Keys:  0 = everything, 1 = ping-pong only, 2 = soccer only, 3 = Galaxy Buds case only,
       s = save snapshot, q = quit
Slider "Conf %": minimum confidence for a box to be shown.
"""

import argparse
import os
import time

import cv2
from ultralytics import YOLO

COLOURS = {0: (0, 140, 255), 1: (255, 255, 255), 2: (255, 200, 0)}   # BGR: orange ping-pong, white soccer, blue buds case
WIN = "Ball detection"


def draw(frame, result, names):
    """Draw boxes, labels and centre points; return list of (name, conf, cx, cy)."""
    h, w = frame.shape[:2]
    cv2.drawMarker(frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 24, 1)  # frame centre
    found = []
    for (x0, y0, x1, y1), conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                           result.boxes.conf.cpu().numpy(),
                                           result.boxes.cls.cpu().numpy().astype(int)):
        cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
        colour = COLOURS.get(cls, (0, 255, 0))
        cv2.rectangle(frame, (int(x0), int(y0)), (int(x1), int(y1)), colour, 2)
        cv2.circle(frame, (cx, cy), 4, colour, -1)
        label = f"{names[cls]} {conf:.2f}"
        cv2.putText(frame, label, (int(x0), max(14, int(y0) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)                     # outline for readability
        cv2.putText(frame, label, (int(x0), max(14, int(y0) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, colour, 1, cv2.LINE_AA)
        found.append((names[cls], float(conf), cx, cy))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video file or image")
    # Model sits next to this script, so the program works from any folder.
    here = os.path.dirname(os.path.abspath(__file__))
    best = os.path.join(here, "buds_best.pt")             # balls + Galaxy Buds case, if trained
    ap.add_argument("--model", default=best if os.path.exists(best) else os.path.join(here, "balls_best.pt"))
    ap.add_argument("--conf", type=float, default=0.10)   # tested on webcam snapshots: 9/10 found, 0 false boxes
    ap.add_argument("--imgsz", type=int, default=416)
    args = ap.parse_args()

    model = YOLO(args.model)
    names = model.names
    classes = None                       # None = both balls

    # Single image: detect once and show it.
    if os.path.splitext(args.source)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        frame = cv2.imread(args.source)
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        print(draw(frame, r, names) or "nothing found")
        cv2.imshow(WIN, frame)
        cv2.waitKey(0)
        return

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and os.name == "nt" else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Conf %", WIN, int(args.conf * 100), 95, lambda _: None)
    fps, t_prev = 0.0, time.perf_counter()
    os.makedirs("recordings", exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        conf = max(0.05, cv2.getTrackbarPos("Conf %", WIN) / 100.0)
        r = model.predict(frame, imgsz=args.imgsz, conf=conf, classes=classes, verbose=False)[0]
        found = draw(frame, r, names)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-3)) if fps else 1.0 / max(now - t_prev, 1e-3)
        t_prev = now
        mode = "both" if classes is None else names[classes[0]]
        cv2.putText(frame, f"FPS {fps:4.1f}  infer {sum(r.speed.values()):4.1f} ms  showing: {mode}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "0 all  1 ping-pong  2 soccer  3 buds  s snapshot  q quit",
                    (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow(WIN, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("0"):
            classes = None
        elif key == ord("1"):
            classes = [0]
        elif key == ord("2"):
            classes = [1]
        elif key == ord("3") and len(names) > 2:
            classes = [2]
        elif key == ord("s"):
            path = time.strftime("recordings/det_%H%M%S.jpg")
            cv2.imwrite(path, frame)
            print("Saved", path, found)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
