"""
yolo_probe.py - Diagnostic: show EVERYTHING YOLO sees, with labels and confidence.

Use it to find out how YOLO classifies an object (e.g. is the mini soccer
ball seen as "sports ball" at 0.15, or as "orange", or not at all?).

Usage:  py -3.11 tools/yolo_probe.py [--camera 0] [--imgsz 640] [--conf 0.05]
Keys:   s = save snapshot to recordings/snap_<n>.jpg,  q = quit
"""

import argparse
import os
import time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--model", default="yolo11n.pt")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    os.makedirs("recordings", exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        view = frame.copy()
        found = []
        for (x0, y0, x1, y1), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int)):
            label = f"{model.names[k]} {c:.2f}"
            found.append(label)
            colour = (0, 255, 0) if k == 32 else (0, 165, 255)   # green = sports ball
            cv2.rectangle(view, (int(x0), int(y0)), (int(x1), int(y1)), colour, 2)
            cv2.putText(view, label, (int(x0), max(12, int(y0) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cv2.putText(view, "s = snapshot, q = quit   (green = sports ball)", (6, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("YOLO probe", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            path = time.strftime("recordings/snap_%H%M%S.jpg")
            cv2.imwrite(path, frame)            # raw frame, for offline testing
            print("Saved", path, "| YOLO saw:", ", ".join(found) or "nothing")
        elif key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
