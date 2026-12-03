"""
record_video.py - Record raw webcam footage for offline testing.

Usage:  python tools/record_video.py recordings/tennis_slow.mp4 [--camera 0]
Press 'r' to start/stop recording, 'q' to quit.

Record each object at slow and normal hand speed, plus a clip where the
object leaves the frame, so you can test lost-target handling.
Tip: record wider than the tracker needs; --sim crops 60% of the frame.
"""

import argparse
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    writer, recording = None, False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if recording:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        view = frame.copy()
        cv2.putText(view, "REC" if recording else "r = record, q = quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if recording else (255, 255, 255), 2)
        cv2.imshow("record", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            recording = not recording
        elif key in (ord("q"), 27):
            break
    cap.release()
    if writer:
        writer.release()
        print("Saved", args.out)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
