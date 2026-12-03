"""
yolo_detector.py - Learned object detector (Ultralytics YOLO) for the tracker.

History / why a custom model:
  * The COCO-pretrained YOLO11n has a "sports ball" class, but on our webcam it
    found the mini soccer ball in 0/10 snapshots (it saw "remote"/"bottle").
  * So YOLO26n was fine-tuned on two Roboflow datasets (ping-pong + soccer,
    221 images; see yolo/train/). Test-split mAP50 0.97; 9/10 webcam
    snapshots found at conf 0.10, imgsz 416, with no false boxes.
  * YOLO26n ("nano") runs at ~30 ms/frame (~30 FPS) on this laptop's CPU.
    The Kalman filter smooths its box jitter and bridges missed frames.

It returns the same Detection type as the colour detectors, so the Kalman
filter, controller, rig, logger and overlay are reused unchanged.
"""

import math

import cv2
import numpy as np

from tracker.detection import Detection

SPORTS_BALL = 32  # COCO class id (only relevant for a COCO-pretrained model)


class YoloDetector:
    """Wraps an Ultralytics YOLO model and picks the best box each frame."""

    def __init__(self, model_path: str = "yolo11n.pt", classes=(SPORTS_BALL,),
                 conf: float = 0.25, imgsz: int = 320, acquire_conf: float = 0.25,
                 gate_px: float = 150.0):
        from ultralytics import YOLO  # heavy import, only when YOLO is used
        self.model = YOLO(model_path)
        self.classes = list(classes)
        # Confidence hysteresis:
        #   conf         - low threshold, accepted only NEAR the Kalman prediction (keep a lock)
        #   acquire_conf - higher threshold for a box anywhere else (start a new lock)
        # Stops weak false boxes (e.g. a blurry hand) stealing the track when
        # the ball is hidden, while still holding on to a ball seen at low confidence.
        self.conf = conf
        self.acquire_conf = acquire_conf
        self.gate_px = gate_px
        self.imgsz = imgsz            # network input size: smaller = faster, larger = finds smaller balls
        self.last_boxes = []          # all boxes this frame, for the overlay
        self.last_infer_ms = 0.0

    @property
    def names(self):
        return self.model.names

    def detect(self, frame_bgr: np.ndarray, hint=None):
        """
        Run YOLO on one frame and return the best Detection, or None.

        hint: optional (x, y) predicted by the Kalman filter; boxes near it are
              preferred, so a second ball in view does not steal the track.
        """
        result = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf,
                                    classes=self.classes, verbose=False)[0]
        self.last_infer_ms = sum(result.speed.values())  # preprocess + inference + postprocess

        boxes = result.boxes
        self.last_boxes = []
        best, best_score = None, -1.0
        for (x0, y0, x1, y1), conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            self.last_boxes.append((int(x0), int(y0), int(x1), int(y1), float(conf)))
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            w, h = x1 - x0, y1 - y0

            dist = math.hypot(cx - hint[0], cy - hint[1]) if hint is not None else None
            near_track = dist is not None and dist <= self.gate_px
            if not near_track and conf < self.acquire_conf:
                continue    # weak box away from the tracked ball: ignore

            score = float(conf)
            if dist is not None:
                score /= (1.0 + dist / 150.0)
            if score > best_score:
                contour = np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.int32)
                best = Detection(float(cx), float(cy), float(max(w, h) / 2.0), float(w * h),
                                 float(conf),           # circularity field reused to carry confidence
                                 contour, ((float(cx), float(cy)), (float(w), float(h)), 0.0))
                best_score = score
        return best

    def draw_all(self, frame):
        """Draw every candidate box with its confidence (thin grey)."""
        for x0, y0, x1, y1, conf in self.last_boxes:
            cv2.rectangle(frame, (x0, y0), (x1, y1), (160, 160, 160), 1)
            cv2.putText(frame, f"{conf:.2f}", (x0, max(10, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
