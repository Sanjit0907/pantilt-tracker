"""
detection.py - Finds the target object in a BGR frame.

Approach: colour segmentation in HSV space followed by contour analysis.
  1. Gaussian blur to suppress sensor noise.
  2. Convert to HSV, where colour (hue) is largely separated from brightness,
     so the threshold survives moderate lighting changes.
  3. Threshold with cv2.inRange, then morphological open/close to remove
     speckles and fill holes (e.g. the tennis ball's seam).
  4. Find external contours, reject small or non-circular blobs, and pick the
     best one, preferring blobs close to where the Kalman filter expects it.

This is cheap (a few ms per 640x480 frame) which matters for a real-time loop.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import ObjectProfile


@dataclass
class Detection:
    """One detected object, in pixel coordinates of the frame it was found in."""
    x: float              # centroid x
    y: float              # centroid y
    radius: float         # radius of the minimum enclosing circle
    area: float           # contour area (px^2)
    circularity: float    # 4*pi*A/P^2
    contour: np.ndarray   # raw contour, for drawing
    rect: tuple           # cv2.minAreaRect -> ((cx, cy), (w, h), angle); useful for Object C


class HSVDetector:
    """Colour + contour detector driven by an ObjectProfile."""

    def __init__(self, profile: ObjectProfile):
        self.profile = profile
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_mask = None  # kept so the UI can display it

    def make_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a binary mask of pixels inside the profile's HSV range."""
        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lo = np.array(self.profile.hsv_lower, dtype=np.uint8)
        hi = np.array(self.profile.hsv_upper, dtype=np.uint8)

        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, lo, hi)
        else:
            # Hue wraps around 0/179 (red objects): OR two ranges together.
            mask = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8)) | \
                   cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)   # remove speckles
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)  # fill small holes
        return mask

    def detect(self, frame_bgr: np.ndarray, hint=None):
        """
        Find the best matching blob.

        hint: optional (x, y) where the object is expected (from the Kalman
              filter). Blobs near it score higher, which stops the tracker
              jumping to a similar-coloured distractor.
        Returns a Detection or None.
        """
        mask = self.make_mask(frame_bgr)
        self.last_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best, best_score = None, -1.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.profile.min_area:
                continue
            perimeter = cv2.arcLength(c, True)
            circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
            if circularity < self.profile.min_circularity:
                continue

            m = cv2.moments(c)
            if m["m00"] == 0:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]

            # Bigger and rounder is better; closer to the predicted position is better.
            score = area * (0.5 + circularity)
            if hint is not None:
                dist = math.hypot(cx - hint[0], cy - hint[1])
                score /= (1.0 + dist / 100.0)

            if score > best_score:
                (_, _), radius = cv2.minEnclosingCircle(c)
                best = Detection(cx, cy, radius, area, circularity, c, cv2.minAreaRect(c))
                best_score = score

        return best


class CircleDetector:
    """
    Shape + texture detector for balls with no single colour (black/white soccer ball).

      1. Greyscale + median blur (keeps edges sharp, removes speckle).
      2. cv2.HoughCircles finds round outlines regardless of colour.
      3. Each candidate must look like a soccer ball inside: MOSTLY WHITE with
         SOME BLACK patches, plus enough contrast (grey-level std-dev).
         "White" and "black" are judged relative to the brightest pixels in the
         circle, so it still works when auto-exposure darkens the image.
         Faces, hands, shelves and plain round objects fail this test.
      4. The best candidate wins (contrast x whiteness), preferring ones near
         the Kalman prediction.

    Tuned on 10 real webcam frames of the mini soccer ball (circle_strict 45,
    radius 15-120): 10/10 found at arm's length, 8/10 when shrunk to simulate
    a ball further away, ~3.5 px mean centre error. The older contrast-only
    check found 8/10 and locked onto faces/hands otherwise.
    """

    def __init__(self, profile: ObjectProfile):
        self.profile = profile
        self.last_mask = None  # Canny edge image = what Hough "sees"; shown with 'm'

    def detect(self, frame_bgr: np.ndarray, hint=None):
        p = self.profile
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        self.last_mask = cv2.Canny(gray, 50, 100)  # same thresholds HoughCircles uses internally

        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=max(20, p.min_radius * 2),
                                   param1=100, param2=max(5, p.circle_strict),
                                   minRadius=max(1, p.min_radius),
                                   maxRadius=max(p.min_radius + 1, p.max_radius))
        if circles is None:
            return None

        h, w = gray.shape
        best, best_score = None, -1.0
        for rank, (x, y, r) in enumerate(circles[0][:20]):   # Hough lists the most convincing circles first
            ri = int(r * 0.8)                     # stay inside the outline
            x0, y0 = max(0, int(x) - ri), max(0, int(y) - ri)
            x1, y1 = min(w, int(x) + ri + 1), min(h, int(y) + ri + 1)
            roi = gray[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            m = np.zeros(roi.shape, np.uint8)
            cv2.circle(m, (int(x) - x0, int(y) - y0), ri, 255, -1)
            px = roi[m > 0]
            if px.size == 0:
                continue

            contrast = float(px.std())
            ref = np.percentile(px, 90)                  # "white" level of this circle
            white_frac = float((px > ref * 0.85).mean())
            black_frac = float((px < ref * 0.45).mean())
            if contrast < p.min_contrast:
                continue
            if white_frac < p.min_white or not (p.min_black < black_frac < 0.45):
                continue                                  # not white-with-black-patches

            # Down-weight less convincing circles so a patterned shelf item found
            # late in Hough's list cannot outrank the ball itself.
            score = contrast * white_frac / (1.0 + rank)
            if hint is not None:
                score /= (1.0 + math.hypot(x - hint[0], y - hint[1]) / 100.0)
            if score > best_score:
                contour = cv2.ellipse2Poly((int(x), int(y)), (int(r), int(r)), 0, 0, 360, 10).reshape(-1, 1, 2)
                best = Detection(float(x), float(y), float(r), math.pi * r * r, 1.0, contour,
                                 ((float(x), float(y)), (2 * float(r), 2 * float(r)), 0.0))
                best_score = score
        return best


def make_detector(profile: ObjectProfile):
    """Pick the detector type named in the profile."""
    return CircleDetector(profile) if profile.detector == "circle" else HSVDetector(profile)
