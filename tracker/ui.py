"""
ui.py - On-screen overlay and live tuning window.

Overlay: detection, Kalman estimate + lead prediction, frame centre,
error vector, commands being sent, FPS, rig link health and state.

Tuning window (OpenCV trackbars): HSV range, min area, PID gains,
Kalman lead time. Changes apply immediately.

Keys (main window):
  1/2/3  switch object A/B/C      k  toggle Kalman filter
  m      show/hide mask window    p  toggle return-home when lost
  h      home the camera (0 0)    space  pause
  q/Esc  quit
"""

import cv2

from .config import AppConfig, ObjectProfile

MAIN_WIN = "Pan-Tilt Tracker"
TUNE_WIN = "Tuning"
MASK_WIN = "Mask"

GREEN, CYAN, RED, YELLOW, WHITE, GREY = (0, 255, 0), (255, 255, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255), (160, 160, 160)


def _noop(_):
    pass


class Tuner:
    """Trackbar window bound to the current ObjectProfile and AppConfig."""

    # (name, max, getter, setter)  - integer trackbars, scaled where needed
    def __init__(self, cfg: AppConfig, profile: ObjectProfile):
        self.cfg = cfg
        cv2.namedWindow(TUNE_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TUNE_WIN, 420, 560)
        for name, mx in [("H lo", 179), ("H hi", 179), ("S lo", 255), ("S hi", 255),
                         ("V lo", 255), ("V hi", 255), ("Min area", 5000),
                         ("Kp x100", 1000), ("Ki x100", 300), ("Kd x100", 200),
                         ("Lead ms", 300), ("Deadband %", 20),
                         # circle detector (soccer ball) only
                         ("Circle strict", 100), ("Min radius", 200), ("Max radius", 300),
                         ("Min contrast", 120)]:
            cv2.createTrackbar(name, TUNE_WIN, 0, mx, _noop)
        self.load(profile)

    def load(self, p: ObjectProfile):
        """Push values into the trackbars (on start and when switching object)."""
        c, k = self.cfg.control, self.cfg.kalman
        vals = {"H lo": p.hsv_lower[0], "H hi": p.hsv_upper[0], "S lo": p.hsv_lower[1],
                "S hi": p.hsv_upper[1], "V lo": p.hsv_lower[2], "V hi": p.hsv_upper[2],
                "Min area": p.min_area, "Kp x100": int(c.kp * 100), "Ki x100": int(c.ki * 100),
                "Kd x100": int(c.kd * 100), "Lead ms": int(k.lead_s * 1000),
                "Deadband %": int(c.deadband * 100),
                "Circle strict": p.circle_strict, "Min radius": p.min_radius,
                "Max radius": p.max_radius, "Min contrast": p.min_contrast}
        for name, v in vals.items():
            cv2.setTrackbarPos(name, TUNE_WIN, int(v))

    def read(self, p: ObjectProfile):
        """Pull trackbar values back into the profile and config."""
        g = lambda n: cv2.getTrackbarPos(n, TUNE_WIN)
        p.hsv_lower = (g("H lo"), g("S lo"), g("V lo"))
        p.hsv_upper = (g("H hi"), g("S hi"), g("V hi"))
        p.min_area = max(10, g("Min area"))
        p.circle_strict = max(5, g("Circle strict"))
        p.min_radius = max(1, g("Min radius"))
        p.max_radius = max(p.min_radius + 1, g("Max radius"))
        p.min_contrast = g("Min contrast")
        c = self.cfg.control
        c.kp, c.ki, c.kd = g("Kp x100") / 100.0, g("Ki x100") / 100.0, g("Kd x100") / 100.0
        c.deadband = g("Deadband %") / 100.0
        self.cfg.kalman.lead_s = g("Lead ms") / 1000.0


def draw_overlay(frame, *, det, est, lead_pt, profile, pan, tilt, err, state,
                 fps, proc_ms, kalman_on, rig_stats, return_home):
    """Draw everything onto `frame` in place."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    # Frame centre crosshair + deadband box
    cv2.drawMarker(frame, (cx, cy), WHITE, cv2.MARKER_CROSS, 30, 1)

    if det is not None:
        cv2.drawContours(frame, [det.contour], -1, GREEN, 2)
        cv2.circle(frame, (int(det.x), int(det.y)), 4, GREEN, -1)
        if profile.detector == "hsv" and profile.min_circularity == 0:  # non-spherical: show orientation box
            box = cv2.boxPoints(det.rect).astype(int)
            cv2.drawContours(frame, [box], 0, YELLOW, 1)
    if est is not None:
        cv2.circle(frame, (int(est[0]), int(est[1])), 8, CYAN, 2)
    if lead_pt is not None:
        cv2.circle(frame, (int(lead_pt[0]), int(lead_pt[1])), 5, RED, -1)
        cv2.line(frame, (cx, cy), (int(lead_pt[0]), int(lead_pt[1])), RED, 1)

    # Text panel
    ex = f"{err[0]:+.2f}" if err and err[0] is not None else "  --"
    ey = f"{err[1]:+.2f}" if err and err[1] is not None else "  --"
    link = "OK" if rig_stats.connected else "DOWN"
    lines = [
        f"[{profile.key}] {profile.name}   state: {state}",
        f"cmd pan {pan:+.3f}  tilt {tilt:+.3f}",
        f"err x {ex}  y {ey}",
        f"FPS {fps:5.1f}  proc {proc_ms:4.1f} ms",
        f"Kalman {'ON' if kalman_on else 'OFF'}   lost->home {'ON' if return_home else 'OFF'}",
        f"rig {link}  sent {rig_stats.sent}  ok {rig_stats.acked}  miss {rig_stats.timeouts}  rtt {rig_stats.last_rtt_ms:.1f}ms",
    ]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (min(w, 470), 18 * len(lines) + 8), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    cv2.putText(frame, "green=detection  cyan=kalman  red=lead target", (6, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
