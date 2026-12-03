"""
config.py - Central configuration for the pan-tilt tracker.

Every tunable number lives here so the rest of the code has no "magic numbers".
Values can also be changed live from the tuning window (see ui.py).

Object profiles describe how each object is detected. HSV ranges use OpenCV's
convention: H in 0-179, S and V in 0-255. They MUST be re-tuned under the
lab lighting with the tuning window before the assessed demo.
"""

from dataclasses import dataclass, field


@dataclass
class ObjectProfile:
    """Detection settings for one trackable object."""
    key: str                         # hotkey / CLI id: "A", "B" or "C"
    name: str                        # human-readable name for the overlay
    hsv_lower: tuple                 # (H, S, V) lower threshold
    hsv_upper: tuple                 # (H, S, V) upper threshold; H lower > H upper means hue wraps (reds)
    min_area: int = 300              # ignore blobs smaller than this (px^2) - removes noise
    min_circularity: float = 0.55    # 4*pi*A/P^2; 1.0 = perfect circle, 0 disables the check
    detector: str = "hsv"            # "hsv" = colour blob, "circle" = shape + texture (Hough)
    # --- only used by the "circle" detector ---
    circle_strict: int = 30          # Hough accumulator threshold: higher = fewer, surer circles
    min_radius: int = 8              # px
    max_radius: int = 150            # px
    min_contrast: int = 20           # grey-level std-dev inside the circle; black/white panels score high
    min_white: float = 0.35          # at least this fraction of the circle must be "white"
    min_black: float = 0.04          # and at least this fraction "black" (the patches)


# Starting values only - tune them under real lighting.
OBJECTS = {
    # Orange ping-pong ball: one strong, saturated colour -> HSV threshold is fast and robust.
    # Small ball, so a lower min_area than a tennis ball would need.
    "A": ObjectProfile("A", "Orange ping-pong ball", (5, 120, 120), (22, 255, 255), 150, 0.60),
    # Mini soccer ball: black and white, i.e. NO single colour. A colour mask would
    # pick up white walls / dark shadows and split the ball into panels, so use the
    # ball's SHAPE (Hough circle) and check it has high black/white contrast inside.
    "B": ObjectProfile("B", "Mini soccer ball", (0, 0, 0), (179, 255, 255), 150, 0.0,
                       # Tuned on real webcam snapshots: 10/10 at arm's length, 8/10 further away.
                       detector="circle", circle_strict=45, min_radius=15, max_radius=120,
                       min_contrast=20),
    # Object C: non-spherical, so the circularity check is disabled (0.0).
    "C": ObjectProfile("C", "Object C (choose me)", (100, 120, 60), (130, 255, 255), 500, 0.0),
}


@dataclass
class ControlConfig:
    """PID controller and lost-target behaviour."""
    # Gains for the REAL rig. One rig unit = 85 deg of pan; a ball at the frame edge
    # (error 1.0, ~30 deg off-axis for a 60 deg webcam) makes the camera turn at
    # kp * 85 deg/s. The loop time constant is ~1 / (2.8 * kp) s. With ~100-150 ms
    # of total delay (camera + YOLO + serial + servo) it must be ~3x slower than
    # that delay to avoid overshoot -> kp ~0.8 (was 2.5, which oscillated on the rig).
    kp: float = 0.8              # proportional gain [rig units / s per unit of normalised error]
    ki: float = 0.0              # integral gain (start at 0, add a little to remove steady offset)
    kd: float = 0.05             # derivative gain - damps overshoot (amplifies detector jitter if high)
    i_limit: float = 0.5         # anti-windup clamp on the integral term
    deadband: float = 0.05       # ignore errors smaller than 5% of half-frame -> camera rests when centred
    max_rate: float = 1.0        # top speed in rig units per second (1.0 = 85 deg/s pan)
    # Direction of each axis. Find these with tools/rig_test.py (USAGE.md section 7)
    # and flip to -1 if the camera runs AWAY from the object.
    pan_sign: int = 1
    tilt_sign: int = 1
    lost_hold_s: float = 1.5     # hold last command this long after losing the object
    return_home: bool = False    # after lost_hold_s, drift back to 0 0 (toggle with 'p')
    home_rate: float = 0.5       # units / s when drifting home


@dataclass
class KalmanConfig:
    """Constant-velocity Kalman filter in pixel space."""
    enabled: bool = True
    accel_std: float = 1500.0    # process noise: how hard the hand can accelerate the object (px/s^2)
    meas_std: float = 4.0        # measurement noise of the detector (px)
    lead_s: float = 0.05         # predict this far ahead to cancel camera + serial + servo latency
                                 # (too much lead amplifies jitter; raise slowly once the loop is stable)
    max_missed: int = 10         # frames to coast on prediction before declaring the object lost
    gate_px: float = 150.0       # reject detections further than this from the prediction (outliers)


@dataclass
class SerialConfig:
    """Serial link to the PanTiltSerial firmware (see USAGE.md)."""
    port: str = None
    baud: int = 115200
    timeout: float = 0.1         # read timeout waiting for "OK" (USAGE.md section 5)
    send_hz: float = 40.0        # 20-50 Hz recommended; the worker sends at this fixed rate
    boot_wait: float = 2.0       # board resets when the port opens


@dataclass
class AppConfig:
    """Everything together, so one object can be passed around."""
    control: ControlConfig = field(default_factory=ControlConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    serial: SerialConfig = field(default_factory=SerialConfig)
    frame_width: int = 640
    frame_height: int = 480
