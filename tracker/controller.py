"""
controller.py - Turns the object's pixel position into pan/tilt commands.

The firmware takes an ABSOLUTE aim point in [-1, 1]. Jumping straight to a
position computed from one frame makes the camera lurch and overshoot,
because the image moves as soon as the camera does. Instead we treat the
centring error as a velocity demand and integrate it:

    error   = (target_px - centre_px) / half_frame      -> roughly [-1, 1]
    rate    = PID(error)                                 -> rig units / second
    command = command + sign * rate * dt                 -> clamped to [-1, 1]

When the error is zero the command stops changing, so the camera holds
still once the object is centred.
"""

from .config import ControlConfig


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class PID:
    """Single-axis PID with integral clamping and a low-passed derivative."""

    def __init__(self, kp, ki, kd, i_limit):
        self.kp, self.ki, self.kd, self.i_limit = kp, ki, kd, i_limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_err = None
        self.d_filt = 0.0

    def update(self, err: float, dt: float) -> float:
        dt = max(dt, 1e-3)
        self.integral = clamp(self.integral + err * dt, -self.i_limit, self.i_limit)
        if self.prev_err is not None:
            d = (err - self.prev_err) / dt
            self.d_filt = 0.7 * self.d_filt + 0.3 * d  # derivative amplifies noise -> low-pass it
        self.prev_err = err
        return self.kp * err + self.ki * self.integral + self.kd * self.d_filt


class PanTiltController:
    """Two PID loops plus the lost-target state machine (TRACK / HOLD / HOMING)."""

    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg
        self.pan = 0.0
        self.tilt = 0.0
        self.pid_x = PID(cfg.kp, cfg.ki, cfg.kd, cfg.i_limit)
        self.pid_y = PID(cfg.kp, cfg.ki, cfg.kd, cfg.i_limit)
        self.lost_time = 0.0
        self.state = "HOLD"

    def sync_gains(self):
        """Copy gains from cfg (they may have been changed in the tuning UI)."""
        for pid in (self.pid_x, self.pid_y):
            pid.kp, pid.ki, pid.kd, pid.i_limit = self.cfg.kp, self.cfg.ki, self.cfg.kd, self.cfg.i_limit

    def home(self):
        self.pan, self.tilt = 0.0, 0.0
        self.pid_x.reset()
        self.pid_y.reset()

    def step(self, target, frame_w: int, frame_h: int, dt: float):
        """
        Advance one frame.

        target: (x, y) pixel position to centre, or None if the object is lost.
        Returns (pan, tilt, err_x, err_y); errors are normalised, None when lost.
        """
        c = self.cfg
        self.sync_gains()

        if target is None:
            self.lost_time += dt
            self.pid_x.reset()
            self.pid_y.reset()
            if c.return_home and self.lost_time > c.lost_hold_s:
                # Drift back to centre at a gentle, rate-limited speed.
                self.state = "HOMING"
                step = c.home_rate * dt
                self.pan -= clamp(self.pan, -step, step)
                self.tilt -= clamp(self.tilt, -step, step)
            else:
                self.state = "HOLD"  # keep the last command -> camera stays still
            return self.pan, self.tilt, None, None

        self.lost_time = 0.0
        self.state = "TRACK"

        half_w, half_h = frame_w / 2.0, frame_h / 2.0
        err_x = (target[0] - half_w) / half_w   # +ve: object right of centre
        err_y = (target[1] - half_h) / half_h   # +ve: object below centre (image y points down)

        # Deadband: small errors are treated as zero so the camera does not twitch.
        ex = 0.0 if abs(err_x) < c.deadband else err_x
        ey = 0.0 if abs(err_y) < c.deadband else err_y

        rate_x = clamp(self.pid_x.update(ex, dt), -c.max_rate, c.max_rate)
        rate_y = clamp(self.pid_y.update(ey, dt), -c.max_rate, c.max_rate)

        self.pan = clamp(self.pan + c.pan_sign * rate_x * dt, -1.0, 1.0)
        self.tilt = clamp(self.tilt + c.tilt_sign * rate_y * dt, -1.0, 1.0)

        # Anti-windup: at a mechanical limit the integral cannot help, so drop it.
        if abs(self.pan) >= 1.0:
            self.pid_x.integral = 0.0
        if abs(self.tilt) >= 1.0:
            self.pid_y.integral = 0.0

        return self.pan, self.tilt, err_x, err_y
