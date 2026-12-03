"""
kalman.py - Constant-velocity Kalman filter for the object's pixel position.

State  x = [px, py, vx, vy]^T   (pixels, pixels/second)
Measure z = [px, py]^T          (detector centroid)

Why a Kalman filter:
  * Smoothing  - weights each new detection against the motion model, so
                 detector jitter does not reach the servos.
  * Bridging   - when a detection is missed (motion blur, occlusion) the
                 predict step keeps producing a position for a few frames.
  * Latency    - the velocity estimate lets us aim where the object WILL be
                 after the camera/serial/servo delay (position(lead_s)).

The process noise uses the discrete white-noise-acceleration model: the
object moves at constant velocity, disturbed by random hand accelerations
with standard deviation accel_std.
"""

import numpy as np

from .config import KalmanConfig

H = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)  # we only measure position


class ConstantVelocityKalman:
    """2-D constant-velocity Kalman filter with outlier gating."""

    def __init__(self, cfg: KalmanConfig):
        self.cfg = cfg
        self.x = None          # state vector, None until the first detection
        self.P = None          # state covariance
        self.missed = 0        # consecutive frames without an accepted detection
        self.rejected = 0      # consecutive detections rejected by the gate

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def reset(self):
        """Forget the track (e.g. when switching objects)."""
        self.x, self.P, self.missed, self.rejected = None, None, 0, 0

    def predict(self, dt: float):
        """Propagate the state forward by dt seconds."""
        if not self.initialized or dt <= 0:
            return
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], dtype=float)
        G = np.array([[0.5 * dt * dt, 0],
                      [0, 0.5 * dt * dt],
                      [dt, 0],
                      [0, dt]], dtype=float)
        Q = G @ G.T * (self.cfg.accel_std ** 2)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z) -> bool:
        """
        Correct the state with a measurement z = (x, y).
        Returns False if the measurement was rejected as an outlier.
        """
        z = np.asarray(z, dtype=float)
        if not self.initialized:
            self._init_at(z)
            return True

        innovation = z - H @ self.x
        if np.hypot(*innovation) > self.cfg.gate_px:
            # Probably a distractor. If it keeps happening, the object really
            # did jump (or we were tracking the wrong thing) - re-initialise.
            self.rejected += 1
            if self.rejected >= 3:
                self._init_at(z)
                return True
            self.mark_missed()
            return False

        R = np.eye(2) * self.cfg.meas_std ** 2
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)       # Kalman gain
        self.x = self.x + K @ innovation
        self.P = (np.eye(4) - K @ H) @ self.P
        self.missed = 0
        self.rejected = 0
        return True

    def mark_missed(self):
        """Call on frames with no usable detection."""
        if not self.initialized:
            return
        self.missed += 1
        self.x[2:] *= 0.85  # decay velocity so a coasting prediction does not run away
        if self.missed > self.cfg.max_missed:
            self.reset()

    def position(self, lead: float = 0.0):
        """Estimated position, optionally extrapolated `lead` seconds ahead."""
        if not self.initialized:
            return None
        return (float(self.x[0] + self.x[2] * lead),
                float(self.x[1] + self.x[3] * lead))

    def velocity(self):
        return None if not self.initialized else (float(self.x[2]), float(self.x[3]))

    def _init_at(self, z):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([self.cfg.meas_std ** 2] * 2 + [500.0 ** 2] * 2)  # velocity unknown at start
        self.missed = 0
        self.rejected = 0
