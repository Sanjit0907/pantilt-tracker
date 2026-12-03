"""
sim.py - Virtual pan-tilt camera for closed-loop testing without the rig.

A recorded video (or webcam) frame is treated as a wide "world" view. The
simulated camera sees only a cropped window of it, and the window moves
according to the MockRig's simulated servo position. So when the controller
pans right, the window slides right and the object moves towards its centre,
exactly like the real rig, except no hardware is needed.

This lets you tune PID gains and the Kalman lead time on recorded footage
and compare runs with identical input.
"""

import numpy as np

from .rig import MockRig


# Real rig geometry (firmware config.h): pan 0-170 deg, tilt 0-110 deg over [-1, 1].
PAN_DEG_PER_UNIT = 85.0
TILT_DEG_PER_UNIT = 55.0


class VirtualCamera:
    def __init__(self, rig: MockRig, crop: float = 0.6, pan_sign: int = 1, tilt_sign: int = 1,
                 hfov_deg: float = 60.0):
        self.rig = rig
        self.crop = crop                  # fraction of the world frame the camera sees
        self.pan_sign = pan_sign          # match the controller signs so the loop closes
        self.tilt_sign = tilt_sign
        self.hfov_deg = hfov_deg          # typical webcam horizontal field of view
        self.last_offset = (0, 0)

    def view(self, world: np.ndarray) -> np.ndarray:
        H, W = world.shape[:2]
        vw, vh = int(W * self.crop), int(H * self.crop)
        # Same scale as the real rig: one rig unit = 85 deg of pan, and the
        # camera sees hfov_deg across vw pixels -> pixels moved per rig unit.
        px_per_deg = vw / self.hfov_deg
        cx = W / 2.0 + self.pan_sign * self.rig.actual[0] * PAN_DEG_PER_UNIT * px_per_deg
        cy = H / 2.0 + self.tilt_sign * self.rig.actual[1] * TILT_DEG_PER_UNIT * px_per_deg
        x0 = int(round(cx - vw / 2.0))
        y0 = int(round(cy - vh / 2.0))
        x0 = max(0, min(W - vw, x0))
        y0 = max(0, min(H - vh, y0))
        self.last_offset = (x0, y0)
        return world[y0:y0 + vh, x0:x0 + vw].copy()
