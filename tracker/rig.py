"""
rig.py - Talks to the pan-tilt rig, or pretends to.

SerialRig: the real PanTiltSerial firmware (protocol in USAGE.md).
  * Opens the port ONCE, waits 2 s for the board to reboot, flushes the banner.
  * A background thread sends the LATEST target at a fixed rate (send_hz).
    - The vision loop never blocks on serial I/O.
    - The board is never flooded (one command per period, not per frame).
    - The same command is re-sent while the camera is still, which keeps the
      servos attached so they hold position (firmware detaches after 1 s).
  * After each command it reads exactly 2 bytes and checks for b"OK".
    Missing OKs are counted and the input buffer is flushed to resync.
  * Serial errors (cable pulled) are caught and the port is reopened.

MockRig: same interface, no hardware. Records every command and simulates
servo lag, so it can drive the VirtualCamera in sim.py for closed-loop tests.
"""

import threading
import time
from dataclasses import dataclass

from .config import SerialConfig


def clamp1(v: float) -> float:
    return max(-1.0, min(1.0, v))


def format_command(pan: float, tilt: float) -> bytes:
    """Build '<pan> <tilt>\\n' exactly as the firmware expects (plain decimals, <=32 chars)."""
    return f"{clamp1(pan):.3f} {clamp1(tilt):.3f}\n".encode("ascii")


@dataclass
class RigStats:
    sent: int = 0
    acked: int = 0
    timeouts: int = 0
    errors: int = 0
    last_rtt_ms: float = 0.0
    connected: bool = False


class SerialRig:
    """Threaded driver for the real rig."""

    def __init__(self, cfg: SerialConfig):
        self.cfg = cfg
        self.stats = RigStats()
        self._target = (0.0, 0.0)
        self._lock = threading.Lock()
        self._running = False
        self._ser = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ---- public API ---------------------------------------------------
    def start(self):
        self._open()
        self._running = True
        self._thread.start()
        return self

    def set_target(self, pan: float, tilt: float):
        """Called by the vision loop every frame; the worker picks it up."""
        with self._lock:
            self._target = (clamp1(pan), clamp1(tilt))

    def close(self, park: bool = True):
        """Stop the worker; optionally centre the camera before closing."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._ser is not None:
            try:
                if park:
                    self._ser.write(format_command(0, 0))
                    self._ser.read(2)
                self._ser.close()
            except Exception:
                pass

    # ---- internals ----------------------------------------------------
    def _open(self):
        import serial  # imported here so mock/sim mode works without pyserial
        self._ser = serial.Serial(self.cfg.port, self.cfg.baud,
                                  timeout=self.cfg.timeout, write_timeout=self.cfg.timeout)
        time.sleep(self.cfg.boot_wait)      # board resets when the port opens
        self._ser.reset_input_buffer()      # discard the startup banner
        self.stats.connected = True

    def _run(self):
        import serial
        period = 1.0 / self.cfg.send_hz
        while self._running:
            t0 = time.perf_counter()

            if self._ser is None:
                # Lost the port - try to reopen every 2 s without killing the app.
                try:
                    self._open()
                except Exception:
                    time.sleep(2.0)
                    continue

            with self._lock:
                pan, tilt = self._target
            try:
                self._ser.write(format_command(pan, tilt))
                self.stats.sent += 1
                reply = self._ser.read(2)   # "OK" has no newline - never use readline()
                if reply == b"OK":
                    self.stats.acked += 1
                    self.stats.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    self.stats.timeouts += 1
                    self._ser.reset_input_buffer()  # drop partial/garbage bytes to resync
            except (serial.SerialException, OSError):
                self.stats.errors += 1
                self.stats.connected = False
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
                continue

            # Keep a steady send rate.
            remaining = period - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)


class MockRig:
    """
    Stand-in for the rig. Logs commands and simulates the servos as a pure
    delay followed by a first-order lag, so the control loop sees realistic
    dynamics in simulation.
    """

    def __init__(self, delay_s: float = 0.05, tau_s: float = 0.08):
        self.stats = RigStats(connected=True)
        self.delay_s = delay_s
        self.tau_s = tau_s
        self.commands = []          # (time, pan, tilt) - every command "sent"
        self.actual = [0.0, 0.0]    # simulated servo position
        self._t = 0.0
        self._target = (0.0, 0.0)

    def start(self):
        return self

    def set_target(self, pan: float, tilt: float):
        self._target = (clamp1(pan), clamp1(tilt))
        self.commands.append((self._t, *self._target))
        self.stats.sent += 1
        self.stats.acked += 1

    def step(self, dt: float):
        """Advance simulated time and move the virtual servos."""
        self._t += dt
        # Command that has "arrived" after the transport delay.
        due = [c for c in self.commands if c[0] <= self._t - self.delay_s]
        goal = due[-1][1:] if due else (0.0, 0.0)
        alpha = min(1.0, dt / self.tau_s)
        for i in range(2):
            self.actual[i] += alpha * (goal[i] - self.actual[i])
        # Keep the command list small.
        if len(self.commands) > 500:
            self.commands = self.commands[-200:]

    def close(self, park: bool = True):
        pass
