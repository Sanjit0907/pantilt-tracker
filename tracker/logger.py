"""
logger.py - Per-frame CSV logging and run summaries.

Every frame records the measured centring error, frame rate, processing time
and the command sent. summary() turns that into the numbers for the README
(RMS / mean / 95th-percentile error, detection rate, FPS).
"""

import csv
import json
import math
import os
import time

FIELDS = ["t", "frame", "object", "fps", "proc_ms", "detected", "det_x", "det_y",
          "est_x", "est_y", "err_x_px", "err_y_px", "err_px", "pan", "tilt",
          "state", "kalman", "rig_sent", "rig_acked", "rig_timeouts", "rig_rtt_ms",
          "box_w", "box_h", "conf"]


class RunLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()
        self.rows = []
        self.t0 = time.time()

    def log(self, **row):
        row = {k: row.get(k, "") for k in FIELDS}
        self._w.writerow(row)
        self.rows.append(row)

    def summary(self) -> dict:
        """Aggregate performance metrics over the run."""
        n = len(self.rows)
        errs = [r["err_px"] for r in self.rows if r["err_px"] not in ("", None)]
        fps = [r["fps"] for r in self.rows if r["fps"]]
        proc = [r["proc_ms"] for r in self.rows if r["proc_ms"]]
        s = {
            "frames": n,
            "detection_rate": (len(errs) / n) if n else 0.0,
            "mean_fps": sum(fps) / len(fps) if fps else 0.0,
            "mean_proc_ms": sum(proc) / len(proc) if proc else 0.0,
        }
        if errs:
            errs_sorted = sorted(errs)
            s["mean_err_px"] = sum(errs) / len(errs)
            s["rms_err_px"] = math.sqrt(sum(e * e for e in errs) / len(errs))
            s["p95_err_px"] = errs_sorted[int(0.95 * (len(errs_sorted) - 1))]
            s["max_err_px"] = errs_sorted[-1]
        return s

    def close(self) -> dict:
        self._f.close()
        s = self.summary()
        with open(os.path.splitext(self.path)[0] + "_summary.json", "w") as f:
            json.dump(s, f, indent=2)
        return s
