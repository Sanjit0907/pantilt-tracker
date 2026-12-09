"""
recorder.py - Record the rig camera while the tracker runs (key r).

Two videos are written at the same time:
  *_raw.mp4      the plain camera image (what the rig camera sees)
  *_tracked.mp4  the same image with the tracker overlay (box, Kalman, errors)

The tracker loop does not run at a fixed rate (often 10-25 fps on the laptop), so for
a live camera each frame is written as many times as needed to fill real time at
OUT_FPS. The videos then play back at the real speed. For a video file every frame
is written once at the file's own frame rate.
"""

import os
import time

import cv2

OUT_FPS = 30.0


class ClipRecorder:
    def __init__(self, folder="recordings", live=True, src_fps=30.0):
        self.folder, self.live = folder, live
        self.fps = OUT_FPS if live else src_fps
        self.writers = None
        self.t0 = self.written = 0
        self.base = None

    @property
    def on(self):
        return self.writers is not None

    def start(self, w, h):
        os.makedirs(self.folder, exist_ok=True)
        self.base = os.path.join(self.folder, time.strftime("rig_%Y%m%d_%H%M%S"))
        four = cv2.VideoWriter_fourcc(*"mp4v")
        self.writers = {k: cv2.VideoWriter(f"{self.base}_{k}.mp4", four, self.fps, (w, h))
                        for k in ("raw", "tracked")}
        self.t0, self.written = time.perf_counter(), 0
        print(f"Recording -> {self.base}_raw.mp4 / _tracked.mp4")

    def write(self, raw, tracked):
        if not self.on:
            return
        if self.live:   # repeat frames to keep real-time speed
            n = int((time.perf_counter() - self.t0) * self.fps) + 1 - self.written
        else:
            n = 1
        for _ in range(max(n, 0)):
            self.writers["raw"].write(raw)
            self.writers["tracked"].write(tracked)
        self.written += max(n, 0)

    def elapsed(self):
        return self.written / self.fps

    def stop(self):
        if not self.on:
            return
        for wr in self.writers.values():
            wr.release()
        print(f"Saved {self.elapsed():.1f} s: {self.base}_raw.mp4 and {self.base}_tracked.mp4")
        self.writers = None

    def toggle(self, w, h):
        self.stop() if self.on else self.start(w, h)

    @staticmethod
    def draw_rec(frame, seconds):
        """Red REC marker (drawn on the screen only, after the frame was recorded)."""
        cv2.circle(frame, (frame.shape[1] - 90, 18), 7, (0, 0, 255), -1)
        cv2.putText(frame, f"REC {seconds:4.0f}s", (frame.shape[1] - 78, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
