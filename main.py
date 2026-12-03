"""
main.py - Entry point: camera -> detection -> Kalman -> PID -> rig.

Examples
  python main.py --port COM5                      # live webcam + real rig
  python main.py --mock                           # live webcam, commands only logged
  python main.py --source recordings/ball.mp4 --sim   # recorded video, simulated rig (closed loop)
  python main.py --source recordings/ball.mp4 --sim --headless --no-kalman   # batch A/B test

Data flow per frame
  1. Grab frame (webcam / video file; in --sim mode cropped by VirtualCamera).
  2. Kalman predict(dt) -> where the object should be now.
  3. HSVDetector.detect(frame, hint=prediction) -> Detection or None.
  4. Kalman update (or mark_missed) -> smoothed position; position(lead_s)
     extrapolates ahead to cancel system latency and bridges missed frames.
  5. PanTiltController.step(target) -> absolute pan/tilt in [-1, 1].
  6. rig.set_target(); a background thread sends it at a fixed rate and checks OK.
  7. Log + overlay + UI.
"""

import argparse
import os
import time

import cv2

from tracker.config import AppConfig, OBJECTS
from tracker.controller import PanTiltController
from tracker.detection import make_detector
from tracker.kalman import ConstantVelocityKalman
from tracker.logger import RunLogger
from tracker.rig import MockRig, SerialRig
from tracker.sim import VirtualCamera
from tracker import ui


def parse_args():
    ap = argparse.ArgumentParser(description="Pan-tilt object tracker")
    ap.add_argument("--source", default="0", help="camera index or video file path")
    rig = ap.add_mutually_exclusive_group()
    rig.add_argument("--port", help="serial port of the rig, e.g. COM5")
    rig.add_argument("--mock", action="store_true", help="no rig: log commands only")
    rig.add_argument("--sim", action="store_true", help="simulated rig + virtual camera (closed loop)")
    ap.add_argument("--object", default="A", choices=list(OBJECTS), help="object to track")
    ap.add_argument("--no-kalman", action="store_true", help="start with the Kalman filter off")
    ap.add_argument("--log", help="CSV log path (default logs/run_<time>.csv)")
    ap.add_argument("--record", help="save the annotated output to this .mp4")
    ap.add_argument("--headless", action="store_true", help="no windows (batch testing)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    ap.add_argument("--pan-sign", type=int, choices=[-1, 1], help="override pan direction")
    ap.add_argument("--tilt-sign", type=int, choices=[-1, 1], help="override tilt direction")
    return ap.parse_args()


def open_source(src: str, cfg: AppConfig):
    """Open a webcam (integer index) or a video file. Returns (cap, is_live, fps)."""
    is_live = src.isdigit()
    if is_live:
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low: always the newest frame
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {src!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return cap, is_live, fps


def main():
    args = parse_args()
    cfg = AppConfig()
    cfg.kalman.enabled = not args.no_kalman
    if args.pan_sign:
        cfg.control.pan_sign = args.pan_sign
    if args.tilt_sign:
        cfg.control.tilt_sign = args.tilt_sign

    cap, is_live, src_fps = open_source(args.source, cfg)

    # --- rig ---------------------------------------------------------
    vcam = None
    if args.port:
        cfg.serial.port = args.port
        print(f"Opening rig on {args.port} (waiting {cfg.serial.boot_wait}s for reset)...")
        rig = SerialRig(cfg.serial).start()
    else:
        rig = MockRig().start()
        if args.sim:
            vcam = VirtualCamera(rig, pan_sign=cfg.control.pan_sign, tilt_sign=cfg.control.tilt_sign)

    profile = OBJECTS[args.object]
    detector = make_detector(profile)
    kf = ConstantVelocityKalman(cfg.kalman)
    ctrl = PanTiltController(cfg.control)
    log = RunLogger(args.log or time.strftime("logs/run_%Y%m%d_%H%M%S.csv"))
    writer = None

    tuner = None
    show_mask = False
    if not args.headless:
        cv2.namedWindow(ui.MAIN_WIN, cv2.WINDOW_NORMAL)
        tuner = ui.Tuner(cfg, profile)

    fps_ema, frame_no, paused = 0.0, 0, False
    t_prev = time.perf_counter()
    try:
        while True:
            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), 27):
                    break
                continue

            ok, frame = cap.read()
            if not ok:
                break  # end of video / camera unplugged
            t_start = time.perf_counter()

            # Live: real elapsed time. Video: nominal frame period, so results are repeatable.
            dt = (t_start - t_prev) if is_live else 1.0 / src_fps
            t_prev = t_start
            dt = min(max(dt, 1e-3), 0.2)

            if vcam is not None:
                rig.step(dt)
                frame = vcam.view(frame)
            h, w = frame.shape[:2]

            if tuner:
                tuner.read(profile)

            # --- estimate where the object is ---------------------------
            kf.predict(dt)
            hint = kf.position() if kf.initialized else None
            det = detector.detect(frame, hint)
            if det is not None:
                kf.update((det.x, det.y))
            else:
                kf.mark_missed()

            est = kf.position() if kf.initialized else None
            lead_pt = kf.position(cfg.kalman.lead_s) if kf.initialized else None
            if cfg.kalman.enabled:
                target = lead_pt          # smoothed, predictive, bridges missed frames
            else:
                target = (det.x, det.y) if det else None   # raw detections only

            # --- control -------------------------------------------------
            pan, tilt, ex, ey = ctrl.step(target, w, h, dt)
            rig.set_target(pan, tilt)

            proc_ms = (time.perf_counter() - t_start) * 1000.0
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps

            # Centring error is measured from the RAW detection (ground truth
            # as far as the camera sees), not the filtered estimate.
            ex_px = ey_px = e_px = None
            if det is not None:
                ex_px, ey_px = det.x - w / 2.0, det.y - h / 2.0
                e_px = (ex_px ** 2 + ey_px ** 2) ** 0.5

            s = rig.stats
            log.log(t=round(time.time() - log.t0, 4), frame=frame_no, object=profile.key,
                    fps=round(fps_ema, 2), proc_ms=round(proc_ms, 2), detected=int(det is not None),
                    det_x=det and round(det.x, 1), det_y=det and round(det.y, 1),
                    est_x=est and round(est[0], 1), est_y=est and round(est[1], 1),
                    err_x_px=ex_px, err_y_px=ey_px, err_px=e_px,
                    pan=round(pan, 4), tilt=round(tilt, 4), state=ctrl.state,
                    kalman=int(cfg.kalman.enabled), rig_sent=s.sent, rig_acked=s.acked,
                    rig_timeouts=s.timeouts, rig_rtt_ms=round(s.last_rtt_ms, 2))
            frame_no += 1

            # --- display -------------------------------------------------
            ui.draw_overlay(frame, det=det, est=est, lead_pt=lead_pt if cfg.kalman.enabled else None,
                            profile=profile, pan=pan, tilt=tilt, err=(ex, ey), state=ctrl.state,
                            fps=fps_ema, proc_ms=proc_ms, kalman_on=cfg.kalman.enabled,
                            rig_stats=s, return_home=cfg.control.return_home)
            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                writer.write(frame)

            if not args.headless:
                cv2.imshow(ui.MAIN_WIN, frame)
                if show_mask and detector.last_mask is not None:
                    cv2.imshow(ui.MASK_WIN, detector.last_mask)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("1"), ord("2"), ord("3")):
                    profile = OBJECTS["ABC"[key - ord("1")]]
                    detector = make_detector(profile)
                    tuner.load(profile)
                    kf.reset()
                elif key == ord("k"):
                    cfg.kalman.enabled = not cfg.kalman.enabled
                elif key == ord("m"):
                    show_mask = not show_mask
                    if not show_mask:
                        cv2.destroyWindow(ui.MASK_WIN)
                elif key == ord("p"):
                    cfg.control.return_home = not cfg.control.return_home
                elif key == ord("h"):
                    ctrl.home()
                elif key == ord(" "):
                    paused = True

            if args.max_frames and frame_no >= args.max_frames:
                break
    finally:
        cap.release()
        if writer:
            writer.release()
        rig.close()
        cv2.destroyAllWindows()
        summary = log.close()
        print(f"Log: {log.path}")
        for k, v in summary.items():
            print(f"  {k:15s} {v:.3f}" if isinstance(v, float) else f"  {k:15s} {v}")


if __name__ == "__main__":
    main()
