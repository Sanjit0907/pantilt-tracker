"""
yolo_main.py - Pan-tilt tracker driven by YOLO detectors.

Same pipeline as main.py; only the detection stage changes:
  camera -> YOLO -> Kalman -> PID -> serial rig

Two custom-trained YOLO26n models:
  * Objects A/B (balls): balls_best.pt (pingpong / soccer). Most confident on the balls.
  * Object C (Samsung Galaxy Buds3 Pro case): buds_best.pt (pingpong / soccer / buds),
    'buds' class, loaded the first time Object C is selected.
Any other model/class can be used for Object C with --c-model / --c-class.

Run (works from any folder):
  py -3.11 yolo/yolo_main.py --mock                       # webcam, no rig (commands only logged)
  py -3.11 yolo/yolo_main.py --port COM5                  # webcam + real rig
  py -3.11 yolo/yolo_main.py --source clip.mp4 --sim      # recorded video, simulated rig

Keys: 0 either ball, 1 ping-pong ball, 2 soccer ball, 3 Object C (Galaxy Buds3 Pro case),
      k Kalman on/off, a show all boxes, m mask window on/off, r record on/off,
      p return-home when lost,
      h home camera, space pause, q quit.
"""

import argparse
import os
import sys
import time
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracker.config import AppConfig, ObjectProfile          # noqa: E402
from tracker.controller import PanTiltController             # noqa: E402
from tracker.kalman import ConstantVelocityKalman            # noqa: E402
from tracker.logger import RunLogger                         # noqa: E402
from tracker.rig import MockRig, SerialRig                   # noqa: E402
from tracker.sim import VirtualCamera                        # noqa: E402
from tracker import ui                                       # noqa: E402
from yolo.yolo_detector import YoloDetector  # noqa: E402
from yolo.mask_view import MASK_WIN, mask_view, object_mask  # noqa: E402
from yolo.recorder import ClipRecorder  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Trained by yolo/train/train.py. balls_best.pt = balls only (used for A/B);
# buds_best.pt = balls + Galaxy Buds3 Pro case (used for Object C). The balls keep their
# own model: adding a third class made the soccer ball less confident on our webcam.
DEFAULT_MODEL = os.path.join(HERE, "balls_best.pt")
C_MODEL = os.path.join(HERE, "buds_best.pt")
IMG_SIZES = [224, 320, 416, 480, 640]   # slider positions for the network input size
TUNE_WIN = "YOLO Tuning"

# Ball keys -> class names in the trained ball model. "ANY" tracks whichever ball is found.
OBJECT_CLASSES = {"A": (["pingpong"], "Orange ping-pong ball"),
                  "B": (["soccer"], "Mini soccer ball"),
                  "ANY": (["pingpong", "soccer"], "Any ball")}


def make_objects(model_names: dict, c_label: str):
    """
    Build overlay profiles and class-id lists for the ball keys.
    Object C always uses its own model (load_object_c), loaded on first use.
    """
    dummy = dict(hsv_lower=(0, 0, 0), hsv_upper=(179, 255, 255), detector="yolo")
    name_to_id = {n: i for i, n in model_names.items()}
    objs, classes = {}, {}
    for key, (cls_names, label) in OBJECT_CLASSES.items():
        ids = [name_to_id[n] for n in cls_names if n in name_to_id]
        objs[key] = ObjectProfile(key, label + " (YOLO)", **dummy)
        classes[key] = ids or None
    objs["C"] = ObjectProfile("C", f"Object C: {c_label} (YOLO)", **dummy)
    classes["C"] = None              # -> separate Object C model, see load_object_c
    return objs, classes


def load_object_c(args, cfg):
    """Load the Object C model (buds_best.pt by default) restricted to --c-class."""
    print(f"Loading {os.path.basename(args.c_model)} for Object C ({args.c_class})...")
    cdet = YoloDetector(args.c_model, conf=args.c_conf, imgsz=args.imgsz,
                        acquire_conf=args.c_acquire_conf, gate_px=cfg.kalman.gate_px)
    ids = [i for i, n in cdet.names.items() if n == args.c_class]
    if not ids:
        raise SystemExit(f"{args.c_model} has no class {args.c_class!r}")
    cdet.classes = ids
    return cdet


class YoloTuner:
    """Trackbars for YOLO confidence / input size plus the control parameters."""

    def __init__(self, cfg: AppConfig, det: YoloDetector):
        self.cfg = cfg
        cv2.namedWindow(TUNE_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TUNE_WIN, 420, 340)
        c, k = cfg.control, cfg.kalman
        for name, mx, val in [("Conf %", 95, int(det.conf * 100)),
                              ("Img size", len(IMG_SIZES) - 1, IMG_SIZES.index(det.imgsz)),
                              ("Kp x100", 1000, int(c.kp * 100)), ("Ki x100", 300, int(c.ki * 100)),
                              ("Kd x100", 200, int(c.kd * 100)), ("Lead ms", 300, int(k.lead_s * 1000)),
                              ("Deadband %", 20, int(c.deadband * 100)),
                              # top camera speed: 100 = 1.0 rig unit/s = 85 deg/s pan
                              ("Max speed %", 300, int(c.max_rate * 100))]:
            cv2.createTrackbar(name, TUNE_WIN, val, mx, lambda _: None)

    def load_conf(self, det: YoloDetector):
        """Show the active detector's confidence on the slider (balls and mug differ)."""
        cv2.setTrackbarPos("Conf %", TUNE_WIN, int(det.conf * 100))

    def read(self, det: YoloDetector):
        g = lambda n: cv2.getTrackbarPos(n, TUNE_WIN)
        det.conf = max(0.05, g("Conf %") / 100.0)
        det.imgsz = IMG_SIZES[g("Img size")]
        c = self.cfg.control
        c.kp, c.ki, c.kd = g("Kp x100") / 100.0, g("Ki x100") / 100.0, g("Kd x100") / 100.0
        c.deadband = g("Deadband %") / 100.0
        c.max_rate = max(0.05, g("Max speed %") / 100.0)
        self.cfg.kalman.lead_s = g("Lead ms") / 1000.0


def parse_args():
    ap = argparse.ArgumentParser(description="Pan-tilt tracker (YOLO detector)")
    ap.add_argument("--source", default="0", help="camera index or video file")
    rig = ap.add_mutually_exclusive_group()
    rig.add_argument("--port", help="serial port of the rig, e.g. COM5")
    rig.add_argument("--mock", action="store_true", help="no rig: log commands only")
    rig.add_argument("--sim", action="store_true", help="simulated rig + virtual camera")
    ap.add_argument("--object", default="A", choices=["A", "B", "ANY", "C"],
                    help="A ping-pong, B soccer, ANY either ball, C Galaxy Buds3 Pro case")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="trained YOLO weights")
    # 0.10 / 416 tested on real webcam snapshots: 9/10 found, no false boxes
    ap.add_argument("--conf", type=float, default=0.10, help="minimum detection confidence")
    ap.add_argument("--imgsz", type=int, default=416, choices=IMG_SIZES, help="network input size")
    ap.add_argument("--acquire-conf", type=float, default=0.25,
                    help="confidence needed to lock on to a ball away from the current track")
    # Object C: COCO class and its own thresholds. The COCO model is confident on real mugs
    # (typically 0.5-0.9), so higher thresholds keep it from locking onto shelf items.
    ap.add_argument("--c-model", default=C_MODEL,
                    help="YOLO weights for Object C")
    ap.add_argument("--c-class", default="buds", help="class name for Object C in --c-model")
    ap.add_argument("--c-conf", type=float, default=0.30, help="Object C confidence near the track")
    ap.add_argument("--c-acquire-conf", type=float, default=0.45, help="Object C confidence to lock on")
    ap.add_argument("--no-kalman", action="store_true")
    ap.add_argument("--log", help="CSV log path (default logs/yolo_<time>.csv)")
    ap.add_argument("--record", help="save annotated output video")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-mask", action="store_true", help="start with the mask window closed")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--pan-sign", type=int, choices=[-1, 1])
    ap.add_argument("--tilt-sign", type=int, choices=[-1, 1])
    return ap.parse_args()


def open_source(src, cfg):
    is_live = src.isdigit()
    if is_live:
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {src!r}")
    return cap, is_live, (cap.get(cv2.CAP_PROP_FPS) or 30.0)


def main():
    args = parse_args()
    cfg = AppConfig()
    cfg.kalman.enabled = not args.no_kalman
    # YOLO boxes jitter more than colour centroids, and run slower: trust the
    # measurement a little less, and allow more frames to coast.
    cfg.kalman.meas_std = 8.0
    cfg.kalman.max_missed = 15
    if args.pan_sign:
        cfg.control.pan_sign = args.pan_sign
    if args.tilt_sign:
        cfg.control.tilt_sign = args.tilt_sign

    print("Loading YOLO model...")
    det = YoloDetector(args.model, conf=args.conf, imgsz=args.imgsz,
                       acquire_conf=args.acquire_conf, gate_px=cfg.kalman.gate_px)
    print("Model classes:", list(det.names.values()))
    c_label = "Galaxy Buds3 Pro case" if args.c_class == "buds" else args.c_class
    objects, classes = make_objects(det.names, c_label)
    cdet = None                                   # COCO fallback detector, only if needed
    # Confidence thresholds per object (balls are low-confidence on our webcam,
    # Object C has its own). Slider changes are remembered per object.
    conf_for = {k: (args.conf, args.acquire_conf) for k in ("A", "B", "ANY")}
    conf_for["C"] = (args.c_conf, args.c_acquire_conf)

    def select(key):
        """Point the right detector at object `key`; return it."""
        nonlocal cdet
        if classes[key] is not None:              # class exists in the trained model
            d_ = det
            d_.classes = classes[key]
        else:                                     # Object C without a trained class
            if cdet is None:
                cdet = load_object_c(args, cfg)   # one-off ~1 s pause
            d_ = cdet
        d_.conf, d_.acquire_conf = conf_for[key]
        return d_

    key_obj = args.object
    active = select(key_obj)                      # detector in use for the current object

    cap, is_live, src_fps = open_source(args.source, cfg)
    vcam = None
    if args.port:
        cfg.serial.port = args.port
        print(f"Opening rig on {args.port}...")
        rig = SerialRig(cfg.serial).start()
    else:
        rig = MockRig().start()
        if args.sim:
            vcam = VirtualCamera(rig, pan_sign=cfg.control.pan_sign, tilt_sign=cfg.control.tilt_sign)

    kf = ConstantVelocityKalman(cfg.kalman)
    ctrl = PanTiltController(cfg.control)
    log = RunLogger(args.log or time.strftime("logs/yolo_%Y%m%d_%H%M%S.csv"))
    tuner = None if args.headless else YoloTuner(cfg, active)
    if not args.headless:
        cv2.namedWindow(ui.MAIN_WIN, cv2.WINDOW_NORMAL)

    writer, show_all, paused = None, True, False
    show_mask = not (args.headless or args.no_mask)
    rec = ClipRecorder(live=is_live, src_fps=src_fps)    # key r: raw + tracked camera video
    fps_ema, frame_no = 0.0, 0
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
                break
            t_start = time.perf_counter()
            dt = (t_start - t_prev) if is_live else 1.0 / src_fps
            t_prev = t_start
            dt = min(max(dt, 1e-3), 0.2)

            if vcam is not None:
                rig.step(dt)
                frame = vcam.view(frame)
            h, w = frame.shape[:2]
            if tuner:
                tuner.read(active)

            # Detect -> filter -> control (identical to main.py apart from the detector)
            kf.predict(dt)
            d = active.detect(frame, kf.position() if kf.initialized else None)
            if d is not None:
                kf.update((d.x, d.y))
            else:
                kf.mark_missed()
            est = kf.position() if kf.initialized else None
            lead_pt = kf.position(cfg.kalman.lead_s) if kf.initialized else None
            target = lead_pt if cfg.kalman.enabled else ((d.x, d.y) if d else None)

            pan, tilt, ex, ey = ctrl.step(target, w, h, dt)
            rig.set_target(pan, tilt)

            proc_ms = (time.perf_counter() - t_start) * 1000.0
            # Live: loop rate is what matters. Video: report the rate we could process at.
            inst_fps = 1.0 / dt if is_live else 1000.0 / max(proc_ms, 1e-3)
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps

            ex_px = ey_px = e_px = None
            if d is not None:
                ex_px, ey_px = d.x - w / 2.0, d.y - h / 2.0
                e_px = (ex_px ** 2 + ey_px ** 2) ** 0.5
            s = rig.stats
            log.log(t=round(time.time() - log.t0, 4), frame=frame_no, object=key_obj,
                    fps=round(fps_ema, 2), proc_ms=round(proc_ms, 2), detected=int(d is not None),
                    det_x=d and round(d.x, 1), det_y=d and round(d.y, 1),
                    est_x=est and round(est[0], 1), est_y=est and round(est[1], 1),
                    err_x_px=ex_px, err_y_px=ey_px, err_px=e_px,
                    pan=round(pan, 4), tilt=round(tilt, 4), state=ctrl.state,
                    kalman=int(cfg.kalman.enabled), rig_sent=s.sent, rig_acked=s.acked,
                    rig_timeouts=s.timeouts, rig_rtt_ms=round(s.last_rtt_ms, 2),
                    # box size: shows how Object C's outline changes as it rotates
                    box_w=d and round(d.rect[1][0], 1), box_h=d and round(d.rect[1][1], 1),
                    conf=d and round(d.circularity, 3))
            frame_no += 1

            raw = frame.copy() if rec.on else None      # clean camera image for the raw video

            # Mask window (made from the clean frame, before the overlay is drawn on it)
            if show_mask:
                mask_ms = time.perf_counter()
                mask = object_mask(frame, d)
                mask_ms = (time.perf_counter() - mask_ms) * 1000.0
                cv2.imshow(MASK_WIN, mask_view(frame, d, mask, f"{objects[key_obj].name}  {mask_ms:.0f} ms"))

            # Overlay
            if show_all:
                active.draw_all(frame)
            ui.draw_overlay(frame, det=d, est=est, lead_pt=lead_pt if cfg.kalman.enabled else None,
                            profile=objects[key_obj], pan=pan, tilt=tilt, err=(ex, ey),
                            state=ctrl.state, fps=fps_ema, proc_ms=proc_ms,
                            kalman_on=cfg.kalman.enabled, rig_stats=s,
                            return_home=cfg.control.return_home)
            info = f"YOLO {active.last_infer_ms:4.1f} ms  imgsz {active.imgsz}  conf>={active.conf:.2f}"
            if d is not None:
                info += f"  best {d.circularity:.2f}"
                if key_obj == "C":   # outline of a non-spherical object changes as it rotates
                    bw, bh = d.rect[1]
                    info += f"  box {bw:.0f}x{bh:.0f}  w/h {bw / max(bh, 1):.2f}"
            cv2.putText(frame, info, (6, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "0 any ball  1 ping-pong  2 soccer  3 buds  m mask  r record  q quit",
                        (6, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                writer.write(frame)
            if rec.on:
                rec.write(raw, frame)
                ClipRecorder.draw_rec(frame, rec.elapsed())   # on screen only, not in the video

            if not args.headless:
                cv2.imshow(ui.MAIN_WIN, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("0"), ord("1"), ord("2"), ord("3")):
                    conf_for[key_obj] = (active.conf, active.acquire_conf)   # remember slider value
                    key_obj = {ord("0"): "ANY", ord("1"): "A", ord("2"): "B", ord("3"): "C"}[key]
                    active = select(key_obj)
                    if tuner:
                        tuner.load_conf(active)
                    kf.reset()
                elif key == ord("k"):
                    cfg.kalman.enabled = not cfg.kalman.enabled
                elif key == ord("a"):
                    show_all = not show_all
                elif key == ord("r"):
                    rec.toggle(w, h)
                elif key == ord("m"):
                    show_mask = not show_mask
                    if not show_mask:
                        cv2.destroyWindow(MASK_WIN)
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
        rec.stop()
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
