# Pan-Tilt Object Tracker (PDE4446 Sensing and Control)

A Python vision system that finds an object with a USB camera and keeps it in the centre of the picture by
steering a pan-tilt rig. The rig is an Arduino running the fixed
[PanTiltSerial](https://github.com/MrRox1337/PanTiltSerial) firmware, so all the work is on the computer side.

**Demo video (5 min, with voiceover):** https://youtu.be/L8dJxCt9VZk

Tracked objects:

| Key | Object | Detector |
|---|---|---|
| A | Orange ping-pong ball | Fine-tuned YOLO26n (`yolo/balls_best.pt`) |
| B | Mini soccer ball | Fine-tuned YOLO26n (`yolo/balls_best.pt`) |
| C | Samsung Galaxy Buds3 Pro charging case (my own choice) | Fine-tuned YOLO26n (`yolo/buds_best.pt`) |

The main program is **`yolo/yolo_main.py`**. The first version (`main.py`, colour and Hough-circle detection)
is kept as a baseline, see section 2.1.

---

## 1. Quick start

Use Python 3.11.

```powershell
py -3.11 -m pip install -r requirements.txt

# Check the detector only (no rig)
py -3.11 yolo/detect_balls.py

# Full tracker, no rig: commands are only logged
py -3.11 yolo/yolo_main.py --mock

# At the lab: find the COM port and the direction of each axis (one-off)
py -3.11 tools/rig_test.py --list
py -3.11 tools/rig_test.py COM5

# Full tracker on the rig (use the signs rig_test.py printed)
py -3.11 yolo/yolo_main.py --port COM5 --pan-sign 1 --tilt-sign 1
```

| Key | Action |
|---|---|
| `0` | Track either ball |
| `1` `2` `3` | Track object A / B / C |
| `k` | Kalman filter on/off |
| `m` | Mask window on/off (outline of the tracked object) |
| `r` | Start/stop recording the rig camera (raw and with overlay) |
| `a` | Show/hide all candidate boxes |
| `p` | Return to centre when the object is lost |
| `h` | Home the camera (`0 0`) |
| `space` | Pause |
| `q` | Quit (centres the camera and prints a summary) |

The **YOLO Tuning** window has sliders for confidence, image size, Kp, Ki, Kd, Kalman lead time, deadband and
maximum speed. More detail and all options: [yolo/README.md](yolo/README.md).

## 2. Design and architecture

```mermaid
flowchart LR
    CAM[Camera / video file] --> DET[YOLO26n detector<br/>confidence hysteresis]
    KF -- predicted position --> DET
    DET -- box centre or None --> KF[Kalman filter<br/>constant velocity]
    KF -- position + lead time --> PID[PID controller<br/>pixel error -> pan, tilt]
    PID -- pan, tilt in -1..1 --> RIG[SerialRig thread<br/>40 Hz, waits for OK]
    RIG -- "pan tilt\n" --> ARD[Arduino PanTiltSerial]
    ARD -- OK --> RIG
    DET & KF & PID & RIG --> UI[Overlay + tuning window + mask window]
    DET & PID & RIG --> LOG[CSV logger]
```

| File | Responsibility |
|---|---|
| `yolo/yolo_main.py` | Entry point and per-frame loop of the YOLO tracker |
| `yolo/yolo_detector.py` | Loads the model, picks the best box, confidence hysteresis |
| `yolo/mask_view.py` | Mask window: GrabCut inside the YOLO box |
| `yolo/recorder.py` | Records the rig camera (key `r`) |
| `yolo/detect_balls.py` | Detection only, for checking a model |
| `yolo/train/` | Dataset builders and training script |
| `tracker/config.py` | All parameters and object profiles |
| `tracker/kalman.py` | Constant-velocity Kalman filter with outlier gating |
| `tracker/controller.py` | PID loops, deadband, clamping, lost-target state machine |
| `tracker/rig.py` | Threaded serial driver (`SerialRig`) and `MockRig` |
| `tracker/sim.py` | Virtual camera for closed-loop testing on recorded video |
| `tracker/ui.py` | Overlay and trackbar tuning window |
| `tracker/logger.py` | Per-frame CSV and summary metrics |
| `tracker/detection.py`, `main.py` | First version: colour and Hough-circle detectors (baseline) |
| `tools/` | Rig test, video recorder, log plotter |

### 2.1 Detection
**First attempt: classic OpenCV** (`main.py`, `tracker/detection.py`). Object A used an HSV colour threshold with
morphology and a circularity check. Object B has no single colour, so it used `HoughCircles` plus a black/white
contrast check. On synthetic test clips both ran in 2-6 ms with a 98% detection rate, but in the lab lighting
they missed the balls too often, and a colour mask also matches walls and shadows.

**Final: fine-tuned YOLO26n** (`yolo/`). A small COCO-pretrained model was fine-tuned on ball images on the CPU
(80 epochs, 416 px, about 30 minutes). It runs in about 30 ms per frame on the laptop CPU.

| Test | Result |
|---|---|
| Held-out test split (22 images) | mAP50 0.970 |
| 10 real webcam snapshots, soccer ball | 9/10 found, no false boxes |
| COCO-pretrained YOLO11n, same snapshots | 0/10 |

**Confidence hysteresis.** On the lab webcam the model is less sure than on the dataset images, so a low
threshold (0.10) is needed to keep the ball. At that level a blurred hand briefly pulled the camera 320 px away.
The detector therefore uses 0.10 only for boxes within 150 px of the Kalman prediction and 0.25 to lock onto a new
object. The Kalman hint is what rejects the distractors.

### 2.2 Filtering (Kalman)
State `[x, y, vx, vy]` in pixels and pixels per second, with a constant-velocity model and white-noise
acceleration. Parameters (`tracker/config.py`):

| Parameter | Value | Meaning |
|---|---|---|
| `accel_std` | 1500 px/s² | How hard a hand can accelerate the object (process noise) |
| `meas_std` | 4 px | Detector noise |
| `lead_s` | 0.05 s | Aim this far ahead to cancel camera, serial and servo delay |
| `max_missed` | 10 frames | Keep coasting on the prediction this long before declaring the target lost |
| `gate_px` | 150 px | Reject detections further than this from the prediction |

The filter does three jobs: it smooths detector jitter, bridges missed frames (motion blur, occlusion), and the
velocity estimate gives the lead prediction.

Effect of the filter in closed-loop simulation (error from the detection to the frame centre):

| Run | Kalman | Mean err | 95% err |
|---|---|---|---|
| Colour detector, synthetic clip | on | 35.0 px | 49.3 px |
| Colour detector, synthetic clip | off | 37.8 px | 53.5 px |
| YOLO, webcam-photo clip | on | 25.8 px | n/a |
| YOLO, webcam-photo clip | off | 26.6 px | n/a |

Plots: `logs/test_compare.png`, `logs/yolo_sim_compare.png` (made with `tools/plot_log.py`). The gain is
small in simulation because the detector is already steady there. On the rig the filter is most useful when
the image blurs and the detector drops frames.

### 2.3 Control
The firmware takes an **absolute** aim point. The controller treats the normalised pixel error as a velocity
demand: `cmd += sign * PID(error) * dt`, clamped to [-1, 1] and slew-limited.

Final gains: **Kp 0.8, Ki 0, Kd 0.05**, deadband 5%, maximum rate 1.0 unit/s, Kalman lead 50 ms.

Tuning procedure: with about 100-150 ms of total delay (camera, YOLO, serial, servo) the loop must be several times
slower than that delay. Kp 2.5 oscillated on the rig, so Kp was lowered to 0.8. A small Kd damps overshoot, the
deadband lets the camera rest when the object is centred, and the Kalman lead time is kept short because too much
lead amplifies detector jitter.

### 2.4 Serial communication
- Port opened once; 2 s wait for the board's reset, then the startup banner is flushed.
- A background thread sends the **latest** command at a fixed 40 Hz (within the 20-50 Hz guidance), so the
  vision loop never blocks and the board is never flooded.
- Each command waits for the 2-byte `OK` (100 ms timeout); misses are counted and the buffer is flushed.
- Commands are re-sent while the target is still, which keeps the servos holding (the firmware detaches after 1 s).
- When the object is lost the last command is held (or, optionally, eased back to `0 0`).
- Serial errors are caught and the port is reopened automatically.

### 2.5 Object C: Galaxy Buds3 Pro case
A small, shiny, **non-spherical** object, so its outline changes as it turns: a rounded square front-on, thinner
sideways, taller with the lid open (box width/height about 0.7 to 2). A plastic bottle was tried first but clear
plastic was too hard to detect on the rig.

No dataset existed, so one was built (`yolo/train/make_buds_dataset.py`): web images, clean product cut-outs
pasted onto real room photos at random size, angle and lighting (so every box is exact), and real photos
checked by hand. The result is a separate 3-class model, `buds_best.pt`, used only for key `3`.

| Check | Result |
|---|---|
| Held-out test split, buds class | mAP50 0.980 |
| Real photos never used in training | found in 11/11 (confidence 0.89-0.94) |
| False buds boxes in 600 frames of ball-only video | none at confidence 0.5 or more |

The tracked point is the box centre. Box width, height and confidence are logged every frame, and the
**mask window** (`m`) shows the outline found by GrabCut inside the box. Full details:
[yolo/README.md](yolo/README.md#object-c-a-galaxy-buds3-pro-case).

## 3. Development and testing tools
- `yolo_main.py --mock` and `main.py --mock`: log the commands with no hardware.
- `--sim`: closed-loop simulation on a recorded video. The virtual camera crops a moving window from the recorded
  frame according to a simulated servo (delay and first-order lag) using the rig's real angle range. This allowed
  tuning before lab time.
- `tools/rig_test.py`: lists ports, checks the axis directions and measures the serial round-trip time.
- `tools/record_video.py`: records raw footage of each object.
- `tools/plot_log.py`: plots and compares runs (centring error, commands, FPS).
- Every run writes a CSV log and a summary JSON; the plots above come from these.

The simulation showed that the hysteresis thresholds were needed: a single 0.10 threshold jumped to a hand
with a 324 px error, while the two-level version peaked at 82 px.

## 4. Performance
Measured on the real rig, Kalman on, from one logged session (`yolo/logs/yolo_20261209_172911.csv`). Each row is
the clip shown in the video. The centring error is the distance in pixels from the raw detection to the frame
centre (640 by 480 image).

| Object | Kalman | Detect rate | Mean err (px) | 95% err (px) | Loop FPS |
|---|---|---|---|---|---|
| A, ping-pong ball | on | 89% | 68 | 157 | 15.4 |
| B, mini soccer ball | on | 80% | 70 | 156 | 12.8 |
| C, Buds3 Pro case | on | 92% | 58 | 117 | 14.2 |

**Serial link** (same session, 18,420 commands): all 18,420 were acknowledged with no timeouts. The
send-to-`OK` round-trip time averaged **4.0 ms** (maximum 8 ms), so the link adds almost nothing to the delay.
Most of the end-to-end delay is the camera, about 30 ms of YOLO inference, and the servo motion.

Not measured on the rig: Kalman off, and slow versus normal hand speed. The Kalman comparison is in
simulation (section 2.2).

## 5. Libraries used
| Library | Why |
|---|---|
| OpenCV | Camera capture, colour conversion, GrabCut, drawing, UI windows |
| Ultralytics | YOLO26n training and inference |
| NumPy | Kalman filter matrix maths |
| pyserial | Serial link to the Arduino |
| matplotlib | Plotting logs for analysis |

## 6. Possible improvements
- More real photos of the buds case taken with the rig's webcam, to make Object C more robust.
- Tune the controller further for fast hand movements.
- Run the Kalman off comparison on the rig.
