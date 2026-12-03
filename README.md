# Pan-Tilt Object Tracker (PDE4446 Sensing and Control)

A Python vision system that detects an object with a USB camera and keeps it centred by
driving a pan-tilt rig running the (unmodified) [PanTiltSerial](https://github.com/MrRox1337/PanTiltSerial) firmware.

> **TODO before submission:** fill in every section marked _TODO_, add your measured results,
> and link your 5-minute demo video.

---

## 1. Quick start

```powershell
pip install -r requirements.txt

# Find the rig's COM port and the direction of each axis (one-off calibration)
python tools/rig_test.py --list
python tools/rig_test.py COM5

# Live tracking on the real rig
python main.py --port COM5 --object A

# No rig: webcam, commands only logged
python main.py --mock

# Closed-loop simulation on a recorded video (no rig needed)
python main.py --source recordings/pingpong_normal.mp4 --sim
```

| Key | Action |
|---|---|
| `1` `2` `3` | Track object A / B / C |
| `k` | Toggle Kalman filter |
| `m` | Show what the detector sees (colour mask, or edges for the soccer ball) |
| `p` | Toggle "return home when lost" |
| `h` | Home the camera (`0 0`) |
| `space` | Pause, `q` quit |

The **Tuning** window has sliders for the HSV range, minimum blob area, circle-detector settings,
PID gains, deadband and Kalman lead time.

## 2. Design and architecture

```mermaid
flowchart LR
    CAM[Camera / video file] --> DET[Detector<br/>A: HSV colour blob<br/>B: Hough circle + contrast]
    KF -- predicted position hint --> DET
    DET -- centroid or None --> KF[Kalman filter<br/>constant velocity]
    KF -- position + lead_s ahead --> PID[PanTiltController<br/>PID on pixel error -> rate -> absolute cmd]
    PID -- pan, tilt in -1..1 --> RIG[SerialRig thread<br/>40 Hz, waits for OK]
    RIG -- "pan tilt\n" --> ARD[Arduino PanTiltSerial]
    ARD -- OK --> RIG
    DET & KF & PID & RIG --> UI[Overlay + tuning UI]
    DET & PID & RIG --> LOG[CSV logger]
```

| File | Responsibility |
|---|---|
| `main.py` | Entry point and per-frame loop |
| `tracker/config.py` | All parameters and object profiles |
| `tracker/detection.py` | HSV colour detector and Hough circle detector |
| `tracker/kalman.py` | Constant-velocity Kalman filter with outlier gating |
| `tracker/controller.py` | PID loops, deadband, clamping, lost-target state machine |
| `tracker/rig.py` | Threaded serial driver (`SerialRig`) and `MockRig` |
| `tracker/sim.py` | Virtual camera for closed-loop testing on recorded video |
| `tracker/ui.py` | Overlay and trackbar tuning window |
| `tracker/logger.py` | Per-frame CSV + summary metrics |
| `tools/` | Rig test, video recorder, synthetic clip generator, log plotter |
| `yolo/` | YOLO version of the tracker (`yolo_main.py`, `yolo_detector.py`) |

### 2.1 Detection
Two detectors, chosen per object (`tracker/detection.py`):

| Object | Detector | Why |
|---|---|---|
| A, orange ping-pong ball | `HSVDetector`: HSV colour threshold, morphology, contours, circularity filter | One strong, saturated colour, so colour segmentation is fast (~3 ms) and robust |
| B, mini soccer ball (black/white) | `CircleDetector`: greyscale, `HoughCircles`, black/white contrast check | No single colour: a colour mask would split it into panels and match white walls or shadows. Its round outline and high internal contrast identify it instead |

_TODO: your tuned values, lab lighting issues, and how the Kalman hint rejects distractors._

### 2.2 Filtering (Kalman)
_TODO: state model, noise parameters, how gating/bridging/lead prediction work, and the plot
comparing Kalman ON vs OFF (`tools/plot_log.py`)._

### 2.3 Control
The firmware takes an **absolute** aim point. The controller treats the normalised pixel error as a
velocity demand: `cmd += sign * PID(error) * dt`, clamped to [-1, 1] and slew-limited.
_TODO: tuning procedure and final gains._

### 2.4 Serial communication
- Port opened once; 2 s wait for the board's reset, then the startup banner is flushed.
- A background thread sends the **latest** command at a fixed 40 Hz (within the 20-50 Hz guidance),
  so the vision loop never blocks and the board is never flooded.
- Each command waits for the 2-byte `OK` (100 ms timeout); misses are counted and the buffer is flushed.
- Commands are re-sent while the target is still, which keeps the servos holding (firmware detaches after 1 s).
- When the object is lost the last command is held (or, optionally, eased back to `0 0`).
- Serial errors are caught and the port is reopened automatically.

### 2.5 YOLO variant
`yolo/yolo_main.py` swaps the detection stage for a pre-trained YOLO11n network (COCO class "sports ball")
and reuses everything else. See [yolo/README.md](yolo/README.md) for usage, sliders and measured speed.
_TODO: compare its detection rate and centring error with the colour/circle detectors on the same recordings._

### 2.6 Object C
_TODO: what object, why, how its non-spherical shape changes the outline as it rotates, chosen detector
and why it is fast enough for real time._

## 3. Development and testing tools
- `tools/record_video.py`: record footage of each object.
- `tools/make_test_video.py`: synthetic clip (`--ball orange|soccer`) with a known path and a deliberate occlusion.
- `main.py --sim`: closed-loop simulation. The virtual camera crops a moving window from the recorded
  frame according to a simulated servo (delay + first-order lag) using the rig's real angle range.
- `main.py --mock`: logs commands with no hardware.
- `tools/plot_log.py`: plots and compares runs.

_TODO: include plots and say how these tools changed your design._

## 4. Performance
Each run writes `logs/run_*.csv` (per frame) and `run_*_summary.json`. The centring error is the distance in pixels
from the **raw detection** to the frame centre.

| Object | Speed | Kalman | Mean err (px) | RMS err (px) | 95% err (px) | Detect rate | FPS |
|---|---|---|---|---|---|---|---|
| A | slow | on | _TODO_ | | | | |
| A | normal | on | | | | | |
| A | normal | off | | | | | |
| B | normal | on | | | | | |
| C | normal | on | | | | | |

_TODO: measured serial round-trip time (`tools/rig_test.py`) and an estimate of end-to-end latency._

## 5. Libraries used
| Library | Why |
|---|---|
| OpenCV | Camera capture, colour conversion, morphology, contours, Hough circles, UI windows |
| NumPy | Kalman filter matrix maths |
| pyserial | Serial link to the Arduino |
| matplotlib | Plotting logs for analysis |
