# YOLO tracker

The pan-tilt tracker driven by **custom-trained YOLO26n** models that detect the two assessed balls and
Object C, a plastic bottle.
Everything after detection is shared with the colour-based program in `tracker/`: the Kalman filter,
PID controller, serial rig driver, logger and overlay.

```
camera -> YOLO26n (pingpong / soccer / bottle) -> Kalman -> PID -> serial rig -> servos
```

| File | What it does |
|---|---|
| `yolo_main.py` | Full tracker: detection, filtering, control, serial, overlay, logging |
| `detect_balls.py` | Detection only (no rig), for checking the model |
| `yolo_detector.py` | Wraps the model, picks the best box, confidence hysteresis |
| `balls_best.pt` | Trained ball model (pingpong / soccer), used for keys 0-2 |
| `objects_best.pt` | Trained 3-class model (pingpong / soccer / bottle), used for Object C |
| `train/merge_datasets.py` | Merges the Roboflow exports into one dataset (`--bottle-dir` adds the bottle) |
| `train/train.py` | Fine-tunes YOLO26n on that dataset |

## Run it
Always use `py -3.11`. The scripts work from any folder.

```powershell
# 1. Check detection only
py -3.11 C:\Users\sanji\Desktop\pantilt_tracker\yolo\detect_balls.py

# 2. Full tracker, no rig (commands are only logged)
py -3.11 C:\Users\sanji\Desktop\pantilt_tracker\yolo\yolo_main.py --mock

# 3. At the lab: find the COM port and axis directions once
py -3.11 C:\Users\sanji\Desktop\pantilt_tracker\tools\rig_test.py --list
py -3.11 C:\Users\sanji\Desktop\pantilt_tracker\tools\rig_test.py COM5

# 4. Full tracker on the rig (use the signs rig_test.py printed)
py -3.11 C:\Users\sanji\Desktop\pantilt_tracker\yolo\yolo_main.py --port COM5 --pan-sign 1 --tilt-sign 1
```

| Key | Action |
|---|---|
| `0` | Track either ball (whichever is found) |
| `1` / `2` | Track the ping-pong ball / the soccer ball |
| `3` | Object C: plastic bottle (`objects_best.pt`, see below) |
| `k` | Kalman filter on/off |
| `a` | Show/hide all candidate boxes |
| `p` | Return to centre when the ball is lost |
| `h` | Home the camera (`0 0`) |
| `space` | Pause |
| `q` | Quit (centres the camera and prints a summary) |

**Sliders** (YOLO Tuning window): Conf %, Img size, Kp, Ki, Kd, Lead ms, Deadband %, Max speed %.

## How the model was made
1. Two Roboflow datasets (YOLO26 format): ping-pong balls (41 images, 2 duplicate class names) and
   soccer balls (180 images). `merge_datasets.py` maps them to `0 pingpong`, `1 soccer`, converts AVIF/WebP
   to JPEG and renames non-ASCII files. Result: 156 train / 43 valid / 22 test.
2. `train.py` fine-tunes COCO-pretrained `yolo26n.pt` for 80 epochs at 416 px on the CPU (31 min).

| Evaluation | Result |
|---|---|
| Held-out test split (22 images) | mAP50 0.970 (ping-pong 0.946, soccer 0.995) |
| 10 real webcam snapshots, soccer ball | 9/10 found, 0 false boxes (conf 0.10, 416 px) |
| COCO-pretrained YOLO11n, same snapshots | 0/10 (called it "remote"/"bottle") |
| Speed, this laptop's CPU | ~31 ms/frame inference, ~25-28 FPS full loop |

## Confidence hysteresis
On our webcam the model is less confident than on the dataset images, so a low threshold (0.10) is needed.
At that level, when the ball was hidden, a weak false box (a blurred hand, conf 0.09-0.10) pulled the camera
320 px away. The detector therefore uses two thresholds:
- **0.10** for boxes within `gate_px` (150 px) of the Kalman prediction, to keep a lock;
- **0.25** (`--acquire-conf`) for boxes anywhere else, to start a new lock.

## Simulated closed-loop test
`tools/make_test_video.py --photo` cuts the real ball out of a webcam snapshot and moves it through the
same room, with a 6-frame occlusion. `yolo_main.py --sim` closes the loop with a simulated servo.

| Run | Detect rate | Mean err | RMS err | Max err |
|---|---|---|---|---|
| Single threshold 0.10 | 99.2% | 30.4 px | 41.4 px | 324 px (jumped to hand) |
| Hysteresis 0.10 / 0.25, Kalman on | 98.3% | 25.8 px | 27.4 px | 82 px (first frame) |
| Hysteresis, Kalman off | 98.3% | 26.6 px | 28.1 px | 82 px |

Plot: `logs/yolo_sim_compare.png`. _TODO: repeat on the real rig with each ball; tune Kp/Kd/Lead to reduce
the ~26 px following lag._

## Object C: a plastic bottle
**Choice.** An ordinary plastic water bottle. It is common, easy to bring to the lab, and clearly
**non-spherical**, so its outline depends strongly on how it is held:
- upright, side-on: a tall narrow rectangle (box w/h about 0.3-0.4);
- lying on its side: a wide rectangle (w/h about 2.5-3);
- end-on (cap or base towards the camera): a small circle, w/h about 1;
- tilted in between: anything between these, and the cap end and base end look different;
- transparent plastic: the background shows through it and the label is often the most visible part.

**Model.** A third Roboflow dataset (430 bottle images) was merged in as class 2 `bottle`
(`merge_datasets.py --bottle-dir`), giving 651 images (457 train / 129 valid / 65 test). YOLO26n was
fine-tuned for 80 epochs at 416 px on the CPU (`train.py --out yolo/objects_best.pt`).

| Held-out test split (65 images) | mAP50 |
|---|---|
| all | 0.927 |
| ping-pong | 0.943 |
| soccer | 0.995 |
| bottle | 0.842 |

Bottle test images: best bottle box at conf >= 0.45 in 36/43, >= 0.30 in 39/43.

**Why two models.** The 3-class model is slightly less confident on our webcam images of the soccer ball
(median 0.35 vs 0.54 on the 10 snapshots). In the simulated closed-loop test its detection rate dropped from
98.3% to 83.1%, mainly while first locking on. So the balls keep `balls_best.pt` and only Object C uses
`objects_best.pt`, loaded the first time `3` is pressed (about 1 s). Only one model runs per frame, so speed
is unchanged (~30-35 ms inference). If `objects_best.pt` is missing, Object C falls back to the COCO
`bottle` class (`--c-model`, `--c-class`).

**How its shape affects detection and tracking**
- The tracked point is the **centre of the bounding box**. When the bottle rotates from upright to lying
  down, the box changes from tall to wide about the same centre, so the aim point stays roughly fixed. When
  it tilts towards the camera, the box shrinks and the centre moves towards the nearer end.
- The box **aspect ratio (w/h)** is shown on screen and logged per frame (`box_w`, `box_h`, `conf` in the
  CSV), so the outline change can be plotted against time while the bottle is rotated.
- Confidence is highest side-on and lowest end-on, where the bottle looks like a small circle. The
  thresholds are therefore separate from the balls: 0.30 to keep a lock near the Kalman prediction and 0.45
  to start a new one (`--c-conf`, `--c-acquire-conf`). In the ball-only test video, Object C never locked onto
  anything (0 false detections).
- **Dataset weakness:** many training images show piles of bottles with only one of them labelled, which
  teaches the model to ignore some real bottles. That partly explains the lower bottle mAP (0.84).

_TODO: rotation test on the rig (plot w/h, confidence and centring error vs time) and tracking measurements._

_Tried and dropped:_ a one-shot "capture the object in a box" detector (ORB feature matching with a GrabCut
cut-out and a colour CamShift fallback). It worked on synthetic tests but was unreliable with real objects
on the webcam. A mug via the COCO `cup` class was also implemented before the bottle was chosen.
