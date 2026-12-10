# YOLO tracker

The pan-tilt tracker driven by **custom-trained YOLO26n** models that detect the two assessed balls and
Object C, a Samsung Galaxy Buds3 Pro charging case.
Everything after detection is shared with the colour-based program in `tracker/`: the Kalman filter,
PID controller, serial rig driver, logger and overlay.

```
camera -> YOLO26n (pingpong / soccer / buds) -> Kalman -> PID -> serial rig -> servos
```

| File | What it does |
|---|---|
| `yolo_main.py` | Full tracker: detection, filtering, control, serial, overlay, logging |
| `detect_balls.py` | Detection only (no rig), for checking the model |
| `mask_view.py` | Mask of the tracked object for the mask window (GrabCut inside the box) |
| `recorder.py` | Records the rig camera (key `r`), raw and with overlay |
| `yolo_detector.py` | Wraps the model, picks the best box, confidence hysteresis |
| `balls_best.pt` | Trained ball model (pingpong / soccer), used for keys 0-2 |
| `buds_best.pt` | Trained 3-class model (pingpong / soccer / buds), used for Object C |
| `train/make_buds_dataset.py` | Builds the Object C dataset (pasted cut-outs + checked real photos) |
| `train/merge_datasets.py` | Merges the Roboflow exports into one dataset (`--c-dir` adds Object C) |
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
| `3` | Object C: Galaxy Buds3 Pro case (`buds_best.pt`, see below) |
| `k` | Kalman filter on/off |
| `a` | Show/hide all candidate boxes |
| `m` | Show/hide the mask window: the tracked object's outline (GrabCut inside the YOLO box) and a cut-out, about 25 ms per frame (`--no-mask` starts with it off) |
| `r` | Start/stop recording the rig camera: `recordings/rig_<time>_raw.mp4` (camera only) and `_tracked.mp4` (with overlay), saved at real-time speed |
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
A test clip was made by cutting the real ball out of a webcam snapshot and moving it through the same room,
with a 6-frame occlusion. `yolo_main.py --sim` closes the loop with a simulated servo.

| Run | Detect rate | Mean err | RMS err | Max err |
|---|---|---|---|---|
| Single threshold 0.10 | 99.2% | 30.4 px | 41.4 px | 324 px (jumped to hand) |
| Hysteresis 0.10 / 0.25, Kalman on | 98.3% | 25.8 px | 27.4 px | 82 px (first frame) |
| Hysteresis, Kalman off | 98.3% | 26.6 px | 28.1 px | 82 px |

Plot: `logs/yolo_sim_compare.png`. On the real rig (Kalman on, one logged session) the mean centring error was
68 px for the ping-pong ball, 70 px for the soccer ball and 58 px for the buds case, larger than in simulation
because the hand moves faster and the real servos and camera add delay. See the main [README](../README.md#4-performance).

## Object C: a Galaxy Buds3 Pro case
**Choice.** A Samsung Galaxy Buds3 Pro charging case. A plastic bottle was tried first (see the end of this
section) but was unreliable on the real rig, so it was replaced. The case is small, silver/grey and **not a
sphere**, so its outline changes a lot with how it is held:
- closed, front-on: a rounded square (box w/h about 1);
- lid open: taller, with the clear lid and the two earbuds on top (w/h about 0.7-0.8);
- turned sideways or seen from above/below: a flatter shape (w/h up to about 1.5-2);
- shiny metal finish: reflections change with the light, and it can blend into grey or white backgrounds.

**Data.** No labelled dataset existed for this exact product, so one was built (`train/make_buds_dataset.py`):
1. About 560 web images of the case were collected and duplicates removed (469 left).
2. **Cut-outs:** 26 clean product shots on a plain background were cut out. Each cut-out is pasted onto real
   indoor photos at a random size, angle (+-35 deg), flip, perspective, brightness, colour tint, blur, noise
   and JPEG quality. The program places the case, so every box is exact. Cut-outs are split by product shot,
   so validation and test cases are never seen in training.
3. **Real photos:** an open-vocabulary detector (YOLO-World, prompt "earbuds charging case") proposed boxes on
   the other web images. These were checked by eye and only the 33 correct ones were kept. One third go to
   the test split, so the test score includes real scenes, not only pasted ones.
4. The case was also pasted onto 10 of our own webcam snapshots (the real room and camera), keeping the
   soccer-ball label, so the model learns both together.

This gave 1,203 Object C images, merged with the ball data (`merge_datasets.py --c-dir`) into 1,424 images
(1,138 train / 193 valid / 93 test). YOLO26n was fine-tuned from `balls_best.pt` for 40 epochs at 416 px on
the CPU (`train.py --out yolo/buds_best.pt`, about 2 hours).

| Held-out test split (93 images) | mAP50 | mAP50-95 |
|---|---|---|
| buds case | 0.980 | 0.905 |
| soccer | 0.995 | 0.933 |
| ping-pong (only 4 test images) | 0.490 | 0.402 |

- Real test photos (never trained on): the case was found in 11/11, confidence 0.89-0.94.
- A separate product photo of the open case: found at 0.87.
- False alarms: in all five ball-only test videos (600 frames checked) the model never reported a buds case
  at conf >= 0.5.

**Why two models.** Adding a third class makes the model less sure about the balls (the bottle model dropped
the simulated soccer detection rate from 98.3% to 83.1%, and this one is weak on ping-pong). So the balls keep
`balls_best.pt` and only Object C uses `buds_best.pt`, loaded the first time `3` is pressed (about 1 s) and
restricted to the `buds` class. Only one model runs per frame, so speed is unchanged (~30-35 ms inference).
Another model/class can be chosen with `--c-model` and `--c-class`.

**How its shape affects detection and tracking**
- The tracked point is the **centre of the bounding box**. Opening the lid makes the box taller, so the centre
  moves up by about half the lid height; the rig follows that small jump.
- The box **aspect ratio (w/h)** is shown on screen and logged per frame (`box_w`, `box_h`, `conf` in the
  CSV), so the outline change can be plotted against time while the case is rotated or opened.
- Confidence is highest front-on and lower edge-on, where the case is a thin shape with few features. The
  thresholds are therefore separate from the balls: 0.30 to keep a lock near the Kalman prediction and 0.45
  to start a new one (`--c-conf`, `--c-acquire-conf`).
- **Dataset weakness:** most training images are pasted or product photos, which are cleaner than a live
  webcam. Extra photos of the real case taken on the rig's webcam (`detect_balls.py`, key `s`) would make it
  more robust.

**Result on the rig.** The buds case was detected in 92% of frames with a mean centring error of 58 px (95% under
117 px) at about 14 FPS while it was moved, rotated and opened. The mask window (`m`) showed the outline changing
with the rotation, and `box_w`, `box_h` and `conf` in the CSV log give the data to plot it. A plot of aspect ratio
against time was not made.

_Earlier choice: a plastic bottle._ A 3-class model with a Roboflow bottle dataset reached bottle mAP50 0.84
on its test split, but on the real rig it often missed the clear plastic bottle, and many training images had
unlabelled bottles. It was replaced by the buds case.

_Tried and dropped:_ a one-shot "capture the object in a box" detector (ORB feature matching with a GrabCut
cut-out and a colour CamShift fallback). It worked on synthetic tests but was unreliable with real objects
on the webcam. A mug via the COCO `cup` class was also implemented before the bottle was chosen.
