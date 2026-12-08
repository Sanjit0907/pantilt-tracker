"""
make_buds_dataset.py - Build the Object C (Galaxy Buds3 Pro case) dataset.

No ready-made labelled dataset existed, so it is built from two sources:

1. Cut-outs: the case cut out of clean product photos (plain background, so the
   outline is exact). Each cut-out is pasted onto real indoor photos at a random
   size, angle, flip, brightness, colour and blur. Because the program places the
   object, every bounding box is exact ("copy-paste" synthetic data).
2. Real photos (reviews, unboxings, the case in a hand) whose boxes were drawn by
   an open-vocabulary detector (YOLO-World, prompt "earbuds charging case") and
   then checked by eye; only correct ones are listed in real_boxes.json.

Cut-outs are split by product photo, so the validation/test cut-outs are never seen
in training. Real photos are split between train and test, so the test score
includes real scenes.

Output: a YOLO dataset with class 0 = buds (and class 1 = soccer on the composites
made on our own webcam snapshots, where the ball's box is known). merge_datasets.py
maps these to the final ids.

Usage:
  py -3.11 yolo/train/make_buds_dataset.py --cutouts DIR --real DIR --real-boxes real_boxes.json
        --backgrounds datasets/balls_bottle --snaps recordings --out datasets/buds_c
"""

import argparse
import glob
import json
import os
import random

import cv2
import numpy as np

# Webcam snapshots of the soccer ball (recordings/snap_XX.jpg): approximate ball (x, y, r).
SNAP_BALLS = [(300, 260, 66), (290, 250, 60), (314, 250, 36), (304, 250, 34), (350, 240, 34),
              (304, 216, 50), (308, 230, 60), (294, 230, 60), (304, 240, 64), (320, 280, 60)]


def transform_cutout(rgba, rng):
    """Random flip, in-plane rotation, mild perspective and colour change of an RGBA cut-out."""
    if rng.random() < 0.5:
        rgba = rgba[:, ::-1]
    h, w = rgba.shape[:2]
    # Mild perspective: move each corner by up to 8% of the size (object seen slightly off-axis).
    j = 0.08
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[rng.uniform(-j, j) * w, rng.uniform(-j, j) * h] for _ in range(4)])
    dst -= dst.min(0)
    W, H = int(dst[:, 0].max()) + 1, int(dst[:, 1].max()) + 1
    rgba = cv2.warpPerspective(rgba, cv2.getPerspectiveTransform(src, dst), (W, H))
    # In-plane rotation up to +-35 degrees, canvas enlarged so nothing is cut off.
    ang = rng.uniform(-35, 35)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * s + W * c), int(H * c + W * s)
    M[0, 2] += nW / 2 - W / 2
    M[1, 2] += nH / 2 - H / 2
    rgba = cv2.warpAffine(rgba, M, (nW, nH))
    # Colour: brightness, contrast and a small warm/cool tint (different lighting).
    rgb = rgba[..., :3].astype(np.float32)
    rgb = (rgb - 128) * rng.uniform(0.7, 1.25) + 128 + rng.uniform(-45, 35)
    rgb *= np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.85, 1.15)], np.float32)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgba


def paste(bg, rgba, rng, frac):
    """Paste rgba onto bg (in place) with its longest side = frac of the bg's short side. Returns box."""
    H, W = bg.shape[:2]
    k = frac * min(H, W) / max(rgba.shape[:2])
    rgba = cv2.resize(rgba, (max(8, int(rgba.shape[1] * k)), max(8, int(rgba.shape[0] * k))))
    ys, xs = np.nonzero(rgba[..., 3] > 127)
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # tight crop = exact box
    h, w = rgba.shape[:2]
    if w >= W or h >= H:
        return None
    x, y = rng.randint(0, W - w), rng.randint(0, H - h)
    a = cv2.GaussianBlur(rgba[..., 3], (3, 3), 0)[..., None] / 255.0   # soft edge
    reg = bg[y:y + h, x:x + w].astype(np.float32)
    bg[y:y + h, x:x + w] = (rgba[..., :3] * a + reg * (1 - a)).astype(np.uint8)
    return x, y, x + w, y + h


def degrade(img, rng):
    """Camera effects: motion/defocus blur, noise and JPEG quality, like a cheap webcam."""
    if rng.random() < 0.4:
        k = rng.choice([3, 5, 7])
        if rng.random() < 0.5:
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:   # horizontal or vertical motion blur (object moved by hand)
            ker = np.zeros((k, k), np.float32)
            if rng.random() < 0.5:
                ker[k // 2, :] = 1.0 / k
            else:
                ker[:, k // 2] = 1.0 / k
            img = cv2.filter2D(img, -1, ker)
    if rng.random() < 0.5:
        img = np.clip(img + np.random.normal(0, rng.uniform(2, 8), img.shape), 0, 255).astype(np.uint8)
    q = rng.randint(55, 95)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def yolo_line(cls, box, W, H):
    x0, y0, x1, y1 = box
    return f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def save(out, split, name, img, lines):
    cv2.imwrite(os.path.join(out, split, "images", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(out, split, "labels", name + ".txt"), "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutouts", required=True, help="folder of RGBA .png cut-outs")
    ap.add_argument("--real", required=True, help="folder of real photos")
    ap.add_argument("--real-boxes", required=True, help="json {file: [[x0,y0,x1,y1], ...]}")
    ap.add_argument("--backgrounds", required=True, help="folder searched for background .jpg files")
    ap.add_argument("--snaps", default="recordings", help="folder with webcam snap_XX.jpg")
    ap.add_argument("--out", default="datasets/buds_c")
    ap.add_argument("--n-train", type=int, default=900)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    for sp in ("train", "valid", "test"):
        os.makedirs(os.path.join(args.out, sp, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.out, sp, "labels"), exist_ok=True)

    cut = sorted(glob.glob(os.path.join(args.cutouts, "*.png")))
    rng.shuffle(cut)
    n_hold = max(2, len(cut) // 6)
    cut_split = {"valid": cut[:n_hold], "test": cut[n_hold:2 * n_hold], "train": cut[2 * n_hold:]}
    cut_img = {f: cv2.imread(f, cv2.IMREAD_UNCHANGED) for f in cut}

    bgs = sorted(glob.glob(os.path.join(args.backgrounds, "**", "bt_*.jpg"), recursive=True))
    rng.shuffle(bgs)
    print(f"{len(cut)} cut-outs ({len(cut_split['train'])} train), {len(bgs)} backgrounds")

    counts = {}
    for split, n in (("train", args.n_train), ("valid", args.n_val), ("test", args.n_test)):
        for i in range(n):
            bg = cv2.imread(bgs[rng.randrange(len(bgs))])
            s = 640 / max(bg.shape[:2])
            bg = cv2.resize(bg, (int(bg.shape[1] * s), int(bg.shape[0] * s)))
            H, W = bg.shape[:2]
            lines = []
            for _ in range(2 if rng.random() < 0.15 else 1):
                rgba = transform_cutout(cut_img[rng.choice(cut_split[split])].copy(), rng)
                box = paste(bg, rgba, rng, rng.uniform(0.12, 0.65))
                if box:
                    lines.append(yolo_line(0, box, W, H))
            save(args.out, split, f"syn_{split}_{i:04d}", degrade(bg, rng), lines)
        counts[split] = n

    # Composites on our own webcam snapshots (the real room and camera), keeping the ball label.
    for i, (bx, by, br) in enumerate(SNAP_BALLS):
        p = os.path.join(args.snaps, f"snap_{i:02d}.jpg")
        if not os.path.exists(p):
            continue
        for v in range(6):
            img = cv2.imread(p)
            H, W = img.shape[:2]
            lines = [yolo_line(1, (bx - br, by - br, bx + br, by + br), W, H)]
            for _ in range(10):   # try a few places that do not cover the ball
                trial = img.copy()
                box = paste(trial, transform_cutout(cut_img[rng.choice(cut_split["train"])].copy(), rng),
                            rng, rng.uniform(0.15, 0.45))
                if box and (box[2] < bx - br or box[0] > bx + br or box[3] < by - br or box[1] > by + br):
                    img = trial
                    lines.append(yolo_line(0, box, W, H))
                    break
            save(args.out, "train", f"snap_{i:02d}_{v}", degrade(img, rng), lines)
            counts["train"] += 1

    # Real photos with checked boxes: about two thirds to train, the rest to test.
    real = json.load(open(args.real_boxes))
    names = sorted(real)
    rng.shuffle(names)
    n_test = len(names) // 3
    for j, n in enumerate(names):
        img = cv2.imread(os.path.join(args.real, n))
        H, W = img.shape[:2]
        split = "test" if j < n_test else "train"
        save(args.out, split, f"real_{j:03d}", img, [yolo_line(0, b, W, H) for b in real[n]])
        counts[split] += 1
    print("images:", counts, "->", args.out)


if __name__ == "__main__":
    main()
