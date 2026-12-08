"""
merge_datasets.py - Combine the Roboflow exports into one multi-class YOLO dataset.

  IEEE.yolo26           (classes 'PingPong', 'ping-pong') -> class 0 'pingpong'
  balls.yolo26          (class 'soccer')                  -> class 1 'soccer'
  Object C dataset      (optional, --c-dir)             -> class 2 (--c-name)
    e.g. datasets/buds_c from make_buds_dataset.py: 0 buds -> 2, 1 soccer -> 1
    (earlier: plastic bottle.yolo26, class 0 -> 2 'bottle')

Also re-saves every image as JPEG with a plain ASCII file name, because some
source files are .avif/.webp or have non-English names that OpenCV on
Windows cannot open.

Usage:
  py -3.11 yolo/train/merge_datasets.py <pingpong_dir> <soccer_dir> [--c-dir DIR --c-name buds] [--out datasets/balls]
"""

import argparse
import os
import shutil

from PIL import Image

try:
    import pillow_avif  # noqa: F401  (adds .avif support to PIL)
except ImportError:
    pass


def convert(src_root, class_map, prefix, out_root, counts):
    """Copy one Roboflow export into out_root, remapping class ids via class_map."""
    for split in ("train", "valid", "test"):
        img_dir = os.path.join(src_root, split, "images")
        lbl_dir = os.path.join(src_root, split, "labels")
        if not os.path.isdir(img_dir):
            continue
        os.makedirs(os.path.join(out_root, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(out_root, split, "labels"), exist_ok=True)
        for i, fname in enumerate(sorted(os.listdir(img_dir))):
            stem = os.path.splitext(fname)[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            try:
                img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
            except Exception:
                print("  skip (unreadable):", ascii(fname))
                counts["skipped"] += 1
                continue
            lines = []
            if os.path.exists(lbl_path):
                for line in open(lbl_path, encoding="utf-8"):
                    p = line.split()
                    if len(p) == 5 and int(p[0]) in class_map:
                        lines.append(" ".join([str(class_map[int(p[0])])] + p[1:]))
            new = f"{prefix}_{split}_{i:04d}"
            img.save(os.path.join(out_root, split, "images", new + ".jpg"), quality=95)
            with open(os.path.join(out_root, split, "labels", new + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            counts[split] += 1
            counts[prefix] = counts.get(prefix, 0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pingpong_dir")
    ap.add_argument("soccer_dir")
    ap.add_argument("--c-dir", help="Object C dataset (YOLO format, class 0 = the object)")
    ap.add_argument("--c-name", default="buds", help="class name for Object C")
    ap.add_argument("--out", default="datasets/balls")
    args = ap.parse_args()

    names = ["pingpong", "soccer"] + ([args.c_name] if args.c_dir else [])
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    counts = {"train": 0, "valid": 0, "test": 0, "skipped": 0}
    convert(args.pingpong_dir, {0: 0, 1: 0}, "pp", args.out, counts)   # both names -> pingpong
    convert(args.soccer_dir, {0: 1}, "sb", args.out, counts)            # soccer -> 1
    if args.c_dir:   # object -> 2; class 1 (soccer ball in our own webcam composites) stays soccer
        convert(args.c_dir, {0: 2, 1: 1}, "oc", args.out, counts)

    root = os.path.abspath(args.out).replace("\\", "/")
    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                f"nc: {len(names)}\nnames: {names}\n")
    print("Merged:", counts, "->", os.path.join(args.out, "data.yaml"))


if __name__ == "__main__":
    main()
