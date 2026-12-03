"""
train.py - Fine-tune a YOLO26-nano model on the merged ball dataset.

Starts from COCO-pretrained yolo26n.pt (transfer learning): the network already
knows generic shapes/edges/textures, so ~200 labelled images are enough to teach
it our two classes (0 pingpong, 1 soccer).

Usage:  py -3.11 yolo/train/train.py [--epochs 80] [--imgsz 416]
Output: runs/detect/runs/balls/<name>/weights/best.pt   (copied to yolo/balls_best.pt)
"""

import argparse
import shutil

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/balls/data.yaml")
    ap.add_argument("--model", default="yolo26n.pt", help="starting weights (downloaded if missing)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=416, help="train size; also run inference at this size")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="yolo26n_balls")
    ap.add_argument("--out", default="yolo/balls_best.pt", help="where to copy the best weights")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",           # no GPU on this laptop
        workers=2,
        patience=20,            # stop early if validation mAP stops improving
        project="runs/balls",
        name=args.name,
        exist_ok=True,
        # Augmentation (defaults plus a bit more colour/scale variety, because the
        # datasets are small and mostly product/office photos, not our webcam).
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5,
        scale=0.6, degrees=10, fliplr=0.5, mosaic=1.0,
        plots=True,
    )

    best = str(model.trainer.best)   # Ultralytics decides the run folder; ask it where best.pt went
    shutil.copy(best, args.out)
    print("Best weights copied to", args.out)

    # Final numbers on the held-out test split, for the README.
    metrics = YOLO(args.out).val(data=args.data, split="test", imgsz=args.imgsz,
                                             device="cpu", plots=False)
    print(f"TEST mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    for i, name in enumerate(metrics.names.values()):
        print(f"  {name:9s} mAP50 {metrics.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()
