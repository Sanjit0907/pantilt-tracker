"""
plot_log.py - Plot one or more run logs (centring error, commands, FPS).

Usage:  python tools/plot_log.py logs/run_a.csv [logs/run_b.csv ...] [--out figure.png]

Pass two logs (e.g. Kalman ON vs OFF on the same recording in --sim mode)
to overlay them; this is the evidence for "show the effect" of the filter.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    num = lambda r, k: float(r[k]) if r[k] not in ("", "None") else float("nan")
    return {k: [num(r, k) for r in rows] for k in ("frame", "err_px", "err_x_px", "pan", "tilt", "fps")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", help="save figure instead of showing it")
    args = ap.parse_args()

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for path in args.logs:
        d = load(path)
        label = os.path.basename(path)
        axes[0].plot(d["frame"], d["err_px"], label=label, lw=1)
        axes[1].plot(d["frame"], d["pan"], label=f"pan {label}", lw=1)
        axes[1].plot(d["frame"], d["tilt"], "--", label=f"tilt {label}", lw=1)
        axes[2].plot(d["frame"], d["fps"], label=label, lw=1)

    axes[0].set_ylabel("centring error (px)")
    axes[1].set_ylabel("command [-1, 1]")
    axes[2].set_ylabel("FPS")
    axes[2].set_xlabel("frame")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=150)
        print("Saved", args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
