"""
rig_test.py - Check the serial link and find each axis' direction (USAGE.md section 7).

Usage:  python tools/rig_test.py --list
        python tools/rig_test.py COM5

Sends a sequence of moves, reports OK / no reply and round-trip time for each,
and asks you which way the camera moved. At the end it prints the pan_sign /
tilt_sign values to put in tracker/config.py.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.rig import format_command  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?")
    ap.add_argument("--list", action="store_true", help="list serial ports")
    args = ap.parse_args()

    import serial
    from serial.tools import list_ports
    if args.list or not args.port:
        for p in list_ports.comports():
            print(f"{p.device:8s} {p.description}")
        return

    ser = serial.Serial(args.port, 115200, timeout=0.1)
    time.sleep(2.0)
    banner = ser.read(ser.in_waiting or 1)
    print("Startup text:", banner.decode(errors="replace").strip() or "(none)")
    ser.reset_input_buffer()

    def send(pan, tilt):
        t0 = time.perf_counter()
        ser.write(format_command(pan, tilt))
        r = ser.read(2)
        return r, (time.perf_counter() - t0) * 1000

    # Latency test
    rtts = []
    for _ in range(50):
        r, ms = send(0, 0)
        if r == b"OK":
            rtts.append(ms)
        time.sleep(0.02)
    if rtts:
        print(f"OK round trip: {len(rtts)}/50 acked, mean {sum(rtts)/len(rtts):.1f} ms, max {max(rtts):.1f} ms")

    answers = {}
    for name, cmd in [("pan +0.5", (0.5, 0)), ("tilt +0.5", (0, 0.5))]:
        send(0, 0)
        time.sleep(1.0)
        r, ms = send(*cmd)
        print(f"\nSent {name}: reply={r!r} ({ms:.1f} ms)")
        answers[name] = input("Which way did the camera point? [l]eft/[r]ight/[u]p/[d]own: ").strip().lower()[:1]
        time.sleep(0.5)
    send(0, 0)
    ser.close()

    # Object right of centre -> err_x > 0 -> we need the camera to turn RIGHT.
    pan_sign = 1 if answers.get("pan +0.5") == "r" else -1
    # Object below centre -> err_y > 0 -> we need the camera to point DOWN.
    tilt_sign = 1 if answers.get("tilt +0.5") == "d" else -1
    print(f"\nPut these in tracker/config.py ControlConfig:\n  pan_sign = {pan_sign}\n  tilt_sign = {tilt_sign}")


if __name__ == "__main__":
    main()
