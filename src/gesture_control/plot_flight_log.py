#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot speed / altitude curves from a flight_log.csv recorded by main.py.

Usage:
    python plot_flight_log.py                       # reads logs/flight_log.csv
    python plot_flight_log.py path/to/flight_log.csv
"""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent


def load_log(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) if k not in ("state", "gesture") else v
                         for k, v in row.items()})
    return rows


def summarize(rows):
    states = Counter(r["state"] for r in rows)
    gestures = Counter(r["gesture"] for r in rows)
    cmd_speed = [math.hypot(r["cmd_vx"], r["cmd_vy"]) for r in rows]
    real_speed = [math.hypot(r["real_vx"], r["real_vy"]) for r in rows]
    alt = [r["altitude"] for r in rows]
    duration = rows[-1]["t"] if rows else 0.0
    print("Duration: %.1f s, frames: %d, avg FPS: %.1f"
          % (duration, len(rows), len(rows) / duration if duration else 0))
    print("States:", dict(states))
    print("Commands:", dict(gestures))
    print("Cmd horizontal speed: mean=%.2f, max=%.2f m/s"
          % (np.mean(cmd_speed), np.max(cmd_speed)))
    print("Real horizontal speed: mean=%.2f, max=%.2f m/s"
          % (np.mean(real_speed), np.max(real_speed)))
    print("Altitude: min=%.2f, max=%.2f m" % (np.min(alt), np.max(alt)))


def plot(rows, output):
    t = np.array([r["t"] for r in rows])
    cmd_v = np.array([math.hypot(r["cmd_vx"], r["cmd_vy"]) for r in rows])
    real_v = np.array([math.hypot(r["real_vx"], r["real_vy"]) for r in rows])
    cmd_vz = np.array([r["cmd_vz"] for r in rows])
    alt = np.array([r["altitude"] for r in rows])
    yaw = np.array([r["cmd_yaw"] for r in rows])
    states = [r["state"] for r in rows]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, dpi=130)
    fig.suptitle("AirSim Gesture Control - Flight Data", fontsize=13, fontweight="bold")

    # Highlight lost-hand hover intervals in light red.
    for ax in axes:
        ax.grid(True, alpha=0.3)
        in_lost = False
        start = 0.0
        for i, s in enumerate(states):
            if s == "LOST_HOVER" and not in_lost:
                in_lost = True
                start = t[i]
            elif s != "LOST_HOVER" and in_lost:
                ax.axvspan(start, t[i], color="#ffcccc", alpha=0.5)
                in_lost = False
        if in_lost:
            ax.axvspan(start, t[-1], color="#ffcccc", alpha=0.5)

    axes[0].plot(t, cmd_v, label="Commanded horizontal speed", color="#d62728", lw=1.6)
    axes[0].plot(t, real_v, label="Measured horizontal speed", color="#1f77b4", lw=1.4)
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].set_title("Horizontal speed: command vs. measured")
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].plot(t, alt, label="Altitude AGL", color="#2ca02c", lw=1.6)
    axes[1].set_ylabel("Altitude (m)")
    axes[1].set_title("Altitude (AirSim Z is downward negative)")
    axes[1].legend(loc="upper right", fontsize=9)

    axes[2].plot(t, cmd_vz, label="Commanded vertical speed", color="#9467bd", lw=1.3)
    axes[2].plot(t, yaw, label="Commanded yaw rate (deg/s)", color="#ff7f0e", lw=1.3)
    axes[2].axhline(0, color="black", lw=0.6, alpha=0.5)
    axes[2].set_ylabel("Vz (m/s) / Yaw (deg/s)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Vertical speed and yaw rate")
    axes[2].legend(loc="upper right", fontsize=9)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output)
    plt.close(fig)
    print("Saved figure:", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?",
                        default=str(MODULE_DIR / "logs" / "flight_log.csv"))
    parser.add_argument("-o", "--output", default="")
    args = parser.parse_args()
    path = Path(args.csv_path)
    rows = load_log(path)
    if not rows:
        raise SystemExit("No flight data in %s" % path)
    summarize(rows)
    output = Path(args.output) if args.output else path.with_name("flight_curves.png")
    plot(rows, output)


if __name__ == "__main__":
    main()
