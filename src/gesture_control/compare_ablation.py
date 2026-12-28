#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare a degraded (ablation) flight log with the full improved version.

Baseline run (disable voting, cooldown and lost-hand hover):
    python main.py --vote-window 1 --switch-cooldown 0 --lost-hover-delay 0 \
        --min-hand-score 0 --edge-margin 0 --log-path logs/ablation_baseline.csv
Full run:
    python main.py

Then:
    python compare_ablation.py logs/ablation_baseline.csv logs/flight_log.csv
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
JUMP_THRESHOLD = 3.0  # m/s per frame


def load_log(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            item = {}
            for k, v in row.items():
                item[k] = v if k in ("state", "gesture") else float(v or 0)
            rows.append(item)
    return rows


def metrics(rows):
    t = np.array([r["t"] for r in rows])
    cmd_v = np.array([math.hypot(r["cmd_vx"], r["cmd_vy"]) for r in rows])
    cmd_vz = np.array([r["cmd_vz"] for r in rows])
    yaw = np.array([r["cmd_yaw"] for r in rows])
    alt = np.array([r["altitude"] for r in rows])

    # Command changes only among accepted CONTROL frames.
    cmds = [r["gesture"] for r in rows if r["state"] == "CONTROL"]
    changes = sum(1 for a, b in zip(cmds, cmds[1:]) if a != b)
    jumps = int(np.sum(np.abs(np.diff(cmd_v)) > JUMP_THRESHOLD))
    return {
        "duration": t[-1] if len(t) else 0.0,
        "frames": len(rows),
        "fps": len(rows) / t[-1] if len(t) and t[-1] else 0.0,
        "states": Counter(r["state"] for r in rows),
        "control_ratio": 100.0 * sum(
            1 for r in rows if r["state"] == "CONTROL") / len(rows),
        "command_changes": changes,
        "speed_jumps": jumps,
        "cmd_jitter": float(np.mean(np.abs(np.diff(cmd_v)))),
        "vz_jitter": float(np.mean(np.abs(np.diff(cmd_vz)))),
        "yaw_jitter": float(np.mean(np.abs(np.diff(yaw)))),
        "max_speed": float(np.max(cmd_v)),
        "alt_min": float(np.min(alt)),
        "alt_max": float(np.max(alt)),
    }, t, cmd_v


def print_table(name_a, a, name_b, b):
    print("%-22s %14s %14s" % ("Metric", name_a, name_b))
    print("-" * 52)
    rows = [
        ("Duration (s)", "%.1f" % a["duration"], "%.1f" % b["duration"]),
        ("Frames", str(a["frames"]), str(b["frames"])),
        ("Avg FPS", "%.1f" % a["fps"], "%.1f" % b["fps"]),
        ("Control frames (%)", "%.1f" % a["control_ratio"], "%.1f" % b["control_ratio"]),
        ("Command changes", str(a["command_changes"]), str(b["command_changes"])),
        ("Changes per minute",
         "%.1f" % (a["command_changes"] * 60.0 / a["duration"] if a["duration"] else 0),
         "%.1f" % (b["command_changes"] * 60.0 / b["duration"] if b["duration"] else 0)),
        ("Speed jumps (>3 m/s)", str(a["speed_jumps"]), str(b["speed_jumps"])),
        ("Horizontal jitter", "%.3f" % a["cmd_jitter"], "%.3f" % b["cmd_jitter"]),
        ("Vertical jitter", "%.3f" % a["vz_jitter"], "%.3f" % b["vz_jitter"]),
        ("Yaw-rate jitter", "%.3f" % a["yaw_jitter"], "%.3f" % b["yaw_jitter"]),
        ("Peak cmd speed", "%.2f" % a["max_speed"], "%.2f" % b["max_speed"]),
        ("Low-confidence frames",
         str(a["states"].get("LOW_CONFIDENCE", 0)),
         str(b["states"].get("LOW_CONFIDENCE", 0))),
        ("Safety-stop frames",
         str(a["states"].get("SAFETY_STOP", 0)),
         str(b["states"].get("SAFETY_STOP", 0))),
    ]
    for label, va, vb in rows:
        print("%-22s %14s %14s" % (label, va, vb))


def plot(name_a, ta, va, ma, name_b, tb, vb, mb, output):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), dpi=130)
    fig.suptitle("Ablation Study: Degraded vs. Full Gesture Controller",
                 fontsize=13, fontweight="bold")

    axes[0].plot(ta, va, color="#d62728", lw=1.2, alpha=0.8, label=name_a)
    axes[0].plot(tb, vb, color="#1f77b4", lw=1.4, label=name_b)
    axes[0].set_title("Commanded horizontal speed")
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)

    labels = ["Command changes", "Speed jumps", "Jitter x10"]
    a_vals = [ma["command_changes"], ma["speed_jumps"], ma["cmd_jitter"] * 10]
    b_vals = [mb["command_changes"], mb["speed_jumps"], mb["cmd_jitter"] * 10]
    x = np.arange(len(labels))
    w = 0.35
    axes[1].bar(x - w / 2, a_vals, w, color="#d62728", alpha=0.8, label=name_a)
    axes[1].bar(x + w / 2, b_vals, w, color="#1f77b4", alpha=0.8, label=name_b)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Count / scaled jitter")
    axes[1].set_title("Stability metrics (lower is better)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=9)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output)
    plt.close(fig)
    print("Saved figure:", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", nargs="?",
                        default=str(MODULE_DIR / "logs" / "ablation_baseline.csv"))
    parser.add_argument("full", nargs="?",
                        default=str(MODULE_DIR / "logs" / "flight_log.csv"))
    parser.add_argument("-o", "--output", default="")
    parser.add_argument("--label-a", default="")
    parser.add_argument("--label-b", default="")
    args = parser.parse_args()

    name_a = args.label_a or Path(args.baseline).stem
    name_b = args.label_b or Path(args.full).stem
    rows_a = load_log(Path(args.baseline))
    rows_b = load_log(Path(args.full))
    if not rows_a or not rows_b:
        raise SystemExit("Both logs must contain data.")
    ma, ta, va = metrics(rows_a)
    mb, tb, vb = metrics(rows_b)
    print_table(name_a, ma, name_b, mb)

    output = Path(args.output) if args.output else Path(args.baseline).with_name(
        "ablation_comparison.png")
    plot(name_a, ta, va, ma, name_b, tb, vb, mb, output)


if __name__ == "__main__":
    main()
