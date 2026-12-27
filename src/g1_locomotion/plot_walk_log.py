"""绘制宇树 G1 行走仿真遥测曲线（速度跟踪、骨盆高度与躯干姿态）。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent


def configure_chinese_font() -> None:
    """尝试选择可用的中文字体，避免图表中出现方块乱码。"""
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "PingFang SC"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_log(csv_path: Path) -> dict[str, np.ndarray]:
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"日志文件为空：{csv_path}")
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0].keys()}


def plot_curves(data: dict[str, np.ndarray], output_path: Path) -> None:
    configure_chinese_font()
    t = data["time_s"]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True, dpi=150)
    fig.patch.set_facecolor("white")

    # 1. 速度跟踪
    ax = axes[0]
    ax.plot(t, data["vel_x"], color="#1f77b4", linewidth=1.6, label="实测前向速度 vx")
    ax.plot(t, data["cmd_vx"], color="#d62728", linestyle="--", linewidth=1.3, label="指令前向速度 cmd_vx")
    ax.plot(t, data["vel_y"], color="#2ca02c", linewidth=1.2, alpha=0.85, label="实测横向速度 vy")
    ax.set_ylabel("速度 (m/s)")
    ax.set_ylim(-0.25, 0.72)
    ax.set_title("宇树 G1 12-DoF 强化学习双足行走实测曲线（MuJoCo 50 Hz 策略 / 500 Hz PD）")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=3, frameon=True, fontsize=9)

    # 2. 骨盆高度
    ax = axes[1]
    ax.plot(t, data["pos_z"], color="#9467bd", linewidth=1.6, label="骨盆高度 Z")
    z_mean = float(np.mean(data["pos_z"]))
    ax.axhline(z_mean, color="#7f7f7f", linestyle="--", linewidth=1.1, label=f"均值 {z_mean:.3f} m")
    ax.set_ylabel("高度 (m)")
    ax.set_ylim(0.758, 0.798)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    # 3. 躯干姿态角
    ax = axes[2]
    ax.plot(t, data["roll_deg"], color="#ff7f0e", linewidth=1.4, label="横滚角 Roll")
    ax.plot(t, data["pitch_deg"], color="#17becf", linewidth=1.4, label="俯仰角 Pitch")
    ax.set_ylabel("角度 (°)")
    ax.set_ylim(-4.5, 5.5)
    ax.set_xlabel("仿真时间 (s)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 已生成曲线图：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据 walk_log.csv 生成行走曲线图")
    parser.add_argument(
        "--log",
        type=str,
        default="logs/walk_log.csv",
        help="输入 CSV 日志路径（默认 logs/walk_log.csv）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../../docs/g1_locomotion/image/04_walk_curves.png",
        help="输出图片路径",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = (MODULE_DIR / log_path).resolve()
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = (MODULE_DIR / out_path).resolve()

    data = load_log(log_path)
    plot_curves(data, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
