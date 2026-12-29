"""宇树 G1 行走控制器鲁棒性与消融对比一键评测脚本。

包含两组无头定量实验：
- 实验 A（阶跃变速指令平滑消融对比，12 s）：
    对比「直接阶跃指令（smooth_cmd=False）」与「加速度限幅平滑（smooth_cmd=True）」
    在多段变速/转向/急停反向指令下的峰值力矩、力矩抖动、姿态倾角与高度稳定性。
- 实验 B（横向外力冲击抗扰动评测，8 s/组）：
    在稳态行走第 3.0 s 对骨盆施加 0.15 s 侧向脉冲力，扫描多档力值评估侧移响应与恢复时间。

运行方式：
    python eval_robustness.py
    python eval_robustness.py --out-dir ../../docs/g1_locomotion/image
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import mujoco
import numpy as np

from controller import G1LocomotionController, check_fallen, quaternion_to_euler_deg
from download_assets import ensure_assets

MODULE_DIR = Path(__file__).resolve().parent

# 实验 A：多阶段变速/转向指令表 [(起始时刻 s, vx, vy, vyaw), ...]
SPEED_SCHEDULE = [
    (0.0, 0.5, 0.0, 0.0),
    (2.5, 0.9, 0.0, 0.5),
    (5.5, -0.2, 0.2, -0.5),
    (8.5, 0.5, 0.0, 0.0),
]

# 实验 B：侧向推力扫描档位（N）
PUSH_FORCES = [0.0, 80.0, 150.0, 220.0]
PUSH_START_S = 3.0
PUSH_DURATION_S = 0.15


def configure_chinese_font() -> None:
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "PingFang SC"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def scheduled_cmd(t: float) -> tuple[float, float, float]:
    cmd = SPEED_SCHEDULE[0][1:]
    for t_start, vx, vy, vyaw in SPEED_SCHEDULE:
        if t >= t_start:
            cmd = (vx, vy, vyaw)
    return cmd


def run_ablation_trial(config_path: Path, smooth_cmd: bool, duration: float = 12.0) -> dict[str, np.ndarray | float | bool]:
    ctrl = G1LocomotionController(
        config_path=config_path,
        module_dir=MODULE_DIR,
        cmd_override=(0.5, 0.0, 0.0),
        smooth_cmd=smooth_cmd,
    )
    m = mujoco.MjModel.from_xml_path(str(ctrl.xml_path))
    d = mujoco.MjData(m)
    m.opt.timestep = ctrl.simulation_dt

    total_steps = int(round(duration / ctrl.simulation_dt))
    times: list[float] = []
    cmd_tgt_vx: list[float] = []
    cmd_cur_vx: list[float] = []
    vel_x: list[float] = []
    pos_z: list[float] = []
    roll_deg: list[float] = []
    pitch_deg: list[float] = []
    torque_rms: list[float] = []
    torque_peak_max = 0.0
    torque_diff_sq: list[float] = []
    prev_tau: np.ndarray | None = None
    fallen_any = False

    for step in range(1, total_steps + 1):
        sim_t = (step - 1) * ctrl.simulation_dt
        vx, vy, vyaw = scheduled_cmd(sim_t)
        ctrl.set_target_cmd(vx, vy, vyaw)

        tau = ctrl.compute_torque(d.qpos, d.qvel)
        d.ctrl[:] = tau
        torque_peak_max = max(torque_peak_max, float(np.max(np.abs(tau))))
        if prev_tau is not None:
            torque_diff_sq.append(float(np.mean(np.square(tau - prev_tau))))
        prev_tau = np.array(tau, dtype=np.float64, copy=True)

        mujoco.mj_step(m, d)
        did_policy = ctrl.post_step(d.qpos, d.qvel)
        if check_fallen(d.qpos, ctrl.fall_z_min, ctrl.fall_angle_max_deg):
            fallen_any = True

        if did_policy:
            r, p, _ = quaternion_to_euler_deg(d.qpos[3:7])
            times.append(ctrl.counter * ctrl.simulation_dt)
            cmd_tgt_vx.append(vx)
            cmd_cur_vx.append(float(ctrl.cmd[0]))
            vel_x.append(float(d.qvel[0]))
            pos_z.append(float(d.qpos[2]))
            roll_deg.append(r)
            pitch_deg.append(p)
            torque_rms.append(float(np.sqrt(np.mean(np.square(tau)))))

    roll_arr = np.array(roll_deg)
    pitch_arr = np.array(pitch_deg)
    z_arr = np.array(pos_z)
    return {
        "time": np.array(times),
        "cmd_tgt_vx": np.array(cmd_tgt_vx),
        "cmd_cur_vx": np.array(cmd_cur_vx),
        "vel_x": np.array(vel_x),
        "pos_z": z_arr,
        "roll_deg": roll_arr,
        "pitch_deg": pitch_arr,
        "torque_rms": np.array(torque_rms),
        "torque_peak_max": torque_peak_max,
        "torque_jitter_rms": float(np.sqrt(np.mean(torque_diff_sq))),
        "torque_rms_mean": float(np.mean(torque_rms)),
        "roll_abs_max": float(np.max(np.abs(roll_arr))),
        "pitch_abs_max": float(np.max(np.abs(pitch_arr))),
        "z_std": float(np.std(z_arr)),
        "z_min": float(np.min(z_arr)),
        "fallen": fallen_any,
    }


def run_push_trial(
    config_path: Path,
    force_n: float,
    duration: float = 8.0,
    push_start: float = PUSH_START_S,
    push_dur: float = PUSH_DURATION_S,
) -> dict[str, np.ndarray | float | bool]:
    ctrl = G1LocomotionController(
        config_path=config_path,
        module_dir=MODULE_DIR,
        cmd_override=(0.5, 0.0, 0.0),
        smooth_cmd=True,
    )
    m = mujoco.MjModel.from_xml_path(str(ctrl.xml_path))
    d = mujoco.MjData(m)
    m.opt.timestep = ctrl.simulation_dt

    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        pelvis_id = 1

    total_steps = int(round(duration / ctrl.simulation_dt))
    times: list[float] = []
    vel_y: list[float] = []
    pos_z: list[float] = []
    roll_deg: list[float] = []
    fallen_any = False

    for step in range(1, total_steps + 1):
        sim_t = (step - 1) * ctrl.simulation_dt
        active_push = force_n if push_start <= sim_t < (push_start + push_dur) else 0.0
        d.xfrc_applied[pelvis_id, 1] = active_push

        d.ctrl[:] = ctrl.compute_torque(d.qpos, d.qvel)
        mujoco.mj_step(m, d)
        did_policy = ctrl.post_step(d.qpos, d.qvel)

        if check_fallen(d.qpos, ctrl.fall_z_min, ctrl.fall_angle_max_deg):
            fallen_any = True

        if did_policy:
            r, _, _ = quaternion_to_euler_deg(d.qpos[3:7])
            times.append(ctrl.counter * ctrl.simulation_dt)
            vel_y.append(float(d.qvel[1]))
            pos_z.append(float(d.qpos[2]))
            roll_deg.append(r)

    t_arr = np.array(times)
    vy_arr = np.array(vel_y)
    z_arr = np.array(pos_z)
    roll_arr = np.array(roll_deg)

    # 仅统计施力开始后的扰动响应指标
    post_mask = t_arr >= push_start
    vy_post_max = float(np.max(np.abs(vy_arr[post_mask])))
    roll_post_max = float(np.max(np.abs(roll_arr[post_mask])))
    z_post_min = float(np.min(z_arr[post_mask]))

    # 计算恢复时间：推力结束后 |Roll| 连续 0.5 s 保持 < 5° 的最早时刻
    recovery_time = float("nan")
    if not fallen_any:
        push_end = push_start + push_dur
        window_n = max(1, int(round(0.5 / ctrl.control_dt)))
        after_indices = np.where(t_arr >= push_end)[0]
        for idx in after_indices:
            if idx + window_n <= len(roll_arr) and np.all(np.abs(roll_arr[idx : idx + window_n]) < 5.0):
                recovery_time = float(t_arr[idx] - push_end)
                break

    return {
        "force_n": force_n,
        "time": t_arr,
        "vel_y": vy_arr,
        "pos_z": z_arr,
        "roll_deg": roll_arr,
        "vy_abs_max": vy_post_max,
        "roll_abs_max": roll_post_max,
        "z_min": z_post_min,
        "recovery_s": recovery_time,
        "fallen": fallen_any,
    }


def plot_ablation(raw: dict, smooth: dict, output_path: Path) -> None:
    configure_chinese_font()
    t = raw["time"]

    fig, axes = plt.subplots(3, 1, figsize=(11.0, 8.6), sharex=True, dpi=150)
    fig.patch.set_facecolor("white")

    # 1. 前向速度指令与跟踪
    ax = axes[0]
    ax.step(t, raw["cmd_tgt_vx"], where="post", color="#7f7f7f", linestyle="--", linewidth=1.3, label="阶跃目标 cmd_vx")
    ax.plot(t, smooth["cmd_cur_vx"], color="#1f77b4", linewidth=1.6, label="平滑指令 cmd_vx")
    ax.plot(t, raw["vel_x"], color="#d62728", alpha=0.72, linewidth=1.2, label="退化版实测 vx")
    ax.plot(t, smooth["vel_x"], color="#2ca02c", linewidth=1.5, label="改进版实测 vx")
    ax.set_ylabel("前向速度 (m/s)")
    ax.set_ylim(-0.65, 1.35)
    ax.set_title("实验 A：阶跃变速指令消融对比（退化版直接阶跃 vs 改进版加速度限幅平滑）")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=4, frameon=True, fontsize=8.5)

    # 2. 横滚角与骨盆姿态响应
    ax = axes[1]
    ax.plot(t, raw["roll_deg"], color="#d62728", alpha=0.75, linewidth=1.3, label="退化版 Roll")
    ax.plot(t, smooth["roll_deg"], color="#2ca02c", linewidth=1.5, label="改进版 Roll")
    r_max = max(float(np.max(np.abs(raw["roll_deg"]))), float(np.max(np.abs(smooth["roll_deg"]))), 6.0)
    ax.set_ylabel("横滚角 (°)")
    ax.set_ylim(-r_max * 1.15, r_max * 1.45)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    # 3. 关节力矩 RMS
    ax = axes[2]
    ax.plot(t, raw["torque_rms"], color="#d62728", alpha=0.75, linewidth=1.3, label="退化版关节力矩 RMS")
    ax.plot(t, smooth["torque_rms"], color="#2ca02c", linewidth=1.5, label="改进版关节力矩 RMS")
    tau_max = max(float(np.max(raw["torque_rms"])), float(np.max(smooth["torque_rms"])), 20.0)
    ax.set_ylabel("力矩 RMS (N·m)")
    ax.set_ylim(0.0, tau_max * 1.32)
    ax.set_xlabel("仿真时间 (s)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    # 标注指令切换时刻
    for t_chg, _, _, _ in SPEED_SCHEDULE[1:]:
        for ax in axes:
            ax.axvline(t_chg, color="#999999", linestyle=":", linewidth=1.0, alpha=0.8)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 已生成消融对比图：{output_path}")


def plot_push_recovery(trials: list[dict], output_path: Path) -> None:
    configure_chinese_font()
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]

    fig, axes = plt.subplots(3, 1, figsize=(11.0, 8.6), sharex=True, dpi=150)
    fig.patch.set_facecolor("white")

    for trial, color in zip(trials, colors):
        label = f"F = {trial['force_n']:.0f} N" + ("（跌倒）" if trial["fallen"] else "")
        t = trial["time"]
        axes[0].plot(t, trial["vel_y"], color=color, linewidth=1.5, label=label)
        axes[1].plot(t, trial["pos_z"], color=color, linewidth=1.5, label=label)
        axes[2].plot(t, trial["roll_deg"], color=color, linewidth=1.5, label=label)

    for ax in axes:
        ax.axvspan(PUSH_START_S, PUSH_START_S + PUSH_DURATION_S, color="#ffcccc", alpha=0.65, label="_nolegend_")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    vy_lim = max(float(np.max(np.abs(tr["vel_y"]))) for tr in trials)
    axes[0].set_ylabel("横向速度 vy (m/s)")
    axes[0].set_ylim(-vy_lim * 1.15, vy_lim * 1.4)
    axes[0].set_title(
        f"实验 B：横向外力冲击抗扰动评测（t = {PUSH_START_S:.1f}–{PUSH_START_S + PUSH_DURATION_S:.2f} s 脉冲推力，粉色区域）"
    )
    axes[0].legend(loc="upper right", ncol=len(trials), frameon=True, fontsize=8.8)

    z_min = min(float(np.min(tr["pos_z"])) for tr in trials)
    z_max = max(float(np.max(tr["pos_z"])) for tr in trials)
    z_pad = max(0.015, (z_max - z_min) * 0.25)
    axes[1].set_ylabel("骨盆高度 Z (m)")
    axes[1].set_ylim(z_min - z_pad * 0.5, z_max + z_pad * 1.2)
    axes[1].legend(loc="upper right", ncol=len(trials), frameon=True, fontsize=8.8)

    r_lim = max(float(np.max(np.abs(tr["roll_deg"]))) for tr in trials)
    axes[2].set_ylabel("横滚角 Roll (°)")
    axes[2].set_ylim(-r_lim * 1.15, r_lim * 1.4)
    axes[2].axhline(5.0, color="#999999", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[2].axhline(-5.0, color="#999999", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[2].set_xlabel("仿真时间 (s)")
    axes[2].legend(loc="upper right", ncol=len(trials), frameon=True, fontsize=8.8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 已生成抗扰动曲线图：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="宇树 G1 指令平滑消融与外力抗扰动评测")
    parser.add_argument("--config", type=str, default="config/g1.yaml", help="YAML 配置文件路径")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="../../docs/g1_locomotion/image",
        help="评测图表输出目录",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_assets(MODULE_DIR)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (MODULE_DIR / cfg_path).resolve()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (MODULE_DIR / out_dir).resolve()

    print("\n=== 实验 A：阶跃变速指令平滑消融对比（12 s） ===")
    raw_res = run_ablation_trial(cfg_path, smooth_cmd=False, duration=12.0)
    smooth_res = run_ablation_trial(cfg_path, smooth_cmd=True, duration=12.0)

    print("| 方案 | 峰值力矩 (N·m) | 力矩抖动 RMS (N·m) | 均力矩 RMS (N·m) | |Roll|max (°) | |Pitch|max (°) | Z 标准差 (m) | Z_min (m) | 状态 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in [("退化版（直接阶跃）", raw_res), ("改进版（加速度限幅平滑）", smooth_res)]:
        status = "跌倒" if r["fallen"] else "稳定"
        print(
            f"| {name} | {r['torque_peak_max']:.2f} | {r['torque_jitter_rms']:.3f} | "
            f"{r['torque_rms_mean']:.2f} | {r['roll_abs_max']:.2f} | {r['pitch_abs_max']:.2f} | "
            f"{r['z_std']:.4f} | {r['z_min']:.3f} | {status} |"
        )
    plot_ablation(raw_res, smooth_res, out_dir / "05_smooth_ablation.png")

    print("\n=== 实验 B：横向外力冲击抗扰动评测（8 s / 组） ===")
    push_trials = [run_push_trial(cfg_path, f, duration=8.0) for f in PUSH_FORCES]
    print("| 侧向推力 (N) | |vy|max (m/s) | |Roll|max (°) | Z_min (m) | 恢复时间 (s) | 状态 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for tr in push_trials:
        rec = "-" if np.isnan(tr["recovery_s"]) else f"{tr['recovery_s']:.2f}"
        status = "失稳跌倒" if tr["fallen"] else "稳定恢复"
        print(
            f"| {tr['force_n']:.0f} | {tr['vy_abs_max']:.3f} | {tr['roll_abs_max']:.2f} | "
            f"{tr['z_min']:.3f} | {rec} | {status} |"
        )
    plot_push_recovery(push_trials, out_dir / "06_push_recovery.png")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
