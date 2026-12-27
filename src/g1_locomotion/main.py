"""宇树 G1 12-DoF 人形机器人双足行走 MuJoCo 仿真一键入口。

默认无参数运行将自动检查模型资产、打开 3D 交互式 MuJoCo 窗口并记录运行日志：
    python main.py

也支持无头模式运行、导出多视角截图和自定义速度指令：
    python main.py --headless --duration 10 --save-frames ../../docs/g1_locomotion/image
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from controller import G1LocomotionController, quaternion_to_euler_deg
from download_assets import ensure_assets

MODULE_DIR = Path(__file__).resolve().parent

LOG_HEADER = [
    "time_s",
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "cmd_vx",
    "cmd_vy",
    "cmd_vyaw",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
]


def build_tracking_camera(
    body_id: int,
    azimuth: float = 135.0,
    elevation: float = -18.0,
    distance: float = 2.8,
) -> mujoco.MjvCamera:
    """创建一个跟踪机器人骨盆（pelvis）的 MuJoCo 相机。"""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = body_id
    cam.fixedcamid = -1
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def record_row(sim_time: float, d: mujoco.MjData, cmd: np.ndarray) -> list[float]:
    roll_deg, pitch_deg, yaw_deg = quaternion_to_euler_deg(d.qpos[3:7])
    return [
        round(sim_time, 4),
        round(float(d.qpos[0]), 5),
        round(float(d.qpos[1]), 5),
        round(float(d.qpos[2]), 5),
        round(float(d.qvel[0]), 5),
        round(float(d.qvel[1]), 5),
        round(float(d.qvel[2]), 5),
        round(float(cmd[0]), 4),
        round(float(cmd[1]), 4),
        round(float(cmd[2]), 4),
        round(roll_deg, 3),
        round(pitch_deg, 3),
        round(yaw_deg, 3),
    ]


def save_csv(rows: list[list[float]], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADER)
        writer.writerows(rows)
    print(f"[log] 已保存 {len(rows)} 条遥测记录到：{log_path}")


def print_summary(rows: list[list[float]]) -> None:
    if not rows:
        return
    arr = np.array(rows, dtype=np.float64)
    duration = arr[-1, 0]
    dx = arr[-1, 1] - arr[0, 1]
    dy = arr[-1, 2] - arr[0, 2]
    z_min, z_max, z_mean = arr[:, 3].min(), arr[:, 3].max(), arr[:, 3].mean()
    vx_mean, vx_max = arr[:, 4].mean(), arr[:, 4].max()
    roll_abs_max = np.abs(arr[:, 10]).max()
    pitch_abs_max = np.abs(arr[:, 11]).max()
    print("\n===== 仿真运行摘要 =====")
    print(f"仿真时长      : {duration:.2f} s ({len(rows)} 条 50 Hz 记录)")
    print(f"前进位移 Δx   : {dx:.3f} m（横向偏移 Δy: {dy:.3f} m）")
    print(f"平均前向速度  : {vx_mean:.3f} m/s（峰值: {vx_max:.3f} m/s）")
    print(f"骨盆高度 Z    : 均值 {z_mean:.3f} m，范围 [{z_min:.3f}, {z_max:.3f}] m")
    print(f"姿态最大倾角  : |Roll| {roll_abs_max:.2f}°, |Pitch| {pitch_abs_max:.2f}°")
    print("========================\n")


def run_headless(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: G1LocomotionController,
    duration: float,
    save_frames_dir: Path | None,
) -> list[list[float]]:
    rows: list[list[float]] = []
    total_steps = int(round(duration / ctrl.simulation_dt))
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        pelvis_id = 1

    # 多视角截图计划：(触发时间 s, 文件名, 方位角, 俯仰角, 距离)
    shots = [
        (0.2, "01_g1_start.png", 140.0, -18.0, 2.7),
        (3.0, "02_g1_walking_iso.png", 135.0, -16.0, 2.8),
        (6.0, "03_g1_walking_side.png", 90.0, -12.0, 2.8),
    ]
    shot_map = {int(round(t / ctrl.simulation_dt)): (name, az, el, dist) for t, name, az, el, dist in shots}

    renderer = None
    if save_frames_dir is not None:
        from PIL import Image

        save_frames_dir.mkdir(parents=True, exist_ok=True)
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
        renderer = mujoco.Renderer(m, height=720, width=1280)

    print(
        f"[sim] 启动无头仿真：duration={duration:.1f}s, "
        f"cmd=({ctrl.cmd[0]:.2f}, {ctrl.cmd[1]:.2f}, {ctrl.cmd[2]:.2f}), "
        f"steps={total_steps}"
    )

    last_print_sec = -1
    try:
        for step in range(1, total_steps + 1):
            d.ctrl[:] = ctrl.compute_torque(d.qpos, d.qvel)
            mujoco.mj_step(m, d)
            did_policy = ctrl.post_step(d.qpos, d.qvel)
            sim_time = ctrl.counter * ctrl.simulation_dt

            if did_policy:
                rows.append(record_row(sim_time, d, ctrl.cmd))

            if renderer is not None and step in shot_map:
                filename, az, el, dist = shot_map[step]
                cam = build_tracking_camera(pelvis_id, azimuth=az, elevation=el, distance=dist)
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
                out_path = save_frames_dir / filename
                Image.fromarray(rgb).save(out_path)
                print(
                    f"[frame] t={sim_time:.2f}s 已保存截图：{out_path} "
                    f"(x={d.qpos[0]:.2f}m, z={d.qpos[2]:.2f}m)"
                )

            cur_sec = int(sim_time)
            if cur_sec > last_print_sec and cur_sec % 1 == 0 and abs(sim_time - cur_sec) < ctrl.simulation_dt:
                last_print_sec = cur_sec
                print(
                    f"[t={sim_time:5.1f}s] x={d.qpos[0]:6.2f}m  y={d.qpos[1]:6.2f}m  "
                    f"z={d.qpos[2]:5.2f}m  vx={d.qvel[0]:5.2f}m/s"
                )
    finally:
        if renderer is not None:
            renderer.close()

    return rows


def run_viewer(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: G1LocomotionController,
    duration: float,
) -> list[list[float]]:
    rows: list[list[float]] = []
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        pelvis_id = 1

    print(
        f"[sim] 启动 3D 交互仿真窗口（关闭窗口或满 {duration:.0f}s 自动结束）：\n"
        f"      速度指令 cmd = (vx={ctrl.cmd[0]:.2f} m/s, vy={ctrl.cmd[1]:.2f} m/s, vyaw={ctrl.cmd[2]:.2f} rad/s)\n"
        "      提示：鼠标左键拖拽旋转视角，滚轮缩放，Ctrl+鼠标拖拽可对机器人施加外力测试抗干扰平衡！"
    )

    last_print_sec = -1
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis_id
        viewer.cam.distance = 2.8
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -18.0

        start_wall = time.time()
        while viewer.is_running() and (time.time() - start_wall) < duration:
            step_start = time.time()
            d.ctrl[:] = ctrl.compute_torque(d.qpos, d.qvel)
            mujoco.mj_step(m, d)
            did_policy = ctrl.post_step(d.qpos, d.qvel)
            sim_time = ctrl.counter * ctrl.simulation_dt

            if did_policy:
                rows.append(record_row(sim_time, d, ctrl.cmd))

            cur_sec = int(sim_time)
            if cur_sec > last_print_sec and abs(sim_time - cur_sec) < ctrl.simulation_dt:
                last_print_sec = cur_sec
                print(
                    f"[t={sim_time:5.1f}s] x={d.qpos[0]:6.2f}m  y={d.qpos[1]:6.2f}m  "
                    f"z={d.qpos[2]:5.2f}m  vx={d.qvel[0]:5.2f}m/s"
                )

            viewer.sync()
            time_until_next = m.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="宇树 G1 12-DoF 人形机器人双足行走 MuJoCo 仿真")
    parser.add_argument(
        "--config",
        type=str,
        default="config/g1.yaml",
        help="YAML 配置文件路径（相对本模块目录或绝对路径，默认 config/g1.yaml）",
    )
    parser.add_argument("--vx", type=float, default=None, help="目标前向速度 (m/s)")
    parser.add_argument("--vy", type=float, default=None, help="目标横向速度 (m/s)")
    parser.add_argument("--vyaw", type=float, default=None, help="目标偏航角速度 (rad/s)")
    parser.add_argument("--duration", type=float, default=None, help="仿真时长 (s)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="无头模式运行（不弹出 GUI 窗口，适合自动化验证与导出截图）",
    )
    parser.add_argument(
        "--save-frames",
        type=str,
        default=None,
        help="无头模式下保存 3 个关键帧 PNG 的输出目录",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default="logs/walk_log.csv",
        help="遥测 CSV 日志输出路径（默认 logs/walk_log.csv）",
    )
    parser.add_argument("--no-log", action="store_true", help="不写入 CSV 日志")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_assets(MODULE_DIR)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (MODULE_DIR / cfg_path).resolve()

    ctrl = G1LocomotionController(
        config_path=cfg_path,
        module_dir=MODULE_DIR,
        cmd_override=(args.vx, args.vy, args.vyaw),
    )
    duration = float(args.duration) if args.duration is not None else ctrl.simulation_duration

    m = mujoco.MjModel.from_xml_path(str(ctrl.xml_path))
    d = mujoco.MjData(m)
    m.opt.timestep = ctrl.simulation_dt

    if args.headless:
        frames_dir = Path(args.save_frames).resolve() if args.save_frames else None
        rows = run_headless(m, d, ctrl, duration, frames_dir)
    else:
        rows = run_viewer(m, d, ctrl, duration)

    print_summary(rows)

    if not args.no_log and rows:
        log_path = Path(args.log_path)
        if not log_path.is_absolute():
            log_path = (MODULE_DIR / log_path).resolve()
        save_csv(rows, log_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
