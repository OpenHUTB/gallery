"""宇树 G1 12-DoF 人形机器人双足行走 MuJoCo 仿真一键入口。

默认无参数运行将自动检查模型资产、打开 3D 交互式 MuJoCo 窗口并记录运行日志：
    python main.py

交互快捷键（基于 MuJoCo 原生回调，无需额外依赖）：
    W / S : 目标前向速度 vx  +0.1 / -0.1 m/s
    A / D : 目标横向速度 vy  +0.1 / -0.1 m/s
    Q / E : 目标偏航速度 vyaw +0.2 / -0.2 rad/s
    X     : 平滑减速归零（目标速度设为 0）
    P     : 对骨盆施加一次侧向推力脉冲，测试抗干扰恢复能力

也支持无头模式运行、定时推力测试与导出多视角截图：
    python main.py --headless --duration 10 --save-frames ../../docs/g1_locomotion/image
    python main.py --headless --duration 8 --push-time 3.0 --push-force 150
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from controller import G1LocomotionController, check_fallen, quaternion_to_euler_deg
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
    "cmd_target_vx",
    "torque_rms",
    "push_force_y",
    "fallen",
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


def record_row(
    sim_time: float,
    d: mujoco.MjData,
    ctrl: G1LocomotionController,
    push_force_y: float,
    fallen: bool,
) -> list[float]:
    roll_deg, pitch_deg, yaw_deg = quaternion_to_euler_deg(d.qpos[3:7])
    torque_rms = float(np.sqrt(np.mean(np.square(ctrl.last_torque))))
    return [
        round(sim_time, 4),
        round(float(d.qpos[0]), 5),
        round(float(d.qpos[1]), 5),
        round(float(d.qpos[2]), 5),
        round(float(d.qvel[0]), 5),
        round(float(d.qvel[1]), 5),
        round(float(d.qvel[2]), 5),
        round(float(ctrl.cmd[0]), 4),
        round(float(ctrl.cmd[1]), 4),
        round(float(ctrl.cmd[2]), 4),
        round(roll_deg, 3),
        round(pitch_deg, 3),
        round(yaw_deg, 3),
        round(float(ctrl.target_cmd[0]), 4),
        round(torque_rms, 3),
        round(float(push_force_y), 2),
        1 if fallen else 0,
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
    torque_rms_max = arr[:, 14].max()
    fallen_any = bool(np.any(arr[:, 16] > 0.5))
    print("\n===== 仿真运行摘要 =====")
    print(f"仿真时长      : {duration:.2f} s ({len(rows)} 条 50 Hz 记录)")
    print(f"前进位移 Δx   : {dx:.3f} m（横向偏移 Δy: {dy:.3f} m）")
    print(f"平均前向速度  : {vx_mean:.3f} m/s（峰值: {vx_max:.3f} m/s）")
    print(f"骨盆高度 Z    : 均值 {z_mean:.3f} m，范围 [{z_min:.3f}, {z_max:.3f}] m")
    print(f"姿态最大倾角  : |Roll| {roll_abs_max:.2f}°, |Pitch| {pitch_abs_max:.2f}°")
    print(f"关节力矩 RMS  : 峰值 {torque_rms_max:.2f} N·m")
    print(f"安全状态      : {'检测到失稳跌倒' if fallen_any else '全程稳定直立（0 次跌倒）'}")
    print("========================\n")


def run_headless(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: G1LocomotionController,
    duration: float,
    save_frames_dir: Path | None,
    push_time: float | None = None,
    push_force: float | None = None,
) -> list[list[float]]:
    rows: list[list[float]] = []
    total_steps = int(round(duration / ctrl.simulation_dt))
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        pelvis_id = 1

    force_val = ctrl.push_force_n if push_force is None else float(push_force)
    push_dur = ctrl.push_duration_s
    fallen_warned = False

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

    smooth_tag = "开启" if ctrl.smoother.enabled else "关闭"
    print(
        f"[sim] 启动无头仿真：duration={duration:.1f}s, "
        f"cmd=({ctrl.cmd[0]:.2f}, {ctrl.cmd[1]:.2f}, {ctrl.cmd[2]:.2f}), "
        f"smooth={smooth_tag}, steps={total_steps}"
    )

    last_print_sec = -1
    try:
        for step in range(1, total_steps + 1):
            cur_time = (step - 1) * ctrl.simulation_dt
            active_push = 0.0
            if push_time is not None and push_time <= cur_time < (push_time + push_dur):
                active_push = force_val
            d.xfrc_applied[pelvis_id, 1] = active_push

            d.ctrl[:] = ctrl.compute_torque(d.qpos, d.qvel)
            mujoco.mj_step(m, d)
            did_policy = ctrl.post_step(d.qpos, d.qvel)
            sim_time = ctrl.counter * ctrl.simulation_dt

            fallen = check_fallen(d.qpos, ctrl.fall_z_min, ctrl.fall_angle_max_deg)
            if fallen and not fallen_warned:
                fallen_warned = True
                print(f"[警告] t={sim_time:.2f}s 检测到机器人失稳跌倒（z={d.qpos[2]:.3f}m）！")

            if did_policy:
                rows.append(record_row(sim_time, d, ctrl, active_push, fallen))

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
            if cur_sec > last_print_sec and abs(sim_time - cur_sec) < ctrl.simulation_dt:
                last_print_sec = cur_sec
                print(
                    f"[t={sim_time:5.1f}s] x={d.qpos[0]:6.2f}m  y={d.qpos[1]:6.2f}m  "
                    f"z={d.qpos[2]:5.2f}m  vx={d.qvel[0]:5.2f}m/s"
                )
    finally:
        d.xfrc_applied[pelvis_id, 1] = 0.0
        if renderer is not None:
            renderer.close()

    return rows


def run_viewer(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: G1LocomotionController,
    duration: float,
    push_time: float | None = None,
    push_force: float | None = None,
) -> list[list[float]]:
    rows: list[list[float]] = []
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        pelvis_id = 1

    force_val = ctrl.push_force_n if push_force is None else float(push_force)
    push_dur = ctrl.push_duration_s
    push_end_sim_time = -1.0
    scheduled_push_done = False
    fallen_warned = False

    def key_callback(keycode: int) -> None:
        nonlocal push_end_sim_time
        ch = chr(keycode).upper() if 0 <= keycode < 128 else ""
        if ch == "W":
            tgt = ctrl.adjust_target_cmd(dvx=0.1)
            print(f"[key W] 目标速度更新: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "S":
            tgt = ctrl.adjust_target_cmd(dvx=-0.1)
            print(f"[key S] 目标速度更新: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "A":
            tgt = ctrl.adjust_target_cmd(dvy=0.1)
            print(f"[key A] 目标速度更新: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "D":
            tgt = ctrl.adjust_target_cmd(dvy=-0.1)
            print(f"[key D] 目标速度更新: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "Q":
            tgt = ctrl.adjust_target_cmd(dvyaw=0.2)
            print(f"[key Q] 目标速度更新: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "E":
            tgt = ctrl.adjust_target_cmd(dvyaw=-0.2)
            print(f"[key E] 目标速度更新: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "X":
            tgt = ctrl.reset_cmd()
            print(f"[key X] 目标速度平滑归零: vx={tgt[0]:.2f}, vy={tgt[1]:.2f}, vyaw={tgt[2]:.2f}")
        elif ch == "P":
            sim_t = ctrl.counter * ctrl.simulation_dt
            push_end_sim_time = sim_t + push_dur
            print(f"[key P] t={sim_t:.2f}s 施加侧向推力脉冲 {force_val:.0f} N（持续 {push_dur:.2f} s）")

    smooth_tag = "开启" if ctrl.smoother.enabled else "关闭"
    print(
        f"[sim] 启动 3D 交互仿真窗口（关闭窗口或满 {duration:.0f}s 自动结束）：\n"
        f"      初始指令 cmd = (vx={ctrl.cmd[0]:.2f} m/s, vy={ctrl.cmd[1]:.2f} m/s, vyaw={ctrl.cmd[2]:.2f} rad/s), 平滑={smooth_tag}\n"
        "      键盘实时控制：W/S 前后调速 | A/D 横向调速 | Q/E 左右转向 | X 归零 | P 侧向推力测试\n"
        "      鼠标操作：左键拖拽旋转视角，滚轮缩放，Ctrl+鼠标拖拽可手动施加外力。"
    )

    last_print_sec = -1
    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis_id
        viewer.cam.distance = 2.8
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -18.0

        start_wall = time.time()
        while viewer.is_running() and (time.time() - start_wall) < duration:
            step_start = time.time()
            cur_sim_time = ctrl.counter * ctrl.simulation_dt

            if push_time is not None and not scheduled_push_done and cur_sim_time >= push_time:
                scheduled_push_done = True
                push_end_sim_time = cur_sim_time + push_dur
                print(f"[push] t={cur_sim_time:.2f}s 触发定时侧向推力 {force_val:.0f} N（持续 {push_dur:.2f} s）")

            active_push = force_val if cur_sim_time < push_end_sim_time else 0.0
            d.xfrc_applied[pelvis_id, 1] = active_push

            d.ctrl[:] = ctrl.compute_torque(d.qpos, d.qvel)
            mujoco.mj_step(m, d)
            did_policy = ctrl.post_step(d.qpos, d.qvel)
            sim_time = ctrl.counter * ctrl.simulation_dt

            fallen = check_fallen(d.qpos, ctrl.fall_z_min, ctrl.fall_angle_max_deg)
            if fallen and not fallen_warned:
                fallen_warned = True
                print(f"[警告] t={sim_time:.2f}s 检测到机器人失稳跌倒（z={d.qpos[2]:.3f}m）！")

            if did_policy:
                rows.append(record_row(sim_time, d, ctrl, active_push, fallen))

            cur_sec = int(sim_time)
            if cur_sec > last_print_sec and abs(sim_time - cur_sec) < ctrl.simulation_dt:
                last_print_sec = cur_sec
                print(
                    f"[t={sim_time:5.1f}s] x={d.qpos[0]:6.2f}m  y={d.qpos[1]:6.2f}m  "
                    f"z={d.qpos[2]:5.2f}m  vx={d.qvel[0]:5.2f}m/s  "
                    f"cmd=({ctrl.cmd[0]:.2f},{ctrl.cmd[1]:.2f},{ctrl.cmd[2]:.2f})"
                )

            viewer.sync()
            time_until_next = m.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

    d.xfrc_applied[pelvis_id, 1] = 0.0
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
        "--no-smooth",
        action="store_true",
        help="关闭速度指令加速度限幅平滑（用于消融对比）",
    )
    parser.add_argument(
        "--push-time",
        type=float,
        default=None,
        help="在指定仿真时刻 (s) 对骨盆施加一次侧向推力脉冲",
    )
    parser.add_argument(
        "--push-force",
        type=float,
        default=None,
        help="侧向推力幅值 (N)，默认读取 config/g1.yaml 中的 push_force_n",
    )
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
        smooth_cmd=not args.no_smooth,
    )
    duration = float(args.duration) if args.duration is not None else ctrl.simulation_duration

    m = mujoco.MjModel.from_xml_path(str(ctrl.xml_path))
    d = mujoco.MjData(m)
    m.opt.timestep = ctrl.simulation_dt

    if args.headless:
        frames_dir = Path(args.save_frames).resolve() if args.save_frames else None
        rows = run_headless(
            m,
            d,
            ctrl,
            duration,
            frames_dir,
            push_time=args.push_time,
            push_force=args.push_force,
        )
    else:
        rows = run_viewer(
            m,
            d,
            ctrl,
            duration,
            push_time=args.push_time,
            push_force=args.push_force,
        )

    print_summary(rows)

    if not args.no_log and rows:
        log_path = Path(args.log_path)
        if not log_path.is_absolute():
            log_path = (MODULE_DIR / log_path).resolve()
        save_csv(rows, log_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
