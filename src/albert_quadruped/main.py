"""微型四足机器人 Albert 强化学习步态控制 MuJoCo 仿真入口。

默认运行将直接加载本地离线资产与预训练 PPO 策略，打开 MuJoCo 3D 交互窗口，
并在退出时输出指标摘要及 100 Hz 遥测日志：
    python main.py

无头验证、摩擦系数测试与多视角截图示例：
    python main.py --headless --duration 10
    python main.py --headless --duration 10 --save-frames ../../docs/albert_quadruped/image
    python main.py --headless --duration 10 --friction 0.6 --no-log
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

from controller import QuadrupedPPOController, SUBSTEPS, TelemetryRow

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_XML = MODULE_DIR / "assets" / "dog.xml"
DEFAULT_MODEL = MODULE_DIR / "assets" / "parallel_ppo_best.pth"
DEFAULT_LOG_PATH = MODULE_DIR / "logs" / "gait_log.csv"

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

CSV_HEADER = [
    "time_s",
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "delta_l2",
    "fallen",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="基于 PPO 强化学习的微型四足机器人（Albert）MuJoCo 步态仿真"
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=DEFAULT_XML,
        help="MuJoCo 机器人模型 XML 路径（默认 assets/dog.xml）",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="预训练 PPO 权重 .pth 路径（默认 assets/parallel_ppo_best.pth）",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="仿真持续时长（秒，默认 10.0）",
    )
    parser.add_argument(
        "--friction",
        type=float,
        default=None,
        help="可选：覆盖地面滑动摩擦系数（默认保持 dog.xml 中的 0.8）",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="无头模式运行（不打开 3D 交互窗口，适合批处理验证和截图）",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="auto",
        help="离屏截图视角：auto（多视角跟踪）/ follow_cam / side_cam / front_cam / top_cam",
    )
    parser.add_argument(
        "--save-frames",
        type=Path,
        default=None,
        help="无头模式下将 3 张 1280x720 关键帧 PNG 保存到指定目录",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="遥测 CSV 保存路径（默认 logs/gait_log.csv）",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="不写入遥测 CSV 文件",
    )
    return parser.parse_args()


def build_tracking_camera(
    body_id: int,
    azimuth: float = 135.0,
    elevation: float = -22.0,
    distance: float = 0.42,
) -> mujoco.MjvCamera:
    """创建紧跟机器人躯干（trunk）的跟踪相机，适配 14 cm 微型四足尺度。"""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = body_id
    cam.fixedcamid = -1
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    return cam


def resolve_capture_plan(
    model: mujoco.MjModel,
    total_steps: int,
    camera_arg: str,
    trunk_id: int,
) -> dict[int, tuple[str, str | mujoco.MjvCamera]]:
    """构造 3 帧关键截图时刻（严格递增）与对应相机配置。"""
    if total_steps < 3:
        raise ValueError("启用 --save-frames 保存 3 张关键帧时，仿真至少需要 3 个控制步（--duration >= 0.03）")

    step_start = min(max(0, int(round(0.02 * total_steps)) - 1), total_steps - 3)
    step_mid = min(max(step_start + 1, total_steps // 2 - 1), total_steps - 2)
    step_end = min(max(step_mid + 1, int(round(0.90 * total_steps)) - 1), total_steps - 1)

    if camera_arg == "auto":
        return {
            step_start: (
                "01_albert_start.png",
                build_tracking_camera(trunk_id, azimuth=130.0, elevation=-20.0, distance=0.38),
            ),
            step_mid: (
                "02_albert_walking_iso.png",
                build_tracking_camera(trunk_id, azimuth=142.0, elevation=-24.0, distance=0.45),
            ),
            step_end: (
                "03_albert_walking_side.png",
                build_tracking_camera(trunk_id, azimuth=90.0, elevation=-14.0, distance=0.42),
            ),
        }

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_arg)
    if cam_id < 0:
        raise ValueError(f"XML 中未找到相机 '{camera_arg}'，可选 auto / follow_cam / side_cam / front_cam / top_cam")

    return {
        step_start: ("01_albert_start.png", camera_arg),
        step_mid: ("02_albert_walking_iso.png", camera_arg),
        step_end: ("03_albert_walking_side.png", camera_arg),
    }


def apply_floor_friction(model: mujoco.MjModel, friction: float) -> None:
    """覆盖地面几何体（floor）的滑动摩擦系数，并提升地面接触优先级使其真正生效。"""
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id < 0:
        raise ValueError("XML 中未找到名为 'floor' 的地面几何体，无法设置摩擦系数")
    model.geom_friction[floor_id, 0] = friction
    model.geom_priority[floor_id] = 1


def save_csv(rows: list[TelemetryRow], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for row in rows:
            writer.writerow(row.as_list())
    print(f"[log] 已保存 {len(rows)} 条遥测记录到：{log_path}")


def print_summary(rows: list[TelemetryRow], x0: float, y0: float, wall_s: float) -> None:
    if not rows:
        print("[summary] 无遥测记录。")
        return

    sim_s = rows[-1].time_s
    dx = rows[-1].pos_x - x0
    dy = rows[-1].pos_y - y0
    avg_vx = dx / max(sim_s, 1e-6)
    z_vals = np.array([r.pos_z for r in rows], dtype=np.float64)
    vx_vals = np.array([r.vel_x for r in rows], dtype=np.float64)
    rolls = np.array([abs(r.roll_deg) for r in rows], dtype=np.float64)
    pitches = np.array([abs(r.pitch_deg) for r in rows], dtype=np.float64)
    fell_any = any(r.fallen == 1 for r in rows)

    print("========== Albert Quadruped 仿真摘要 ==========")
    print(f"仿真时长 / 墙钟耗时 : {sim_s:.2f} s / {wall_s:.2f} s（{len(rows)} 步，100 Hz）")
    print(f"前向位移 / 横向偏移 : dx = {dx:.3f} m，dy = {dy:+.3f} m")
    print(f"平均前向速度 / 峰值 : avg_vx = {avg_vx:.3f} m/s，max_vx = {vx_vals.max():.3f} m/s")
    print(f"机身高度 Z          : 均值 {z_vals.mean():.4f} m，范围 [{z_vals.min():.4f}, {z_vals.max():.4f}] m")
    print(f"姿态角最大幅值      : |Roll|_max = {rolls.max():.2f} deg，|Pitch|_max = {pitches.max():.2f} deg")
    print(f"跌倒判定            : {'触发跌倒' if fell_any else '全程稳定（0 次跌倒）'}")
    print("==============================================")


def run_headless(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: QuadrupedPPOController,
    total_steps: int,
    ctrl_dt: float,
    save_frames_dir: Path | None,
    camera_arg: str,
    trunk_id: int,
) -> tuple[list[TelemetryRow], float]:
    rows: list[TelemetryRow] = []
    renderer: mujoco.Renderer | None = None
    capture_plan: dict[int, tuple[str, str | mujoco.MjvCamera]] = {}

    if save_frames_dir is not None:
        capture_plan = resolve_capture_plan(model, total_steps, camera_arg, trunk_id)
        save_frames_dir.mkdir(parents=True, exist_ok=True)
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), FRAME_WIDTH)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), FRAME_HEIGHT)
        renderer = mujoco.Renderer(model, height=FRAME_HEIGHT, width=FRAME_WIDTH)

    t_wall0 = time.perf_counter()
    try:
        for step_idx in range(total_steps):
            fallen = controller.step(model, data)
            sim_time = (step_idx + 1) * ctrl_dt
            row = controller.collect_telemetry(sim_time, data, fallen)
            rows.append(row)

            if renderer is not None and step_idx in capture_plan:
                fname, cam = capture_plan[step_idx]
                renderer.update_scene(data, camera=cam)
                frame = renderer.render()
                out_path = save_frames_dir / fname
                Image.fromarray(frame).save(out_path)
                print(
                    f"[frame] 已保存 {out_path.name} "
                    f"(t={sim_time:.2f}s, x={row.pos_x:.3f}m, z={row.pos_z:.4f}m)"
                )

            if fallen:
                print(f"[warn] 检测到机身跌倒（t={sim_time:.2f}s，z={row.pos_z:.4f}m，pitch={row.pitch_deg:.1f}deg），提前终止。")
                break
    finally:
        if renderer is not None:
            renderer.close()

    wall_s = time.perf_counter() - t_wall0
    return rows, wall_s


def run_interactive(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: QuadrupedPPOController,
    total_steps: int,
    ctrl_dt: float,
    trunk_id: int,
) -> tuple[list[TelemetryRow], float]:
    rows: list[TelemetryRow] = []
    t_wall0 = time.perf_counter()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = trunk_id
            viewer.cam.distance = 0.45
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -22.0
        viewer.sync()

        for step_idx in range(total_steps):
            if not viewer.is_running():
                break

            step_wall0 = time.perf_counter()
            fallen = controller.step(model, data)
            sim_time = (step_idx + 1) * ctrl_dt
            rows.append(controller.collect_telemetry(sim_time, data, fallen))
            viewer.sync()

            if fallen:
                print(f"[warn] 检测到机身跌倒（t={sim_time:.2f}s），提前终止。")
                break

            sleep_s = ctrl_dt - (time.perf_counter() - step_wall0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    wall_s = time.perf_counter() - t_wall0
    return rows, wall_s


def main() -> None:
    args = parse_args()

    if not math.isfinite(args.duration) or args.duration <= 0.0:
        raise ValueError("--duration 必须为大于 0 的有限数值")
    if args.friction is not None and (not math.isfinite(args.friction) or args.friction <= 0.0):
        raise ValueError("--friction 必须为大于 0 的有限数值")
    if not args.xml.is_file():
        raise FileNotFoundError(f"未找到 MuJoCo XML 模型文件：{args.xml}")
    if args.save_frames is not None and not args.headless:
        print("[info] 检测到 --save-frames，自动启用无头离屏渲染。")
        args.headless = True

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    if args.friction is not None:
        apply_floor_friction(model, args.friction)

    data = mujoco.MjData(model)
    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    if trunk_id < 0:
        raise ValueError("XML 中未找到名为 'trunk' 的机身刚体")

    controller = QuadrupedPPOController(weight_path=args.model, substeps=SUBSTEPS)
    controller.reset(model, data)

    ctrl_dt = model.opt.timestep * SUBSTEPS
    total_steps = max(1, int(round(args.duration / ctrl_dt)))

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    active_friction = float(model.geom_friction[floor_id, 0]) if floor_id >= 0 else float("nan")
    print(
        f"[init] 模型={args.xml.name} | 权重={args.model.name} | "
        f"步长={model.opt.timestep*1000:.1f}ms (500Hz) | 控制={ctrl_dt*1000:.1f}ms (100Hz) | "
        f"地面摩擦={active_friction:.2f} | 时长={args.duration:.1f}s"
    )

    if args.headless:
        rows, wall_s = run_headless(
            model=model,
            data=data,
            controller=controller,
            total_steps=total_steps,
            ctrl_dt=ctrl_dt,
            save_frames_dir=args.save_frames,
            camera_arg=args.camera,
            trunk_id=trunk_id,
        )
    else:
        rows, wall_s = run_interactive(
            model=model,
            data=data,
            controller=controller,
            total_steps=total_steps,
            ctrl_dt=ctrl_dt,
            trunk_id=trunk_id,
        )

    print_summary(rows, controller.x0, controller.y0, wall_s)
    if not args.no_log:
        save_csv(rows, args.log_path)


if __name__ == "__main__":
    main()
