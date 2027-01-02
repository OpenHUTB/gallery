"""color_following —— 基于 HSV 颜色分割的 AirSim 无人机目标识别与跟随。

先启动 AirSim 1.8.1 场景（Blocks / AirSimNH 均可）并点击 Play，再在 src/color_following 目录运行：
    python main.py --debug                       # 弹出检测窗口，方便录素材
    python main.py --log logs/flight_log.csv     # 跑一轮并记录逐帧日志

场景里没有红色目标时（如 AirSimNH），程序会自动在机头前方生成一个红色球体并贴上红色纹理
（assets/red_target.png）作为待跟目标，可用 --no-spawn-target 关闭。

参考项目：https://github.com/jimzers/drone-sim-rl
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import airsim
import cv2
import numpy as np

# HSV 阈值（OpenCV: H 0~180, S/V 0~255）
# 红色跨 0/180 两端，所以给两段；若场景里的目标不是红色，改这里即可（先用 --debug 看 mask）
HSV_RANGES = [
    ((0, 80, 60), (12, 255, 255)),
    ((168, 80, 60), (180, 255, 255)),
]

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
TARGET_TEXTURE = ASSETS_DIR / "red_target.png"

FIELDS = ["t_s", "found", "cx", "cy", "h_ratio", "vx_mps", "vz_mps", "yaw_rate_dps", "z_m", "yaw_deg"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="基于 HSV 颜色分割的无人机目标识别与跟随")
    p.add_argument("--camera", default="0", help="AirSim 相机名称，前视中心相机为 '0'")
    p.add_argument("--alt", type=float, default=2.5, help="巡航高度（m，相对起飞点）")
    p.add_argument("--vmax", type=float, default=1.5, help="最大水平跟踪速度（m/s）")
    p.add_argument("--wmax", type=float, default=35.0, help="最大偏航角速度（deg/s）")
    p.add_argument("--zmax", type=float, default=0.8, help="最大垂直跟踪速度（m/s）")
    p.add_argument("--desired-h", type=float, default=0.25, help="期望目标框高度占画面高度比例")
    p.add_argument("--kp-yaw", type=float, default=1.0, help="横向偏差 -> 偏航角速度 比例增益")
    p.add_argument("--kp-fwd", type=float, default=1.5, help="框高偏差 -> 前后速度 比例增益")
    p.add_argument("--kp-z", type=float, default=1.0, help="纵向偏差 -> 垂直速度 比例增益")
    p.add_argument("--kd-yaw", type=float, default=4.0,
                   help="横向偏差变化率 dcx/dt -> 偏航角速度 微分增益（s），0 表示退回纯比例控制")
    p.add_argument("--dcx-alpha", type=float, default=0.3,
                   help="偏差变化率的一阶低通系数（越小越平滑），防止检测框抖动被微分放大")
    p.add_argument("--min-area", type=int, default=0,
                   help="目标最小连通域面积（像素），0 表示按画面分辨率自动取 0.15%%（640x480 约 460，256x144 约 55）")
    p.add_argument("--dt", type=float, default=0.2, help="单个速度指令持续时长（s），即控制周期")
    p.add_argument("--lost-timeout", type=float, default=3.0, help="丢失后原地转向搜索的时长（s），超时悬停退出")
    p.add_argument("--hold-frames", type=int, default=6,
                   help="目标短暂丢失时先原地悬停等待的帧数（遮挡/检测闪烁时不立即扫视），0 表示丢失即搜索")
    p.add_argument("--max-time", type=float, default=0.0, help="最长运行时间（s），0 表示不限制")
    p.add_argument("--log", default="", help="逐帧日志 CSV 路径，留空不记录")
    p.add_argument("--debug", action="store_true", help="弹出检测窗口（ESC 退出）")
    p.add_argument("--no-fly", action="store_true", help="只连接并打印相机信息，不起飞")

    g = p.add_argument_group("红色目标球（用于场景里没有红色物体的环境，如 AirSimNH）")
    g.add_argument("--spawn-target", dest="spawn_target", action="store_true", default=True,
                   help="场景中没有目标球时自动生成一个红色球体（默认开启）")
    g.add_argument("--no-spawn-target", dest="spawn_target", action="store_false",
                   help="不生成目标球，直接检测场景中已有的红色物体")
    g.add_argument("--target-name", default="RedTarget", help="目标球在场景中的名字")
    g.add_argument("--target-dist", type=float, default=8.0, help="目标球生成在机头前方多远（m）")
    g.add_argument("--target-height", type=float, default=2.0, help="目标球球心高于起飞点多少（m）")
    g.add_argument("--target-sway", type=float, default=1.0,
                   help="目标球左右往返运动的幅度（m），0 表示静止不动")
    g.add_argument("--target-period", type=float, default=12.0, help="目标球往返一个周期的时间（s）")
    g.add_argument("--keep-target", action="store_true", help="退出时不销毁本程序生成的目标球")
    return p.parse_args()


def grab_bgr(client: airsim.MultirotorClient, camera: str):
    """抓一帧前视 RGB 图（PNG 压缩传输），返回 BGR 数组；失败返回 None。"""
    req = airsim.ImageRequest(camera, airsim.ImageType.Scene, False, True)
    resp = client.simGetImages([req])
    if not resp or not resp[0].image_data_uint8:
        return None
    buf = np.frombuffer(resp[0].image_data_uint8, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def detect_target(frame: np.ndarray, min_area: int):
    """HSV 阈值分割 + 形态学开运算 + 最大连通域，返回 ((x, y, w, h) 或 None, mask)。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in HSV_RANGES:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None, mask
    x, y, w, h = cv2.boundingRect(c)
    return (x, y, w, h), mask


def climb_to(client: airsim.MultirotorClient, z_target: float, timeout: float = 8.0) -> None:
    """用速度接口把高度伺服到 z_target（NED 坐标，向上为负）。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        z = client.getMultirotorState().kinematics_estimated.position.z_val
        if abs(z - z_target) < 0.2:
            return
        client.moveByVelocityZAsync(
            0.0, 0.0, z_target, 0.3,
            airsim.DrivetrainType.MaxDegreeOfFreedom, airsim.YawMode(True, 0.0),
        ).join()


def ensure_red_target(client: airsim.MultirotorClient, args: argparse.Namespace, home: airsim.Vector3r):
    """确保场景里有一个红色球体可被 HSV 检测到。

    若场景中已有名为 args.target_name 的物体则直接复用，否则用 simSpawnObject 生成一个
    Sphere 并用 simSetObjectMaterialFromTexture 贴上纯红纹理（AirSim 原生图元默认是蓝灰色）。
    返回 (目标名 或 None, 是否由本次运行生成, 目标球基准位置 或 None)。
    """
    if not args.spawn_target:
        if args.target_name in client.simListSceneObjects():
            base = client.simGetObjectPose(args.target_name).position
            return args.target_name, False, base
        return None, False, None

    name = args.target_name
    created = False
    if name not in client.simListSceneObjects():
        base = airsim.Vector3r(home.x_val + args.target_dist, home.y_val, home.z_val - args.target_height)
        pose = airsim.Pose(base, airsim.to_quaternion(0.0, 0.0, 0.0))
        client.simSpawnObject(name, "Sphere", pose, airsim.Vector3r(1.5, 1.5, 1.5), False, False)
        created = True
        print(f"已生成红色目标球 {name}，位于机头前方 {args.target_dist:.1f} m、高 {args.target_height:.1f} m")
    base = client.simGetObjectPose(name).position

    ok = client.simSetObjectMaterialFromTexture(name, str(TARGET_TEXTURE))
    if not ok:
        print(f"[WARN] 贴红色纹理失败（纹理路径：{TARGET_TEXTURE}），目标球可能不是红色，"
              "请确认该路径只含英文且文件存在")
    return name, created, base


def main() -> None:
    args = parse_args()
    client = airsim.MultirotorClient()
    client.confirmConnection()

    if args.no_fly:
        print("相机信息:", client.simGetCameraInfo(args.camera))
        return

    target_name = None
    target_base = None
    created_target = False

    try:
        client.enableApiControl(True)
        client.armDisarm(True)
        home = client.getMultirotorState().kinematics_estimated.position
        target_name, created_target, target_base = ensure_red_target(client, args, home)

        client.takeoffAsync().join()
        climb_to(client, -args.alt)

        rows: list[dict] = []
        t0 = time.time()
        frames = found_frames = 0
        lost_since = None
        lost_frames = 0
        cx_prev = t_prev = None      # 上一帧的 cx 与时刻，用来算偏差变化率
        prev_dcx = 0.0
        print(f"开始跟踪：alt={args.alt} m, vmax={args.vmax} m/s, wmax={args.wmax} deg/s")

        while args.max_time <= 0 or time.time() - t0 < args.max_time:
            loop_start = time.time()

            if target_name is not None and target_base is not None and args.target_sway > 0:
                y = target_base.y_val + args.target_sway * math.sin(
                    2 * math.pi * (time.time() - t0) / max(args.target_period, 1e-3))
                client.simSetObjectPose(
                    target_name,
                    airsim.Pose(airsim.Vector3r(target_base.x_val, y, target_base.z_val),
                                airsim.to_quaternion(0.0, 0.0, 0.0)),
                    True,
                )

            frame = grab_bgr(client, args.camera)
            if frame is None:
                time.sleep(0.05)
                continue

            frames += 1
            H, W = frame.shape[:2]
            min_area = args.min_area if args.min_area > 0 else max(40, int(0.0015 * W * H))
            box, _ = detect_target(frame, min_area)

            state = client.getMultirotorState()
            z = state.kinematics_estimated.position.z_val
            yaw_deg = float(np.degrees(airsim.to_eularian_angles(state.kinematics_estimated.orientation)[2]))

            found = box is not None
            cx = cy = h_n = 0.0
            vx = vz = yaw_rate = 0.0
            status = "TRACK"

            if found:
                found_frames += 1
                lost_since = None
                lost_frames = 0
                x, y, w, h = box
                cx = (x + w / 2 - W / 2) / (W / 2)        # 目标偏右为正，[-1, 1]
                cy = (H / 2 - (y + h / 2)) / (H / 2)      # 目标偏上为正，[-1, 1]
                h_n = h / H
                # 偏航用 PD：比例项看偏差有多大，微分项看目标横向跑得多快，提前转过去以减小跟随滞后
                now = time.time()
                dcx = 0.0
                if cx_prev is not None and t_prev is not None:
                    dcx = (cx - cx_prev) / max(now - t_prev, 1e-3)
                dcx_f = args.dcx_alpha * dcx + (1.0 - args.dcx_alpha) * prev_dcx
                prev_dcx = dcx_f
                cx_prev, t_prev = cx, now
                yaw_rate = float(np.clip(
                    args.wmax * (args.kp_yaw * cx + args.kd_yaw * dcx_f), -args.wmax, args.wmax))
                vx = float(np.clip(
                    args.kp_fwd * args.vmax * (args.desired_h - h_n) / args.desired_h,
                    -0.5 * args.vmax, args.vmax))
                vz = float(np.clip(args.kp_z * args.zmax * cy, -args.zmax, args.zmax))
            else:
                cx_prev = t_prev = None      # 丢失时清空微分状态，重新捕获后不继承旧的变化率
                prev_dcx = 0.0
                lost_frames += 1
                if lost_since is None:
                    lost_since = time.time()
                if time.time() - lost_since > args.lost_timeout:
                    status = "HOVER"
                    print(f"[LOST] 目标丢失超过 {args.lost_timeout:.1f} s，悬停退出")
                    break
                if lost_frames <= args.hold_frames:
                    # 短暂丢帧（被遮挡/检测闪烁）：原地悬停保持朝向，等目标重新出现再续上 PD
                    status = "HOLD"
                else:
                    status = "SEARCH"
                    yaw_rate = 25.0 if int((time.time() - lost_since) / 2.0) % 2 == 0 else -25.0

            z_cmd = z - vz * args.dt                 # NED：向上机动 -> z 减小
            client.moveByVelocityZAsync(
                vx, 0.0, z_cmd, args.dt,
                airsim.DrivetrainType.MaxDegreeOfFreedom, airsim.YawMode(True, yaw_rate),
            )

            rows.append({
                "t_s": round(time.time() - t0, 3), "found": int(found),
                "cx": round(cx, 4), "cy": round(cy, 4), "h_ratio": round(h_n, 4),
                "vx_mps": round(vx, 3), "vz_mps": round(vz, 3),
                "yaw_rate_dps": round(yaw_rate, 2), "z_m": round(z, 3), "yaw_deg": round(yaw_deg, 2),
            })

            if args.debug:
                vis = frame.copy()
                if found:
                    x, y, w, h = box
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.circle(vis, (x + w // 2, y + h // 2), 4, (0, 255, 255), -1)
                cv2.putText(vis, f"{status} cx={cx:+.2f} cy={cy:+.2f} h={h_n:.2f}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if found else (0, 0, 255), 2)
                cv2.imshow("color_following", vis)
                if (cv2.waitKey(1) & 0xFF) == 27:    # ESC 退出
                    break

            time.sleep(max(0.0, args.dt - (time.time() - loop_start)))
    except KeyboardInterrupt:
        print("用户中断")
    finally:
        try:
            client.hoverAsync().join()
            client.armDisarm(False)
            client.enableApiControl(False)
        except Exception:
            pass
        if created_target and target_name and not args.keep_target:
            try:
                client.simDestroyObject(target_name)
            except Exception:
                pass
        if args.debug:
            cv2.destroyAllWindows()

    if args.log:
        path = Path(args.log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"日志已写入 {path}（{len(rows)} 帧）")

    print(f"结束：帧数 {frames}，检出 {found_frames} 帧"
          f"（检出率 {100.0 * found_frames / max(frames, 1):.1f}%）")


if __name__ == "__main__":
    main()
