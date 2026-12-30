import argparse
import json
import math
import time
from datetime import datetime
from contextlib import ExitStack
from pathlib import Path

import airsim
import cv2
import numpy as np


def positive(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} 必须为有限正数")
    return float(value)


def load_plan(path, speed_override=None):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("航线文件应为 JSON 对象")
    speed = positive(data.get("speed_mps") if speed_override is None else speed_override,
                     "speed_mps")
    points = data.get("waypoints")
    if not isinstance(points, list) or not points:
        raise ValueError("waypoints 至少需要一个航点")

    route = []
    for i, point in enumerate(points, 1):
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError(f"航点 {i} 应为 [北向距离, 东向距离, 高度]")
        north, east, height = point
        if not all(type(v) in (int, float) and math.isfinite(v) for v in point):
            raise ValueError(f"航点 {i} 坐标必须为有限数值")
        route.append((north, east, -positive(height, f"航点 {i} 高度")))
    return speed, route


def land(client):
    if client.getMultirotorState().landed_state != airsim.LandedState.Landed:
        stopped = client.landAsync().get()
        state = client.getMultirotorState()
        kin = state.kinematics_estimated
        at_ground = (stopped and abs(kin.position.z_val) < 0.25
                     and abs(kin.linear_velocity.z_val) < 0.1)
        if state.landed_state != airsim.LandedState.Landed and not at_ground:
            raise RuntimeError("未确认降落，未上锁，请检查仿真场景")
    client.armDisarm(False)


def position(client):
    pos = client.getMultirotorState().kinematics_estimated.position
    return pos.x_val, pos.y_val, pos.z_val


def settle(client, point, speed):
    for _ in range(20):
        current = position(client)
        error = math.dist(current, point)
        if not 0.12 < error <= 1.5:
            break
        gain = min(1.2, 0.6 / error, speed / error)
        velocity = [(target - actual) * gain for target, actual in zip(point, current)]
        client.moveByVelocityAsync(*velocity, 0.2).get()
    client.moveByVelocityAsync(0, 0, 0, 0.4).get()
    return math.dist(position(client), point)


def capture(client, point, index, folder):
    stable = 0
    for _ in range(25):
        client.moveByVelocityAsync(0, 0, 0, 0.2).get()
        kin = client.getMultirotorState().kinematics_estimated
        p = kin.position
        error = math.dist((p.x_val, p.y_val, p.z_val), point)
        if not error <= 0.5:
            raise RuntimeError(f"航点 {index} 悬停偏差 {error:.2f} m，取消拍照")
        stable = stable + 1 if kin.linear_velocity.get_length() <= 0.15 else 0
        if stable >= 3:
            break
    else:
        raise RuntimeError(f"航点 {index} 悬停超时")

    for _ in range(3):
        data = client.simGetImage("0", airsim.ImageType.Scene)
        if data and cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is not None:
            if not math.dist(position(client), point) <= 0.5:
                raise RuntimeError(f"航点 {index} 拍照时偏离目标")
            path = folder / f"waypoint_{index:03d}.png"
            with path.open("xb") as file:
                file.write(data)
            print(f"已保存 {path}")
            return
        time.sleep(0.2)
    raise RuntimeError(f"航点 {index} 未获取到有效图像")


def fly(client, speed, route, record=False, output=None):
    if not client.ping():
        raise RuntimeError("AirSim 未响应")
    if client.getMultirotorState().landed_state != airsim.LandedState.Landed:
        raise RuntimeError("无人机已经在空中，请先降落")
    if record and client.isRecording():
        raise RuntimeError("场景已在录制，请先结束原有录制")

    if output is not None:
        folder = Path(output) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)

    with ExitStack() as cleanup:
        client.enableApiControl(True)
        cleanup.callback(client.enableApiControl, False)
        if not client.armDisarm(True):
            raise RuntimeError("无人机解锁失败")
        cleanup.callback(land, client)
        client.takeoffAsync(timeout_sec=4).get()
        state = client.getMultirotorState()
        if (state.landed_state != airsim.LandedState.Flying
                or not state.kinematics_estimated.position.z_val <= -0.5):
            raise RuntimeError("未确认起飞")
        if record:
            client.startRecording()
            cleanup.callback(client.stopRecording)
        for i, point in enumerate(route, 1):
            timeout = 3 + 1.5 * math.dist(position(client), point) / speed
            client.moveToPositionAsync(*point, speed, timeout_sec=timeout).get()
            error = settle(client, point, speed)
            if not error <= 0.5:
                raise RuntimeError(f"航点 {i} 未到达，偏差 {error:.2f} m")
            if output is not None:
                capture(client, point, i, folder)
            print(f"到达航点 {i}/{len(route)}，偏差 {error:.2f} m")


def main():
    parser = argparse.ArgumentParser(description="AirSim 无人机航点飞行")
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("route.json"),
                        help="JSON 航线文件")
    parser.add_argument("--speed", type=float, help="本次飞行速度（米/秒）")
    parser.add_argument("--preview", action="store_true", help="只检查航线，不连接模拟器")
    parser.add_argument("--record", action="store_true", help="启用 AirSim 自带的连续录制")
    parser.add_argument("--output", type=Path, default=Path.home() / "AirSim" / "waypoint_capture",
                        help="航点照片保存目录")
    args = parser.parse_args()
    try:
        speed, route = load_plan(args.plan, args.speed)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))

    print(f"计划速度 {speed:g} m/s，共 {len(route)} 个航点")
    for i, (x, y, z) in enumerate(route, 1):
        print(f"{i}. 北 {x:g} m，东 {y:g} m，高 {-z:g} m")
    if not args.preview:
        fly(airsim.MultirotorClient(ip="127.0.0.1"), speed, route, args.record, args.output)


if __name__ == "__main__":
    main()
