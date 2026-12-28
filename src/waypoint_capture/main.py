"""Run a local AirSim multirotor survey from a JSON flight plan."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import airsim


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
        # AirSim uses NED coordinates, with positive Z pointing down.
        route.append((north, east, -positive(height, f"航点 {i} 高度")))
    return speed, route


def land(client):
    if client.getMultirotorState().landed_state != airsim.LandedState.Landed:
        stopped = client.landAsync().get()
        state = client.getMultirotorState()
        kin = state.kinematics_estimated
        # SimpleFlight may still report Flying after touchdown at the launch site.
        at_ground = (stopped and abs(kin.position.z_val) < 0.25
                     and abs(kin.linear_velocity.z_val) < 0.1)
        if state.landed_state != airsim.LandedState.Landed and not at_ground:
            raise RuntimeError("未确认降落，未上锁，请检查仿真场景")
    client.armDisarm(False)


def position(client):
    pos = client.getMultirotorState().kinematics_estimated.position
    return pos.x_val, pos.y_val, pos.z_val


def settle(client, point, speed):
    # A short velocity command can correct offsets below the path follower's lookahead.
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


def fly(client, speed, route, record=False):
    if not client.ping():
        raise RuntimeError("AirSim 未响应")
    if client.getMultirotorState().landed_state != airsim.LandedState.Landed:
        raise RuntimeError("无人机已经在空中，请先降落")
    if record and client.isRecording():
        raise RuntimeError("场景已在录制，请先结束原有录制")

    with ExitStack() as cleanup:
        client.enableApiControl(True)
        cleanup.callback(client.enableApiControl, False)
        if not client.armDisarm(True):
            raise RuntimeError("无人机解锁失败")
        cleanup.callback(land, client)
        # SimpleFlight may time out after lift-off. Check the measured state.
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
            print(f"到达航点 {i}/{len(route)}，偏差 {error:.2f} m")


def main():
    parser = argparse.ArgumentParser(description="AirSim 无人机航点飞行")
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("route.json"),
                        help="JSON 航线文件")
    parser.add_argument("--speed", type=float, help="本次飞行速度（米/秒）")
    parser.add_argument("--preview", action="store_true", help="只检查航线，不连接模拟器")
    parser.add_argument("--record", action="store_true", help="启用 AirSim 自带的连续录制")
    args = parser.parse_args()
    try:
        speed, route = load_plan(args.plan, args.speed)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))

    print(f"计划速度 {speed:g} m/s，共 {len(route)} 个航点")
    for i, (x, y, z) in enumerate(route, 1):
        print(f"{i}. 北 {x:g} m，东 {y:g} m，高 {-z:g} m")
    if not args.preview:
        fly(airsim.MultirotorClient(ip="127.0.0.1"), speed, route, args.record)


if __name__ == "__main__":
    main()
