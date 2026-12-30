"""Main_可靠刹车.py —— 原 Main.py 的最小改动版（只改摆牌和刹车判据）

改动 1：CARLA 0.9.15 蓝图库里没有 static.prop.stop / static.prop.speedlimit.*，
        原 spawn_dynamic_elements() 实际摆出 0 个牌子。改为用包里现成的路边道具
        (static.prop.streetsign / streetsign01 / streetsign04 / busstop)，
        按道路右侧 4 m 摆放 8 个，作为标志牌替身。

改动 2：刹车判据由固定 15 m 阈值升级为按车速计算的动态距离阈值，
        并根据剩余距离和速度渐进调整刹车力度；YOLO 停车标志结果仍作为辅助判据。
        YOLO 仍每帧运行并打印结果，但在 CARLA 合成画面上的识别结果不稳定。

改动 3：控制指令每帧只下发一次（原始写法在同一帧里先 throttle 后 brake，油门会把刹车覆盖掉）。

其余逻辑（车道保持、随机交通、Pygame 显示、2 分钟结束、actor 清理）与原版一致。
"""

import argparse
import math
import os
import random
import time
from pathlib import Path

import carla
import numpy as np
import pygame
import torch
from ultralytics import YOLO

SIGN_CANDIDATES = [
    "static.prop.streetsign",
    "static.prop.streetsign01",
    "static.prop.streetsign04",
    "static.prop.busstop",
]
MIN_STOP_DISTANCE_M = 5.0
MAX_STOP_DISTANCE_M = 22.0
SAFE_DISTANCE_M = 2.5
COMFORT_DECEL_MPS2 = 3.0
MAX_BRAKE_DECEL_MPS2 = 8.0
MIN_BRAKE_INPUT = 0.2
BASE_DIR = Path(__file__).resolve().parent


def resolve_model_path():
    """优先使用环境变量、模块自带权重；找不到时交给 Ultralytics 自动下载。"""
    candidates = []
    env_model = os.getenv("YOLO_MODEL_PATH")
    if env_model:
        candidates.append(Path(env_model))

    candidates.extend([
        BASE_DIR / "models" / "yolov8n.pt",
        BASE_DIR.parent.parent
        / "archive"
        / "original_traffic_sign_project"
        / "Code"
        / "yolov8n.pt",
    ])
    for path in candidates:
        if path and path.exists():
            return str(path)
    return "yolov8n.pt"


def init_pygame(width, height):
    pygame.init()
    display = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Driver's View")
    return display


def process_image(image):
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))[:, :, :3]
    return array


MODEL_PATH = resolve_model_path()
print("Loading YOLO model:", MODEL_PATH)
model = YOLO(MODEL_PATH)


def detect_traffic_signs(image_np):
    results = model.predict(source=image_np, imgsz=640, conf=0.5,
                            device='cuda' if torch.cuda.is_available() else 'cpu',
                            verbose=False)
    detections = results[0].boxes.data.cpu().numpy()
    names = results[0].names
    signs_detected = []
    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        label = names[int(cls)]
        signs_detected.append((label, conf, (int(x1), int(y1), int(x2), int(y2))))
    return signs_detected


def get_steering_angle(vehicle_transform, waypoint_transform):
    v_loc = vehicle_transform.location
    v_forward = vehicle_transform.get_forward_vector()
    wp_loc = waypoint_transform.location
    direction = wp_loc - v_loc
    direction = carla.Vector3D(direction.x, direction.y, 0.0)
    v_forward = carla.Vector3D(v_forward.x, v_forward.y, 0.0)
    norm_dir = math.sqrt(direction.x ** 2 + direction.y ** 2)
    norm_fwd = math.sqrt(v_forward.x ** 2 + v_forward.y ** 2)
    dot = v_forward.x * direction.x + v_forward.y * direction.y
    angle = math.acos(max(-1.0, min(1.0, dot / (norm_dir * norm_fwd + 1e-5))))
    cross = v_forward.x * direction.y - v_forward.y * direction.x
    if cross < 0:
        angle *= -1
    return angle


def nearest_sign_ahead(vehicle, signs):
    transform = vehicle.get_transform()
    fwd = transform.get_forward_vector()
    best = float("inf")
    for s in signs:
        try:
            d = s.get_transform().location - transform.location
        except RuntimeError:
            continue
        d.z = 0.0
        if d.x * fwd.x + d.y * fwd.y <= 0.0:
            continue
        best = min(best, math.sqrt(d.x ** 2 + d.y ** 2))
    return best


def get_vehicle_speed(vehicle):
    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)


def adaptive_stop_distance(speed):
    """车速越高，提前制动距离越长；低速时避免过早刹停。"""
    braking_distance = speed ** 2 / (2.0 * COMFORT_DECEL_MPS2)
    return max(MIN_STOP_DISTANCE_M,
               min(MAX_STOP_DISTANCE_M, SAFE_DISTANCE_M + braking_distance))


def brake_input_for_distance(speed, distance):
    """根据剩余距离和当前速度估算渐进刹车力度。"""
    gap = max(distance - SAFE_DISTANCE_M, 0.5)
    required_decel = speed ** 2 / (2.0 * gap)
    return max(MIN_BRAKE_INPUT,
               min(1.0, required_decel / MAX_BRAKE_DECEL_MPS2))


def emergency_brake_input(speed):
    return max(0.45, min(1.0, speed / 8.0))


def evaluate_braking(vehicle, detected_signs, signs):
    """返回 (是否刹车, 原因, 刹车力度, 前方距离)。只做判断，不下发控制。"""
    speed = get_vehicle_speed(vehicle)

    traffic_light = vehicle.get_traffic_light()
    if traffic_light is not None and traffic_light.state == carla.TrafficLightState.Red:
        return (True, "traffic light RED",
                emergency_brake_input(speed), None)

    distance = nearest_sign_ahead(vehicle, signs)
    if math.isinf(distance):
        distance = None
    else:
        threshold = adaptive_stop_distance(speed)
        if distance < threshold:
            brake_value = brake_input_for_distance(speed, distance)
            reason = "sign {:.1f} m ahead, threshold {:.1f} m".format(
                distance, threshold)
            return True, reason, brake_value, distance

    for sign, conf, _ in detected_signs:
        if "stop" in sign.lower() and conf > 0.5:
            return (True, "yolo stop sign {:.2f}".format(conf),
                    emergency_brake_input(speed), distance)

    return False, "cruising", 0.0, distance


def spawn_roadside_signs(world, blueprint_library):
    ids = [bid for bid in SIGN_CANDIDATES if blueprint_library.find(bid) is not None]
    if not ids:
        print("[WARN] no sign-like blueprint in this CARLA build")
        return []
    world_map = world.get_map()
    points = world_map.get_spawn_points()
    random.shuffle(points)
    signs = []
    for pt in points:
        if len(signs) >= 8:
            break
        waypoint = world_map.get_waypoint(pt.location)
        right = waypoint.transform.get_right_vector()
        loc = pt.location + right * 4.0
        loc.z = 0.3
        bp = blueprint_library.find(ids[len(signs) % len(ids)])
        actor = world.try_spawn_actor(bp, carla.Transform(loc, pt.rotation))
        if actor:
            signs.append(actor)
    print("Spawned {} roadside signs: {}".format(len(signs), ids))
    return signs


def connect_carla(host, port, timeout=10.0, wait_seconds=120.0):
    """等待 CARLA 服务端完成首次地图加载，避免启动慢时直接超时。"""
    deadline = time.time() + wait_seconds
    last_error = None
    while True:
        try:
            client = carla.Client(host, port)
            client.set_timeout(timeout)
            world = client.get_world()
            print("Connected to CARLA:", world.get_map().name)
            return client, world
        except RuntimeError as exc:
            last_error = exc
            if time.time() >= deadline:
                raise RuntimeError(
                    "无法连接 CARLA，请确认 CarlaUE4.exe 已启动且监听 2000 端口。"
                ) from exc
            print("Waiting for CARLA server... ({})".format(exc))
            time.sleep(2.0)


def main(host="localhost", port=2000, duration=120.0):
    actor_list = []
    try:
        client, world = connect_carla(host, port)
        map_layer = world.get_map()
        blueprint_library = world.get_blueprint_library()

        signs = spawn_roadside_signs(world, blueprint_library)
        actor_list.extend(signs)

        vehicle_bp = blueprint_library.filter("vehicle.tesla.model3")[0]
        sign_locs = [s.get_transform().location for s in signs]
        spawn_points = map_layer.get_spawn_points()
        random.shuffle(spawn_points)
        spawn_point = None
        for pt in spawn_points:
            if all(pt.location.distance(l) > 6.0 for l in sign_locs):
                spawn_point = pt
                break
        if spawn_point is None:
            spawn_point = random.choice(spawn_points)
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        actor_list.append(vehicle)
        print("Vehicle spawned at: {}".format(spawn_point.location))

        for _ in range(10):
            traffic_bp = random.choice(blueprint_library.filter('vehicle.*'))
            traffic_spawn = random.choice(map_layer.get_spawn_points())
            traffic_vehicle = world.try_spawn_actor(traffic_bp, traffic_spawn)
            if traffic_vehicle:
                traffic_vehicle.set_autopilot(True)
                actor_list.append(traffic_vehicle)

        camera_bp = blueprint_library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", "800")
        camera_bp.set_attribute("image_size_y", "600")
        camera_bp.set_attribute("fov", "90")
        camera = world.spawn_actor(camera_bp, carla.Transform(carla.Location(x=1.5, z=1.7)), attach_to=vehicle)
        actor_list.append(camera)

        display = init_pygame(800, 600)

        image_surface = [None]

        def image_callback(image):
            image_surface[0] = process_image(image)

        camera.listen(image_callback)

        spectator = world.get_spectator()

        def update_spectator():
            transform = vehicle.get_transform()
            spectator.set_transform(carla.Transform(
                transform.location + carla.Location(z=50),
                carla.Rotation(pitch=-90)
            ))

        clock = pygame.time.Clock()
        start_time = time.time()
        last_reason = ""

        while True:
            update_spectator()

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return

            transform = vehicle.get_transform()
            waypoint = map_layer.get_waypoint(transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            next_waypoints = waypoint.next(2.0)
            if not next_waypoints:
                continue
            angle = get_steering_angle(transform, next_waypoints[0].transform)
            steer = max(-1.0, min(1.0, angle * 2.0))

            detected_signs = []
            if image_surface[0] is not None:
                detected_signs = detect_traffic_signs(image_surface[0])

            brake, reason, brake_value, _ = evaluate_braking(
                vehicle, detected_signs, signs)

            # 每帧只下发一次控制，避免油门把刹车覆盖掉
            control = carla.VehicleControl()
            control.steer = steer
            if brake:
                control.throttle = 0.0
                control.brake = brake_value
            else:
                control.throttle = 0.5
                control.brake = 0.0
            vehicle.apply_control(control)

            if reason != last_reason:
                speed = get_vehicle_speed(vehicle) * 3.6
                print("[{}] {} (speed {:.1f} km/h, brake {:.0%})".format(
                    "BRAKE" if brake else "DRIVE", reason, speed, brake_value))
                last_reason = reason

            if image_surface[0] is not None:
                surface = pygame.image.frombuffer(image_surface[0].tobytes(), (800, 600), "RGB")
                display.blit(surface, (0, 0))
                pygame.display.flip()

            clock.tick(30)

            if time.time() - start_time > duration:
                print("Simulation duration elapsed, stopping.")
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
                break

    finally:
        print("Cleaning up actors...")
        for actor in actor_list:
            try:
                actor.destroy()
            except Exception:
                pass
        pygame.quit()
        print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CARLA sign-distance braking demo")
    parser.add_argument("--host", default=os.getenv("CARLA_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CARLA_PORT", "2000")))
    parser.add_argument(
        "--duration",
        type=float,
        default=float(os.getenv("SIM_DURATION", "120")),
        help="simulation duration in seconds",
    )
    args = parser.parse_args()
    main(host=args.host, port=args.port, duration=args.duration)
