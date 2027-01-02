# -*- coding: utf-8 -*-
"""用 OpenHUTB（CARLA 内核）采集「RGB + 可行驶区域语义标签」数据。

做的事：
  1. 连上正在运行的 OpenHUTB（默认 localhost:2000）
  2. 生成一辆自动驾驶车，挂两颗相机：sensor.camera.rgb + sensor.camera.semantic_segmentation
  3. 依次切天气（晴/日落湿路/大雨/雾/夜）→ 各采 N 帧（RGB 存 png，语义原始 tag 存灰度 png）
  4. 统计原始 tag 直方图 → 自动判断 CARLA tag 编号体系 → 写 data/class_map.json（4 类映射）

用法（先启动 OpenHUTB）：
    python main.py collect --out data --frames 100
    python main.py collect --probe                 # 只连一下、采 1 帧看正常不正常
    python main.py collect --map Town03 --weathers clear_noon,hard_rain_noon --frames 60

产物：
    data/
      class_map.json                 # tag→类别(0 road/1 sidewalk/2 obstacle/3 background)
      meta.json
      clear_noon/rgb/000000.png ...  # 512×512 RGB
      clear_noon/tag/000000.png ...  # 512×512 灰度：像素值=原始语义 tag id
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np
from PIL import Image

from labels import CLASS_NAMES, write_class_map

try:
    import carla
except ImportError:
    print("找不到 carla 模块：请先安装 OpenHUTB 的 PythonAPI（hutb/PythonAPI/carla/dist/hutb-*-win_amd64.whl）")
    raise

WEATHER_PRESETS = {
    # name: (base preset 名, 覆盖字段)
    "clear_noon":     ("ClearNoon", {}),
    "wet_sunset":     ("WetSunset", {}),
    "hard_rain_noon": ("HardRainNoon", {}),
    "fog":            ("ClearNoon", {"fog_density": 80.0, "fog_distance": 15.0, "fog_falloff": 0.6, "sun_altitude_angle": 40.0}),
    "clear_night":    ("ClearNight", {"sun_altitude_angle": -35.0}),
    "wet_night":      ("WetNight", {"sun_altitude_angle": -35.0}),
}


def make_weather(name):
    """构造 WeatherParameters：用某预设的全部小写字段克隆，再覆盖；预设不存在时退回 Default。"""
    if name not in WEATHER_PRESETS:
        raise ValueError(f"未知天气 {name}，可选：{list(WEATHER_PRESETS)}")
    base_name, over = WEATHER_PRESETS[name]
    W = carla.WeatherParameters
    base = getattr(W, base_name, None)
    if base is None:
        base = W.Default
        print(f"  [warn] 本版 carla 没有预设 {base_name}，用 Default 代替并叠加字段")
        if name in ("clear_night", "wet_night"):
            over = dict(over, cloudiness=10.0, precipitation=0.0, sun_azimuth_angle=-90.0)
        if name == "wet_sunset":
            over = dict(over, sun_altitude_angle=15.0, wetness=60.0, precipitation=20.0)
        if name == "hard_rain_noon":
            over = dict(over, precipitation=80.0, precipitation_deposits=60.0, wetness=80.0)
    fields = [a for a in dir(base) if a and a[0].islower() and not a.startswith("_")]
    kwargs = {f: getattr(base, f) for f in fields}
    for k, v in over.items():
        if k in kwargs:
            kwargs[k] = v
        else:
            print(f"  [warn] 本版 WeatherParameters 没有字段 {k}，跳过")
    return W(**kwargs)


def decode_tag(arr_bgra, stats=None):
    """从语义相机 BGRA 里取 tag 通道。

    CARLA 语义图的 tag 一般在 R 通道（BGRA 的下标 2）；个别版本/Wrapper 可能放别的通道，
    这里按「最大像素值 ≤ 40 且非全 0」挑一个合法通道，并打印一次诊断。
    """
    chosen = 2
    ok = []
    for ci in (2, 1, 0):
        ch = arr_bgra[:, :, ci]
        mx = int(ch.max())
        if mx <= 40:
            ok.append((ci, mx, len(np.unique(ch))))
    if stats is not None:
        stats["channels"] = [(i, int(arr_bgra[:, :, i].max()), int(arr_bgra[:, :, i].mean())) for i in range(3)]
        stats["chosen"] = ok[0][0] if ok else 2
    if ok:
        chosen = ok[0][0]
    return arr_bgra[:, :, chosen].astype(np.uint8).copy()


class SensorPair:
    """管理 RGB + 语义 两颗相机，按 frame 号配对缓存。"""

    def __init__(self, world, vehicle, size=512, fov=90.0):
        self.size = size
        self.lock = threading.Lock()
        self.rgb = {}
        self.tag = {}
        self.decoded = False
        self.channel_stats = {}
        self.tag_hist = {}

        bp_lib = world.get_blueprint_library()
        tr = carla.Transform(carla.Location(x=1.5, y=0.0, z=2.2), carla.Rotation(pitch=-10.0, yaw=0.0, roll=0.0))

        rgb_bp = bp_lib.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(size))
        rgb_bp.set_attribute("image_size_y", str(size))
        rgb_bp.set_attribute("fov", str(fov))
        self.rgb_cam = world.spawn_actor(rgb_bp, tr, attach_to=vehicle)

        sem_bp = bp_lib.find("sensor.camera.semantic_segmentation")
        sem_bp.set_attribute("image_size_x", str(size))
        sem_bp.set_attribute("image_size_y", str(size))
        sem_bp.set_attribute("fov", str(fov))
        self.sem_cam = world.spawn_actor(sem_bp, tr, attach_to=vehicle)

        self.rgb_cam.listen(self._on_rgb)
        self.sem_cam.listen(self._on_sem)

    def _on_rgb(self, image):
        h = int(getattr(image, "height", self.size))
        w = int(getattr(image, "width", self.size))
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(h, w, 4)
        rgb = arr[:, :, :3][:, :, ::-1].copy()      # BGRA → RGB
        with self.lock:
            self.rgb[image.frame] = rgb
            self._trim()

    def _on_sem(self, image):
        h = int(getattr(image, "height", self.size))
        w = int(getattr(image, "width", self.size))
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(h, w, 4)
        if not self.decoded:
            tag = decode_tag(arr, self.channel_stats)
            self.decoded = True
            print(f"  [tag] 语义相机通道诊断: {self.channel_stats}")
        else:
            tag = arr[:, :, self.channel_stats.get("chosen", 2)].astype(np.uint8).copy()
        with self.lock:
            self.tag[image.frame] = tag
            self._trim()

    def _trim(self, keep=80):
        if len(self.rgb) > keep:
            for k in sorted(self.rgb)[:-keep]:
                del self.rgb[k]
        if len(self.tag) > keep:
            for k in sorted(self.tag)[:-keep]:
                del self.tag[k]

    def clear(self):
        with self.lock:
            self.rgb.clear()
            self.tag.clear()

    def pop_pairs(self):
        """取出两边都到齐的 (frame, rgb, tag)，按 frame 升序。"""
        out = []
        with self.lock:
            common = sorted(set(self.rgb.keys()) & set(self.tag.keys()))
            for fr in common:
                r = self.rgb.pop(fr)
                t = self.tag.pop(fr)
                # 更新 tag 直方图
                vals, cnts = np.unique(t, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    self.tag_hist[int(v)] = self.tag_hist.get(int(v), 0) + int(c)
                out.append((fr, r, t))
        return out

    def destroy(self):
        for cam in (self.rgb_cam, self.sem_cam):
            try:
                cam.stop()
            except Exception:
                pass
            try:
                cam.destroy()
            except Exception:
                pass


def run_collect(args):
    print(f"[collect] 连接 OpenHUTB {args.host}:{args.port} ...")
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    if args.map:
        maps = list(client.get_available_maps())
        print(f"[collect] 可用地图 {len(maps)} 个，切换到 {args.map}（如果名字不对会报错并列出可选）")
        try:
            world = client.load_world(args.map)
        except Exception as e:
            print("load_world 失败：", e)
            print("可用地图：", [m.split('/')[-1] for m in maps][:40])
            raise
    else:
        world = client.get_world()
    print(f"[collect] 当前地图: {world.get_map().name}")

    bp_lib = world.get_blueprint_library()
    vbps = bp_lib.filter("vehicle.tesla.model3") or bp_lib.filter("vehicle.*")
    vehicle_bp = vbps[0]
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("地图没有 spawn point")
    import random
    rng = random.Random(args.seed)
    sp = rng.choice(spawn_points)
    vehicle = world.spawn_actor(vehicle_bp, sp)
    try:
        vehicle.set_autopilot(True)
    except Exception as e:
        print("  [warn] set_autopilot 失败（继续，车可能不动）:", e)

    pair = SensorPair(world, vehicle, size=args.size)
    print(f"[collect] 相机已挂好（{args.size}×{args.size}），等 1.5s 预热 ...")
    time.sleep(1.5)

    os.makedirs(args.out, exist_ok=True)
    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]
    meta = {"map": world.get_map().name, "size": args.size, "seed": args.seed, "weathers": {}}
    total_tags = {}
    t_all = time.time()

    for wi, wname in enumerate(weathers):
        wp = make_weather(wname)
        world.set_weather(wp)
        # 换天气后挪到新出生点，增加场景多样性
        if wi > 0 or args.teleport_each:
            sp = rng.choice(spawn_points)
            vehicle.set_transform(sp)
        time.sleep(1.5)
        pair.clear()
        wdir = os.path.join(args.out, wname)
        rgb_dir = os.path.join(wdir, "rgb")
        tag_dir = os.path.join(wdir, "tag")
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(tag_dir, exist_ok=True)
        print(f"[collect] 天气 {wname}: 采 {args.frames} 帧 ...", flush=True)

        saved = 0
        last_frame = -1
        t0 = time.time()
        timeout = args.timeout
        while saved < args.frames and time.time() - t0 < timeout:
            time.sleep(0.03)
            for fr, rgb, tag in pair.pop_pairs():
                if fr <= last_frame:
                    continue
                last_frame = fr
                name = f"{saved:06d}.png"
                Image.fromarray(rgb).save(os.path.join(rgb_dir, name))
                Image.fromarray(tag, mode="L").save(os.path.join(tag_dir, name))
                vals, cnts = np.unique(tag, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    total_tags[int(v)] = total_tags.get(int(v), 0) + int(c)
                saved += 1
                if saved >= args.frames:
                    break
        meta["weathers"][wname] = {"frames": saved, "seconds": round(time.time() - t0, 1),
                                   "tag_hist": {str(k): v for k, v in sorted(pair.tag_hist.items())}}
        print(f"[collect]   {wname}: 采到 {saved}/{args.frames} 帧，用时 {time.time()-t0:.1f}s")
        if saved < args.frames:
            print(f"  [warn] 超时（{timeout}s）只采到 {saved} 帧，检查模拟器是否卡住/帧率低")

    pair.destroy()
    try:
        vehicle.destroy()
    except Exception:
        pass

    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if total_tags:
        path, cm = write_class_map(args.out, total_tags)
        print(f"[collect] tag→4 类映射写入 {path}（scheme={cm['scheme']}）")
        tot = sum(total_tags.values())
        print("  tag 像素占比：" + ", ".join(f"{k}:{v/tot*100:.2f}%" for k, v in sorted(total_tags.items())))
        print("  类别:", {i: n for i, n in enumerate(CLASS_NAMES)})
    print(f"[collect] 完成，总耗时 {time.time()-t_all:.1f}s → {args.out}")


def run_probe(args):
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    maps = [m.split("/")[-1] for m in client.get_available_maps()]
    print("[probe] 已连接。当前地图:", world.get_map().name)
    print("[probe] 可用地图:", maps[:30])
    bp_lib = world.get_blueprint_library()
    vbps = bp_lib.filter("vehicle.tesla.model3") or bp_lib.filter("vehicle.*")
    sp = world.get_map().get_spawn_points()
    vehicle = world.spawn_actor(vbps[0], sp[0])
    pair = SensorPair(world, vehicle, size=args.size)
    time.sleep(2.0)
    got = pair.pop_pairs()
    n = 0
    os.makedirs(args.out, exist_ok=True)
    for fr, rgb, tag in got[:5]:
        Image.fromarray(rgb).save(os.path.join(args.out, f"probe_rgb_{n}.png"))
        Image.fromarray(tag, mode="L").save(os.path.join(args.out, f"probe_tag_{n}.png"))
        vals, cnts = np.unique(tag, return_counts=True)
        print(f"[probe] frame {fr}: rgb {rgb.shape} tag 值分布:",
              {int(v): round(int(c)/tag.size*100, 1) for v, c in zip(vals, cnts)})
        n += 1
    print(f"[probe] 共收到 {len(got)} 对配对帧；已存 {n} 对到 {args.out}")
    pair.destroy()
    vehicle.destroy()
    if n == 0:
        print("[probe] 没收到配对帧：确认模拟器窗口已开、0.9.11/2.10 世界在跑、相机传感器可被世界驱动（别开 -RenderOffScreen 太旧版本）")


def build_parser():
    ap = argparse.ArgumentParser(description="OpenHUTB 道路语义分割数据采集")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--map", default="", help="要加载的地图（默认用当前世界，如 Town03）")
    ap.add_argument("--out", default="data")
    ap.add_argument("--weathers", default="clear_noon,wet_sunset,hard_rain_noon,fog,clear_night")
    ap.add_argument("--frames", type=int, default=100, help="每种天气采多少帧")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=120.0, help="每种天气最多等多少秒")
    ap.add_argument("--teleport-each", action="store_true", help="每次都换出生点（默认第一种天气用初始点）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probe", action="store_true", help="只探测连接/相机/通道，不正式采")
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.probe:
        run_probe(args)
    else:
        run_collect(args)
