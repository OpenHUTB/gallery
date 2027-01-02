# -*- coding: utf-8 -*-
"""道路语义标签映射（4 类）：把 CARLA/OpenHUTB 语义相机输出的原始 tag id 映射成 4 类。

类别（顺序固定，训练/评估/可视化都用这一套）：
    0 road        可行驶路面（Road + RoadLine）
    1 sidewalk    人行道
    2 obstacle    障碍物（建筑/墙/围栏/杆/交通灯/交通标志/车辆/行人等）
    3 background  背景（天空/植被/地形/未标注）

CARLA 不同大版本的语义 tag 编号有两套：
    - carla12（0.9.11 等旧版）：0 None, 1 Buildings, 2 Fences, 3 Other, 4 Pedestrians,
      5 Poles, 6 RoadLines, 7 Road, 8 Sidewalks, 9 Vegetation, 10 Vehicles, 11 Walls
    - cityscapes（0.9.13+ / OpenHUTB 2.10）：Cityscapes 编号：
      0 unlabeled, 1 road, 2 sidewalk, 3 building, 4 wall, 5 fence, 6 pole,
      7 traffic light, 8 traffic sign, 9 vegetation, 10 terrain, 11 sky,
      12 person, 13 rider, 14 car, 15 truck, 16 bus, 17 train, 18 motorcycle, 19 bicycle
采集时 `collect.py` 会按实际出现的 tag 自动猜一套写进 `data/class_map.json`；
如果猜错（比如 OpenHUTB 改过编号），直接手改那个 json 里的 `tag_to_class` 即可，训练代码只认 json。
"""
import json
import os

CLASS_NAMES = ["road", "sidewalk", "obstacle", "background"]

# 可视化配色（RGB）
CLASS_COLORS = {
    0: (128, 64, 128),    # road：紫
    1: (244, 35, 232),    # sidewalk：洋红
    2: (70, 70, 70),      # obstacle：深灰
    3: (70, 130, 180),    # background：蓝
}

OLD12_TAG_TO_CLASS = {
    0: 3,   # None
    1: 2,   # Buildings
    2: 2,   # Fences
    3: 3,   # Other
    4: 2,   # Pedestrians
    5: 2,   # Poles
    6: 0,   # RoadLines
    7: 0,   # Road
    8: 1,   # Sidewalks
    9: 3,   # Vegetation
    10: 2,  # Vehicles
    11: 2,  # Walls
}

CITYSCAPES_TAG_TO_CLASS = {
    0: 3,   # unlabeled
    1: 0,   # road
    2: 1,   # sidewalk
    3: 2,   # building
    4: 2,   # wall
    5: 2,   # fence
    6: 2,   # pole
    7: 2,   # traffic light
    8: 2,   # traffic sign
    9: 3,   # vegetation
    10: 3,  # terrain（非铺装地面，算背景）
    11: 3,  # sky
    12: 2,  # person
    13: 2,  # rider
    14: 2,  # car
    15: 2,  # truck
    16: 2,  # bus
    17: 2,  # train
    18: 2,  # motorcycle
    19: 2,  # bicycle
    # 20–28：OpenHUTB 2.10 / CARLA 0.9.14+ 扩展标签（官方 ref_sensors 文档：
    # 20 Static 21 Dynamic 22 Other 23 Water 24 RoadLine 25 Ground 26 Bridge 27 RailTrack 28 GuardRail）
    # 2027-01-02 probe 实测：tag 24=路面标线（黄网格线，2% 像素）、21=路面杂物/店面活动物、22=雨棚、
    # 20=建筑附着物/灯杆、25=地面小块 —— 与官方表一致，按下面映射：
    20: 2,  # Static（固定道具：消防栓/长椅/车站等）→ 障碍物
    21: 2,  # Dynamic（可移动物：垃圾桶/推车/袋子等）→ 障碍物
    22: 2,  # Other（不属于任何类的物体，实测是店面雨棚/招牌）→ 障碍物
    23: 3,  # Water → 背景
    24: 0,  # RoadLine（路面标线）→ **road**（可行驶路面的一部分）
    25: 3,  # Ground（非可行驶的水平地面）→ 背景
    26: 2,  # Bridge（桥体结构）→ 障碍物
    27: 3,  # RailTrack → 背景
    28: 2,  # GuardRail → 障碍物
}


def guess_scheme(tag_hist):
    """tag_hist: {int tag: count}。返回 'carla12' / 'cityscapes'。

    判据：
      1) 出现 12..19 号 tag → 只能是 cityscapes；
      2) 只有 0..11 时：旧版「Road=7、Building=1」，新版「road=1、sky=11」。
         看 1 号(旧=建筑/新=路) 与 7 号(旧=路/新=交通灯) 的像素占比：
         1 号占比远大于 7 号 → cityscapes；否则 carla12。
    """
    tags = {int(k): int(v) for k, v in tag_hist.items() if int(v) > 0}
    if any(t >= 12 for t in tags):
        return "cityscapes"
    c1 = tags.get(1, 0)
    c7 = tags.get(7, 0)
    return "cityscapes" if c1 > c7 * 3 else "carla12"


def write_class_map(out_dir, tag_hist):
    scheme = guess_scheme(tag_hist)
    mapping = CITYSCAPES_TAG_TO_CLASS if scheme == "cityscapes" else OLD12_TAG_TO_CLASS
    data = {
        "classes": CLASS_NAMES,
        "scheme": scheme,
        "tag_to_class": {str(k): v for k, v in sorted(mapping.items())},
        "tag_hist": {str(k): int(v) for k, v in sorted(tag_hist.items())},
        "note": "未知 tag 按 background(3) 处理；若 OpenHUTB 编号不同，手改 tag_to_class 即可",
    }
    path = os.path.join(out_dir, "class_map.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path, data


def load_lut(data_dir):
    """读 data/class_map.json → 256 项 LUT（uint8 tag → uint8 class）。"""
    path = os.path.join(data_dir, "class_map.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 {path}，先运行 collect.py 或手写一份 class_map.json")
    with open(path, encoding="utf-8") as f:
        cm = json.load(f)
    lut = [3] * 256
    for k, v in cm["tag_to_class"].items():
        lut[int(k)] = int(v)
    return lut
