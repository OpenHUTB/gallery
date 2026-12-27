# -*- coding: utf-8 -*-
"""全局配置：网格尺寸、起终点、障碍布局、代价与渲染参数。

模块在纯 Python 的 pygame 网格世界中运行，不依赖 ROS 2、AirSim、Carla 等
外部仿真器；无头模式下用 Pillow 直接把画面绘制到内存位图，便于在无显示
环境中复现与出图。
"""

from pathlib import Path

# 网格世界尺寸（列数 = x，行数 = y）
GRID_WIDTH = 30
GRID_HEIGHT = 20

# 起点与目标点（网格坐标）
START = (1, 18)
GOAL = (28, 1)

# 固定障碍（墙体与静态块），坐标 (x, y)
STATIC_OBSTACLES = {
    # 左侧竖向墙体（下方留出起点通道）
    (5, 11), (5, 12), (5, 13), (5, 14), (5, 15), (5, 16), (5, 17),
    # 中部横向墙段（留缺口）
    (10, 8), (11, 8), (12, 8), (13, 8), (14, 8), (15, 8), (16, 8),
    (17, 8), (18, 8), (19, 8), (20, 8),
    # 右侧竖向障碍块
    (24, 2), (24, 3), (24, 4), (24, 5),
    # 零散块
    (12, 14), (13, 14), (18, 11), (19, 11), (22, 15), (23, 15),
}

# 规划器允许的移动方向：8 邻域（上下左右 + 对角）
# 对角移动代价为 sqrt(2)，正交为 1。
MOTIONS = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, 1.41421356), (1, -1, 1.41421356),
    (-1, 1, 1.41421356), (-1, -1, 1.41421356),
]

# 路径平滑参数
SMOOTH_WINDOW = 3          # 二次平滑滑动窗口半径
SMOOTH_PASSES = 3          # 平滑迭代轮数

# 渲染参数
CELL = 30                  # 每格像素
LINE_WIDTH = 1             # 网格线宽
COLORS = {
    "background": (245, 246, 248),
    "grid": (220, 224, 230),
    "obstacle": (70, 76, 86),
    "start": (52, 152, 219),
    "goal": (39, 174, 96),
    "path": (231, 76, 60),
    "smoothed": (155, 89, 182),
    "visited": (189, 195, 199),
}

# 路径与日志输出目录（向上探测 docs/logs，兼容源码根布局与交付布局）
MODULE_DIR = Path(__file__).resolve().parent


def _find_upward(name: str) -> Path:
    cur = MODULE_DIR
    for _ in range(4):
        candidate = cur / name
        if candidate.is_dir():
            return candidate
        cur = cur.parent
    # 兜底：在模块内创建
    return MODULE_DIR / name


DOCS_DIR = _find_upward("docs")
LOGS_DIR = _find_upward("logs")
