# -*- coding: utf-8 -*-
"""路径后处理：二次滑动平均平滑 + 障碍回退。

原始 A* 路径在网格上呈锯齿状转折，直接执行会让无人车频繁打方向。
这里用滑动窗口对路径点坐标做加权平均，得到更平顺的折线；平滑后再逐点
校验是否压入障碍，一旦平滑点进入障碍或越界，则回退到原始路径点，保证
平滑后的路径仍然可通行。
"""

from typing import List, Set, Tuple

import config

Pos = Tuple[int, int]


def _is_free(x: int, y: int, obstacles: Set[Pos]) -> bool:
    return 0 <= x < config.GRID_WIDTH and 0 <= y < config.GRID_HEIGHT \
        and (x, y) not in obstacles


def smooth_path(path: List[Pos], obstacles: Set[Pos],
                passes: int = config.SMOOTH_PASSES,
                window: int = config.SMOOTH_WINDOW) -> List[Pos]:
    """对路径做居中滑动平均平滑，端点保持不变。"""
    if len(path) <= 2:
        return list(path)

    current = [tuple(float(v) for v in p) for p in path]
    for _ in range(passes):
        new = [current[0]]
        for i in range(1, len(current) - 1):
            lo = max(1, i - window)
            hi = min(len(current) - 2, i + window)
            xs = [current[k][0] for k in range(lo, hi + 1)]
            ys = [current[k][1] for k in range(lo, hi + 1)]
            new.append((sum(xs) / len(xs), sum(ys) / len(ys)))
        new.append(current[-1])
        current = new

    # 障碍校验：平滑点不可行时回退到对应原始网格点。
    # 用目标点周围 3×3 邻域做宽松校验，避免折线斜穿障碍角。
    result: List[Pos] = [path[0]]
    for i, raw in enumerate(path):
        sx, sy = round(current[i][0]), round(current[i][1])
        if _free_with_padding(sx, sy, obstacles):
            result.append((sx, sy))
        else:
            result.append(raw)
    return result


def _free_with_padding(x: int, y: int, obstacles: Set[Pos], pad: int = 1) -> bool:
    for dx in range(-pad, pad + 1):
        for dy in range(-pad, pad + 1):
            if not (0 <= x + dx < config.GRID_WIDTH and
                    0 <= y + dy < config.GRID_HEIGHT):
                return False
            if (x + dx, y + dy) in obstacles:
                return False
    return True


def resample(path: List[Pos], step: float = 0.5) -> List[Tuple[float, float]]:
    """沿折线按固定弧长重采样，便于后续动画逐帧展示。"""
    if len(path) <= 1:
        return [tuple(path[0])]
    samples: List[Tuple[float, float]] = [tuple(path[0])]
    for a, b in zip(path, path[1:]):
        seg = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        n = max(1, int(seg / step))
        for k in range(1, n + 1):
            t = k / n
            samples.append((a[0] + (b[0] - a[0]) * t,
                            a[1] + (b[1] - a[1]) * t))
    return samples
