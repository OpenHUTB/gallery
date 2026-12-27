# -*- coding: utf-8 -*-
"""画面渲染。

有显示环境时使用 pygame 绘制并实时动画；无头（无显示器/服务器）环境下
设置环境变量 HEADLESS=1，改用 Pillow 在内存位图上绘制，直接保存 PNG，
便于复现与出报告截图。
"""

import os
from typing import List, Optional, Set, Tuple

import config

Pos = Tuple[int, int]


def _pixel(cell: int) -> Tuple[int, int]:
    return cell[0] * config.CELL, cell[1] * config.CELL


def draw_grid_pillow(obstacles: Set[Pos], path: List[Pos],
                     smoothed: List[Pos], visited: Set[Pos],
                     frame: Optional[List[Tuple[float, float]]] = None):
    """返回 Pillow Image，供无头模式保存。"""
    from PIL import Image, ImageDraw

    w = config.GRID_WIDTH * config.CELL
    h = config.GRID_HEIGHT * config.CELL
    img = Image.new("RGB", (w, h), config.COLORS["background"])
    draw = ImageDraw.Draw(img)

    # 网格线
    for x in range(config.GRID_WIDTH + 1):
        draw.line([(x * config.CELL, 0), (x * config.CELL, h)],
                  fill=config.COLORS["grid"], width=config.LINE_WIDTH)
    for y in range(config.GRID_HEIGHT + 1):
        draw.line([(0, y * config.CELL), (w, y * config.CELL)],
                  fill=config.COLORS["grid"], width=config.LINE_WIDTH)

    # 已搜索节点（浅色）
    for vx, vy in visited:
        if 0 <= vx < config.GRID_WIDTH and 0 <= vy < config.GRID_HEIGHT:
            draw.rectangle([vx * config.CELL + 2, vy * config.CELL + 2,
                            (vx + 1) * config.CELL - 2, (vy + 1) * config.CELL - 2],
                           fill=config.COLORS["visited"])

    # 障碍
    for ox, oy in obstacles:
        draw.rectangle([ox * config.CELL + 1, oy * config.CELL + 1,
                        (ox + 1) * config.CELL - 1, (oy + 1) * config.CELL - 1],
                       fill=config.COLORS["obstacle"])

    # 原始路径
    if len(path) >= 2:
        pts = [(p[0] * config.CELL + config.CELL / 2,
                p[1] * config.CELL + config.CELL / 2) for p in path]
        draw.line(pts, fill=config.COLORS["path"], width=3)

    # 平滑路径
    if len(smoothed) >= 2:
        pts = [(p[0] * config.CELL + config.CELL / 2,
                p[1] * config.CELL + config.CELL / 2) for p in smoothed]
        draw.line(pts, fill=config.COLORS["smoothed"], width=2)

    # 当前行驶帧
    if frame:
        fx, fy = frame[-1]
        draw.ellipse([fx * config.CELL - 6, fy * config.CELL - 6,
                      fx * config.CELL + 6, fy * config.CELL + 6],
                     fill=(26, 188, 156))

    # 起点 / 目标点
    for pt, color in [(config.START, config.COLORS["start"]),
                      (config.GOAL, config.COLORS["goal"])]:
        cx, cy = pt[0] * config.CELL + config.CELL / 2, pt[1] * config.CELL + config.CELL / 2
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=color)

    return img


def draw_grid_pygame(screen, obstacles: Set[Pos], path: List[Pos],
                     smoothed: List[Pos], visited: Set[Pos],
                     frame: Optional[List[Tuple[float, float]]] = None):
    """在 pygame Surface 上绘制一帧。"""
    import pygame

    screen.fill(config.COLORS["background"])
    for x in range(config.GRID_WIDTH + 1):
        pygame.draw.line(screen, config.COLORS["grid"],
                         (x * config.CELL, 0),
                         (x * config.CELL, config.GRID_HEIGHT * config.CELL))
    for y in range(config.GRID_HEIGHT + 1):
        pygame.draw.line(screen, config.COLORS["grid"],
                         (0, y * config.CELL),
                         (config.GRID_WIDTH * config.CELL, y * config.CELL))

    for vx, vy in visited:
        if 0 <= vx < config.GRID_WIDTH and 0 <= vy < config.GRID_HEIGHT:
            pygame.draw.rect(screen, config.COLORS["visited"],
                             (vx * config.CELL + 2, vy * config.CELL + 2,
                              config.CELL - 4, config.CELL - 4))

    for ox, oy in obstacles:
        pygame.draw.rect(screen, config.COLORS["obstacle"],
                         (ox * config.CELL + 1, oy * config.CELL + 1,
                          config.CELL - 2, config.CELL - 2))

    if len(path) >= 2:
        pts = [(p[0] * config.CELL + config.CELL / 2,
                p[1] * config.CELL + config.CELL / 2) for p in path]
        pygame.draw.lines(screen, config.COLORS["path"], False, pts, 3)

    if len(smoothed) >= 2:
        pts = [(p[0] * config.CELL + config.CELL / 2,
                p[1] * config.CELL + config.CELL / 2) for p in smoothed]
        pygame.draw.lines(screen, config.COLORS["smoothed"], False, pts, 2)

    if frame:
        fx, fy = frame[-1]
        pygame.draw.circle(screen, (26, 188, 156),
                           (int(fx * config.CELL), int(fy * config.CELL)), 6)

    for pt, color in [(config.START, config.COLORS["start"]),
                      (config.GOAL, config.COLORS["goal"])]:
        pygame.draw.circle(screen, color,
                           (pt[0] * config.CELL + config.CELL // 2,
                            pt[1] * config.CELL + config.CELL // 2), 8)


def is_headless() -> bool:
    return os.environ.get("HEADLESS", "0") == "1"
