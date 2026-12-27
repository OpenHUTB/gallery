# -*- coding: utf-8 -*-
"""一键运行入口：基于 A* 的二维无人车避障路径规划仿真。

用法：
    python main.py                 # 有显示环境，弹出 pygame 窗口动画
    python main.py --headless      # 无头模式，直接输出结果图与日志到 logs/
    python main.py --save-images   # 额外把结果图保存到 docs 文档目录

流程：加载网格障碍 -> A* 规划最短路径 -> 二次滑动平均平滑 -> 校验可通行
-> 输出路径长度、搜索节点数、日志与仿真截图。
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 保证无论从源码根目录还是 code/ 子目录运行，都能导入本模块
MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import config
from navigation.astar import AStarPlanner, path_length
from navigation.smoothing import smooth_path, resample
from navigation.renderer import draw_grid_pillow, draw_grid_pygame, is_headless


def run(headless: bool, save_images: bool):
    obstacles = set(config.STATIC_OBSTACLES)
    planner = AStarPlanner(obstacles)
    path = planner.plan(config.START, config.GOAL)

    if path is None:
        print("[FAIL] 起点到目标点不可达，请检查障碍布局。")
    else:
        smoothed = smooth_path(path, obstacles)
        raw_len = path_length(path)
        smooth_len = path_length(smoothed)
        sampled = resample(smoothed, step=0.5)

        summary = {
            "start": list(config.START),
            "goal": list(config.GOAL),
            "grid": [config.GRID_WIDTH, config.GRID_HEIGHT],
            "obstacle_count": len(obstacles),
            "path_found": True,
            "path_nodes": len(path),
            "raw_length": round(raw_len, 3),
            "smoothed_length": round(smooth_len, 3),
            "visited_nodes": len(planner.visited),
            "path": [list(p) for p in path],
            "smoothed": [list(p) for p in smoothed],
        }

        # 日志落盘
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = config.LOGS_DIR / "navigation_result.json"
        log_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")

        print("[OK] A* 路径规划完成")
        print(f"  路径节点数: {len(path)}  搜索节点数: {len(planner.visited)}")
        print(f"  原始路径长度: {raw_len:.3f}  平滑后长度: {smooth_len:.3f}")
        print(f"  结果日志: {log_path}")

        if headless or save_images:
            # 无头 / 出图：Pillow 位图
            img = draw_grid_pillow(obstacles, path, smoothed, planner.visited, sampled[-1:])
            out_dir = config.DOCS_DIR / "astar_vehicle_navigation" / "image"
            out_dir.mkdir(parents=True, exist_ok=True)
            img_path = out_dir / "01_plan_result.png"
            img.save(img_path)
            print(f"  结果截图: {img_path}")
            return summary

        # 有显示环境：pygame 动画
        import pygame
        pygame.init()
        screen = pygame.display.set_mode(
            (config.GRID_WIDTH * config.CELL, config.GRID_HEIGHT * config.CELL))
        pygame.display.set_caption("A* 无人车路径规划仿真")
        clock = pygame.time.Clock()

        frame_idx = 0
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            frame = sampled[: frame_idx + 1] if sampled else None
            draw_grid_pygame(screen, obstacles, path, smoothed,
                             planner.visited, frame)
            pygame.display.flip()
            clock.tick(12)
            frame_idx = (frame_idx + 1) % len(sampled)
        pygame.quit()
        return summary


def get_args():
    parser = argparse.ArgumentParser(description="A* 二维无人车避障导航仿真")
    parser.add_argument("--headless", action="store_true", help="无头模式，不弹窗")
    parser.add_argument("--save-images", action="store_true", help="保存结果截图到 docs")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    headless = args.headless or is_headless()
    run(headless=headless, save_images=args.save_images)
