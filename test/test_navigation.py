# -*- coding: utf-8 -*-
"""自动化验证：零参数运行，输出 PASS / FAIL。

校验项：
1. 起点、终点本身不处于障碍；
2. A* 返回了非空路径；
3. 路径首尾与起点、终点一致；
4. 路径上每个网格都在界内且非障碍；
5. 相邻路径点之间是 8 邻域合法移动；
6. 平滑后路径同样满足界内 + 非障碍。
"""

import sys
from pathlib import Path

# 探测源码目录并加入 sys.path
CANDIDATES = [
    Path(__file__).resolve().parent.parent / "src" / "astar_vehicle_navigation",
    Path(__file__).resolve().parent.parent / "code" / "astar_vehicle_navigation",
]
SRC = next((c for c in CANDIDATES if c.is_dir()), CANDIDATES[0])
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
from navigation.astar import AStarPlanner  # noqa: E402
from navigation.smoothing import smooth_path  # noqa: E402

MOVES = {(dx, dy) for dx, dy, _ in config.MOTIONS}


def check(cond: bool, msg: str, failures: list):
    if cond:
        print(f"  [PASS] {msg}")
    else:
        print(f"  [FAIL] {msg}")
        failures.append(msg)


def main():
    failures = []
    obstacles = set(config.STATIC_OBSTACLES)
    planner = AStarPlanner(obstacles)
    path = planner.plan(config.START, config.GOAL)

    check(config.START not in obstacles, "起点不在障碍中", failures)
    check(config.GOAL not in obstacles, "终点不在障碍中", failures)
    check(path is not None, "A* 返回了可达路径", failures)

    if path is None:
        print("RESULT: FAIL")
    else:
        check(path[0] == config.START, "路径起点与配置一致", failures)
        check(path[-1] == config.GOAL, "路径终点与配置一致", failures)

        for i, (x, y) in enumerate(path):
            inside = 0 <= x < config.GRID_WIDTH and 0 <= y < config.GRID_HEIGHT
            free = (x, y) not in obstacles
            check(inside and free, f"路径点 {i} ({x},{y}) 在界内且非障碍", failures)

        for a, b in zip(path, path[1:]):
            check((b[0] - a[0], b[1] - a[1]) in MOVES,
                  f"相邻点 {a}->{b} 为 8 邻域移动", failures)

        smoothed = smooth_path(path, obstacles)
        for i, (x, y) in enumerate(smoothed):
            inside = 0 <= x < config.GRID_WIDTH and 0 <= y < config.GRID_HEIGHT
            free = (x, y) not in obstacles
            check(inside and free, f"平滑点 {i} ({x},{y}) 在界内且非障碍", failures)

    print("RESULT: " + ("PASS" if not failures else f"FAIL ({len(failures)})"))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
