# -*- coding: utf-8 -*-
"""A* 网格路径规划。

代价模型：g(n) 为从起点到当前节点的实际累计代价，h(n) 为到目标点的
启发式估计（对角距离），评估函数 f(n) = g(n) + h(n)。
启发式取对角距离（octile distance），在 8 邻域可通行的网格上是可采纳的，
因此规划得到的路径在该离散网格下为最短代价路径。
"""

import heapq
from typing import Dict, List, Optional, Set, Tuple

import config

Pos = Tuple[int, int]


def _in_bounds(x: int, y: int) -> bool:
    return 0 <= x < config.GRID_WIDTH and 0 <= y < config.GRID_HEIGHT


def octile_distance(a: Pos, b: Pos) -> float:
    """对角距离启发式：dx, dy 为两点网格坐标差。

    h = max(|dx|, |dy|) + (sqrt(2) - 1) * min(|dx|, |dy|)
    """
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (1.41421356 - 1.0) * min(dx, dy)


class AStarPlanner:
    """在给定障碍集合上运行 A*，回溯得到网格路径。"""

    def __init__(self, obstacles: Set[Pos]):
        self.obstacles = obstacles
        self.open: List[Tuple[float, float, Pos]] = []
        self.came_from: Dict[Pos, Pos] = {}
        self.g_score: Dict[Pos, float] = {}
        self.visited: Set[Pos] = set()

    def _is_free(self, x: int, y: int) -> bool:
        return _in_bounds(x, y) and (x, y) not in self.obstacles

    def plan(self, start: Pos, goal: Pos) -> Optional[List[Pos]]:
        """返回从 start 到 goal 的路径（含首尾）；不可达返回 None。"""
        if not self._is_free(*start) or not self._is_free(*goal):
            return None

        heapq.heappush(self.open, (octile_distance(start, goal), 0.0, start))
        self.g_score[start] = 0.0

        while self.open:
            f, g, current = heapq.heappop(self.open)
            if current in self.visited:
                continue
            self.visited.add(current)

            if current == goal:
                return self._reconstruct(goal)

            for dx, dy, step_cost in config.MOTIONS:
                # 8 邻域扩展
                nx, ny = current[0] + dx, current[1] + dy
                if not self._is_free(nx, ny):
                    continue
        # 防止对角穿越两面夹击的障碍（角穿越）
                if dx != 0 and dy != 0:
                    if (current[0] + dx, current[1]) in self.obstacles and \
                       (current[0], current[1] + dy) in self.obstacles:
                        continue
                neighbor = (nx, ny)
                tentative = g + step_cost
                if tentative < self.g_score.get(neighbor, float("inf")):
                    self.g_score[neighbor] = tentative
                    self.came_from[neighbor] = current
                    f_neighbor = tentative + octile_distance(neighbor, goal)
                    heapq.heappush(self.open, (f_neighbor, tentative, neighbor))

        return None

    def _reconstruct(self, goal: Pos) -> List[Pos]:
        path = [goal]
        current = goal
        while current in self.came_from:
            current = self.came_from[current]
            path.append(current)
        path.reverse()
        return path


def path_length(path: List[Pos]) -> float:
    """沿路径累计欧氏长度。"""
    total = 0.0
    for a, b in zip(path, path[1:]):
        total += ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    return total
