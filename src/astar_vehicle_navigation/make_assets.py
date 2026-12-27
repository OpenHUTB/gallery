# -*- coding: utf-8 -*-
"""生成文档用的补充素材：版本环境图、搜索过程图。"""

import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from navigation.astar import AStarPlanner  # noqa: E402
from navigation.renderer import draw_grid_pillow  # noqa: E402

OUT = config.DOCS_DIR / "astar_vehicle_navigation" / "image"
OUT.mkdir(parents=True, exist_ok=True)


def version_image():
    import numpy, PIL
    rows = [
        ("Python", sys.version.split()[0]),
        ("NumPy", numpy.__version__),
        ("matplotlib", matplotlib.__version__),
        ("Pillow", PIL.__version__),
        ("pygame", __import__("pygame").__version__),
        ("Platform", platform.platform()),
    ]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axis("off")
    for i, (k, v) in enumerate(rows):
        ax.text(0.05, 0.85 - i * 0.16, f"{k}: ", fontsize=12, fontweight="bold")
        ax.text(0.35, 0.85 - i * 0.16, str(v), fontsize=12)
    ax.set_title("Runtime Environment Versions", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "00_environment.png", dpi=120)
    plt.close(fig)


def search_image():
    obstacles = set(config.STATIC_OBSTACLES)
    planner = AStarPlanner(obstacles)
    path = planner.plan(config.START, config.GOAL)
    img = draw_grid_pillow(obstacles, path or [], [], planner.visited)
    img.save(OUT / "02_search_process.png")


if __name__ == "__main__":
    version_image()
    search_image()
    print("assets ->", OUT)
