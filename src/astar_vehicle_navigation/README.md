# astar_vehicle_navigation 基于 A* 路径规划算法的二维无人车避障导航

- 一键运行入口：`python main.py`（有显示环境弹出 pygame 动画；无头环境加 `--headless`）
- 依赖清单：`requirements.txt`
- 完整在线技术文档：`https://openhutb.github.io/gallery/astar_vehicle_navigation/README.md`（仓库内 `docs/astar_vehicle_navigation/README.md`）
- 自动化验证：`python ../../test/test_navigation.py`，零参数输出 PASS / FAIL
- 复现思路：在开源 A* 网格规划的基础上做 8 邻域扩展、角穿越规避、滑动平均路径平滑与可通行性回退。

## 运行方式

```bash
# 有显示环境（弹窗动画）
python main.py

# 无头 / 服务器环境，直接输出结果图与日志
python main.py --headless --save-images

# 运行自动化测试
python ../../test/test_navigation.py
```

## 目录结构

```text
astar_vehicle_navigation/
├── main.py                 # 一键运行入口
├── config.py               # 网格、起终点、障碍、代价与渲染配置
├── make_assets.py          # 生成文档用版本图与搜索过程图
├── requirements.txt         # 依赖清单
└── navigation/
    ├── astar.py             # A* 规划器（8 邻域、对角距离启发式）
    ├── smoothing.py        # 路径平滑、障碍回退与弧长重采样
    └── renderer.py         # pygame / Pillow 双模式画面渲染
```
