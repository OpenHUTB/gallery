# 基于 A* 路径规划算法的二维无人车避障导航

本模块在开源 A* 网格路径规划的基础上复现并改进，在纯 Python 的二维网格世界中完成无人车从起点到目标点的避障路径规划，包含 8 邻域扩展、角穿越规避、滑动平均路径平滑与可通行性回退，配套一键运行脚本与自动化验证。

## 1. 运行环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10 / 11（其他装有 Python 3 的系统亦可） |
| 仿真环境 | 纯 Python 网格世界，不依赖 ROS 2、AirSim、Carla、HoloOcean、Mujoco |
| Python | 3.13（3.9 及以上均可） |
| 主要依赖 | numpy、matplotlib、Pillow、pygame（见 `src/astar_vehicle_navigation/requirements.txt`） |
| 硬件 | 普通笔记本即可；无头模式无需显示器或独立显卡 |

![运行环境版本信息](./image/00_environment.png)

## 2. 仓库目录结构

按照仓库约定，代码位于 `src/`，文档位于 `docs/`：

```text
├── src/astar_vehicle_navigation/   # 模块源代码
│   ├── main.py                      # 一键运行入口
│   ├── config.py                    # 网格、起终点、障碍、代价与渲染配置
│   ├── make_assets.py               # 生成版本图与搜索过程图
│   ├── requirements.txt              # 依赖清单
│   ├── README.md
│   └── navigation/
│       ├── astar.py                  # A* 规划器
│       ├── smoothing.py              # 路径平滑、障碍回退、重采样
│       └── renderer.py              # pygame / Pillow 双模式渲染
├── docs/astar_vehicle_navigation/    # 本模块在线文档
│   ├── README.md
│   └── image/                       # 运行效果图
├── test/test_navigation.py          # 自动化验证脚本（零参数 PASS/FAIL）
└── logs/navigation_result.json      # 本次运行结果日志
```

## 3. 安装与运行步骤

### 3.1 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r src/astar_vehicle_navigation/requirements.txt
```

### 3.2 一键运行

进入源码目录：

```bash
cd src/astar_vehicle_navigation
python main.py
```

- 有显示环境：弹出 pygame 窗口，按规划出的平滑路径循环动画行驶；关闭窗口即退出。
- 无头 / 服务器环境：

```bash
python main.py --headless --save-images
```

程序会在 `docs/astar_vehicle_navigation/image/` 下生成结果截图，并在 `logs/navigation_result.json` 写入路径节点数、搜索节点数、原始与平滑后路径长度等信息。

### 3.3 自动化验证

在仓库根目录执行：

```bash
python test/test_navigation.py
```

脚本零参数运行，逐条校验路径可达性、首尾一致性、相邻点为 8 邻域移动、平滑点不穿障，最终输出 `RESULT: PASS`。

## 4. 原理与算法流程

### 4.1 A* 评估函数

A* 在开放表中选择评估值最小的节点扩展，评估函数为：

$$
f(n) = g(n) + h(n)
$$

其中：
- $g(n)$ 为从起点到当前节点 $n$ 的实际累计移动代价；
- $h(n)$ 为从当前节点到目标点的启发式估计代价；
- 本模块在 8 邻域网格上采用对角距离（octile distance）作为启发式：

$$
h(a, b) = \max(|dx|, |dy|) + (\sqrt{2} - 1)\min(|dx|, |dy|)
$$

该启发式在 8 邻域可通行网格上是可采纳的，因此规划得到的离散路径为该网格下的最短代价路径。

### 4.2 代价与移动方向

允许 8 个移动方向：上下左右正交移动代价为 1，对角移动代价为 $\sqrt{2}$。对角移动时若两侧正交格均为障碍，则判定为角穿越，禁止该方向扩展，避免路径贴着障碍角斜穿。

### 4.3 算法流程

1. 将起点放入开放表，记录 $g(\text{start}) = 0$；
2. 从开放表取出 $f$ 值最小的节点，若已扩展过则跳过；
3. 若当前节点为目标点，沿 `came_from` 回溯得到路径；
4. 否则按 8 邻域扩展邻居，做角穿越与可行性校验，更新 $g$ 值并加入开放表；
5. 开放表清空仍未到达目标，则判定不可达。

### 4.4 路径平滑

原始网格路径呈锯齿状转折，直接执行会让无人车频繁转向。模块对路径点做居中滑动平均平滑（多轮迭代），平滑后逐点做 3×3 邻域障碍校验，平滑点进入障碍或越界时回退到原始网格点，保证平滑折线仍然可通行。

### 4.5 算法流程图

```mermaid
graph TD
    A[起点入开放表 g=0] --> B[取 f=g+h 最小节点]
    B --> C{是否目标点?}
    C -- 是 --> D[回溯得到路径]
    C -- 否 --> E[8邻域扩展邻居]
    E --> F[障碍/角穿越校验]
    F --> G[更新 g 并入开放表]
    G --> B
    D --> H[滑动平均平滑]
    H --> I[逐点障碍回退校验]
    I --> J[输出路径与结果日志]
```

## 5. 源码解析

- **`navigation/astar.py`**：`AStarPlanner.plan()` 维护开放表（优先队列）、`g_score` 与 `came_from`；`octile_distance()` 提供启发式；`path_length()` 沿路径累计欧氏长度。
- **`navigation/smoothing.py`**：`smooth_path()` 做多轮滑动平均并回退不可行点；`resample()` 沿折线按固定弧长重采样，供动画逐帧使用。
- **`navigation/renderer.py`**：`draw_grid_pillow()` 在内存位图上绘制（无头出图），`draw_grid_pygame()` 在窗口 Surface 上绘制实时动画。
- **`main.py`**：串联规划、平滑、日志落盘与出图；`--headless` 控制是否走 Pillow 无头路径。

## 6. 运行效果图

环境连通与规划结果（红为原始 A* 路径，紫为平滑后路径，蓝为起点，绿为目标点）：

![规划结果](./image/01_plan_result.png)

A* 搜索过程（灰色为已扩展节点）：

![搜索过程](./image/02_search_process.png)

## 7. 相对基础版本的改进

1. **角穿越规避**：对角移动在两侧正交格均为障碍时拒绝扩展，避免贴墙斜穿。
2. **路径平滑与回退**：滑动平均消除锯齿转折，平滑点不可行时自动回退原始网格点，保证可通行。
3. **双模式渲染**：有显示环境用 pygame 动画，无头环境用 Pillow 直接出图，便于无显示器环境复现与出报告。
4. **可复现与可验证**：统一配置、结果日志落盘，并提供零参数自动化测试脚本校验路径合法性。
