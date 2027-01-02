# 基于 PPO 强化学习的微型四足机器人步态控制

本模块复用开源项目 [thinking0things/AlbertPro](https://github.com/thinking0things/AlbertPro)（MIT License）的 8 自由度微型四足机器人模型与预训练 PPO 策略权重，在 MuJoCo 物理引擎下完成了独立的推理控制器封装、多视角无头渲染、地面摩擦参数覆盖与 100 Hz 遥测记录。全部模型资产和权重已直接随代码放入仓库（约 620 KB），在普通 Windows 笔记本上安装 4 个 Python 包即可离线运行，不需要配置 ROS、虚拟机或 CUDA 环境。

## 1. 运行环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10 / 11（支持 Linux；macOS 交互窗口需使用 `mjpython`） |
| 物理仿真器 | MuJoCo（本机实测 `4.2.0`，要求 `>=3.1.0`） |
| Python | 3.10+（本机实测 `3.13.17`） |
| 深度学习框架 | PyTorch CPU（本机实测 `2.16.0+cpu`，无需独立显卡） |
| 其他依赖 | `numpy`（实测 `2.5.5`）、`Pillow`（实测 `13.0.0`），见 `src/albert_quadruped/requirements.txt` |
| 硬件要求 | 普通 CPU 即可实时运行（10 秒纯无头仿真墙钟耗时约 0.45 秒） |

## 2. 仓库目录结构

代码与在线文档分别放在 `src/albert_quadruped/` 和 `docs/albert_quadruped/`：

```text
.
├── src/albert_quadruped/
│   ├── main.py                          # 统一仿真入口（交互 3D / 无头截图 / 摩擦参数 / CSV 日志）
│   ├── controller.py                    # 24 维观测拼接、PPO 推理、ΔΔθ 积分与跌倒判定
│   ├── requirements.txt                 # Python 依赖清单
│   ├── README.md                        # 模块快速说明
│   ├── .gitignore                       # 忽略 __pycache__/ 与运行生成的 logs/
│   └── assets/
│       ├── dog.xml                      # Albert 8-DoF 四足机器人 MuJoCo MJCF 模型
│       ├── parallel_ppo_best.pth        # 预训练 PPO 权重（302 KB）
│       ├── LICENSE_AlbertPro.txt        # 上游 MIT 许可证原文
│       └── meshes/
│           ├── trunk.stl                # 躯干网格（184 KB）
│           ├── upper_leg.stl            # 大腿网格（38 KB）
│           └── lower_leg.stl            # 小腿网格（82 KB）
└── docs/
    ├── index.md                         # 文档首页入口
    └── albert_quadruped/
        ├── README.md                    # 本说明文档
        └── image/
            ├── 01_albert_start.png      # 起步阶段近景（t = 0.20 s）
            ├── 02_albert_walking_iso.png  # 稳态行走斜视角（t = 5.00 s）
            └── 03_albert_walking_side.png # 稳态行走侧视角（t = 9.00 s）
```

模块复用边界说明：

- 复用自 `thinking0things/AlbertPro` 的部分：`dog.xml`、3 个 `.stl` 网格、`parallel_ppo_best.pth` 权重文件，以及原训练脚本中的状态/动作定义与网络层尺寸。
- 本模块新编写的工程部分：剥离 Jupyter 训练依赖后的独立推理模块 `controller.py`（使用 `torch.load(..., weights_only=True)` 在 CPU 上加载），支持任意工作目录启动的 `main.py`、针对 14 cm 小机身尺寸调整的跟踪相机、同步提升地面接触优先级的 `--friction` 参数以及 100 Hz 遥测导出。

## 3. 快速上手与一键运行

```bash
# 1. 进入模块目录
cd src/albert_quadruped

# 2. 安装最小依赖
pip install -r requirements.txt

# 3. 启动 3D 交互仿真窗口（默认 10 秒；macOS 请改用 mjpython main.py）
python main.py
```

在弹出的 MuJoCo 3D 窗口中：

- 鼠标左键拖拽：旋转观察视角
- 鼠标滚轮：缩放相机距离
- 先双击选中机器人机身，再按住 `Ctrl` 加鼠标左键拖拽可施加旋转扰动，按住 `Ctrl+Shift` 加鼠标右键拖拽可施加水平平移扰动，用于观察步态恢复情况
- 仿真结束或关闭窗口后，终端打印位移、速度、机身高度与姿态角摘要，并将 100 Hz 数据写入 `logs/gait_log.csv`

## 4. 运行效果展示

以下三张图均由 `python main.py --headless --duration 10 --save-frames ../../docs/albert_quadruped/image` 在默认地面摩擦系数 `0.80` 下实时离屏渲染得到（分辨率 `1280×720`）。

### 起步姿态（t = 0.20 s，x = 0.034 m，z = 0.0757 m）

![起步姿态](./image/01_albert_start.png)

### 稳态行走斜视角（t = 5.00 s，x = 1.232 m，z = 0.0729 m）

![稳态行走斜视角](./image/02_albert_walking_iso.png)

### 稳态行走侧视角（t = 9.00 s，x = 2.212 m，z = 0.0746 m）

![稳态行走侧视角](./image/03_albert_walking_side.png)

## 5. 命令行参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--xml` | `assets/dog.xml` | MuJoCo MJCF 模型路径 |
| `--model` | `assets/parallel_ppo_best.pth` | 预训练 PPO 策略权重路径 |
| `--duration` | `10.0` | 仿真持续时长（秒，须大于 0） |
| `--friction` | 不覆盖（`0.80`） | 覆盖地面滑动摩擦系数，并设置 `geom_priority[floor] = 1` 使其对脚地接触生效 |
| `--headless` | 关闭 | 无头模式运行，不弹窗 |
| `--camera` | `auto` | 截图视角：`auto` 为三视角跟踪相机，也可指定 XML 内置的 `follow_cam` / `side_cam` / `front_cam` / `top_cam` |
| `--save-frames` | 无 | 保存 3 张 1280×720 关键帧 PNG 到目标目录（自动启用无头模式，要求 `--duration >= 0.03`） |
| `--log-path` | `logs/gait_log.csv` | 遥测 CSV 输出路径 |
| `--no-log` | 关闭 | 不输出 CSV 日志 |

> 路径解析说明：未显式传入 `--xml`、`--model` 或 `--log-path` 时，默认路径均按 `main.py` 所在目录定位；若手动传入自定义相对路径，则按当前终端工作目录解析。

常用运行示例：

```bash
# 无头模式运行 10 秒并导出 3 张多视角截图
python main.py --headless --duration 10 --save-frames ../../docs/albert_quadruped/image

# 在较低摩擦地面（0.20）下测试 10 秒步态表现
python main.py --headless --duration 10 --friction 0.20 --no-log

# 从仓库根目录直接调用（内部基于脚本路径定位资产）
python src/albert_quadruped/main.py --headless --duration 5 --no-log
```

## 6. 关键技术原理

机器人躯干尺寸约为 `14 cm × 11 cm × 2 cm`，四条腿各含 1 个髋关节（hip）和 1 个膝关节（knee），共 8 个旋转关节（`FL/FR/RL/RR`）。控制回路按 **100 Hz 强化学习策略 + 500 Hz 物理引擎位置伺服** 分层执行：

```mermaid
graph LR
    M["MuJoCo 物理引擎 500 Hz / RK4"] --> S["24 维状态拼接"]
    D["增量缓冲 delta"] --> S
    S --> P["PPO Actor MLP 100 Hz"]
    P --> I["二阶增量积分 ddelta → delta → ctrl"]
    I --> D
    I --> A["8 路位置执行器 kp=60 damping=0.5"]
    A --> M
```

1. **初始化与静置**：
   - 重置时将机身高度置于 `z = 0.10 m`，8 个关节设到初始蹲姿（`HIP_INIT = 0.90 rad`，`KNEE_INIT = -1.40 rad`）。
   - 先保持初始指令运行 `0.30 s`（150 个物理步）让四足自然落地稳定，再进入策略控制回路，避免初始下落冲击干扰第一步推理。

2. **24 维状态空间**：
   - `s[0:8]`：8 个关节当前角度 `qpos[7:15]`（顺序为 `FL/FR/RL/RR` 的 hip 与 knee）
   - `s[8:16]`：8 个关节当前角速度 `qvel[6:14]`
   - `s[16:24]`：当前 8 维关节增量缓冲 `delta`

3. **轻量化 Actor 网络与 `ΔΔθ` 二阶增量控制**：
   - 策略网络 `pi` 为两层全连接结构 `24 -> 64 (ReLU) -> 8 -> tanh`，推理阶段关闭高斯采样，直接取确定性输出 `a_t = tanh(pi(s_t)) ∈ [-1, 1]^8`。
   - 网络输出不直接给绝对关节角，而是作为二阶增量更新缓冲变量 `delta`，再叠加到目标关节角 `ctrl`：
     - `delta_t = clip(delta_{t-1} + 0.02 * a_t, -0.05, 0.05)`
     - `ctrl_t = clip(ctrl_{t-1} + delta_t, JOINT_LO, JOINT_HI)`
   - 其中每条腿关节限位以初姿为中心对称展开：`hip ∈ [0.40, 1.40] rad`、`knee ∈ [-1.70, -1.10] rad`（执行器层仍受 `dog.xml` 的 `ctrlrange` 物理硬限幅约束）。这种两级积分和限幅能从结构上抑制相邻步的关节角跳变。

4. **双频仿真步进与跌倒判定**：
   - 策略每 `SUBSTEPS = 5` 个物理步推理一次；`dog.xml` 采用 `timestep = 0.002 s` 与 RK4 积分器，因此物理频率为 `500 Hz`，策略频率为 `100 Hz`（`ctrl_dt = 0.01 s`）。
   - 底层由 8 个 MuJoCo 位置执行器（`kp = 60`，关节阻尼 `damping = 0.5`）跟踪 `ctrl_t`。
   - 跌倒判定与训练脚本一致：当机身质心高度 `z < 0.03 m` 或 `|Pitch| > 45°` 时立即触发停机并记入日志 `fallen = 1`。

## 7. 实测数据分析

`parallel_ppo_best.pth` 在上游 `AllLegs_parallel.ipynb` 中以目标前向速度 `TARGET_VX = 0.25 m/s`（容差 `0.02 m/s`）通过 4 进程并行 PPO 训练得到。本机在纯无头模式（`--headless --duration 10 --no-log`，不含截图与写盘开销）下对默认地面摩擦 `0.80` 及两组降摩擦条件各执行 10 秒（1000 个控制步）仿真，结果如下：

| 地面滑动摩擦系数 | 仿真时长 / 墙钟耗时 | 前向位移 `Δx` | 横向偏移 `Δy` | 平均速度 `avg_vx` | 峰值速度 `max_vx` | 机身高度 `Z` 均值与范围 | 最大横滚 / 俯仰角 | 跌倒次数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.80`（默认） | 10.00 s / 0.46 s | 2.459 m | -0.162 m | 0.246 m/s | 0.338 m/s | 0.0742 m `[0.0696, 0.0761]` | 3.35° / 3.55° | 0 |
| `0.40` | 10.00 s / 0.45 s | 2.435 m | +0.119 m | 0.243 m/s | 0.309 m/s | 0.0741 m `[0.0696, 0.0758]` | 2.98° / 3.25° | 0 |
| `0.20` | 10.00 s / 0.43 s | 2.187 m | -0.038 m | 0.219 m/s | 0.279 m/s | 0.0741 m `[0.0696, 0.0758]` | 3.17° / 3.38° | 0 |

注：墙钟耗时由 `time.perf_counter()` 统计，受本机当时负载影响会有轻微波动；若在默认摩擦 `0.80` 下额外开启 `--save-frames` 导出 3 张 `1280×720` PNG 并写 CSV 日志，同版本实测墙钟耗时约 `0.55 s`（步态指标完全一致）。

实测现象说明：

- 在默认摩擦 `0.80` 下，10 秒平均前向速度为 `0.246 m/s`，与训练目标 `0.25 m/s` 偏差仅 `0.004 m/s`；机身高度全程维持在 `7.0~7.6 cm` 区间内，横滚角和俯仰角峰值均低于 `3.6°`，未发生跌倒。
- 当地面摩擦系数降至 `0.20` 时，前向平均速度从 `0.246 m/s` 降至 `0.219 m/s`（下降约 11.0%），可能与低摩擦下足端滑动增加有关（当前遥测日志未直接记录足端滑移量），但机器人仍维持了低俯仰摆幅且未失稳。
- 开发测试中还确认了一项 MuJoCo 接触机制：当两接触几何体优先级相同时，引擎默认取二者摩擦系数的较大值；若只改 `floor` 摩擦而不设 `geom_priority[floor] = 1`，降摩擦设置会被腿部默认的 `0.80` 掩盖。`main.py` 中的 `apply_floor_friction` 已处理该细节。

## 8. 常见问题

- **为什么安装 `torch` 后体积较大？** Windows 默认 PyPI 源可能拉取带 CUDA 的 PyTorch 安装包。推理阶段调用的 Actor 网络仅含一个 64 维隐藏层（`24 → 64 → 8`），纯 CPU 推理速度已远超实时，可使用官方 CPU 源安装以节省空间：`pip install torch --index-url https://download.pytorch.org/whl/cpu`，再安装其余 3 个包。
- **无头截图出现帧缓冲尺寸报错怎么办？** `main.py` 在创建 `mujoco.Renderer` 前会自动把 `model.vis.global_.offwidth` 和 `offheight` 扩展到至少 `1280×720`，不需要手工改 `dog.xml`。
- **在哪里查看原始遥测数据？** 不带 `--no-log` 运行后，数据保存在 `src/albert_quadruped/logs/gait_log.csv`（已被 `.gitignore` 忽略，不会污染 Git 仓库），包含时刻、三轴位置/速度、欧拉角、`delta` 二范数和跌倒标志共 12 列。

## 9. 开源来源与参考

- 上游机器人模型与 PPO 预训练权重：[thinking0things/AlbertPro](https://github.com/thinking0things/AlbertPro)（MIT License, Copyright (c) 2026 Cristiano Capone）
- 物理仿真引擎：[google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
- 强化学习基础算法：Schulman J, Wolski F, Dhariwal P, et al. Proximal Policy Optimization Algorithms (PPO), 2017.
