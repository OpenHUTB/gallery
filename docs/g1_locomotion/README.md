# 基于强化学习的宇树G1人形机器人双足行走控制

本模块在宇树官方开源仓库 [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) 的基础上复现并封装，无需安装 Isaac Gym 或从头训练模型，直接加载预训练 TorchScript 策略权重（`motion.pt`），在 **MuJoCo** 物理引擎中实时驱动 **宇树 G1（12-DoF）** 人形机器人完成稳定双足行走，并支持遥测记录、曲线可视化与无头模式多视角截图。

## 1. 运行环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10 / 11（亦支持 Linux / macOS） |
| 物理仿真器 | MuJoCo（本机实测 `4.2.0`，最低要求 `>=3.2.0`） |
| Python | 3.10+（本机实测 `3.13.5`） |
| 深度学习框架 | PyTorch CPU 推理（本机实测 `2.12.1+cpu`，无需 CUDA 即可实时运行） |
| 主要依赖 | 见 `src/g1_locomotion/requirements.txt` |
| 硬件要求 | 普通笔记本电脑即可流畅运行（无需大显存） |

## 2. 仓库目录结构

按照 OpenHUTB 仓库规范，代码位于 `src/g1_locomotion/`，在线文档位于 `docs/g1_locomotion/`：

```text
.
├── src/g1_locomotion/                   # 模块源代码
│   ├── main.py                          # 一键运行入口（交互式 3D / 无头验证）
│   ├── controller.py                    # 47 维观测构建、50 Hz 策略推理与 500 Hz PD 控制
│   ├── download_assets.py               # 自动检查并下载 G1 27 个 STL 网格文件
│   ├── plot_walk_log.py                 # 遥测 CSV 绘图脚本（速度/高度/姿态曲线）
│   ├── requirements.txt                 # 依赖清单
│   ├── README.md                        # 快速上手说明
│   ├── config/
│   │   └── g1.yaml                      # 仿真步长、PD 增益、缩放系数与默认速度指令
│   └── assets/
│       ├── motion.pt                    # 预训练 TorchScript 行走策略（约 142 KB）
│       └── g1_description/
│           ├── scene.xml                # MuJoCo 地面与光照场景
│           ├── g1_12dof.xml             # 宇树 G1 12-DoF 机器人 MJCF 模型
│           └── meshes/                  # 27 个 STL 网格（已 .gitignore，首次运行自动下载）
└── docs/
    ├── index.md                         # 文档首页（含本模块入口）
    └── g1_locomotion/
        ├── README.md                    # 本说明文档
        └── image/
            ├── 01_g1_start.png          # 起步阶段（t=0.2s）
            ├── 02_g1_walking_iso.png    # 行走斜视角（t=3.0s）
            ├── 03_g1_walking_side.png   # 行走侧视角（t=6.0s）
            └── 04_walk_curves.png       # 10 秒实测遥测曲线图
```

> 说明：为保持仓库轻量，约 24 MB 的二进制 `.STL` 网格文件未被提交到 Git，而是在首次运行 `main.py` 时由 `download_assets.py` 自动从官方仓库按需拉取到 `meshes/` 目录。

## 3. 快速上手与一键运行

```bash
# 1. 进入模块目录
cd src/g1_locomotion

# 2. 安装依赖（只需一条命令，无需 ROS 或虚幻引擎）
pip install -r requirements.txt

# 3. 一键启动 3D 交互仿真窗口（首次运行自动拉取 STL 网格）
python main.py
```

在弹出的 MuJoCo 3D 窗口中：
- **鼠标左键拖拽**：旋转视角
- **鼠标滚轮**：缩放视角
- **按住 `Ctrl` + 鼠标左键拖拽机器人**：对机身施加外力，直观测试强化学习策略的抗干扰平衡能力
- 退出时自动打印运行摘要并将 50 Hz 遥测数据保存到 `logs/walk_log.csv`

## 4. 运行效果展示

### 起步姿态（t = 0.20 s，x = 0.01 m，z = 0.77 m）

![起步姿态](./image/01_g1_start.png)

### 行走斜视角（t = 3.00 s，x = 1.28 m，z = 0.77 m）

![行走斜视角](./image/02_g1_walking_iso.png)

### 行走侧视角（t = 6.00 s，x = 2.70 m，z = 0.77 m）

![行走侧视角](./image/03_g1_walking_side.png)

### 10 秒实测遥测曲线（速度跟踪 / 骨盆高度 / 躯干姿态角）

![实测遥测曲线](./image/04_walk_curves.png)

## 5. 命令行参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `config/g1.yaml` | YAML 配置文件路径 |
| `--vx` | `0.5` | 目标前向速度（m/s） |
| `--vy` | `0.0` | 目标横向速度（m/s） |
| `--vyaw` | `0.0` | 目标偏航角速度（rad/s） |
| `--duration` | `60.0` | 仿真持续时长（s） |
| `--headless` | 关闭 | 无头模式运行（不弹窗，适合自动验证与截图） |
| `--save-frames` | 无 | 无头模式下保存 3 张关键帧 PNG 到指定目录 |
| `--log-path` | `logs/walk_log.csv` | 遥测 CSV 日志保存路径 |
| `--no-log` | 关闭 | 不写入 CSV 日志 |

常用示例：

```bash
# 无头模式运行 10 秒并导出 3 张多视角截图
python main.py --headless --duration 10 --save-frames ../../docs/g1_locomotion/image

# 根据日志绘制遥测曲线图
python plot_walk_log.py --output ../../docs/g1_locomotion/image/04_walk_curves.png

# 以更高速度运行并微调偏航
python main.py --vx 0.6 --vyaw 0.1 --duration 30
```

## 6. 关键技术原理

本模块采用 **“低频强化学习策略 + 高频底层 PD 控制”** 的双层控制架构：

```mermaid
graph LR
    S[MuJoCo 状态 qpos/qvel] --> O[47维观测向量构建]
    C[速度指令 vx/vy/vyaw + 步态相位] --> O
    O --> P[TorchScript 策略网络 50Hz]
    P --> T[目标关节角 q_target]
    S --> PD[PD 力矩控制器 500Hz]
    T --> PD
    PD --> M[MuJoCo 物理引擎 0.002s]
    M --> S
```

1. **47 维观测向量 `obs`**：
   - `obs[0:3]`：机体系角速度 `ω × 0.25`
   - `obs[3:6]`：重力方向在机体系下的投影 `g`（由四元数 `[w, x, y, z]` 解析得到）
   - `obs[6:9]`：缩放后的目标速度指令 `[vx, vy, vyaw] ⊙ [2.0, 2.0, 0.25]`
   - `obs[9:21]`：12 个腿部关节相对默认站立角的偏差 `q - q_default`
   - `obs[21:33]`：12 个腿部关节角速度 `dq × 0.05`
   - `obs[33:45]`：上一帧策略输出的 12 维动作 `a_{t-1}`
   - `obs[45:47]`：步态周期时钟 `[sin(2πφ), cos(2πφ)]`（周期 `T = 0.8 s`）

2. **动作解码与高频 PD 控制**：
   - 策略每 10 个物理步（`0.002 × 10 = 0.02 s`，即 `50 Hz`）推理一次，输出 12 维动作增量 `a_t`，目标关节角为 `q_target = a_t × 0.25 + q_default`。
   - 底层以 `500 Hz`（每个物理步 `0.002 s`）执行 PD 力矩控制：`τ = Kp ⊙ (q_target - q) - Kd ⊙ dq`，驱动左右腿共 12 个关节（髋俯仰/横滚/偏航、膝、踝俯仰/横滚）。

## 7. 实测数据分析

在默认速度指令 `cmd = (0.50, 0.00, 0.00)` 下执行 10 秒无头仿真（共 5000 个物理步、500 条 50 Hz 遥测记录），实测指标如下：

| 指标 | 实测数值 |
| --- | --- |
| 仿真时长 / 记录数 | 10.00 s / 500 条（50 Hz） |
| 前进位移 `Δx` | 4.589 m |
| 横向偏移 `Δy` | -0.390 m |
| 平均前向速度 `vx` | 0.460 m/s（峰值 0.529 m/s，目标 0.50 m/s） |
| 骨盆高度 `Z` | 均值 0.770 m，范围 `[0.763, 0.791]` m |
| 最大横滚角 `|Roll|` | 4.06° |
| 最大俯仰角 `|Pitch|` | 1.11° |
| 摔倒次数 | 0 次（全程稳定直立行走） |

从实测曲线可见：机器人在起步后约 0.8 s 内迅速加速到目标速度 `0.5 m/s` 附近并呈周期性步态稳态前进；骨盆高度全程稳定在 `0.770 m ± 0.015 m` 范围内，横滚与俯仰摆幅规律且有界，复现效果与官方基准一致。

## 8. 常见问题

- **首次运行下载 STL 网格失败或超时**：国内直连 `raw.githubusercontent.com` 可能较慢，可先开启 Steam++（Watt Toolkit）或其他代理后重新运行 `python download_assets.py`；也可以手动将 `unitreerobotics/unitree_rl_gym` 仓库中 `resources/robots/g1_description/meshes/` 下的对应 `.STL` 文件复制到 `src/g1_locomotion/assets/g1_description/meshes/`。
- **提示 `Image width 1280 > framebuffer width 640`**：`main.py` 已在创建离屏渲染器前自动扩充 `m.vis.global_.offwidth/offheight`，无需手动修改 `scene.xml`。
- **PyTorch 加载 `motion.pt`**：本模块通过 `torch.jit.load(..., map_location="cpu")` 在 CPU 上运行轻量策略网络，无需 GPU / CUDA 环境，避免不同显卡驱动导致的兼容问题。

## 9. 开源来源与参考

- 上游复现仓库：[unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)（BSD-3-Clause）
- 物理仿真引擎：[google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
- 课程候选仓库入口：[MuJoCo Dependents](https://github.com/google-deepmind/mujoco/network/dependents)
