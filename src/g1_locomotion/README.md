# 宇树 G1 人形机器人强化学习双足行走控制（MuJoCo）

本模块基于宇树官方开源仓库 [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) 复现并封装，无需安装 Isaac Gym 或自行训练，直接加载预训练策略权重 `assets/motion.pt` 即可在 MuJoCo 中实时运行宇树 G1（12-DoF）双足行走仿真。

> 完整原理、实测数据与效果图说明请查看在线文档：[docs/g1_locomotion/README.md](../../docs/g1_locomotion/README.md)。

## 快速开始

```bash
cd src/g1_locomotion
pip install -r requirements.txt
python main.py
```

首次运行 `main.py` 时，若 `assets/g1_description/meshes/` 中缺少 `.STL` 网格文件，`download_assets.py` 会自动从 GitHub 下载所需的 27 个文件（共约 24 MB，国内网络可先开启 Steam++ / Watt Toolkit 或代理）。

## 常用命令行参数

```bash
# 自定义目标速度与仿真时长（单位：m/s, rad/s, s）
python main.py --vx 0.6 --vy 0.0 --vyaw 0.2 --duration 30

# 无头模式运行并导出 3 张关键帧截图
python main.py --headless --duration 10 --save-frames ../../docs/g1_locomotion/image

# 生成行走曲线图（读取 logs/walk_log.csv）
python plot_walk_log.py --output ../../docs/g1_locomotion/image/04_walk_curves.png
```

## 目录说明

- `main.py`：一键仿真入口（支持交互式 3D 窗口与 `--headless` 无头模式）
- `controller.py`：47 维观测构建、50 Hz 策略推理与 500 Hz PD 力矩控制
- `download_assets.py`：自动检查并下载 G1 12-DoF 所需的 27 个 STL 网格
- `plot_walk_log.py`：遥测日志可视化脚本
- `config/g1.yaml`：机器人控制与仿真参数配置
- `assets/motion.pt`：预训练 TorchScript 行走策略权重（约 142 KB）
- `assets/g1_description/`：MuJoCo 场景与机器人 XML 描述文件（`meshes/*.STL` 由 `.gitignore` 忽略，首次运行自动拉取）

## 开源来源

- 策略权重、控制参数与机器人模型：[unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)（BSD-3-Clause）
- 物理仿真引擎：[google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
