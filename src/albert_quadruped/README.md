# 微型四足机器人 Albert 步态控制（MuJoCo + PPO）

本模块基于开源项目 [thinking0things/AlbertPro](https://github.com/thinking0things/AlbertPro)（MIT License）的机器人模型与预训练 PPO 策略权重，在 Windows 下整理为独立可运行的 MuJoCo 仿真入口。仓库已自带模型、网格和权重文件（合计约 620 KB），安装依赖后可直接离线运行，无需自行训练。

完整原理、实测数据与运行截图见在线文档：[docs/albert_quadruped/README.md](../../docs/albert_quadruped/README.md)。

## 快速运行

```bash
cd src/albert_quadruped
pip install -r requirements.txt
python main.py
```

默认执行将打开 MuJoCo 3D 窗口，持续仿真 10 秒，结束后在终端打印摘要，并把 100 Hz 遥测数据保存到 `logs/gait_log.csv`。

## 常用命令行参数

```bash
# 无头模式跑 10 秒并验证数值摘要
python main.py --headless --duration 10

# 无头模式导出 3 张 1280x720 多视角截图
python main.py --headless --duration 10 --save-frames ../../docs/albert_quadruped/image

# 调整地面滑动摩擦系数（默认 0.80），且不写日志
python main.py --headless --duration 10 --friction 0.2 --no-log

# 指定 XML 中内置的固定或跟踪相机名称
python main.py --headless --duration 10 --camera follow_cam --save-frames logs/frames
```

## 目录说明

- `main.py`：统一仿真入口，支持交互式 3D 窗口、无头离屏渲染、地面摩擦系数覆盖与 CSV 遥测导出
- `controller.py`：24 维状态构建、CPU 确定性 PPO 推理、二阶增量（`ΔΔθ`）动作积分、500 Hz 物理步进与跌倒检测
- `requirements.txt`：最小运行依赖（`mujoco`、`torch`、`numpy`、`Pillow`）
- `assets/dog.xml`：Albert 8 自由度四足机器人 MuJoCo MJCF 描述文件
- `assets/meshes/`：躯干与大小腿 3 个 `.stl` 网格文件（共约 305 KB）
- `assets/parallel_ppo_best.pth`：预训练 PPO 策略权重（约 302 KB，推理时使用 `weights_only=True` 安全加载）
- `assets/LICENSE_AlbertPro.txt`：上游项目原始 MIT 许可证副本

## 开源归属

- 机器人模型、STL 网格与预训练策略权重：[thinking0things/AlbertPro](https://github.com/thinking0things/AlbertPro)（MIT License, Copyright (c) 2026 Cristiano Capone）
- 物理仿真引擎：[google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
