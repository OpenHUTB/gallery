# 基于强化学习与多模态感知的自适应巡航控制（ACC）

本模块基于 CARLA 仿真器（兼容 **CARLA 0.9.13** 与 **0.9.15**）、**PPO 强化学习策略**、**语义分割 CNN 特征提取**、**YOLOv8 目标检测** 与 **Ultra-Fast Lane Detection（UFLD）车道线检测** 实现端到端自适应巡航控制（Adaptive Cruise Control, ACC）。系统在同步仿真模式下自动生成前车与自车，实时融合语义感知特征与距离平滑滤波控制油门、刹车和转向，并可视化输出多模态检测画面。

## 1. 运行环境

| 项目 | 版本或说明 |
| --- | --- |
| 操作系统 | Ubuntu 20.04 / Linux（已实测通过；亦兼容 Windows） |
| 仿真器 | CARLA 0.9.13（已实测）或 CARLA 0.9.15 |
| Python | 3.8.10（与 CARLA 0.9.13 `cp38` wheel 匹配） |
| 主要依赖 | `carla==0.9.13`、`torch>=2.1.0`、`torchvision>=0.16.0`、`gymnasium==0.29.1`、`stable-baselines3==2.3.2`、`ultralytics==8.3.110`、`h5py==3.11.0`、`opencv-python`、`scipy` |
| 模型权重 | 内置 `ppo_acc_500000.zip`（1.7 MB）、`model_saved_from_CNN.h5`（1.8 MB）、`yolov8n.pt`（6.2 MB）；可选 `culane_18.pth`（170 MB，不纳入 Git，通过脚本下载） |
| 硬件 | 建议配备 NVIDIA GPU（已于 RTX 4060 Laptop 8 GB 显存实测流畅运行） |

> 说明：CARLA 仿真器本体及约 170 MB 的 UFLD 车道线权重 `culane_18.pth` 未纳入 Gallery 仓库。未下载 `culane_18.pth` 时程序会自动跳过车道线叠加层并正常运行。

## 2. 仓库目录结构

按照 OpenHUTB Gallery 仓库规范，代码位于 `src/adaptive_cruise/`，在线文档位于 `docs/adaptive_cruise/`：

```text
src/adaptive_cruise/
├── main.py                      # 统一推理与可视化入口
├── environment.py               # CARLA Gym 自定义环境（兼容 0.9.13 / 0.9.15 + PyTorch CNN 推理）
├── lane_detector.py             # UFLD 车道线检测与 CULane 后处理
├── download_weights.py          # 可选：自动下载 170 MB culane_18.pth 权重
├── evaluate.py                  # RL 控制指标评估（跟车距离误差、转向/油门冲击度）
├── train.py                     # PPO 策略训练脚本
├── run.sh                       # Linux 一键启动脚本
├── requirements.txt             # 已验证依赖清单
├── .gitignore                   # 忽略日志与大权重 culane_18.pth
├── README.md                    # 快速入口说明
├── ufld/                        # UFLD 推理所需精简网络与配置代码
│   ├── model/                   # ResNet-18 Backbone 与 parsingNet
│   ├── configs/culane.py        # CULane 网格参数配置
│   ├── data/constant.py         # CULane row anchors 定义
│   └── utils/visualization.py   # 车道线坐标缩放与绘制
└── models/
    ├── model_saved_from_CNN.h5  # 语义特征提取 CNN（1.8 MB）
    ├── ppo_acc_500000.zip       # 预训练 PPO 策略模型（1.7 MB）
    └── yolov8n.pt               # YOLOv8n 目标检测权重（6.2 MB）

docs/adaptive_cruise/
├── README.md                    # 本说明文档
└── image/
    ├── 01_yolo_detection.jpg    # YOLOv8 目标检测示例
    ├── 02_ufld_lanes.png        # UFLD 车道线检测示例
    ├── 03_semantic_camera.png   # CARLA 0.9.13 语义分割相机画面
    └── 04_acc_combined_view.png # CARLA 0.9.13 综合感知与 ACC 叠加密集画面
```

## 3. 安装与启动

### 3.1 启动 CARLA 0.9.13 服务端

```bash
/home/yume/CARLA_0.9.13/CarlaUE4.sh -quality-level=Low -ResX=960 -ResY=540 -nosound -world-port=2000
```

等待 CARLA 窗口加载完成并保持打开状态。

### 3.2 安装 Python 依赖

建议使用与 CARLA 0.9.13 匹配的 Python 3.8 虚拟环境：

```bash
# 1. 安装 CARLA 0.9.13 Python wheel（路径按本机安装目录调整）
pip install /path/to/CARLA_0.9.13/PythonAPI/carla/dist/carla-0.9.13-cp38-cp38-manylinux_2_27_x86_64.whl

# 2. 安装模块依赖
cd src/adaptive_cruise
pip install -r requirements.txt
```

### 3.3 （可选）下载 UFLD 车道线检测权重

如需开启车道线叠加显示，运行以下命令自动下载 `culane_18.pth`（约 170 MB）到 `src/adaptive_cruise/models/culane_18.pth`：

```bash
python download_weights.py
```

也可以手动下载后放入 `src/adaptive_cruise/models/culane_18.pth`：
- Google Drive：[culane_18.pth](https://drive.google.com/file/d/1zXBRTw50WOzvUp6XKsi8Zrk3MUC3uFuq/view?usp=sharing)
- 百度网盘：[culane_18.pth](https://pan.baidu.com/s/19Ig0TrV8MfmFTyCvbSa4ag)（提取码：`w9tw`）

### 3.4 运行模块

```bash
cd src/adaptive_cruise
bash run.sh
```

或直接通过 Python 运行并传入自定义参数：

```bash
python main.py --host localhost --port 2000 --duration 300
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--host` | `localhost` | CARLA 服务端地址 |
| `--port` | `2000` | CARLA RPC 端口 |
| `--model` | `models/ppo_acc_500000.zip` | 预训练 PPO 模型路径 |
| `--yolo` | `models/yolov8n.pt` | YOLOv8 权重路径 |
| `--lane-weights` | `models/culane_18.pth` | 可选 UFLD 权重路径 |
| `--duration` | `600` | 运行时长（秒） |
| `--no-render` | 关闭 | 关闭 OpenCV 预览窗口 |
| `--save-frames` | 无 | 将实测语义图与综合画面截图保存到指定目录 |

选中任意 OpenCV 预览窗口按 **`q`** 键即可安全退出并自动恢复 CARLA 异步模式。

## 4. 系统架构与语义感知原理

```mermaid
graph LR
    C[CARLA 0.9.13 同步仿真] -->|语义分割相机 320x240| S[CityScapes 调色板裁剪 120x288]
    S -->|PyTorch CNN 编码器| F[7x18x8 语义特征张量]
    F --> PPO[PPO 策略网络]
    C -->|自车/前车速度与车距| ACC[低通滤波 + 平滑 ACC 纵向控制]
    PPO -->|离散转向 + 刹车干预| CTRL[VehicleControl 下发]
    ACC -->|油门/刹车指令| CTRL
    CTRL --> C
    C -->|RGB 相机 320x240| YOLO[YOLOv8 目标检测]
    C -->|RGB 相机 320x240| UFLD[UFLD 车道线检测]
    YOLO --> VIS[OpenCV 综合可视化窗口]
    UFLD --> VIS
```

1. **语义分割与 CNN 特征编码**：
   - 车载 `sensor.camera.semantic_segmentation` 通过 `CityScapesPalette` 将路面、车辆、车道线、人行道等类别映射为彩色语义图，实时显示在 `Sem Camera` 窗口。
   - 程序截取画面下半部 50% × 中间 90%（`120×288×3`）的前方道路区域，送入 5 层 CNN（4×Conv2D/MaxPool + 1×Dense）压缩为 `(7, 18, 8)` 特征张量作为 PPO 观测输入。
2. **RL 转向与 ACC 纵向协同控制**：
   - PPO 输出 `MultiDiscrete([9, 3])` 动作：9 档离散转向角（`[-0.9, 0.9]`）与 3 档刹车干预（沿用 ACC / 轻刹 / 全刹）。
   - ACC 控制器对前车距离做一阶低通滤波（`alpha = 0.3`），依据 2 秒安全车距规则平滑调整油门与刹车（限制单步最大变化率），避免频繁急加减速。
3. **视觉叠加层**：
   - 在原始 RGB 帧上并行执行 YOLOv8 车辆/行人检测与 UFLD 车道线检测，并叠加车速、目标车速与实时跟车距离。

## 5. 运行效果图

### YOLOv8 目标检测

![YOLOv8 目标检测](./image/01_yolo_detection.jpg)

### UFLD 车道线检测

![UFLD 车道线检测](./image/02_ufld_lanes.png)

### CARLA 0.9.13 语义分割相机（`Sem Camera`）

![CARLA 0.9.13 语义分割画面](./image/03_semantic_camera.png)

### CARLA 0.9.13 综合感知与 ACC 实时跟车画面

![CARLA 0.9.13 综合感知画面](./image/04_acc_combined_view.png)

## 6. 实测结果

在 Ubuntu Linux + CARLA 0.9.13（`Town10HD_Opt` 地图，RTX 4060 GPU）下运行 `main.py`，实测日志摘录如下：

```text
[INFO] Loaded CNN feature extractor via PyTorch (cuda): .../models/model_saved_from_CNN.h5
[INFO] Lead vehicle spawned at 20m with speed 21.90 km/h
[INFO] LaneDetector using device: cuda
[INFO] Lane detector initialized successfully.
[INFO] YOLO detector initialized (cuda): .../models/yolov8n.pt
[DISTANCE] Ego-to-Lead: 19.68 meters
[DETECTED] {'car': 1}
[ACC] Estimated distance to vehicle ahead: 28.39m
steer input from model: 0.05
ACC: Speed=29km/h, Distance=19.7m, RelSpeed=-0.5m/s, Throttle=0.30, Brake=0.00
[INFO] Episode ended. Total reward: 170.00
```

## 7. 相对原始项目的修改

1. **向下兼容 CARLA 0.9.13**：原项目依赖 CARLA 0.9.14+ 新增的 `TrafficManager.set_desired_speed()`；现改为自动检测接口并在 0.9.13 中通过 `vehicle_percentage_speed_difference()` 换算目标车速，同时兼容 0.9.13 与 0.9.15。
2. **修复同步模式生成与清理缺陷**：补齐 `synchronous_mode` 与 `fixed_delta_seconds=0.05` 设置；在生成自车后立即 `world.tick()` 避免坐标停留在 `(0, 0, 0)`；改用 `waypoint.next()` 在自车正前方稳定生成前车；退出时通过 `close()` 安全销毁传感器与车辆并恢复异步模式。
3. **移除对 TensorFlow 的强制依赖**：编写等价的 `PyTorchSemanticCNN` 直接通过 `h5py` 读取 `model_saved_from_CNN.h5`（与 TensorFlow 2.5 输出误差 `< 2e-5`），避免 TensorFlow 抢占显存及 CUDA 11/12 冲突。
4. **修复跨 Python/SB3 版本模型加载与路径硬编码**：为 `PPO.load` 增加 `custom_objects` 兼容 Python 3.8 + SB3 2.3.2；移除原代码中的 Windows 绝对路径与不存在的 `vehicle_setup` 导入。
5. **修复 UFLD 车道线解码**：对齐官方 `demo.py` 的 `module.` 权重前缀处理、`strict=False` 加载、`culane_row_anchor` 行锚点与背景类屏蔽逻辑，且在原始无框 RGB 图上推理。

## 8. 已知限制

- 预训练 PPO 策略在原项目训练环境中收敛，在复杂交叉路口或强弯道场景下可能出现车道偏离并触发回合重置。
- UFLD 预训练权重基于真实道路 CULane 数据集，在 CARLA 仿真光照或无标线路段可能存在偶发漏检。
- 若脚本被强制中止（如 `kill -9`）而未执行 `close()`，CARLA 可能停留在同步模式导致下次连接超时，此时重启 CARLA 即可恢复。

## 9. 开源来源与代码

- 基础框架参考：[vadim7s/SelfDrive](https://github.com/vadim7s/SelfDrive)
- 车道线检测上游：[cfzd/Ultra-Fast-Lane-Detection](https://github.com/cfzd/Ultra-Fast-Lane-Detection)
- 目标检测上游：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- 本模块源码：[`src/adaptive_cruise/main.py`](../../src/adaptive_cruise/main.py)
