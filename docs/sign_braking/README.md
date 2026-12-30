# 基于 YOLOv8 与 CARLA 的交通标志检测与可靠制动

本模块基于 CARLA 0.9.15、YOLOv8 和 Python 实现。系统生成自车、社会车辆、道路标志牌和车载 RGB 相机，通过航点转向、YOLO 目标检测、标志牌空间距离、红绿灯状态和车辆控制指令，形成“感知—决策—控制”的完整仿真闭环。

## 1. 运行环境

| 项目 | 版本或说明 |
| --- | --- |
| 操作系统 | Windows 10/11，已在 Windows 环境验证 |
| 仿真器 | CARLA 0.9.15 |
| Python | 3.8.10；也可使用与 CARLA Python wheel 匹配的 3.7–3.10 版本 |
| 主要依赖 | `carla==0.9.15`、`pygame==2.6.1`、`numpy==1.24.4`、`torch==2.4.1+cpu`、`torchvision==0.19.1+cpu`、`ultralytics==8.4.254` |
| 模型 | YOLOv8n，权重位于 `src/sign_braking/models/yolov8n.pt`，约 6.2 MB |
| 硬件 | 建议 16 GB 以上内存；有 NVIDIA GPU 时可使用 CUDA 版 PyTorch 提高推理速度 |

CARLA 模拟器本体、压缩包和运行日志未纳入 Gallery 仓库，需要按课程要求单独下载。

## 2. 仓库目录结构

```text
src/sign_braking/
├── main.py              # 统一运行入口
├── main.bat             # Windows 一键启动脚本
├── requirements.txt     # 已验证依赖版本
└── models/
    └── yolov8n.pt       # YOLOv8n 权重

docs/sign_braking/
├── README.md           # 本页面
└── image/
    ├── 01_driver_view.png
    ├── 02_detected_vehicle.png
    ├── 03_spectator_view.png
    └── 04_vehicle_test.png
```

## 3. 安装与启动

### 3.1 启动 CARLA 服务端

```powershell
cd "$env:USERPROFILE\Desktop\carla\CARLA_0.9.15\WindowsNoEditor"
.\CarlaUE4.exe -windowed -ResX=1280 -ResY=720 -quality-level=Low
```

首次启动可能需要 40–60 秒加载地图。CARLA 窗口保持打开，不要关闭。

### 3.2 创建 Python 环境

```powershell
cd C:\path\to\gallery
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r src\sign_braking\requirements.txt
```

如果使用 NVIDIA GPU，可先安装 CUDA 版 PyTorch，再安装其余依赖：

```powershell
python -m pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 `
  --index-url https://download.pytorch.org/whl/cu121

python -m pip install carla==0.9.15 pygame==2.6.1 numpy==1.24.4 ultralytics==8.4.254
```

### 3.3 运行模块

```powershell
cd src\sign_braking
python main.py
```

Windows 也可以直接运行：

```text
src/sign_braking/main.bat
```

`main.bat` 会尝试激活上级目录中的 `.venv`，并在 CARLA 未运行时尝试启动默认路径下的 `CarlaUE4.exe`。

常用参数：

```powershell
python main.py --host 127.0.0.1 --port 2000 --duration 180
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--host` | `localhost` | CARLA 服务地址 |
| `--port` | `2000` | CARLA RPC 端口 |
| `--duration` | `120` | 仿真运行时长，单位秒 |

## 4. 运行流程

1. 连接 CARLA；首次连接失败时最多等待 120 秒。
2. 在当前地图出生点附近生成 8 个道路标志牌作为交通标志替代物。
3. 生成特斯拉 Model 3 自车、10 辆自动驾驶社会车辆和车载 RGB 相机。
4. 将 CARLA 图像转换为 NumPy 数组并送入 YOLOv8。
5. 根据车辆位置和前方航点计算转向角。
6. 综合红灯状态、当前车速、前方标志牌距离和 YOLO 检测结果生成制动决策。
7. 每个控制周期只下发一次 `VehicleControl`，刹车力度随车速和剩余距离变化，避免油门覆盖刹车。
8. 到达运行时长、用户按 `Esc` 或关闭 Pygame 窗口后，清理所有生成的 actor。

## 5. 控制逻辑

### 5.1 转向控制

程序取车辆当前位置对应的道路航点，并选择前方约 2 米的航点作为目标。通过车辆前向向量和目标方向的夹角计算转向角：

```python
direction = target_location - vehicle_location
angle = math.acos(
    dot / (norm_forward * norm_direction + 1e-5)
)
```

再将角度限制在 `[-1, 1]` 后作为 `steer` 输入。

### 5.2 制动条件

满足以下任一条件时进入制动状态：

- 车辆前方交通灯为红灯；
- 前方最近标志牌进入按当前车速计算的安全制动距离；
- YOLO 检测到类别为 `stop sign`、置信度大于 0.5 的目标。

动态制动距离采用简化公式：

```text
安全距离 = 2.5 m
舒适减速度 = 3.0 m/s²
制动触发距离 = 安全距离 + 车速² / (2 × 舒适减速度)
```

触发距离限制在 `5–22 m`。制动后，程序根据剩余距离和当前速度估算所需减速度，并把刹车输入限制在 `0.2–1.0`：距离越近、速度越高，刹车力度越大。

核心判断如下：

```python
speed = get_vehicle_speed(vehicle)
distance = nearest_sign_ahead(vehicle, signs)
threshold = adaptive_stop_distance(speed)

if distance < threshold:
    brake_value = brake_input_for_distance(speed, distance)
    reason = "sign {:.1f} m ahead, threshold {:.1f} m".format(
        distance, threshold)
```

红灯和 YOLO 停车标志使用独立的紧急制动力度，最低为 `0.45`，高速时可达到 `1.0`。

### 5.3 单帧控制指令

原始版本可能在同一帧先设置油门，再设置刹车，导致刹车被覆盖。当前版本每个周期只构造一次控制对象，并写入渐进刹车力度：

```python
control = carla.VehicleControl()
control.steer = steer

if brake:
    control.throttle = 0.0
    control.brake = brake_value
else:
    control.throttle = 0.5
    control.brake = 0.0

vehicle.apply_control(control)
```

## 6. 运行效果图

驾驶员视角：

![驾驶员视角](./image/01_driver_view.png)

车辆检测视角：

![车辆检测视角](./image/02_detected_vehicle.png)

旁观视角：

![旁观视角](./image/03_spectator_view.png)

车辆运行测试：

![车辆运行测试](./image/04_vehicle_test.png)

## 7. 实测结果

在 CARLA 0.9.15 中运行可靠刹车版本时，车辆能够沿道路行驶，并在前方标志牌接近时持续减速。一次实测的终端输出为：

```text
[DRIVE] cruising (speed 0.0 km/h)
[BRAKE] sign 14.4 m ahead (speed 42.4 km/h)
[BRAKE] sign 11.9 m ahead (speed 39.6 km/h)
[BRAKE] sign  7.5 m ahead (speed 26.7 km/h)
[BRAKE] sign  5.4 m ahead (speed  7.9 km/h)
[BRAKE] sign  5.3 m ahead (speed  0.6 km/h)
```

红灯判断也能够触发制动逻辑。运行结束后，脚本会尝试销毁车辆、相机、交通参与者和标志牌。

加入动态制动距离后，终端会同时输出触发阈值和刹车百分比：

```text
[BRAKE] sign 21.8 m ahead, threshold 22.0 m
(speed 39.9 km/h, brake 40%)

[BRAKE] sign 15.0 m ahead, threshold 15.1 m
(speed 31.0 km/h, brake 38%)

[BRAKE] traffic light RED
(speed 24.5 km/h, brake 86%)
```

## 8. 相对原始项目的修改

1. **替换不可用的标志牌蓝图。**  
   当前 CARLA 0.9.15 蓝图库中未找到 `static.prop.stop` 和 `static.prop.speedlimit.*`，因此使用 `streetsign`、`streetsign01`、`streetsign04` 和 `busstop` 等现有道具作为替代。

2. **增加基于空间距离的制动判据。**  
   YOLOv8n 是 COCO 通用模型，在 CARLA 合成画面上的 STOP 标志检出不稳定。当前版本保留 YOLO 输出，但主要使用前方标志牌距离和红灯状态控制车辆。

3. **修复控制指令覆盖问题。**  
   每个控制周期只下发一次 `VehicleControl`，制动时油门归零，避免油门指令覆盖刹车。

4. **增加道路尽头保护。**  
   当 `waypoint.next(2.0)` 返回空列表时跳过本帧转向更新，避免索引错误。

5. **修复交通灯 API。**  
   将不存在的 `get_traffic_light_state()` 改为 `get_traffic_light()`，并读取 `carla.TrafficLightState.Red`。

6. **统一运行入口和路径查找。**  
   模型路径优先读取 `YOLO_MODEL_PATH`，其次查找模块内 `models/yolov8n.pt`，并兼容旧项目目录。CARLA 连接支持等待重试，运行时长和连接参数可通过命令行传入。

7. **增加车速自适应制动。**  
   固定 `15 m` 阈值升级为随车速变化的制动距离，并根据剩余距离和所需减速度调整刹车输入，减少低速过早刹车和高速制动余量不足的问题。

## 9. 已知限制

- 替代标志牌不是真实 STOP 标志资产，视觉语义与交通标志不完全一致。
- YOLOv8n 不能读取限速牌中的数字，因此当前版本没有完整的限速值 OCR 控制。
- CPU 模式下推理较慢，实际帧率可能约为 3–5 FPS。
- 不同地图的道路、出生点和道具数量可能影响生成结果。
- 若异常退出导致 actor 残留，需要重启 CARLA 或手动清理场景。

## 10. 后续改进

- 使用真实交通标志数据集训练或微调检测模型。
- 当前已加入基于车速、距离和简化减速度模型的纵向控制；后续可接入 PID、ACC 或车辆真实加速度反馈，并增加 OCR 限速识别。
- 增加 CSV/JSON 日志，记录时间、车速、目标距离、刹车状态、YOLO 类别和置信度。
- 增加连续运行录屏、统计图表和多场景对比实验。
- 若扩展到无人机或空地协同，应拆分到独立模块，例如 `vehicle_tracking` 或 `drone_following`，避免模块名过于宽泛。

## 11. 来源与代码

- 原始项目：[Akhila-ch-40/Maintaining-Sign-Boards](https://github.com/Akhila-ch-40/Maintaining-Sign-Boards)
- 本模块源码：[`src/sign_braking/main.py`](../../src/sign_braking/main.py)
- 课程要求的模块名为两个英文单词并使用下划线分隔，因此统一命名为 `sign_braking`。
