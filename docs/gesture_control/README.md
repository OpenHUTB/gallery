# 基于 MediaPipe 手势识别的 AirSim 无人机手势控制

本模块在开源项目 [chwee/AutonomusDroneHandGestureProject](https://github.com/chwee/AutonomusDroneHandGestureProject) 的基础上复现并改进，使用摄像头实时识别右手手势，通过 AirSim Python API 控制 Blocks 场景中的多旋翼无人机完成起飞、悬停、升降、平移与旋转。

## 1. 运行环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10 / 11 |
| 仿真器 | AirSim 1.8.1（学校定制版 `Blocks` 场景，`run.bat` / `.exe` 启动） |
| Python | 3.10（推荐，MediaPipe 0.10.20 需要 3.9+） |
| 主要依赖 | 见 `src/gesture_control/requirements.txt` |
| 硬件 | 普通笔记本摄像头 + 独立显卡（建议 4 GB 显存以上） |

## 2. 仓库目录结构

按照仓库约定，代码位于 `src/`，文档位于 `docs/`：

```text
.
├── src/gesture_control/             # 模块源代码
│   ├── main.py                      # 一键运行入口
│   ├── airsim_controller.py         # AirSim 飞行控制与手势指令映射
│   ├── KeyController.py             # 键盘备用控制（pynput）
│   ├── requirements.txt             # 依赖版本清单
│   ├── airsim_functions/orbit.py    # 原项目的绕飞辅助模块
│   ├── utils/cvfpscalc.py           # FPS 计算
│   └── model/
│       ├── keypoint_classifier/     # 21 点手势分类 TFLite 模型与标签
│       └── point_history_classifier/# 指尖轨迹（顺/逆时针）TFLite 模型与标签
└── docs/
    ├── index.md                     # 文档首页（含本模块入口）
    └── gesture_control/             # 本模块在线文档，与 src 下文件夹同名
        ├── README.md                # 本说明文档
        └── image/                   # 运行效果图
```

## 3. 安装步骤

1. 启动学校提供的 AirSim 1.8.1 `Blocks` 场景，等待左上角出现 `Asset database ready!`。
2. 准备 Python 3.10 虚拟环境并安装依赖：

   ```bash
   python -m venv .venv
   .venv\Scripts\activate.bat
   pip install -r requirements.txt
   ```

3. 准备 `airsim` Python 客户端（二选一）：
   - 使用学校解压目录自带的 `PythonClient/airsim` 文件夹，将其放在 `src/` 同级或 `src/gesture_control/` 的上一级目录；
   - 或将 `airsim` 客户端文件夹复制到 `AIRSIM_CLIENT_PATH` 指定的位置。
   
   `main.py` 会自动查找 `airsim` 客户端，无需额外设置 `PYTHONPATH`。

## 4. 运行方法

保持 AirSim 窗口开启，在 `src/gesture_control/` 目录下执行：

```bash
python main.py
```

程序会依次完成：连接 AirSim → 起飞 → 爬升至安全悬停高度（默认 2 m）→ 转向空旷方向（默认 yaw 180°）→ 打开摄像头并弹出 `Hand Gesture Recognition` 窗口。按 **ESC** 退出，程序自动悬停并释放 API 控制。

可选参数：

```bash
python main.py --device 0 --hover-altitude 2.0 --initial-yaw 180 --max-velocity 8 --max-altitude 8 --max-radius 15
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--device` | 0 | 摄像头编号 |
| `--hover-altitude` | 2.0 | 起飞后爬升高度（m） |
| `--initial-yaw` | 180.0 | 起飞后转向角度（°），设为 0 可关闭 |
| `--max-velocity` | 8.0 | 水平速度上限（m/s） |
| `--max-altitude` | 8.0 | 最大飞行高度（m） |
| `--max-radius` | 15.0 | 最大水平飞行半径（m） |
| `--vote-window` | 5 | 手势多数表决窗口帧数 |
| `--lost-hover-delay` | 2.0 | 连续无手超过该秒数自动悬停，设为 0 关闭 |

## 5. 手势对照表

模型使用**右手**的 21 个关键点训练，请右手手掌正对摄像头、距离 30~50 cm、保持光线充足。

| ID | 手势 | 动作要领 | 无人机响应 |
| --- | --- | --- | --- |
| 0 | Stop | 四指微弯的「停」手势（参见原仓库 README 示例图） | 速度归零、悬停 |
| 1 | Up | 仅食指竖直向上 | 以 1.2 m/s 持续上升 |
| 2 | Down | 仅食指竖直向下 | 以 1.2 m/s 持续下降 |
| 3 | Left | 食指水平朝左 | 向左平移 |
| 4 | Right | 食指水平朝右 | 向右平移 |
| 5 | Front | 五指张开朝镜头前推 | 向前加速 |
| 6 | Back | 五指微曲回收 | 向后减速 |
| 7 | Pointer | 食指伸出并画圈 | 顺时针 / 逆时针旋转 |

> 识别窗口左上角显示 `Hand Gesture: xxx` 即表示分类成功；`Pointer` 状态下还会显示 `Finger history: Clockwise / Anticlockwise` 及绿色指尖轨迹。

## 6. 运行效果图

环境连通（命令行与 AirSim 握手成功）：

![环境连通](./image/01_environment.jpg)

Stop 手势悬停（`Right hand:Stop` + 21 点骨架）：

![Stop 悬停](./image/02_stop.png)

Up 手势上升（`Right hand:Up`）：

![Up 上升](./image/03_up.png)

Pointer 画圈旋转（`Right hand:Pointer` + 绿色指尖轨迹）：

![Pointer 旋转](./image/04_pointer_rotate.png)

手势丢失超时保护触发（画面红字 `LOST: HOVERING`，无人机悬停）：

![手势丢失超时保护](./image/05_lost_hover.png)

## 7. 相对原仓库的改进

1. **统一入口与路径自适应**：以 `main.py` 一键运行，模型、标签均按 `__file__` 定位，不再依赖当前工作目录或外部 `PYTHONPATH`。
2. **手势多数表决防抖**：对最近 `W` 帧分类结果取众数 `g_t = mode(g_{t-W+1}, ..., g_t)`，抑制单帧误识别造成的速度突变。
3. **安全飞行包络**：起飞后先爬升到 2 m 并转向空旷方向（使用与手势控制一致的 `moveByVelocityZAsync` 速度接口，规避学校定制版位置控制器偶发不响应的问题），避免贴地碰撞与正面撞墙；飞行中限制水平速度 `v = clip(v + Δv, -v_max, v_max)`，当离地高度超过 `h_max` 或水平半径超过 `r_max` 时自动覆盖为 `Stop` 指令悬停，并在画面显示 `SAFETY LIMIT` 提示。
4. **控制器缺陷修复**：修正原 `airsim_controller.py` 中 `current_y_vel` 误取 `x_val` 导致左右轴速度错误的问题；`np.math.pi` 改为 `math.pi`；退出时先 `hoverAsync()` 再释放 API 控制。
5. **运行信息可视化**：实时显示 FPS、手势名、指尖轨迹和安全状态；退出时打印飞行时长、安全干预次数与最终坐标。
6. **手势丢失超时保护**：无手时间超过 `--lost-hover-delay`（默认 2.0 s）时调用 `cancelLastTask()` + `hoverAsync()` 让无人机悬停，画面显示红字 `LOST: HOVERING`；重新识别到手后自动恢复控制，避免手离开镜头后飞机继续漂移。
7. **帧率解耦的速度平滑**：把原代码每帧固定 `+1 m/s` 的阶跃加速改为基于真实时间间隔 `Δt` 的一阶响应与加速度限幅，在 15 FPS 与 60 FPS 下得到一致的速度曲线，飞行更平顺。

## 8. 关键原理

- **手部关键点归一化**：以手腕关键点 `p_0` 为基准，将 21 个点转换为相对坐标后按最大绝对分量归一化：

  `p'_i = (p_i - p_0) / max_j(max(|x_j - x_0|, |y_j - y_0|))`

  得到 42 维特征输入 `keypoint_classifier.tflite`，输出 8 类静态手势。
- **指尖轨迹分类**：连续 16 帧记录食指指尖坐标，同样转为相对归一化坐标构成 32 维特征，输入 `point_history_classifier.tflite` 判断顺/逆时针旋转。
- **速度控制**：每帧间隔 `Δt = t_k - t_{k-1}`（钳制到 0.01~0.2 s），先由手势给出目标速度 `v*`，再做一阶响应并按加速度上限限幅：

  `α = Δt / (τ + Δt)`，`Δv = clip(α(v* - v_{k-1}), -a·Δt, a·Δt)`，`v_k = v_{k-1} + Δv`

  其中 `τ = 0.12 s`、水平 `a = 4.0 m/s²`、垂直 `a = 2.0 m/s²`。AirSim 的 Z 轴向下为正，故上升时目标垂直速度为 `-1.2 m/s`，换算成短周期目标高度 `z_target = z + v_z·T`（`T = 0.1 s`）后调用 `moveByVelocityZAsync(vx, vy, z_target, T, MaxDegreeOfFreedom, YawMode(True, yaw))`。这样加速度只与真实时间有关，不受摄像头帧率波动影响。

- **手势丢失判定**：记录最近一次检测到手的时间 `t_last`，若 `t - t_last ≥ T_lost` 则进入悬停状态且不再下发手势速度；检测到手时重置 `t_last` 并退出悬停状态。

## 9. 常见问题

- **始终识别为 `Back`**：模型只用右手训练，请切换为右手并正对镜头。
- **`No module named 'airsim'`**：确认已把学校目录中的 `airsim` 客户端文件夹放到 `src/` 同级或 `src/gesture_control/` 上一级目录，或安装 `msgpack==0.6.2`、`msgpack-rpc-python==0.4.1` 后使用官方客户端。
- **Windows + Python 3.10 下 `MultirotorClient()` 报 `PeriodicCallback` / `io_loop` 参数错误**：旧版 `msgpackrpc` 与 tornado 5 接口不一致，需将 `msgpackrpc/loop.py` 中 `PeriodicCallback(callback, callback_time, self._ioloop)` 改为 `PeriodicCallback(callback, callback_time)`，并将 `msgpackrpc/transport/tcp.py` 中 `IOStream(..., io_loop=...)` 的 `io_loop` 参数去掉；同时设置 asyncio WindowsSelectorEventLoop 策略。
- **起飞后撞墙**：调整 `--initial-yaw` 或按 AirSim 窗口 `Backspace` 重置场景后重新运行。
- **飞机起飞后不响应移动指令**：多次重置后学校版 AirSim 的位置控制器可能失效，关闭并重新打开模拟器窗口即可恢复；本模块已改用速度接口并加入高度校验重试。

## 10. 来源

- 原项目：[chwee/AutonomusDroneHandGestureProject](https://github.com/chwee/AutonomusDroneHandGestureProject)
- 候选题目列表：[OpenHUTB AirSim 使用项目](https://openhutb.github.io/air_doc/third/used_by/)
- 仿真环境：[Microsoft AirSim 1.8.1](https://microsoft.github.io/AirSim/)
