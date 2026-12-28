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
│   ├── plot_flight_log.py           # 飞行日志绘图脚本（速度/高度曲线）
│   ├── compare_ablation.py          # 消融对比脚本（退化版 vs 完整版）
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
        └── image/                   # 运行效果图与飞行曲线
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

程序会依次完成：连接 AirSim → 起飞 → 爬升至安全悬停高度（默认 2 m）→ 转向空旷方向（默认 yaw 180°）→ 打开摄像头并弹出 `Hand Gesture Recognition` 窗口。按 **ESC** 退出，程序自动悬停并释放 API 控制，同时把逐帧飞行数据写入 `logs/flight_log.csv`。

用绘图脚本生成速度/高度曲线（用于实验分析）：

```bash
python plot_flight_log.py
```

默认读取 `logs/flight_log.csv`，输出 `logs/flight_curves.png`；也可指定路径 `python plot_flight_log.py path/to/log.csv -o out.png`。

若要复现消融对比实验，先运行一次关闭防抖与输入门限的退化版，再运行默认完整版，最后生成对比表与柱状图：

```bash
python main.py --vote-window 1 --switch-cooldown 0 --lost-hover-delay 0 --min-hand-score 0 --edge-margin 0 --log-path logs/ablation_baseline.csv
python main.py
python compare_ablation.py logs/ablation_baseline.csv logs/flight_log.csv
```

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
| `--switch-cooldown` | 0.3 | 两次不同手势指令之间的最小间隔（s），设为 0 关闭 |
| `--log-path` | `logs/flight_log.csv` | 逐帧飞行日志 CSV 路径，留空则不记录 |
| `--min-hand-score` | 0.8 | MediaPipe 左右手分类置信度门限，低于该值视为无效手，设为 0 关闭 |
| `--edge-margin` | 0.03 | 21 个关键点距画面边缘的最小归一化距离，任一越界即视为手被裁切，设为 0 关闭 |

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

飞行数据曲线（红色竖带为失联悬停区间，上图为指令/实测水平速度，中图为高度，下图为垂直速度与角速度）：

![飞行数据曲线](./image/06_flight_curves.png)

消融对比实验（退化版与完整版的指令水平速度曲线及稳定性指标）：

![消融对比](./image/07_ablation_comparison.png)

## 7. 相对原仓库的改进

1. **统一入口与路径自适应**：以 `main.py` 一键运行，模型、标签均按 `__file__` 定位，不再依赖当前工作目录或外部 `PYTHONPATH`。
2. **手势多数表决防抖**：对最近 `W` 帧分类结果取众数 `g_t = mode(g_{t-W+1}, ..., g_t)`，抑制单帧误识别造成的速度突变。
3. **安全飞行包络**：起飞后先爬升到 2 m 并转向空旷方向（使用与手势控制一致的 `moveByVelocityZAsync` 速度接口，规避学校定制版位置控制器偶发不响应的问题），避免贴地碰撞与正面撞墙；飞行中限制水平速度 `v = clip(v + Δv, -v_max, v_max)`，当离地高度超过 `h_max` 或水平半径超过 `r_max` 时自动覆盖为 `Stop` 指令悬停，并在画面显示 `SAFETY LIMIT` 提示。
4. **控制器缺陷修复**：修正原 `airsim_controller.py` 中 `current_y_vel` 误取 `x_val` 导致左右轴速度错误的问题；`np.math.pi` 改为 `math.pi`；退出时先 `hoverAsync()` 再释放 API 控制。
5. **运行信息可视化**：实时显示 FPS、手势名、指尖轨迹和安全状态；退出时打印飞行时长、安全干预次数与最终坐标。
6. **手势丢失超时保护**：无手时间超过 `--lost-hover-delay`（默认 2.0 s）时调用 `cancelLastTask()` + `hoverAsync()` 让无人机悬停，画面显示红字 `LOST: HOVERING`；重新识别到手后自动恢复控制，避免手离开镜头后飞机继续漂移。
7. **帧率解耦的速度平滑**：把原代码每帧固定 `+1 m/s` 的阶跃加速改为基于真实时间间隔 `Δt` 的一阶响应与加速度限幅，在 15 FPS 与 60 FPS 下得到一致的速度曲线，飞行更平顺。
8. **手势切换冷却与角速度平滑**：新手势需保持稳定并超过冷却时间 `T_cool = 0.3 s` 才替换当前指令，安全越界时则立即覆盖为 `Stop`；偏航角速度同样做一阶响应与角加速度限幅（上限 `40°/s`、角加速度 `120°/s²`），抑制单帧误识别造成的突然甩头。
9. **逐帧飞行日志与可视化**：主循环记录时间戳、状态、当前指令、指令/实测速度、高度与 FPS，退出时写入 CSV；配套 `plot_flight_log.py` 输出速度、高度、垂直速度与角速度曲线，便于定量分析控制效果。
10. **输入质量门限**：只有左右手分类置信度 `score ≥ 0.8` 且 21 个关键点全部位于画面内（距边缘 ≥ 0.03）才刷新失联计时并进入多数表决；低置信度或手部被裁切时画面提示 `LOW CONFIDENCE`，不向控制器下发新指令，从输入侧抑制误识别。

## 8. 关键原理

- **手部关键点归一化**：以手腕关键点 `p_0` 为基准，将 21 个点转换为相对坐标后按最大绝对分量归一化：

  `p'_i = (p_i - p_0) / max_j(max(|x_j - x_0|, |y_j - y_0|))`

  得到 42 维特征输入 `keypoint_classifier.tflite`，输出 8 类静态手势。
- **指尖轨迹分类**：连续 16 帧记录食指指尖坐标，同样转为相对归一化坐标构成 32 维特征，输入 `point_history_classifier.tflite` 判断顺/逆时针旋转。
- **速度控制**：每帧间隔 `Δt = t_k - t_{k-1}`（钳制到 0.01~0.2 s），先由手势给出目标速度 `v*`，再做一阶响应并按加速度上限限幅：

  `α = Δt / (τ + Δt)`，`Δv = clip(α(v* - v_{k-1}), -a·Δt, a·Δt)`，`v_k = v_{k-1} + Δv`

  其中 `τ = 0.12 s`、水平 `a = 4.0 m/s²`、垂直 `a = 2.0 m/s²`。AirSim 的 Z 轴向下为正，故上升时目标垂直速度为 `-1.2 m/s`，换算成短周期目标高度 `z_target = z + v_z·T`（`T = 0.1 s`）后调用 `moveByVelocityZAsync(vx, vy, z_target, T, MaxDegreeOfFreedom, YawMode(True, yaw))`。这样加速度只与真实时间有关，不受摄像头帧率波动影响。

- **手势丢失判定**：记录最近一次检测到手的时间 `t_last`，若 `t - t_last ≥ T_lost` 则进入悬停状态且不再下发手势速度；检测到手时重置 `t_last` 并退出悬停状态。
- **切换冷却**：设当前生效指令为 `g_active`，候选表决结果为 `g_t`，仅当 `g_t ≠ g_active` 且 `t - t_switch ≥ T_cool` 时更新 `g_active ← g_t`、`t_switch ← t`；安全包络触发时不受冷却限制，立即置为 `Stop`。
- **角速度平滑**：`YawMode(True, ω)` 的第二个参数为角速度（°/s），对目标角速度 `ω*` 复用同样的一阶限幅：`Δω = clip(α_ω(ω* − ω), −a_ω·Δt, a_ω·Δt)`，其中 `τ_ω = 0.15 s`、`a_ω = 120°/s²`、`|ω*| ≤ 40°/s`。
- **输入质量判定**：设 `s` 为 MediaPipe 左右手分类置信度，`(x_i, y_i)` 为 21 个关键点归一化坐标，有效手需同时满足 `s ≥ s_min`（默认 0.8）与 `m ≤ x_i, y_i ≤ 1 − m`（默认 `m = 0.03`）；否则本帧不计入表决、不刷新 `t_last`，并按 `LOW_CONFIDENCE` 状态处理。

## 9. 实测数据分析

在学校版 AirSim 1.8.1 Blocks 场景中完成一组 42.3 s 的短时实测（370 帧，平均 8.9 FPS），统计如下：

| 指标 | 数值 |
| --- | --- |
| 状态分布 | 正常控制 268 帧（72%）、失联悬停 91 帧、平滑衰减 11 帧 |
| 实际下发指令 | `Stop` 245、`Anticlockwise` 43、`Up` 38、`Down` 27、`Front` 17 帧 |
| 切换 / 失联 / 安全干预 | 18 次 / 1 次 / 0 次 |
| 水平速度 | 指令峰值 7.96 m/s，实测峰值 5.24 m/s |
| 飞行高度 | 1.81 m → −0.12 m（下降过程正常，未越界） |

从 [飞行数据曲线](./image/06_flight_curves.png) 可见：粉色竖带内无手，指令与实测速度均为 0、高度保持不变，说明失联悬停生效；`Front` 段指令速度按加速度上限平滑爬升，实测速度因机体惯性滞后并平滑收敛，无阶跃突变；`Pointer` 画圈段角速度在 0 与 −40°/s 之间平滑切换，未出现瞬时甩头。

### 消融对比实验

在同一环境与相近手势序列下，分别运行退化版（关闭表决、冷却、失联悬停与输入门限）与完整版，由 `compare_ablation.py` 统计如下：

| 指标 | 退化版（37.6 s / 264 帧） | 完整版（68.6 s / 874 帧） |
| --- | --- | --- |
| 指令切换次数 | 26 | 11 |
| 单位时间切换次数（次/分钟） | 41.5 | 9.6 |
| 水平速度抖动 `mean(|Δv|)` | 0.124 | 0.043 |
| 垂直速度抖动 | 0.018 | 0.005 |
| 角速度抖动 | 1.538 | 0.329 |
| `LOW_CONFIDENCE` 拦截帧 | 0 | 17 |
| 安全干预帧 | 0 | 0 |

完整版在 [消融对比图](./image/07_ablation_comparison.png) 中的速度曲线没有退化版 10 s、19 s、32 s 附近的单帧误触发尖峰，单位时间指令切换率由 41.5 次/分钟降到 9.6 次/分钟，水平、垂直与角速度抖动均明显下降；同时输入质量门限拦下 17 帧低置信度/裁切输入。说明多数表决、切换冷却、失联悬停与输入质量门限共同抑制了误触发。两组安全干预均为 0，未发生越界。

## 10. 常见问题

- **始终识别为 `Back`**：模型只用右手训练，请切换为右手并正对镜头。
- **`No module named 'airsim'`**：确认已把学校目录中的 `airsim` 客户端文件夹放到 `src/` 同级或 `src/gesture_control/` 上一级目录，或安装 `msgpack==0.6.2`、`msgpack-rpc-python==0.4.1` 后使用官方客户端。
- **Windows + Python 3.10 下 `MultirotorClient()` 报 `PeriodicCallback` / `io_loop` 参数错误**：旧版 `msgpackrpc` 与 tornado 5 接口不一致，需将 `msgpackrpc/loop.py` 中 `PeriodicCallback(callback, callback_time, self._ioloop)` 改为 `PeriodicCallback(callback, callback_time)`，并将 `msgpackrpc/transport/tcp.py` 中 `IOStream(..., io_loop=...)` 的 `io_loop` 参数去掉；同时设置 asyncio WindowsSelectorEventLoop 策略。
- **起飞后撞墙**：调整 `--initial-yaw` 或按 AirSim 窗口 `Backspace` 重置场景后重新运行。
- **飞机起飞后不响应移动指令**：多次重置后学校版 AirSim 的位置控制器可能失效，关闭并重新打开模拟器窗口即可恢复；本模块已改用速度接口并加入高度校验重试。

## 11. 来源

- 原项目：[chwee/AutonomusDroneHandGestureProject](https://github.com/chwee/AutonomusDroneHandGestureProject)
- 候选题目列表：[OpenHUTB AirSim 使用项目](https://openhutb.github.io/air_doc/third/used_by/)
- 仿真环境：[Microsoft AirSim 1.8.1](https://microsoft.github.io/AirSim/)
