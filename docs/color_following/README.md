# 基于 HSV 颜色分割的 AirSim 无人机目标识别与跟随

本模块在开源项目 [jimzers/drone-sim-rl](https://github.com/jimzers/drone-sim-rl) 的基础上复现并改进：无人机起飞并爬升到巡航高度，用前视相机实时抓图，通过 HSV 颜色阈值分割找到红色球形目标并取最大连通域的外接框，再按「目标框中心偏移 → 偏航/升降、目标框高度 → 前后速度」的闭环比例控制跟随目标；目标短暂丢失（遮挡或检测闪烁）时先原地悬停保持朝向，持续丢失才原地转向搜索，超时悬停退出，全程逐帧记录飞行日志。

针对 AirSim 默认图元（`Sphere`/`Cube`/`Cylinder`）只有蓝灰色、场景里不一定有红色物体的问题，程序启动时会自动在机头前方生成一个贴了红色纹理（`assets/red_target.png`）的球体作为目标，并让它左右缓慢往复运动，从而在一台只有 AirSim 预编译场景的电脑上也能复现「识别 + 跟随」。

## 1. 运行环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10 / 11 |
| 仿真器 | AirSim 1.8.1，实测场景为 `AirSimNH`（预编译版 `AirSimNH.exe`）；`Blocks` 场景接口一致，同样可用 |
| Python | 3.12（实测）；3.9+ 理论可用 |
| 主要依赖 | `numpy`、`opencv-python`；AirSim Python 客户端及其依赖 `msgpack-rpc-python`、`backports.ssl_match_hostname`，见 `src/color_following/requirements.txt` |
| 硬件 | 普通笔记本即可，无需 GPU、无需额外相机 |

说明：AirSim 抓图默认分辨率是 256×144。`main.py` 的最小目标面积会按分辨率自动缩放，所以不改分辨率也能跑；为了让截图/曲线更清晰，实测时用 `-settings` 指定了一个把前视相机设为 640×480 的配置文件（见第 3 节）。

## 2. 仓库目录结构

```bash
.
├── src/color_following/          # 模块源代码
│   ├── main.py                   # 一键运行入口（检测 + 控制 + 日志）
│   ├── requirements.txt          # 依赖清单
│   ├── assets/
│   │   └── red_target.png        # 目标球红色纹理（64×64 纯红 PNG）
│   ├── airsim_settings.json      # 可选：把前视相机抓图分辨率设为 640×480 的场景配置
│   ├── README.md                 # 简要运行说明
│   └── .gitignore                # 忽略 logs/、.venv/、__pycache__/
└── docs/
    └── color_following/          # 本模块在线文档（与 src 下文件夹同名）
        ├── README.md             # 本说明文档
        └── image/
            ├── 01_target_scene.png   # 实测前视画面（跟随中的目标球）
            ├── 02_detection.png      # 检测框 + HSV 掩码
            └── 03_log_curves.png     # 实测日志曲线
```

## 3. 安装步骤

1. 启动 AirSim 1.8.1 仿真场景并点击画面让仿真运行：
   - 本机实测用的是预编译 `AirSimNH`，并用 `-settings` 指定仓库里自带的 `airsim_settings.json` 把抓图分辨率提到 640×480：

```bat
D:\AirSimNH\AirSimNH\WindowsNoEditor\AirSimNH.exe -settings="D:\shixun\gallery\src\color_following\airsim_settings.json"
```

   - 若自己的机器上是学校提供的 `Blocks`，直接运行 `Blocks.exe` / `run.bat` 即可（分辨率默认 256×144 也能跑，只是截图小一些），后面步骤完全相同。

   `airsim_settings.json` 内容：

```json
{
  "SeeDocsAt": "https://github.com/Microsoft/AirSim/blob/main/docs/settings.md",
  "SettingsVersion": 1.2,
  "SimMode": "Multirotor",
  "CameraDefaults": {
    "CaptureSettings": [
      { "ImageType": 0, "Width": 640, "Height": 480 }
    ]
  }
}
```

2. 准备 Python 虚拟环境并安装依赖（国内网络建议加镜像和超时参数，默认 15 s 超时下大 wheel 容易断线）：

```shell
cd src\color_following
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 10
```

3. 安装 AirSim Python 客户端及其通信依赖：

```shell
pip install msgpack-rpc-python backports.ssl_match_hostname -i https://pypi.tuna.tsinghua.edu.cn/simple
```

   然后把 AirSim 安装目录下的 `PythonClient\airsim` 文件夹复制到 `.venv\Lib\site-packages\airsim`（或 `src\color_following\` 下，从该目录运行也能导入）。

   验证：

```shell
python -c "import airsim; print(airsim.__version__)"
```

   输出 `1.8.1` 即可。

注意：`msgpack-rpc-python 0.4.1` 把 tornado 锁在 `tornado<5`（实测装的是 4.5.3），不要手动升级 tornado；Python 3.12 下 tornado 4.5.3 需要 `backports.ssl_match_hostname` 才能 import，否则报 `ModuleNotFoundError: No module named 'backports'`。

## 4. 运行方法

保持 AirSim 窗口开启，在 `src/color_following/` 目录下依次执行：

```shell
python main.py --no-fly                      # 只连接并打印相机信息，确认连通
python main.py --debug                       # 弹出检测窗口，ESC 退出，方便看检测框
python main.py --log logs/flight_log.csv --max-time 30   # 跑 30 s 并记录逐帧日志
```

程序依次完成：连接 AirSim → 必要时在机头前方 8 m、高 2 m 处生成红色目标球并贴红纹理 → 起飞 → 爬到 2.5 m 巡航高度 → 循环「移动目标球（左右摆动）→ 抓前视相机图像 → HSV 分割 + 最大连通域 → 比例控制输出前后/垂直速度与偏航角速度」→ 目标短暂丢失时原地悬停 `HOLD` 等待、持续丢失才扫视 / 超时退出 → 退出时悬停、释放控制、销毁自己生成的目标球。

常用参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--camera` | `0` | 相机名，前视中心相机为 `0` |
| `--alt` | `2.5` | 巡航高度（m） |
| `--vmax` | `1.5` | 最大水平跟踪速度（m/s） |
| `--wmax` | `35` | 最大偏航角速度（°/s） |
| `--zmax` | `0.8` | 最大垂直跟踪速度（m/s） |
| `--desired-h` | `0.25` | 期望目标框高度占画面高度的比例 |
| `--kp-yaw` / `--kp-fwd` / `--kp-z` | `1.0` / `1.5` / `1.0` | 偏航 / 前后 / 垂直三个比例增益 |
| `--kd-yaw` | `4.0` | 偏航微分增益（s）：按横向偏差的变化率提前转向，`0` 表示退回纯比例 |
| `--dcx-alpha` | `0.3` | 偏差变化率的一阶低通系数，越小越平滑 |
| `--min-area` | `0`（自动） | 最小连通域面积；0 表示取画面像素数的 0.15%（640×480 为 461，256×144 为 55） |
| `--dt` | `0.2` | 控制周期（s） |
| `--hold-frames` | `6` | 目标短暂丢失时先原地悬停等待（保持朝向）的帧数，6 帧约 1.2 s；`0` 表示丢失即扫视 |
| `--lost-timeout` | `3.0` | 目标丢失后的总超时（s，含悬停等待期），超过则悬停退出 |
| `--max-time` | `0` | 最长运行时间（s），0 不限 |
| `--log` | 空 | 逐帧日志 CSV 路径 |
| `--debug` | 关 | 弹出检测窗口（ESC 退出） |
| `--no-fly` | 关 | 只打印相机信息不起飞 |
| `--no-spawn-target` | 关 | 不自动生成目标球，直接检测场景里已有的红色物体 |
| `--target-name` | `RedTarget` | 目标球在场景里的名字 |
| `--target-dist` / `--target-height` | `8.0` / `2.0` | 目标球生成在机头前方多远、高于起飞点多高（m） |
| `--target-sway` / `--target-period` | `1.0` / `12.0` | 目标球左右摆动幅度（m）与一个周期的时间（s），`--target-sway 0` 为静止目标 |
| `--keep-target` | 关 | 退出时不销毁本程序生成的目标球 |

## 5. 颜色阈值与参数

目标球的红色来自 `assets/red_target.png`（纯红纹理），在 640×480 实测帧里对目标框内像素统计得到：H 的 5%/50%/95% 分位为 0 / 172 / 176，S 中位数 255，V 的 5%~95% 为 64~183。也就是说：

- 受光的球面 H 接近 0~10，背光/阴影侧红色会偏到 168~180，所以红色必须用**两段** `H∈[0,12]` 与 `H∈[168,180]` 一起包住，否则球的一半会丢；
- 背景是灰路面、灰房子、蓝天和绿树，S 都很低，所以 `S≥80` 就能把灰白背景基本滤掉；
- 阴影处 V 会降到 60 左右，所以 `V≥60` 既滤掉近黑区域又保留球体暗部。

最终阈值（`main.py` 顶部 `HSV_RANGES`）：

| 区间 | H | S | V |
| --- | --- | --- | --- |
| 红色段 1 | 0 ~ 12 | 80 ~ 255 | 60 ~ 255 |
| 红色段 2 | 168 ~ 180 | 80 ~ 255 | 60 ~ 255 |

其余处理参数：

- 形态学开运算 `cv2.morphologyEx(mask, MORPH_OPEN, np.ones((5,5)))`：去掉落叶、路牌等零散小红点；
- 最小面积：默认按画面像素的 0.15% 自动取（640×480→461 px，256×144→55 px）。实测 8 m 处球体在 640×480 下轮廓面积约 1029 px，3 m 处约 1.9 万 px，两端都有余量；
- `--desired-h 0.25`：目标框高占画面 1/4 时停止前进。球直径约 1.5 m，640×480 下竖向焦距约 240 px，`d ≈ 240×1.5/(0.25×480) ≈ 3 m`，与实测稳定距离 2.7~3 m 一致。

如果以后要把目标换成别的颜色（例如场景里自带的红色方块、橙色锥桶），只需改 `HSV_RANGES`，先跑 `--debug` 看掩码再起飞。

## 6. 运行效果图

跟随状态下的前视相机画面（无人机在 2.5 m 高度、距目标球约 2.7 m 处悬停跟踪）：

![跟随中的目标球](image/01_target_scene.png)

`--debug` 对应的检测效果（绿色框为最大连通域外接框，黄点为框中心，右下角为 HSV 掩码）：

![检测框与掩码](image/02_detection.png)

实测日志曲线（`--log` 导出的 `flight_log.csv` 绘制，20 s 摆动目标，默认参数的 PD 控制）：

![实测日志曲线](image/03_log_curves.png)

## 7. 相对原仓库的改进

1. **抓图方式**：原仓库用 `np.fromstring(image_data_uint8, np.uint8)` 再 `np.reshape`、`np.flipud`，该函数在新版 NumPy 已弃用 → 现在用 `np.frombuffer` + `cv2.imdecode(buf, IMREAD_COLOR)` 直接解 PNG，颜色顺序和朝向一次到位，也兼容 NumPy 2.x。
2. **控制方式**：原仓库 `act_on_detection.py` 检测到红色后按固定角速度 85°/s 转 1 s、再盲飞 5 s，全程开环 → 现在用归一化中心偏差 `(cx, cy)` 和框高占比 `h_n` 做闭环比例控制，每 0.2 s 更新一次前后/垂直速度与偏航角速度，目标偏离后立刻修正。
3. **检测逻辑**：原仓库 `detect_red_color.py` 用「红色像素数 > 700」判断有无目标、再用像素均值决定转向 → 现在用 `inRange` 两段红色阈值 + 5×5 开运算 + 最大外接轮廓 + 最小面积门限，能排除孤立噪点、给出目标框尺寸，并据此估算距离（用于前后速度）。
4. **目标丢失处理**：原仓库的 `while see_red` 一旦检测不到目标就原地停死、只能等目标重新出现 → 现在改用三级丢失状态机：短暂丢失先 `HOLD` 原地悬停保持朝向（默认 6 帧≈1.2 s），仍丢失才 `SEARCH` 左右转向扫视，总时长超过 `--lost-timeout`（默认 3 s）悬停退出，日志逐帧记录 `found=0`，不会无限空转。
5. **目标来源**：原仓库依赖作者自己改过的 `jimzers/airsim-blocks` 场景里预置的红物体 → 现在默认在启动时用 `simSpawnObject` 生成球体并用 `simSetObjectMaterialFromTexture` 贴红纹理，并在飞行中让其左右摆动；同时保留 `--no-spawn-target`，场景里已有红色目标时可直接切换。
6. **统一入口与参数化**：原仓库是 `detect_red_color.py` / `act_on_detection.py` / `basic_movement_class.py` / `a_to_b.py` 几个零散脚本，相机名还不一致（`"0"` 和 `"front_left"`）→ 现在统一为 `main.py`，相机、速度限幅、增益、超时、目标位置等全部命令行参数化。
7. **可复现的实测数据**：新增逐帧 CSV 日志（时间、是否检出、偏差、框高占比、三轴指令、高度、偏航角）与配套曲线、三轮对比实验（静态目标 / 摆动目标 / 无目标）。
8. **偏航控制由 P 改为 PD**：纯比例控制下，目标横向移动时总有「偏航角速度追不上目标角速度」的跟随滞后，12 s 周期摆动时 `|cx|` 平均 0.135、峰值 0.258 → 现在加入偏差变化率项 `kd_yaw·d(cx)/dt`（微分先过一阶低通 `--dcx-alpha 0.3`），提前朝目标运动方向转，同一场景 `|cx|` 平均降到 0.049、峰值 0.089（降 64% / 66%），偏航角速度峰值仍只有 9°/s（限幅 35°/s），未饱和、未振荡。顺带试过在偏差上加死区 + 对指令做一阶低通，实测 `|cx|` 反而从 0.135 升到 0.156——合成目标本身几乎无抖动，死区只带来稳态误差，故未采用。
9. **短暂丢失保护（遮挡保持）**：原来只要有一帧没检出，程序立刻进入 ±25°/s 的左右扫视——目标被灯杆挡住 1 s，机头就已经转走 17°，目标重新露出来时落在画面边缘，`|cx|` 冲到 0.57、要 9.8 s 才拉回中心。现在先原地悬停 `--hold-frames` 帧（默认 6 帧≈1.2 s）保持朝向并清空微分状态，只有丢失超过这个窗口才转入扫视；同一遮挡场景下机头不转、目标重现首帧 `cx=0.00`，全程 `|cx|` 峰值 0.003，而 `--hold-frames 0` 可完整退回原行为做对照。

## 8. 关键原理

- **为什么用 HSV 不用 RGB**：RGB 三通道同时受光照影响，同一红色物体在阴影和阳光下 RGB 差异很大；HSV 把色调 H 单独拿出来，红色目标无论在亮面还是暗面 H 都落在 0 附近或 180 附近，阈值分割更稳。OpenCV 中 H 取值范围是 0~180，红色横跨 0/180 两端，所以用两段 `inRange` 再按位或合并。
- **形态学开运算**：先腐蚀后膨胀，去掉小于 5×5 结构的零散亮点，同时保持目标轮廓大小基本不变；`RETR_EXTERNAL` 只取外轮廓，`max(contours, key=cv2.contourArea)` 选最大连通域，`cv2.boundingRect` 得到外接框 `(x, y, w, h)`。
- **归一化偏差**：
  - `cx = (x + w/2 - W/2) / (W/2)`，目标偏画面右侧为正，范围约 [-1, 1]；
  - `cy = (H/2 - (y + h/2)) / (H/2)`，目标偏画面上方为正（图像 y 向下，因此用 H/2 减去中心 y）；
  - `h_n = h / H`，目标框高度占画面高度比例，可近似反映距离的倒数（球体尺寸固定）。
- **比例控制律**：
  - 偏航（PD）：`yaw_rate = clip(wmax · (kp_yaw · cx + kd_yaw · d(cx)/dt), ±wmax)`。比例项把目标拉回画面中心；微分项按目标横向移动速度提前转向，补偿「看到偏了才转」的滞后。`d(cx)/dt` 由相邻两帧差分再经一阶低通 `dcx_f = α·dcx + (1-α)·dcx_f_prev`（`α=0.3`）得到，避免检测框一两像素的抖动被微分放大；`--kd-yaw 0` 即退回纯比例。
  - 前后：`vx = clip(kp_fwd · vmax · (h_des - h_n) / h_des, -0.5·vmax, vmax)`，目标太小（远）就前进、太大（近）就后退，后退速度限到前进上限的一半以防撞上目标；
  - 垂直：`vz = clip(kp_z · zmax · cy, ±zmax)`，目标偏上就上升、偏下就下降。
- **丢失状态机（`HOLD → SEARCH → HOVER`）**：一帧都没检出 → 进入 `HOLD`，`vx = vz = yaw_rate = 0` 原地悬停并保持机头朝向（同时清空微分状态 `dcx_f`，避免重新捕获时继承旧的变化率），最多 `--hold-frames` 帧；仍丢失 → `SEARCH`，以 ±25°/s 左右扫视；从第一次丢失起累计超过 `--lost-timeout` → `HOVER` 悬停退出。遮挡、检出闪烁这类 1~2 s 的短暂丢失只触发 `HOLD`，机头不转，目标重新露出时几乎正对镜头。
- **NED 坐标与指令接口**：AirSim 用 NED（x 前、y 右、z 向下），所以目标高度 2 m 对应 `z ≈ -2`。高度指令 `z_cmd = z - vz·dt`：希望上升（`vz>0`）时把目标 z 调小。`moveByVelocityZAsync(vx, 0, z_cmd, dt, DrivetrainType.MaxDegreeOfFreedom, YawMode(True, yaw_rate))` 表示「在 dt 秒内保持水平速度 `(vx, 0)`、高度伺服到 `z_cmd`，不约束机头方向，同时以 `yaw_rate`（°/s）主动偏航」；`YawMode(True, ...)` 第一参数为 `is_rate`，即第二参数按角速度解释。
- **目标球生成**：AirSim 的 `Sphere` 资产默认是蓝灰色材质，所以生成后用 `simSetObjectMaterialFromTexture` 把纯红纹理贴上去（内部是 domain randomization 材质 + 漫反射贴图，球面 UV 会让红色随光照出现明暗，正好接近真实目标）；移动目标用 `simSetObjectPose(name, pose, teleport=True)` 每周期把 y 坐标按正弦更新。

## 9. 实测数据分析

测试环境：AirSimNH 场景 + 640×480 相机，巡航高度 2.5 m，目标球直径 1.5 m、初始在机头前方 8 m、高 2 m。三轮日志均由 `python main.py --log ...` 生成：

| 轮次 | 目标状态 | 时长 | 帧数 | 检出率 | 水平速度均值/峰值 (m/s) | `vx` 饱和次数 | 平均 / 峰值 \|偏航角速度\| (°/s) | 平均 / 峰值 \|cx\| | 结束时框高占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 静态目标 | 不摆动 | 13.8 s | 70 | 100% | 0.34 / 1.43 | 0 | 0.0 / 0.1 | 0.001 / 0.003 | 0.250 |
| 2 摆动目标 | ±1 m，周期 12 s | 19.9 s | 100 | 100% | 0.31 / 1.41 | 0 | 4.4 / 9.0 | 0.049 / 0.089 | 0.237 |
| 3 无目标 | 关闭目标生成 | 2.8 s | 15 | 0% | 0 / 0 | 0 | 15.0 / 25.0 | 0 / 0 | 0（先悬停 6 帧，3 s 超时悬停退出） |

说明（对应第 6 节曲线图）：

- 第 1 轮体现了完整的进近过程：`h_ratio` 从初始 0.09 单调上升，约 4 s 后到达 0.25 并在 0.24~0.25 附近稳定，`vx` 从 1.43 m/s 线性衰减到 0，说明「框高 → 前后速度」这一环路的阻尼合适，没有过冲和速度振荡。
- 第 2 轮里 `cx` 随目标左右摆动仍呈周期约 12 s 的波动，但峰值只有 0.089（纯比例控制时为 0.258，见下表），说明微分项把跟随滞后基本补掉了；`yaw_rate` 峰值 9.0°/s、无人机偏航角在 ±15° 内摆动，进近结束后 `h_ratio` 稳定在 0.237~0.267，全程未丢目标、检出率 100%。
- 第 3 轮验证丢失保护：场景无红色物体时 `found=0` 连续 15 帧，程序先原地悬停 6 帧（`HOLD`，`yaw_rate=0`），随后输出 `SEARCH` 的 ±25°/s 交替搜索指令（9 帧，平均 |yaw_rate| = 25×9/15 = 15.0），约 3 s 后触发 `[LOST] 目标丢失超过 3.0 s，悬停退出`，完整退出并释放控制。
- 三轮 `vx` 饱和次数都是 0：初始 `h_ratio≈0.09`，对应 `vx = 1.5×1.5×(0.25-0.09)/0.25 ≈ 1.44 m/s`，已经接近但未超过 `--vmax=1.5` 的上限。

（第 1、3 轮与偏航微分项无关：静止目标 `d(cx)/dt≈0`，无目标时进入搜索分支，故沿用基线数据；第 2 轮为当前默认参数 `--kd-yaw 4.0 --dcx-alpha 0.3` 的实测。）

### 偏航 PD 微分增益对照

同一摆动场景（±1 m / 12 s，各 100 帧、20 s，每轮前复位无人机），只改 `--kd-yaw` 与 `--dcx-alpha`：

| `--kd-yaw` | `--dcx-alpha` | cx 平均绝对偏差 | cx 峰值绝对偏差 | 进近后 cx RMS | 偏航角速度峰值 (°/s) |
| --- | --- | --- | --- | --- | --- |
| 0（纯 P，基线） | — | 0.135 | 0.258 | 0.171 | 9.0 |
| 1.0 | 0.5 | 0.095 | 0.173 | 0.120 | 8.2 |
| 2.0 | 0.5 | 0.072 | 0.131 | 0.091 | 9.4 |
| 3.0 | 0.5 | 0.058 | 0.108 | 0.073 | 10.0 |
| 4.0 | 0.5 | 0.049 | 0.091 | 0.061 | 10.6 |
| 5.0 | 0.5 | 0.059 | 0.184 | 0.090 | 35.0（顶到限幅，框抖动被放大） |
| **4.0（默认）** | **0.3** | 0.049 | 0.089 | 0.061 | 9.1 |
| 5.0 | 0.3 | 0.043 | 0.077 | 0.052 | 9.1 |

结论：微分增益从 0 加到 4，`|cx|` 平均降 64%、峰值降 66%，且偏航角速度峰值仍不到限幅的 1/3，没有出现振荡；`kd` 到 5 且微分低通较弱（`α=0.5`）时指令顶到 ±35°/s，偏航角速度出现抖动，说明极小框抖动也能被微分项放大——所以默认取 `kd=4.0` 并配上更强的微分低通 `α=0.3`（峰值回落到 9.1°/s）。上表「进近后 RMS」指 `t>8 s` 段的 `sqrt(mean(cx²))`。

可继续做的对比实验（换参数重跑即可）：`--kp-z 0`（去掉垂直通道，看目标上下偏移时的偏差）、`--lost-timeout 0`（不搜索立即退出）、`--target-sway 2.0 --target-period 8`（更快摆动下的跟踪误差）、`--kd-yaw 0`（退回纯比例，复现 `|cx|` 峰值 0.26）、`--hold-frames 0`（丢失即扫视，复现上表基线）。

### 目标短暂遮挡对照（`--hold-frames`）

场景：静止目标球（`--target-sway 0`，其余默认），无人机已进近稳定后，在 `开始跟踪` 后 9 s 把目标球隐藏 1.2 s（6 帧，相当于被灯杆/树干挡住）再放回原位；只改 `--hold-frames`，两组各 120 帧 / 24 s：

| `--hold-frames` | 遮挡期 `yaw_rate` | 遮挡期偏航角变化 | 目标重现首帧 `cx` | 重现后 2 s `\|cx\|` 均值 / 峰值 | 拉回 `\|cx\|<0.1` 并保持 | 全程 `\|cx\|` 均值 / 峰值 |
| --- | --- | --- | --- | --- | --- | --- |
| 0（基线：丢失即扫视） | 恒为 +25°/s | +16.9° | −0.452 | 0.416 / 0.567 | 需 9.8 s（t=18.96 s） | 0.100 / 0.567 |
| **6（默认：先悬停等待）** | 恒为 0 | 0.0° | +0.000 | 0.000 / 0.000 | 无需恢复（首帧即居中） | 0.001 / 0.003 |

再验证「遮挡更久时保护会失效并恢复扫视」：同样条件把遮挡拉长到 2.0 s（10 帧，默认 `--hold-frames 6`），日志里前 6 帧 `yaw_rate=0`（`HOLD`）、后 4 帧 `yaw_rate=+25`（`SEARCH`），目标重现时偏航已偏 13.4°、`cx` 峰值 0.364 仍能被 PD 拉回，说明 `HOLD` 只挡住短暂丢失、不会让无人机「干等」到丢失保护失效。

## 10. 常见问题

| 现象 | 原因 / 解决 |
| --- | --- |
| `pip` 下载到一半 `ReadTimeoutError: HTTPSConnectionPool(host='files.pythonhosted.org'...)` | 默认 15 s 超时太短，改用镜像并加长超时：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 10` |
| `ModuleNotFoundError: No module named 'backports'` | Python 3.12 已删除 `ssl.match_hostname`，tornado 4.5.3 需要 `pip install backports.ssl_match_hostname` |
| `No module named 'msgpackrpc'` | 没装 `msgpack-rpc-python`，执行 `pip install msgpack-rpc-python -i https://pypi.tuna.tsinghua.edu.cn/simple`；同时把 tornado 保持在 4.x，升级到 6 会崩 |
| `Cannot connect` / `Connection refused` / 卡在 `confirmConnection` | AirSim 场景没启动或窗口没点 Play；确认 `Get-NetTCPConnection -LocalPort 41451` 有 LISTENING |
| `No module named airsim` | 没把 `PythonClient\airsim` 拷到 `site-packages` 或工作目录不对；在 `src\color_following` 下运行并确认 `python -c "import airsim"` 通过 |
| 抓到的图是 256×144 太小，远处目标检测不到 | AirSim 默认抓图分辨率低；用 `-settings` 指定 640×480 配置（见第 3 节）。不改也能跑，`--min-area` 会自动按分辨率缩放 |
| `--debug` 里天空/路面一片红、或者球没有红色 | 阈值与画面不匹配，改 `HSV_RANGES`；另外确认 `[WARN] 贴红色纹理失败` 没有出现——纹理路径含中文或空格会导致 `simSetObjectMaterialFromTexture` 失败，把工程放到纯英文路径即可 |
| 目标球是蓝灰色的 | AirSim 原生 `Sphere` 默认材质就是蓝灰色，纹理没贴上；检查 `assets/red_target.png` 是否存在、路径是否纯英文 |
| 用 `--no-spawn-target` 后检测不到 | 该参数要求场景里本身有红色物体；场景里没有时保持默认（自动生成目标球） |
| 重启 AirSim 后 `settings.json` 被改回默认 | 该版本会把用户目录的 `Documents\AirSim\settings.json` 重写为默认内容，所以实测用 `-settings="绝对路径\airsim_settings.json"` 从命令行指定，不依赖用户目录文件 |
| 跑完一轮后无人机落地 / 需要重跑 | 脚本结束会 `hoverAsync` 再 `armDisarm(False)`，无人机会落地；重新起飞前在 AirSim 里用 Reset（或重新启动场景）即可 |
| `PeriodicCallback` 报错、无人机对速度指令没反应 | 检查 `enableApiControl`/`armDisarm` 和推进器是否解锁（F1 帮助里可远程控制模式）；本脚本每次启动都会自动 enable + arm |

## 11. 来源

- 原项目：[jimzers/drone-sim-rl](https://github.com/jimzers/drone-sim-rl)
- 候选题目列表：[OpenHUTB AirSim 使用项目](https://openhutb.github.io/air_doc/third/used_by/)
- 相关文档：[目标检测 API](https://openhutb.github.io/air_doc/object_detection)、[图像 API](https://openhutb.github.io/air_doc/image_apis)
- 仿真环境：[Microsoft AirSim 1.8.1](https://microsoft.github.io/AirSim/)
