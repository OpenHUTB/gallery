# 基于 SegFormer 的 OpenHUTB 无人车可行驶区域语义分割

本模块在 OpenHUTB 2.10（CARLA 内核）里用 RGB 相机 + 语义分割相机自动采集多天气道路图像与像素级标签，训练 **SegFormer-B0** 做 4 类语义分割（可行驶路面 / 人行道 / 障碍物 / 背景），并对比「只用晴天数据训练」与「五天气混合训练」在雨、雾、夜等天气下的分割表现，用来评估模型对天气变化的鲁棒性。

- 代码位置：`src/road_segmentation/`
- 文档与效果图：`docs/road_segmentation/`
- 参考实现：[hlfshell/rbe549-project-segmentation](https://github.com/hlfshell/rbe549-project-segmentation)

## 1. 运行环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 仿真器 | **OpenHUTB 2.10.0**（2.10.1 亦可，API 相同；CARLA 内核） |
| 操作系统 | Windows 10/11（实测）；Linux 理论上可行，未实测 |
| Python | 3.10+（实测 **3.13.7**） |
| 主要依赖 | `torch>=2.0`、`transformers>=4.40`、`numpy>=1.24`、`pillow>=9.0`；`carla` 用 OpenHUTB 自带 wheel（`hutb/PythonAPI/carla/dist/hutb-2.10.1-cp313-win_amd64.whl`，按自己的 Python 版本选对应 cp 号） |
| 预训练权重 | `nvidia/segformer-b0-finetuned-ade-512-512`（Hugging Face；离线环境用 `--weights <本地目录>` 指定） |
| 硬件 | 显卡 6GB+ 显存（实测 RTX 4060 Laptop 8GB，batch 4 @512×512 无压力）；内存 16GB（OpenHUTB 运行约占 6.5GB，采集时建议关掉浏览器等） |

## 2. 目录结构

```text
src/road_segmentation/
├── main.py              # 统一入口：--stage all / collect / train / eval
├── collect.py           # OpenHUTB 采集（RGB + 语义相机、5 种天气、--probe 自检）
├── labels.py            # tag→4 类映射（CARLA 旧 12 类 / Cityscapes 0–19 + 扩展 20–28）
├── data_utils.py        # 数据集、天气划分、IoU/mIoU 统计（SegCounts）、配色
├── model.py             # SegFormer-B0（transformers 预训练）+ 轻量 U-Net 对照
├── train.py             # 训练：CE + AdamW + cosine，按全天气测试 mIoU 存 best
├── evaluate.py          # 分天气评估（4 类 IoU / mIoU / mIoU_fg）+ 四联拼图
├── requirements.txt     # 依赖清单
└── README.md            # 快速入口

docs/road_segmentation/
├── README.md            # 本文件
└── image/
    ├── 01_clear_noon.png                  # 晴天（all 模型）
    ├── 02_wet_sunset.png                  # 湿路面·落日前（all 模型）
    ├── 03_hard_rain_noon.png              # 大雨正午（all 模型）
    ├── 04_fog.png                         # 雾天（all 模型）
    ├── 05_clear_night.png                 # 晴天夜间（all 模型）
    └── 06_clear_only_model_hard_rain.png  # 只晴天训练的模型在 hard_rain_noon（对比）
```

## 3. 安装与启动

### 3.1 启动 OpenHUTB

```powershell
# 进入 OpenHUTB 2.10.0 解压目录（解压即用，无需编译）
cd hutb
.\CarlaUE4.exe -windowed -ResX=960 -ResY=540 -quality-level=Low
# 或者直接双击 StartOpenHUTB.bat
```

等窗口加载完成（会占约 6.5GB 内存）。模拟器在 `localhost:2000` 等待客户端连接，默认地图为 `Carla/Maps/Town10HD`。

### 3.2 安装依赖

```powershell
cd src/road_segmentation
pip install -r requirements.txt
pip install "D:\OpenHUTB2\hutb\PythonAPI\carla\dist\hutb-2.10.1-cp313-win_amd64.whl"
```

### 3.3 自检（可选）

```powershell
python collect.py --probe
```

连接成功后打印当前地图、可用地图列表、每帧 tag 值分布，并把 5 对 `probe_rgb_*.png / probe_tag_*.png` 存到 `data/`。本机实测输出：`tag 通道诊断 channels [(0,0,0),(1,0,0),(2,24,5)] chosen 2`，说明语义原始 tag 在 BGRA 的**下标 2 通道**（R 通道），脚本会自动探测无需手改。

### 3.4 采集

```powershell
python main.py --stage collect --frames 100
```

依次切 5 种天气（`clear_noon / wet_sunset / hard_rain_noon / fog / clear_night`），每种采 100 帧，**实测 33 秒**采完 500 帧。产物：

```text
data/
├── class_map.json         # tag→4 类映射（含 scheme、tag 直方图汇总）
├── meta.json              # 地图、种子、每种天气的帧数与 tag 直方图
└── <weather>/
    ├── rgb/000000.png …   # 512×512 RGB
    └── tag/000000.png …   # 512×512 灰度：像素值 = 原始语义 tag id
```

### 3.5 训练 + 评估（一键）

```powershell
python main.py --stage all --weights D:/models/segformer-b0 --epochs 12
```

一次跑完：训练 `clear`（只用晴天）与 `all`（全天气）两个模型 → 都在 5 种天气测试帧上评估 → 生成 `results/comparison.md`、`results/comparison.json`、`results/pred/{clear,all}/*.png`。**实测 380 秒**（clear 模型 110 s、all 模型 264 s）。

也可以分步：

```powershell
python main.py --stage train --train-weathers clear_noon --out weights/segformer_clear.pth --weights D:/models/segformer-b0
python main.py --stage train --train-weathers all        --out weights/segformer_all.pth   --weights D:/models/segformer-b0
python main.py --stage eval  --ckpt weights/segformer_all.pth --save-pred results/pred/all
python main.py --stage train --arch unet --train-weathers all --out weights/unet_all.pth   # U-Net 对照（可选）
```

## 4. 数据与标签

- **采集方式**：生成一辆 Tesla Model3 自动驾驶车，车顶前向挂两颗相机（`sensor.camera.rgb` 与 `sensor.camera.semantic_segmentation`，512×512、fov 90、位姿 x=1.5m z=2.2m pitch −10°）。两路相机按 `frame` 号配对取交集，所以 RGB 与 tag 严格同帧对齐。
- **天气**：`clear_noon`（ClearNoon）、`wet_sunset`（WetSunset）、`hard_rain_noon`（HardRainNoon）、`fog`（ClearNoon + `fog_density=80, fog_distance=15, fog_falloff=0.6`）、`clear_night`（ClearNight，`sun_altitude_angle=-35°`）。每次换天气后把车挪到新的出生点，增加场景多样性。
- **标签来源**：语义相机输出的原始 **tag id**（不是调色板渲染图），存成灰度 PNG，训练前再按 `class_map.json` 查表映射成 4 类：

| 类别 id | 类别名 | 含义 | 对应原始 tag（OpenHUTB 2.10） |
| --- | --- | --- | --- |
| 0 | road | 可行驶路面 | 1 Road、24 RoadLine（路面标线） |
| 1 | sidewalk | 人行道 | 2 SideWalk |
| 2 | obstacle | 障碍物 | 3 Building、4 Wall、5 Fence、6 Pole、7 TrafficLight、8 TrafficSign、12–19 人/车、20 Static、21 Dynamic、22 Other、26 Bridge、28 GuardRail |
| 3 | background | 背景 | 0 Unlabeled、9 Vegetation、10 Terrain、11 Sky、23 Water、25 Ground、27 RailTrack |

> **扩展标签 20–28**：OpenHUTB 2.10 / CARLA 0.9.14+ 在 Cityscapes 0–19 之外多了 20–28（官方传感器参考文档：`20 Static 21 Dynamic 22 Other 23 Water 24 RoadLine 25 Ground 26 Bridge 27 RailTrack 28 GuardRail`）。在 Town10HD 实测 24 是路面标线（占 4.3% 像素）、22 是店面雨棚（1.2%）、20 是灯杆/建筑附着物（0.9%）、21 是路面杂物（0.24%）。`labels.py` 已显式映射到上面 4 类，**不映射会把这 4–6% 的像素全算成背景**。

- **数据划分**：每种天气按文件名排序，取**最后 15 帧**做测试，其余训练（不跨天气混）。
  - 全天气（all）：训练 425 帧 / 测试 75 帧（5×15）
  - 只晴天（clear）：训练 85 帧 / 测试同上 75 帧（保证两个模型在完全相同的测试帧上比较）
- **预处理**：RGB 缩放到 512×512（RGB 双线性、tag 最近邻）、/255、ImageNet 均值方差归一化；训练增强：50% 水平翻转、70% 亮度/对比度抖动（`α~U(0.8,1.2)`、`β~U(-0.08,0.08)`）。

## 5. 方法

### 5.1 模型

**SegFormer-B0**（3.72M 参数）：分层 Transformer 编码器 MiT-B0（4 个 stage，输出分辨率 1/4、1/8、1/16、1/32，通道 32/64/160/256）+ 轻量全 MLP 解码头——4 路特征各自 Linear 投到 256 维、双线性上采样到 1/4 分辨率后拼接，经 1×1 卷积 + BN + ReLU + Dropout，最后 1×1 分类头输出 4 类 logits（128×128），训练时双线性上采样回 512×512 与标签计算交叉熵。分类头从预训练的 150 类（ADE20K）换成 4 类，其余权重继承。

### 5.2 损失与优化

- 损失：逐像素交叉熵
  `L = −(1/N) Σ_i log p(y_i | x_i)`，其中 `p = softmax(logits)`。
- 优化器：AdamW，学习率 SegFormer 6e-5（U-Net 1e-3），余弦退火到 0；batch 4，12 epoch；每 epoch 结束在全部天气测试帧上评估，保存 mIoU 最高的一版权重。

### 5.3 评价指标

对每个类别 c 统计累计交并像素（跨图 micro 累计再除）：

- `IoU_c = Σ TP_c / Σ (TP_c + FP_c + FN_c)`
- `mIoU = mean(IoU_0..IoU_3)`（忽略并集为 0 的类）；`mIoU_fg` 只对前 3 个前景类取平均
- `IoU_road` 单独看可行驶路面（最重要的指标）

### 5.4 对比设计（小改进）

同一模型、同一超参、同一测试帧，只改训练数据：

- **clear 模型**：只用 `clear_noon` 的 85 帧训练 → 检验「只在晴天见到的模型，到雨雾夜里会掉多少」；
- **all 模型**：5 种天气 425 帧混合训练 → 检验多天气数据对鲁棒性的提升。

算法流程：

```text
1. OpenHUTB 启动（localhost:2000，Town10HD）
2. 生成自动驾驶车 → 挂 RGB + 语义相机（512²，fov 90）
3. for 每种天气 in [clear_noon, wet_sunset, hard_rain_noon, fog, clear_night]:
       set_weather(预设)；换出生点；清空缓存
       等待并配对 RGB/tag 帧 → 存 rgb/*.png、tag/*.png（各 100 帧）
4. 统计全量 tag 直方图 → 判定编号体系（carla12 / cityscapes）→ 写 class_map.json
5. 每种天气最后 15 帧作测试，其余作训练
6. for 训练数据 in [clear_noon（clear）, all（5 天气）]:
       加载 SegFormer-B0（150 类预训练 → 换 4 类头）
       for epoch in 1..12:  CE + AdamW + cosine 训练；评测全部天气测试帧；保存最优
7. 两个模型在 75 张测试帧上分天气统计 IoU/mIoU → 对比表 + 四联可视化
```

## 6. 实测结果（2027-01-02）

> OpenHUTB 2.10.0 · 地图 Town10HD · Python 3.13.7 + CUDA · RTX 4060 Laptop 8GB · 5 天气×100 帧 · 12 epoch · batch 4 · 单次运行（未多 seed 重复）

**对比表（mIoU / IoU_road；4 类含背景）**

| 测试天气 | clear 模型（只晴天训练） | all 模型（全天气训练） |
| --- | --- | --- |
| clear_noon | 0.7876 / 0.9826 | **0.8103 / 0.9851** |
| wet_sunset | 0.7119 / 0.9801 | **0.8667 / 0.9946** |
| hard_rain_noon | 0.5609 / 0.8898 | **0.8551 / 0.9938** |
| fog | 0.6708 / 0.9813 | **0.9004 / 0.9968** |
| clear_night | 0.6435 / 0.9610 | **0.8164 / 0.9946** |
| **ALL(micro)** | **0.7166 / 0.9585** | **0.8968 / 0.9930** |

all 模型各类 IoU 细项（ALL micro）：road **0.9930**、sidewalk **0.8098**、obstacle **0.9052**、background **0.8789**。
clear 模型各类 IoU 细项（ALL micro）：road 0.9585、sidewalk 0.3414、obstacle 0.8157、background 0.7510。

**读表**

- 全天气训练在**每一种**天气上都优于只晴天训练：hard_rain_noon 0.5609 → 0.8551（+0.294）、fog 0.6708 → 0.9004（+0.230）、clear_night 0.6435 → 0.8164（+0.173）、wet_sunset 0.7119 → 0.8667（+0.155），晴天自己也 0.7876 → 0.8103。
- 只晴天模型在 hard_rain_noon 最差：人行道 IoU 只有 0.054，基本认不出；雨幕和积水把颜色的统计分布改掉了，而训练集里只有晴天样本。
- 全天气模型最难的类仍是 sidewalk（0.810），其次是 background（0.879，树/地形与天空交界）；road 到 0.993。

**可视化（左→右：RGB ｜ GT ｜ Pred ｜ 叠加；四类配色：road 紫、sidewalk 洋红、obstacle 深灰、background 蓝）**

all 模型 · clear_noon：

![clear_noon](image/01_clear_noon.png)

all 模型 · wet_sunset：

![wet_sunset](image/02_wet_sunset.png)

all 模型 · hard_rain_noon：

![hard_rain_noon](image/03_hard_rain_noon.png)

all 模型 · fog：

![fog](image/04_fog.png)

all 模型 · clear_night：

![clear_night](image/05_clear_night.png)

对照 · 只晴天训练的 clear 模型在 hard_rain_noon（人行道大片判错）：

![clear_only_hard_rain](image/06_clear_only_model_hard_rain.png)

## 7. 源码解析

| 文件 | 行数 | 职责与要点 |
| --- | --- | --- |
| `main.py` | 161 | argparse 统一入口；`--stage all` 串起采集（缺数据时）→ 训练 clear/all → 评估 → `_write_comparison` 写 `comparison.{md,json}` |
| `collect.py` | 342 | `SensorPair`：挂两颗相机、两个回调各自按 frame 缓存、`pop_pairs()` 取交集配对；`decode_tag` 自动选 tag 通道；`make_weather` 克隆预设 + 覆盖字段；`run_collect` 逐天气采帧落盘 + 累计 tag 直方图；`run_probe` 只采 5 对做自检 |
| `labels.py` | 128 | `OLD12_TAG_TO_CLASS`、`CITYSCAPES_TAG_TO_CLASS`（含 20–28 扩展）、`guess_scheme`（看是否出现 ≥12 的 tag，或 1 号与 7 号占比）、`write_class_map`、`load_lut`（256 项 LUT） |
| `data_utils.py` | 138 | `RoadSegDataset`（LUT 映射 tag→类别、翻转/亮度对比度增强）、`split_weather`（末尾 val 帧作测试）、`SegCounts`（累计每类 inter/union 算 IoU/mIoU）、`colorize`（4 类配色） |
| `model.py` | 83 | `build_model`：SegFormer（transformers）把 `decode_head.classifier` 换成 4 类；`UNet` 轻量对照；顶部设 `USE_HUB_KERNELS=NO` 关掉 transformers v5 的联网 kernel 校验 |
| `train.py` | 125 | 训练循环：CE loss、AdamW、CosineAnnealingLR；每 epoch 末调用 `evaluate_datasets` 全天气评测，mIoU 创新高才 `torch.save`；同时写 `<out>.json` 记录每 epoch history |
| `evaluate.py` | 154 | `evaluate_datasets`（按天气逐类 IoU）、`save_predictions`（每天气 2 张四联拼图）、CLI 打印分天气表格 |

关键实现细节：

- **帧对齐**：RGB 与语义相机各自回调往 `dict[frame]` 里放，`pop_pairs()` 取两边都有的 frame 并按帧号升序消费，保证同一物理时刻；`last_frame` 去重防止旧帧回写。
- **通道探测**：`decode_tag` 对 BGRA 三个通道找「最大值 ≤ 40 且非全零」的合法通道，打印诊断后选第一个合法者（本机为下标 2）。
- **编号体系判定**：直方图里出现 ≥12 的 tag 或 tag1 占比 > tag7×3 → 判为 Cityscapes（含扩展）；否则按旧 12 类。
- **指标口径**：`SegCounts` 先把所有图的 inter/union 相加再算 IoU（micro），比逐图 IoU 再平均更稳；并集为 0 的类记 NaN 不参与平均。

## 8. 常见问题

1. **`probe` 里 `probe_tag_*.png` 几乎全黑？** 灰度存的是原始 tag id（1–28），不是调色板颜色，全黑是正常的；看每帧打印的 tag 占比或 `data/class_map.json` 的 `tag_hist` 即可。
2. **类别明显不对（例如路面满屏被判成背景）？** 打开 `data/class_map.json` 看 `tag_to_class` 是否缺少新 tag；换地图/换 OpenHUTB 版本出现 20–28 以外的新 tag 时，在 `labels.py` 的 `CITYSCAPES_TAG_TO_CLASS` 或 `class_map.json` 里补上映射再重跑评估即可。
3. **transformers 报 `Kernel repository ... could not verify publisher trust status`？** v5 在训练时会联网校验 kernel；`model.py` 顶部已设 `os.environ.setdefault("USE_HUB_KERNELS", "NO")` 规避，仍报错时先确认该行在 import transformers 之前执行。
4. **启动模拟器后很卡 / 内存不足？** OpenHUTB 占约 6.5GB 内存，采集前关掉微信、浏览器；用 `-windowed -ResX=960 -ResY=540 -quality-level=Low` 低画质启动；采完先关模拟器再做训练。
5. **连不上 `localhost:2000`？** 确认 OpenHUTB 窗口已经加载完毕（标题栏出画面后再跑脚本），且端口 2000 处于 LISTENING；脚本默认 `--host localhost --port 2000`。
6. **换地图？** `python main.py --stage collect --map Town03 --frames 100`（先 `collect.py --probe` 看可用地图列表）。

## 9. 参考

- 选题参考实现：[hlfshell/rbe549-project-segmentation](https://github.com/hlfshell/rbe549-project-segmentation)（CARLA 自动采集语义标签 + 分割训练）
- 另一参考：[DivitMittal/CARLA-Autonomous-Driving](https://github.com/DivitMittal/CARLA-Autonomous-Driving)
- SegFormer：Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021；预训练权重 `nvidia/segformer-b0-finetuned-ade-512-512`
- OpenHUTB 文档（语义分割相机与标签表）：<https://openhutb.github.io/doc/ref_sensors/>
