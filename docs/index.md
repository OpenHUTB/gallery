title: 主页



# [OpenHUTB Page 模板](https://github.com/OpenHUTB/template)

欢迎使用 OpenHUTB 的 Github Page 模板文档 [@he2024dynsyn]。





- [简介](#introduction)
    - [部署方法](#deploy)
    - [mkdocs简介](#mkdocs)
    - [手势控制无人机](#gesture_control)
    - [宇树G1人形机器人双足行走](#g1_locomotion)
    - [交通标志检测与可靠制动](#sign_braking)
    - [无人机航点飞行与图像采集](#waypoint_capture)
    - [自适应巡航控制](#adaptive_cruise)
    - [无人机颜色目标识别与跟随](#color_following)
    - [可行驶区域语义分割](#road_segmentation)
    - [播放视频](#videos)
- [表格](#table)
    - [普通表格](#普通表格)
    - [跨越多行和多列](#跨越多行和多列)
- [列表](#list)
    
    

---


## 1. 简介 <span id="introduction"></span>

### 1.1 [__部署方法__](./deploy.md) <span id="deploy"></span>


### 1.1 [__mkdocs简介__](./mkdocs.md) <span id="mkdocs"></span>

### 1.1 [__手势控制无人机__](./gesture_control/README.md) <span id="gesture_control"></span>

基于 MediaPipe 手势识别的 AirSim 无人机手势控制：运行环境、安装步骤、手势对照表与运行效果图。

### 1.1 [__宇树G1人形机器人双足行走__](./g1_locomotion/README.md) <span id="g1_locomotion"></span>

基于强化学习预训练策略（`unitree_rl_gym`）的 MuJoCo 宇树 G1（12-DoF）双足行走控制：极简安装、一键运行、原理架构、实测曲线与多视角效果图。

### 1.1 [__交通标志检测与可靠制动__](./sign_braking/README.md) <span id="sign_braking"></span>

基于 CARLA 0.9.15、YOLOv8 和空间距离判据的交通标志检测与车辆制动模块：包含统一运行入口、Windows 一键脚本、依赖清单、实测速度日志和多视角运行效果图。

### 1.1 [__无人机航点飞行与图像采集__](./waypoint_capture/README.md) <span id="waypoint_capture"></span>

基于 AirSim 的无人机航点导航，支持自定义航线、飞行速度和到点误差检查。

### 1.1 [__自适应巡航控制__](./adaptive_cruise/README.md) <span id="adaptive_cruise"></span>

基于 CARLA 0.9.13/0.9.15、PPO 强化学习、语义分割 CNN、YOLOv8 与 UFLD 车道线检测的端到端自适应巡航控制（ACC）模块：包含统一运行入口、权重下载脚本、控制架构说明与多模态运行效果图。

### 1.1 [__无人机颜色目标识别与跟随__](./color_following/README.md) <span id="color_following"></span>

基于 HSV 颜色分割的 AirSim 无人机目标识别与跟随：颜色分割、视觉伺服闭环跟随、目标丢失保护与逐帧飞行日志。

### 1.1 [__可行驶区域语义分割__](./road_segmentation/README.md) <span id="road_segmentation"></span>

基于 SegFormer 的 OpenHUTB 无人车可行驶区域语义分割：RGB + 语义相机自动采集 5 种天气道路图像与标签，训练 SegFormer-B0 做 4 类分割（可行驶路面/人行道/障碍物/背景），并对比只晴天训练与全天气训练的天气鲁棒性。

* mermaid 图表渲染支持

```mermaid
graph LR
    K[键盘输入] -->|pynput 监听| T[drone_ros_teleop 键盘发布节点]
    T -->|/drone/cmd_vel Twist 10 Hz| B[drone_ros_node 桥接控制节点]
    B -->|AirSim RPC 41451| A[Windows 宿主机 AirSim 模拟器]
```

* [播放视频](videos.md) <span id="videos"></span>

* 显示图片 
```
![](./img/action_page.jpg)
```

![](./img/action_page.jpg)

* [VS Code 实时预览](./preview.md)

## 2. 表格 <span id='table'></span>

### 普通表格

| 命令  | 描述 |
|-------|--------|
| `make help`     | 打印所有可用的命令。  |

### 跨越多行和多列

```text
+---------+----------+------+
| 控制方案|    值    | 动作 |
+=========+==========+======+
|         |   `[0]`  |向前走|
+         +----------+------+
|  离散   |   `[1]`  |向后走|
+  (`0`)  +----------+------+
|         |  `[2]`   | 右转 |
+         +----------+------+
|         |   `[3]`  | 左转 |
+---------+----------+------+
|   连续  | `forward_speed`,|
|  (`1`)  |   `rot_speed`   |
+---------+----------+------+
```
渲染为：

+---------+----------+------+
| 控制方案|    值    | 动作 |
+=========+==========+======+
|         |   `[0]`  |向前走|
+         +----------+------+
|  离散   |   `[1]`  |向后走|
+  (`0`)  +----------+------+
|         |  `[2]`   | 右转 |
+         +----------+------+
|         |   `[3]`  | 左转 |
+---------+----------+------+
|   连续  | `forward_speed`,|
|  (`1`)  |   `rot_speed`   |
+---------+----------+------+

```text
+-------+----------+------+
| Table Headings   | Here |
+-------+----------+------+
| Sub   | Headings | Too  |
+=======+==========+======+
| cell  | column spanning |
+ spans +----------+------+
| rows  | normal   | cell |
+-------+----------+------+
| multi | cells can be    |
| line  | *formatted*     |
|       | **paragraphs**  |
| cells |                 |
| too   |                 |
+-------+-----------------+
```

渲染为：

+-------+----------+------+
| Table Headings   | Here |
+-------+----------+------+
| Sub   | Headings | Too  |
+=======+==========+======+
| cell  | column spanning |
+ spans +----------+------+
| rows  | normal   | cell |
+-------+----------+------+
| multi | cells can be    |
| line  | *formatted*     |
|       | **paragraphs**  |
| cells |                 |
| too   |                 |
+-------+-----------------+

## 3. 列表 <span id='list'></span>

与 GitHub 的预览效果一致，列表前不需要空行，可以直接写在段落后面（由 `hooks.py` 中的 `on_page_markdown` 在构建时自动补上空行）：

```text
支持的图片格式：
- PNG
- JPG

安装步骤：
1. 安装 Python 3.8+
2. 安装依赖
```

渲染为：

支持的图片格式：
- PNG
- JPG

安装步骤：
1. 安装 Python 3.8+
2. 安装依赖





___

如果对文档中的任何问题可以在[问题](https://github.com/OpenHUTB/templte/issues)或[公众号](https://mp.weixin.qq.com/s/Fxfh98b-UEpJhbINDjroJQ)页面讨论或者提交 [拉取请求](https://github.com/OpenHUTB/.github/blob/master/CONTRIBUTING.md) 直接修改文档。

## 参考文献
