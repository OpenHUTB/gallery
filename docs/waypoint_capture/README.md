# 基于航点导航的无人机定点图像采集

## 航线与速度设置

项目取自[无人机题库的“AirSim 数据收集”](https://openhutb.github.io/air_doc/third/used_by/#_11)。原项目 [adamdai/AirSim-Data-Collection 的 fly_path.py](https://github.com/adamdai/AirSim-Data-Collection/blob/72febe3814e8a5592a1ac90591f1c7fa79b45da2/scripts/fly_path.py) 在脚本内定义 11 个场景坐标，换算后以 4 m/s 沿路径飞行并录制。

本次复现起飞、航线飞行、可选录制和降落流程。航点改用相对起点的坐标，按顺序单独下发，便于检查每个采集位置。当前版本支持 AirSim 连续录制，单点悬停拍照留待下一阶段实现。

## 运行

在 Windows、Python 3.11 和 AirSimNH 1.8.1 多旋翼环境测试。进入仓库根目录后，在已激活的 Python 虚拟环境中执行以下命令。已有 AirSim Python 客户端的环境可跳过安装。

```shell
python -m pip install numpy==1.26.4 msgpack-rpc-python==0.4.1 opencv-contrib-python==4.10.0.84 setuptools wheel
python -m pip install --no-build-isolation airsim==1.8.1
cd src/waypoint_capture
python main.py --preview
```

预览只检查参数和坐标，不会连接模拟器。确认本机 AirSim 多旋翼场景已启动、无人机已落地且航线周围无障碍物后，运行 `python main.py`。程序连接本机 41451 端口，自动起飞，逐点输出三维位置偏差，最后在当前位置降落。程序不做避障。

## 修改航线

编辑 `route.json`，或用 `python main.py --plan route.json --speed 1.5` 临时覆盖速度。可加 `--record` 启用模拟器自带的连续录制。

```json
{
  "speed_mps": 2,
  "waypoints": [
    [0, 0, 5],
    [4, 0, 5],
    [4, 3, 5],
    [0, 3, 5],
    [0, 0, 5]
  ]
}
```

每行按北向距离、东向距离、相对起点的高度排列，单位为米。例如 `[4, 3, 5]` 表示向北 4 米、向东 3 米、高度 5 米，转换为 AirSim 的 NED 坐标为 `(4, 3, -5)`。高度和速度必须为正数。默认矩形路线的末点回到起点上方，自定义路线若需返回，须将起点列为末点。

## 验证

在模块目录运行 `python -m unittest -v`，可离线检查配置读取、航点顺序、速度覆盖、起飞失败和中断处理。

程序按实际位置计算误差。当偏差大于 0.12 米且不超过 1.5 米时，按目标方向发送短时速度指令，每 0.2 秒更新一次，最多 20 次。修正速度不超过设定速度和 0.6 m/s 中的较小值。减速后再测量一次。最终偏差超过 0.5 米时停止后续航点并尝试降落。

### AirSimNH 实测

在本机独立的 SimpleFlight 实例中，用同一条矩形航线分别测试两档速度。下表为每次到点后测得的三维位置误差，单位为米。每档各飞行一次，未开启连续录制。

| 设定速度 | 航点 1 | 航点 2 | 航点 3 | 航点 4 | 航点 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 m/s | 0.13 | 0.11 | 0.11 | 0.09 | 0.10 |
| 1.5 m/s | 0.12 | 0.39 | 0.07 | 0.07 | 0.07 |

两次飞行均完成五个航点，结束后状态为已降落，API 控制权已释放。表中结果仅对应这两次仿真，换用其他场景时应先检查高度和障碍物。
