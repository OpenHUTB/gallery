# 基于航点导航的无人机定点图像采集

基于 [AirSim-Data-Collection](https://github.com/adamdai/AirSim-Data-Collection/blob/72febe3814e8a5592a1ac90591f1c7fa79b45da2/scripts/fly_path.py) 的航点飞行示例。无人机按指定速度逐点飞行，检查到点误差，在最后一个航点降落。

## 运行环境

Windows，Python 3.11，AirSimNH 1.8.1。

```shell
python -m pip install numpy==1.26.4 msgpack-rpc-python==0.4.1 opencv-contrib-python==4.10.0.84 setuptools wheel
python -m pip install --no-build-isolation airsim==1.8.1
```

## 航线设置

在 `src/waypoint_capture/route.json` 中设置速度和航点。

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

- `speed_mps` 为飞行速度，单位为米/秒。
- `waypoints` 中每个航点按 `[北向距离, 东向距离, 高度]` 填写，坐标相对于起飞点，单位为米。

## 运行

在仓库根目录执行以下命令预览航线。

```shell
cd src/waypoint_capture
python main.py --preview
```

启动 AirSimNH，选择多旋翼模式，在同一目录运行。

```shell
python main.py
```

指定航线文件和飞行速度，开启 AirSim 连续录制。

```shell
python main.py --plan route.json --speed 1.5 --record
```

## 测试

```shell
python -m unittest -v
```
