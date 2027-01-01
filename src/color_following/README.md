# color_following

基于 HSV 颜色分割的 AirSim 无人机目标识别与跟随（原仓库：[jimzers/drone-sim-rl](https://github.com/jimzers/drone-sim-rl)）。

## 运行

先启动 AirSim 1.8.1 场景（`Blocks` 或 `AirSimNH` 均可）并点击 Play；想让抓图更清晰，可带本目录的配置启动场景：
`<AirSim.exe> -settings="<本目录绝对路径>\airsim_settings.json"`（640×480）。然后在本目录执行：

```shell
python main.py --no-fly                      # 先确认能连上、相机 '0' 存在
python main.py --debug                       # 弹出检测窗口，看检测框
python main.py --log logs/flight_log.csv --max-time 30   # 跑一轮并记录逐帧日志
```

场景里没有红色物体时（如 `AirSimNH`），程序启动会自动在机头前方生成一个红色球体并让它左右摆动作为目标；
场景里本身有红色目标时加 `--no-spawn-target`。其余参数见 `python main.py -h`。

依赖：`numpy`、`opencv-python`，外加 AirSim Python 客户端（`msgpack-rpc-python` + `backports.ssl_match_hostname`，详见
`docs/color_following/README.md` 第 3 节）。
