# adaptive_cruise

基于 CARLA、PPO 强化学习、语义分割 CNN 特征提取、YOLOv8 目标检测与 UFLD 车道线检测的自适应巡航控制（ACC）模块。

- 统一运行入口：`python main.py`（需先启动 CARLA 0.9.13 或 0.9.15 服务端）
- Linux 启动脚本：`bash run.sh`
- 依赖清单：`requirements.txt`
- 预训练模型：`models/ppo_acc_500000.zip`、`models/model_saved_from_CNN.h5`、`models/yolov8n.pt`
- 可选车道线权重下载：`python download_weights.py`（下载约 170 MB 的 `models/culane_18.pth`）
- 完整文档与效果图：见 [`docs/adaptive_cruise/README.md`](../../docs/adaptive_cruise/README.md)
- 原始项目来源：AI-Powered Adaptive Cruise Control（基于 [vadim7s/SelfDrive](https://github.com/vadim7s/SelfDrive) 扩展）
