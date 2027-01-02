# road_segmentation

基于 SegFormer 的 OpenHUTB 无人车可行驶区域语义分割模块：在 OpenHUTB 2.10（CARLA 内核）中挂 RGB + 语义分割相机自动采集 5 种天气的道路图像与像素级标签，训练 SegFormer-B0 做 4 类语义分割（road / sidewalk / obstacle / background），并比较「只晴天训练」与「全天气训练」在雨、雾、夜等天气下的表现。

- 统一运行入口：`python main.py`（需先启动 OpenHUTB 2.10 服务端，默认 localhost:2000）
- 采集自检：`python collect.py --probe`
- 依赖清单：`requirements.txt`
- 预训练模型：不随仓库分发；默认从 Hugging Face 拉 `nvidia/segformer-b0-finetuned-ade-512-512`，离线环境用 `--weights <本地目录>` 指定
- 完整文档与实测结果：见 [`docs/road_segmentation/README.md`](../../docs/road_segmentation/README.md)
- 参考实现：[hlfshell/rbe549-project-segmentation](https://github.com/hlfshell/rbe549-project-segmentation)
