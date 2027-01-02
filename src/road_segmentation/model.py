# -*- coding: utf-8 -*-
"""分割模型：SegFormer（默认，transformers 预训练 MiT-B0）+ 一个轻量 U-Net 对照。"""
import os

# transformers v5 在 train()/加载时会尝试联网拉「优化 kernel」并校验发布者，国内/离线环境会报
# ValueError: Kernel repository 'kernels-community/activation' could not verify publisher trust status
# 必须在 import transformers 之前关掉（与毕设 #43 踩过同一个坑）
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WEIGHTS = "nvidia/segformer-b0-finetuned-ade-512-512"


def build_model(arch="segformer", num_classes=4, weights=None, config_only=False):
    """config_only=True：只按 config 搭结构（评估时用，加载自己的 ckpt 即可，不重复读预训练权重）。"""
    if arch == "segformer":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        w = weights or DEFAULT_WEIGHTS
        if config_only:
            cfg = SegformerConfig.from_pretrained(w)
            model = SegformerForSemanticSegmentation(cfg)
        else:
            # 本地目录（如 D:/models/segformer-b0）或 HuggingFace 仓库名都走 from_pretrained
            model = SegformerForSemanticSegmentation.from_pretrained(w)
        in_ch = model.decode_head.classifier.in_channels
        model.decode_head.classifier = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        return model
    if arch == "unet":
        return UNet(num_classes)
    raise ValueError(f"未知 arch: {arch}")


def logits_of(model, arch, x):
    if arch == "segformer":
        return model(x).logits            # (B, C, H/4, W/4)
    return model(x)                       # U-Net 直接 (B, C, H, W)


def count_params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


# ---------------- 轻量 U-Net（纯 torch，对照用） ----------------
class _ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, num_classes=4, base=32):
        super().__init__()
        b = base
        self.e1 = _ConvBlock(3, b)
        self.e2 = _ConvBlock(b, b * 2)
        self.e3 = _ConvBlock(b * 2, b * 4)
        self.bn = _ConvBlock(b * 4, b * 8)
        self.d3 = _ConvBlock(b * 8 + b * 4, b * 4)
        self.d2 = _ConvBlock(b * 4 + b * 2, b * 2)
        self.d1 = _ConvBlock(b * 2 + b, b)
        self.head = nn.Conv2d(b, num_classes, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        bn = self.bn(F.max_pool2d(e3, 2))
        x = F.interpolate(bn, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.d3(torch.cat([x, e3], 1))
        x = F.interpolate(x, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.d2(torch.cat([x, e2], 1))
        x = F.interpolate(x, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.d1(torch.cat([x, e1], 1))
        return self.head(x)
