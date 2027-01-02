# -*- coding: utf-8 -*-
"""数据集与评估口径（4 类道路语义分割）。

目录约定（collect.py 产出）：
    data/
      class_map.json
      meta.json
      <weather>/rgb/000000.png ...
      <weather>/tag/000000.png ...   # 像素值 = 原始语义 tag

划分：每种天气按文件名排序，**最后 val_per_weather 帧做测试**，其余训练。
这样同一个「多天气训练」模型在每种天气上都有独立的测试帧可评。
"""
import os

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

CLASS_NAMES = ["road", "sidewalk", "obstacle", "background"]
IGNORE_INDEX = 255
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

PALETTE = np.array([[128, 64, 128], [244, 35, 232], [70, 70, 70], [70, 130, 180]], dtype=np.uint8)


def load_class_lut(data_dir):
    import json
    with open(os.path.join(data_dir, "class_map.json"), encoding="utf-8") as f:
        cm = json.load(f)
    lut = np.full(256, 3, dtype=np.int64)
    for k, v in cm["tag_to_class"].items():
        if int(k) < 256:
            lut[int(k)] = int(v)
    return lut


def list_weathers(data_dir):
    ws = []
    for n in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, n)
        if os.path.isdir(d) and os.path.isdir(os.path.join(d, "rgb")) and os.path.isdir(os.path.join(d, "tag")):
            ws.append(n)
    return ws


def split_weather(data_dir, weather, val_per_weather):
    rgb_dir = os.path.join(data_dir, weather, "rgb")
    names = sorted(f for f in os.listdir(rgb_dir) if f.lower().endswith(".png"))
    names = [n for n in names if os.path.exists(os.path.join(data_dir, weather, "tag", n))]
    n = len(names)
    n_val = min(val_per_weather, max(1, n // 5)) if val_per_weather > 0 else 0
    if n_val == 0:
        return names, []
    return names[: n - n_val], names[n - n_val:]


class RoadSegDataset(Dataset):
    def __init__(self, data_dir, weathers, split="train", val_per_weather=15, size=512, augment=False):
        self.data_dir = data_dir
        self.lut = load_class_lut(data_dir)
        self.size = size
        self.augment = augment and split == "train"
        self.items = []  # (weather, filename)
        for w in weathers:
            tr, te = split_weather(data_dir, w, val_per_weather)
            names = tr if split == "train" else te
            self.items += [(w, n) for n in names]
        if not self.items:
            raise RuntimeError(f"没有样本：data_dir={data_dir} weathers={weathers} split={split}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        w, name = self.items[idx]
        rgb = Image.open(os.path.join(self.data_dir, w, "rgb", name)).convert("RGB")
        tag = Image.open(os.path.join(self.data_dir, w, "tag", name)).convert("L")
        if rgb.size != (self.size, self.size):
            rgb = rgb.resize((self.size, self.size), Image.BILINEAR)
        if tag.size != (self.size, self.size):
            tag = tag.resize((self.size, self.size), Image.NEAREST)
        img = np.asarray(rgb, dtype=np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        mask = self.lut[np.asarray(tag, dtype=np.uint8)].astype(np.int64)
        if self.augment:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                img = img[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()
            # 轻微亮度/对比度扰动（道路场景光照本来就多变）
            if rng.random() < 0.7:
                alpha = float(rng.uniform(0.8, 1.2))
                beta = float(rng.uniform(-0.08, 0.08))
                img = np.clip(img * alpha + beta, 0.0, 1.0)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(mask))


def colorize(mask):
    """(H,W) 类别图 → (H,W,3) 彩色图（uint8）"""
    m = np.asarray(mask)
    out = np.zeros((m.shape[0], m.shape[1], 3), dtype=np.uint8)
    for c in range(len(PALETTE)):
        out[m == c] = PALETTE[c]
    return out


class SegCounts:
    """累计各类别 交/并 像素数。"""

    def __init__(self, num_classes=4):
        self.num_classes = num_classes
        self.inter = np.zeros(num_classes, dtype=np.int64)
        self.union = np.zeros(num_classes, dtype=np.int64)
        self.pixels = 0

    def update(self, pred, target):
        pred = pred.reshape(-1)
        target = target.reshape(-1)
        self.pixels += int(target.numel())
        for c in range(self.num_classes):
            p = pred == c
            t = target == c
            self.inter[c] += int((p & t).sum().item())
            self.union[c] += int((p | t).sum().item())

    def metrics(self):
        ious = []
        for c in range(self.num_classes):
            ious.append(float(self.inter[c] / self.union[c]) if self.union[c] > 0 else float("nan"))
        valid = [x for x in ious if not np.isnan(x)]
        miou = float(np.mean(valid)) if valid else float("nan")
        fg = [x for x in ious[:3] if not np.isnan(x)]
        miou_fg = float(np.mean(fg)) if fg else float("nan")
        return {"iou": ious, "miou": miou, "miou_fg": miou_fg, "pixels": self.pixels}
