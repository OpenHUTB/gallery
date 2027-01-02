# -*- coding: utf-8 -*-
"""训练道路语义分割模型（SegFormer-B0 或 U-Net）。

用法：
    python train.py --data data --weathers clear_noon --out weights/segformer_clear.pth \
        --arch segformer --weights D:/models/segformer-b0 --epochs 12
    python train.py --data data --weathers all --out weights/segformer_all.pth ...
    python train.py --data data --weathers all --arch unet --out weights/unet_all.pth ...
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import evaluate as eval_mod
from data_utils import RoadSegDataset, list_weathers
from model import build_model, count_params_m, logits_of


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser():
    ap = argparse.ArgumentParser(description="训练道路语义分割")
    ap.add_argument("--data", default="data")
    ap.add_argument("--weathers", default="all", help="训练用的天气（all 或逗号分隔）")
    ap.add_argument("--out", default="weights/model.pth")
    ap.add_argument("--arch", default="segformer", choices=["segformer", "unet"])
    ap.add_argument("--weights", default=None,
                    help="SegFormer 预训练权重来源（本地目录如 D:/models/segformer-b0 或 HF 名；unet 忽略）")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None, help="默认 segformer 6e-5 / unet 1e-3")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--val-per-weather", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def run(args):
    t_all = time.time()
    seed_everything(args.seed)
    all_weathers = list_weathers(args.data)
    train_weathers = eval_mod.resolve_weathers(args.data, args.weathers)
    test_weathers = all_weathers  # 统一在所有天气的测试帧上评，方便对比
    lr = args.lr if args.lr is not None else (6e-5 if args.arch == "segformer" else 1e-3)

    train_ds = RoadSegDataset(args.data, train_weathers, "train", args.val_per_weather, args.size, augment=True)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=False)
    print(f"[train] arch={args.arch} | 训练天气={train_weathers} | 训练样本={len(train_ds)} | 每 epoch {len(loader)} 步 | lr={lr} | device={args.device}")

    model = build_model(args.arch, num_classes=4, weights=args.weights).to(args.device)
    print(f"[train] 参数量 {count_params_m(model):.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    loss_fn = nn.CrossEntropyLoss()

    meta = {
        "arch": args.arch, "weights": args.weights, "train_weathers": train_weathers,
        "data": os.path.abspath(args.data), "size": args.size, "batch": args.batch, "lr": lr,
        "epochs": args.epochs, "val_per_weather": args.val_per_weather, "seed": args.seed,
        "classes": ["road", "sidewalk", "obstacle", "background"], "history": [],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_miou, best_state = -1.0, None

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss, n = 0.0, 0
        t0 = time.time()
        for imgs, masks in loader:
            imgs = imgs.to(args.device, non_blocking=True)
            masks = masks.to(args.device, non_blocking=True)
            logits = logits_of(model, args.arch, imgs)
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss_fn(logits, masks)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * imgs.size(0)
            n += imgs.size(0)
        sched.step()
        train_s = time.time() - t0
        per, overall = eval_mod.evaluate_datasets(model, args.arch, args.data, test_weathers,
                                                  args.val_per_weather, args.size, args.device, batch_size=args.batch)
        miou = overall["miou"]
        rec = {"epoch": ep, "loss": round(total_loss / max(1, n), 4), "test_miou": round(miou, 4),
               "test_miou_fg": round(overall["miou_fg"], 4),
               "per_weather_miou": {w: round(per[w]["miou"], 4) for w in per},
               "train_s": round(train_s, 1)}
        meta["history"].append(rec)
        print(f"[train] epoch {ep}/{args.epochs} loss {rec['loss']:.4f} | 全天气测试 mIoU {miou:.4f} (前3类 {rec['test_miou_fg']:.4f}) | {train_s:.1f}s")
        if miou > best_miou:
            best_miou = miou
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, args.out)
            meta["best"] = {"epoch": ep, "test_miou": round(miou, 4)}
            print(f"  [best] mIoU={miou:.4f} → 保存 {args.out}")

    if best_state is None:
        torch.save(model.state_dict(), args.out)
    meta["seconds"] = round(time.time() - t_all, 1)
    meta["best_miou"] = round(best_miou, 4)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[train] 完成：best mIoU {best_miou:.4f}，总耗时 {meta['seconds']}s → {args.out} (+ .json)")
    return meta


if __name__ == "__main__":
    run(build_parser().parse_args())
