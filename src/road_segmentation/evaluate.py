# -*- coding: utf-8 -*-
"""评估：按天气分别算 4 类 IoU / mIoU（测试集 = 每种天气最后 val_per_weather 帧）。"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from data_utils import (CLASS_NAMES, RoadSegDataset, SegCounts, colorize, list_weathers, split_weather)
from model import build_model, count_params_m, logits_of


def resolve_weathers(data_dir, spec):
    all_w = list_weathers(data_dir)
    if not spec or spec == "all":
        return all_w
    ws = [w.strip() for w in spec.split(",") if w.strip()]
    missing = [w for w in ws if w not in all_w]
    if missing:
        raise ValueError(f"数据里没有天气 {missing}，现有: {all_w}")
    return ws


@torch.inference_mode()
def evaluate_datasets(model, arch, data_dir, weathers, val_per_weather=15, size=512, device="cuda", batch_size=4):
    """返回 (per_weather_metrics, overall_metrics)。"""
    model.eval()
    per = {}
    overall = SegCounts()
    for w in weathers:
        ds = RoadSegDataset(data_dir, [w], "test", val_per_weather=val_per_weather, size=size, augment=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        cnt = SegCounts()
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            out = logits_of(model, arch, imgs)
            if out.shape[-2:] != masks.shape[-2:]:
                out = F.interpolate(out, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            pred = out.argmax(dim=1)
            cnt.update(pred.cpu(), masks.cpu())
        m = cnt.metrics()
        m["n"] = len(ds)
        per[w] = m
        overall.inter += cnt.inter
        overall.union += cnt.union
        overall.pixels += cnt.pixels
    return per, overall.metrics()


@torch.inference_mode()
def save_predictions(model, arch, data_dir, weathers, val_per_weather, size, device, out_dir, n_per_weather=2):
    """每天气存 n 张拼图：[RGB | GT | Pred | 叠加]，供 README 展示。"""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    for w in weathers:
        _, names = split_weather(data_dir, w, val_per_weather)
        for k, name in enumerate(names[:n_per_weather]):
            rgb = Image.open(os.path.join(data_dir, w, "rgb", name)).convert("RGB")
            tag = Image.open(os.path.join(data_dir, w, "tag", name)).convert("L")
            if rgb.size != (size, size):
                rgb = rgb.resize((size, size), Image.BILINEAR)
            if tag.size != (size, size):
                tag = tag.resize((size, size), Image.NEAREST)
            from data_utils import load_class_lut
            lut = load_class_lut(data_dir)
            img_np = np.asarray(rgb, dtype=np.float32) / 255.0
            x = ((img_np.transpose(2, 0, 1) - np.array([0.485, 0.456, 0.406])[:, None, None]) /
                 np.array([0.229, 0.224, 0.225])[:, None, None])
            x = torch.from_numpy(x[None].astype(np.float32)).to(device)
            gt = lut[np.asarray(tag, dtype=np.uint8)]
            out = logits_of(model, arch, x)
            if out.shape[-2:] != gt.shape[-2:]:
                out = F.interpolate(out, size=gt.shape[-2:], mode="bilinear", align_corners=False)
            pred = out.argmax(1)[0].cpu().numpy().astype(np.uint8)
            gt_col = colorize(gt)
            pr_col = colorize(pred)
            over = (np.asarray(rgb, dtype=np.float32) * 0.45 + pr_col.astype(np.float32) * 0.55).astype(np.uint8)
            panel = np.concatenate([np.asarray(rgb, dtype=np.uint8), gt_col, pr_col, over], axis=1)
            Image.fromarray(panel).save(os.path.join(out_dir, f"{w}_{k}.png"))


def print_metrics(per, overall, title="", max_len=14):
    print(f"\n=== {title} ===")
    hdr = f"{'weather':<{max_len}} {'n':>3}  " + " ".join(f"{c:>10}" for c in CLASS_NAMES) + f" {'mIoU':>7} {'mIoU_fg':>7}"
    print(hdr)
    for w, m in per.items():
        vals = " ".join(f"{v:>10.4f}" for v in m["iou"])
        print(f"{w:<{max_len}} {m['n']:>3}  {vals} {m['miou']:>7.4f} {m['miou_fg']:>7.4f}")
    vals = " ".join(f"{v:>10.4f}" for v in overall["iou"])
    print(f"{'ALL(micro)':<{max_len}} {'':>3}  {vals} {overall['miou']:>7.4f} {overall['miou_fg']:>7.4f}")


def load_ckpt_model(ckpt, arch, data_classes=4, weights=None, device="cuda"):
    if weights is None and arch == "segformer":
        # 训练时会在 <ckpt>.json 里记下 weights 来源；评估时复用它的 config，避免再连 HF
        j = ckpt + ".json"
        if os.path.exists(j):
            try:
                with open(j, encoding="utf-8") as f:
                    weights = json.load(f).get("weights")
            except Exception:
                pass
    model = build_model(arch, data_classes, weights=weights, config_only=True)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device)


def build_parser():
    ap = argparse.ArgumentParser(description="评估道路语义分割模型")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="segformer", choices=["segformer", "unet"])
    ap.add_argument("--weights", default=None, help="SegFormer 的 config 来源（本地模型目录或 HF id），评估时只读 config")
    ap.add_argument("--weathers", default="all")
    ap.add_argument("--val-per-weather", type=int, default=15)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-pred", default="", help="把预测拼图存到该目录")
    ap.add_argument("--save-json", default="")
    return ap


def run(args):
    t0 = time.time()
    weathers = resolve_weathers(args.data, args.weathers)
    model = load_ckpt_model(args.ckpt, args.arch, weights=args.weights, device=args.device)
    print(f"模型 {args.arch} 参数量 {count_params_m(model):.2f} M | 权重 {args.ckpt} | 设备 {args.device}")
    per, overall = evaluate_datasets(model, args.arch, args.data, weathers,
                                     args.val_per_weather, args.size, args.device, args.batch)
    print_metrics(per, overall, title=f"{os.path.basename(args.ckpt)} on {args.data}")
    if args.save_pred:
        save_predictions(model, args.arch, args.data, weathers, args.val_per_weather,
                         args.size, args.device, args.save_pred)
        print("预测拼图已存到", args.save_pred)
    res = {"ckpt": args.ckpt, "arch": args.arch, "classes": CLASS_NAMES,
           "per_weather": per, "overall": overall, "seconds": round(time.time() - t0, 1)}
    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("结果保存到", args.save_json)
    return res


if __name__ == "__main__":
    run(build_parser().parse_args())
