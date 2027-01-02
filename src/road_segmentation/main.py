# -*- coding: utf-8 -*-
"""road_segmentation 一键入口（OpenHUTB 可行驶区域语义分割）。

    python main.py                      # 默认 --stage all：采集(若没数据) → 训练 clear/all 两模型 → 评估对比
    python main.py --stage collect --frames 100
    python main.py --stage train --train-weathers clear_noon --out weights/segformer_clear.pth
    python main.py --stage eval --ckpt weights/segformer_all.pth

先决条件（collect 阶段）：OpenHUTB 已启动（CarlaUE4.exe/StartOpenHUTB.bat，默认 localhost:2000）。
"""
import argparse
import json
import os
import sys
import time

import torch

import collect as collect_mod
import evaluate as eval_mod
import train as train_mod
from data_utils import CLASS_NAMES, list_weathers


def build_parser():
    ap = argparse.ArgumentParser(description="OpenHUTB 可行驶区域语义分割（road_segmentation）")
    ap.add_argument("--stage", default="all", choices=["all", "collect", "train", "eval"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out-dir", default="weights")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--arch", default="segformer", choices=["segformer", "unet"])
    ap.add_argument("--weights", default=None, help="SegFormer 预训练权重（本地目录如 D:/models/segformer-b0 或 HF 名）")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--val-per-weather", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # collect
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--map", default="")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--weathers", default="clear_noon,wet_sunset,hard_rain_noon,fog,clear_night")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--force-collect", action="store_true")
    # train / eval
    ap.add_argument("--train-weathers", default="all")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--eval-weathers", default="all")
    ap.add_argument("--save-pred", default="")
    return ap


def _collect(a, out_dir):
    ns = argparse.Namespace(host=a.host, port=a.port, map=a.map, out=out_dir, weathers=a.weathers,
                            frames=a.frames, size=a.size, timeout=a.timeout, teleport_each=False,
                            seed=a.seed, probe=False)
    collect_mod.run_collect(ns)


def _train(a, weathers, out):
    ns = argparse.Namespace(data=a.data, weathers=weathers, out=out, arch=a.arch, weights=a.weights,
                            epochs=a.epochs, batch=a.batch, lr=a.lr, size=a.size,
                            val_per_weather=a.val_per_weather, workers=a.workers, seed=a.seed,
                            device=a.device)
    return train_mod.run(ns)


def _eval(a, ckpt, weathers="all", save_pred=""):
    ns = argparse.Namespace(data=a.data, ckpt=ckpt, arch=a.arch, weights=a.weights, weathers=weathers,
                            val_per_weather=a.val_per_weather, size=a.size, batch=a.batch,
                            device=a.device, save_pred=save_pred, save_json="")
    return eval_mod.run(ns)


def _write_comparison(a, results):
    """results: {tag: eval_res}；输出 results/comparison.{json,md} 并打印。"""
    os.makedirs(a.results_dir, exist_ok=True)
    tags = list(results.keys())
    weathers = list(results[tags[0]]["per_weather"].keys()) + ["ALL(micro)"]

    def get(res, w):
        if w == "ALL(micro)":
            m = res["overall"]
        else:
            m = res["per_weather"][w]
        return {"iou_road": round(m["iou"][0], 4), "miou": round(m["miou"], 4), "miou_fg": round(m["miou_fg"], 4)}

    table = {}
    for w in weathers:
        table[w] = {t: get(results[t], w) for t in tags}
    with open(os.path.join(a.results_dir, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": CLASS_NAMES, "table": table}, f, ensure_ascii=False, indent=2)

    lines = ["| 测试天气 | " + " | ".join(f"{t} mIoU / IoU_road" for t in tags) + " |",
             "|---|" + "---|" * len(tags)]
    for w in weathers:
        cells = [f"{table[w][t]['miou']:.4f} / {table[w][t]['iou_road']:.4f}" for t in tags]
        lines.append(f"| {w} | " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(a.results_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n=== 对比表（mIoU / IoU_road，4 类含背景；测试集=每种天气最后 val_per_weather 帧）===")
    print(md)
    return table


def main():
    a = build_parser().parse_args()
    if a.stage == "collect":
        _collect(a, a.data)
        return
    if a.stage == "train":
        out = a.out or os.path.join(a.out_dir, f"{a.arch}.pth")
        _train(a, a.train_weathers, out)
        return
    if a.stage == "eval":
        if not a.ckpt:
            raise SystemExit("--stage eval 需要 --ckpt <权重.pth>")
        _eval(a, a.ckpt, a.eval_weathers, a.save_pred)
        return

    # ---------------- stage all ----------------
    t0 = time.time()
    if a.force_collect or not os.path.exists(os.path.join(a.data, "class_map.json")) or not list_weathers(a.data):
        print("[main] 数据不存在 → 先采集（需要 OpenHUTB 已启动）")
        _collect(a, a.data)
    ws = list_weathers(a.data)
    if not ws:
        raise SystemExit("没有采集到数据：先启动 OpenHUTB 再运行，或准备 data/ 目录")
    clear_w = "clear_noon" if "clear_noon" in ws else ws[0]
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.results_dir, exist_ok=True)

    # 1) 只在晴天训练 / 全部天气训练 各一个模型（同 arch / 同超参）
    runs = [("clear", clear_w)]
    if len(ws) > 1:
        runs.append(("all", "all"))
    ckpts = {}
    for tag, tw in runs:
        out = os.path.join(a.out_dir, f"{a.arch}_{tag}.pth")
        print(f"\n[main] === 训练模型 {tag}（train_weathers={tw}）→ {out} ===")
        _train(a, tw, out)
        ckpts[tag] = out
    # 2) 都在全部天气测试帧上评
    results = {}
    for tag, ckpt in ckpts.items():
        pred_dir = os.path.join(a.results_dir, "pred", tag)
        print(f"\n[main] === 评估模型 {tag}（ckpt={ckpt}）===")
        results[tag] = _eval(a, ckpt, "all", pred_dir)
    # 3) 对比表
    _write_comparison(a, results)
    print(f"[main] 全部完成，用时 {time.time()-t0:.0f}s；结果在 {a.results_dir}/（comparison.md / comparison.json / pred/）")


if __name__ == "__main__":
    main()
