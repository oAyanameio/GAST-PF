#!/usr/bin/env python3
"""五场景训练实时监控：每 60 秒刷新状态表并追加到 monitor.txt。"""
import csv
import glob
import os
import subprocess
import time
from datetime import datetime, timedelta

ROOT = "outputs/trajgap_bench_gast_bestof20_seed2024"
OUT = os.path.join(ROOT, "logs", "monitor.txt")
STATE = os.path.join(ROOT, "logs", ".monitor_state.json")
SCENES = ["ETH-M", "HOTEL-M", "UNIV-M", "ZARA1-M", "ZARA2-M"]
PREV = {}


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def scene_state(scene):
    pat = glob.glob(f"{ROOT}/*{scene}*/train/logs/version_*/metrics.csv")
    if not pat:
        return dict(scene=scene, epoch=0, ade=None, fde=None, best=None,
                    best_ep=None, loss=None, eta="-", done=False)
    # resume 会新建 version_N，取 epoch 最大的那个文件
    best_file, best_ep_seen = None, -1
    for f in pat:
        try:
            rows = [r for r in csv.DictReader(open(f)) if num(r.get("val_new_minFDE20")) is not None]
        except Exception:
            continue
        if not rows:
            continue
        ep = int(float(rows[-1]["epoch"]))
        if ep > best_ep_seen:
            best_ep_seen, best_file = ep, f
    if best_file is None:
        return dict(scene=scene, epoch=0, ade=None, fde=None, best=None,
                    best_ep=None, loss=None, eta="-", done=False)
    f = best_file
    rows = list(csv.DictReader(open(f)))
    val = [r for r in rows if num(r.get("val_new_minFDE20")) is not None]
    los = [r for r in rows if num(r.get("train/loss_epoch")) is not None]
    ep = int(float(val[-1]["epoch"])) if val else 0
    fde = num(val[-1]["val_new_minFDE20"]) if val else None
    ade = num(val[-1]["val_new_minADE20"]) if val else None
    loss = num(los[-1]["train/loss_epoch"]) if los else None
    best_ep, best = None, None
    for r in val:
        v = num(r["val_new_minFDE20"])
        if v is not None and (best is None or v < best):
            best, best_ep = v, int(float(r["epoch"]))
    done = bool(glob.glob(f"{ROOT}/*{scene}*/eval/**/results.json", recursive=True))
    eta = "-"
    prev = PREV.get(scene)
    if prev and ep > prev[1]:
        per = (time.time() - prev[0]) / (ep - prev[1])
        PREV[scene] = (time.time(), ep)
        if not done:
            eta = (datetime.now() + timedelta(seconds=per * (100 - ep))).strftime("%d日%H:%M")
    elif not prev:
        PREV[scene] = (time.time(), ep)
    return dict(scene=scene, epoch=ep, ade=ade, fde=fde, best=best,
                best_ep=best_ep, loss=loss, eta=eta, done=done)


def gpu_line():
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
             "--format=csv,noheader"], text=True)
        return " | ".join(x.replace(" MiB", "M").replace(" %", "%").strip()
                          for x in o.strip().splitlines())
    except Exception:
        return "nvidia-smi 不可用"


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    while True:
        lines = [f"=== {datetime.now():%F %T} ==="]
        for s in SCENES:
            st = scene_state(s)
            if st["done"]:
                lines.append(f"{s:8s} 完成 (eval 已有 results.json)")
                continue
            fde = f"{st['fde']:.4f}" if st["fde"] else "  -   "
            ade = f"{st['ade']:.4f}" if st["ade"] else "  -   "
            loss = f"{st['loss']:.4f}" if st["loss"] else "  -   "
            lines.append(
                f"{s:8s} epoch {st['epoch']:3d}/100  "
                f"loss {loss}  val {ade}/{fde}  "
                f"best {st['best']:.4f}@{st['best_ep']}  ETA {st['eta']}"
                if st["best"] is not None else
                f"{s:8s} epoch {st['epoch']:3d}/100  loss {loss}  (无验证)")
        lines.append("GPU: " + gpu_line())
        with open(OUT, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
