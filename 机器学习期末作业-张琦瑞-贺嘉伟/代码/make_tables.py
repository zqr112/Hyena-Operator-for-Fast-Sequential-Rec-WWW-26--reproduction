# -*- coding: UTF-8 -*-
"""从日志与数据文件生成报告用的 markdown 表格。

输出到 results/tables.md
"""

import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

ROOT = r"D:\机器学习理论课大作业"
LOG_DIR = os.path.join(ROOT, "results", "logs")
OUT = os.path.join(ROOT, "results", "tables.md")

MODELS = ["GRU4Rec", "SASRec", "TiSASRec", "ContraRec", "HyenaRec"]
DS = {"grocery": "Grocery", "ml1m": "ML-1M"}
METRICS = ["HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20"]

RE_BEST = re.compile(r"Best Iter\(dev\)=\s*\d+\s+dev=\(([^)]*)\)")
RE_TEST = re.compile(r"Test After Training:\s*\(([^)]*)\)")
RE_PARAMS = re.compile(r"#params:\s*([\d,]+)")
RE_EPOCH = re.compile(r"Epoch\s+\d+\s+loss=[\d.]+\s+\[([\d.]+)\s*s\]")


def metrics(text):
    return {k: float(v) for k, v in re.findall(r"([A-Za-z]+@\d+):\s*([\d.\-]+)", text)}


def load(path):
    if not os.path.exists(path):
        return None
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    m = RE_TEST.search(txt)
    if not m:
        return None
    rec = dict(metrics(m.group(1)))
    p = RE_PARAMS.search(txt)
    rec["params"] = int(p.group(1).replace(",", "")) if p else None
    eps = [float(x) for x in RE_EPOCH.findall(txt)]
    rec["epoch_time"] = float(np.mean(eps)) if eps else None
    return rec


def table_dataset():
    rows = []
    for name, d in [("Grocery", "Grocery_and_Gourmet_Food"), ("ML-1M", "MovieLens_1M")]:
        base = os.path.join(ROOT, "code", "ReChorus-master", "data", d)
        users, items, inter = set(), set(), 0
        for fn in ["train.csv", "dev.csv", "test.csv"]:
            path = os.path.join(base, fn)
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                next(f)
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 2:
                        continue
                    users.add(parts[0]); items.add(parts[1]); inter += 1
        # dev/test 的目标物品也要计入
        for fn in ["dev.csv", "test.csv"]:
            path = os.path.join(base, fn)
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                next(f)
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        items.add(parts[1])
        rows.append((name, len(users), len(items), inter, inter / max(len(users), 1),
                     1 - inter / (len(users) * len(items))))
    lines = ["| 数据集 | 用户数 | 物品数 | 交互数 | 平均长度 | 稀疏度 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s | %s | %.1f | %.2f%% |" %
                     (r[0], f"{r[1]:,}", f"{r[2]:,}", f"{r[3]:,}", r[4], r[5] * 100))
    return "\n".join(lines)


def table_main():
    out = ["| 数据集 | 模型 | " + " | ".join(METRICS) + " |",
           "|---|---|" + "---|" * len(METRICS)]
    for ds in ["grocery", "ml1m"]:
        for model in MODELS:
            recs = []
            for seed in [0, 1, 2]:
                r = load(os.path.join(LOG_DIR, "%s_%s_s%d.txt" % (model, ds, seed)))
                if r:
                    recs.append(r)
            if not recs:
                continue
            cells = []
            for met in METRICS:
                vals = [r[met] for r in recs if met in r]
                cells.append("%.4f±%.4f" % (np.mean(vals), np.std(vals)) if vals else "-")
            out.append("| %s | %s | %s |" % (DS[ds], model, " | ".join(cells)))
    return "\n".join(out)


def table_params():
    out = ["| 数据集 | 模型 | 参数量 | 每轮耗时(s) |", "|---|---|---|---|"]
    for ds in ["grocery", "ml1m"]:
        for model in MODELS:
            r = load(os.path.join(LOG_DIR, "%s_%s_s0.txt" % (model, ds)))
            if not r:
                continue
            out.append("| %s | %s | %s | %s |" % (
                DS[ds], model, f"{r['params']:,}" if r["params"] else "-",
                "%.1f" % r["epoch_time"] if r["epoch_time"] else "-"))
    return "\n".join(out)


def table_ablation():
    tags = [("ab_K4", "K=4"), ("ab_K8", "K=8"), ("-", "K=16（默认）"),
            ("ab_K32", "K=32"), ("ab_O1", "O=1"), ("ab_O3", "O=3"),
            ("ab_free", "自由卷积核"), ("ab_f1", "L1 归一化")]
    base = load(os.path.join(LOG_DIR, "HyenaRec_grocery_s0.txt"))
    out = ["| 配置 | 参数量 | HR@10 | NDCG@10 | 相对基线 |", "|---|---|---|---|---|"]
    for tag, label in tags:
        r = base if tag == "-" else load(os.path.join(LOG_DIR, "HyenaRec_grocery_%s.txt" % tag))
        if not r:
            continue
        delta = ""
        if base and tag != "-":
            delta = "%+.2f%%" % ((r["HR@10"] / base["HR@10"] - 1) * 100)
        out.append("| %s | %s | %.4f | %.4f | %s |" % (
            label, f"{r['params']:,}" if r["params"] else "-", r["HR@10"], r["NDCG@10"], delta))
    return "\n".join(out)


def main():
    parts = ["## 数据集统计\n", table_dataset(), "\n## 主结果\n", table_main(),
             "\n## 参数量与耗时\n", table_params(), "\n## 消融\n", table_ablation()]
    text = "\n".join(parts)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
