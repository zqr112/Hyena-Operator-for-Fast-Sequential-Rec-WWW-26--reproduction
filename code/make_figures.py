# -*- coding: UTF-8 -*-
"""从 results/logs 里的 ReChorus 日志生成报告用图。

用法：python make_figures.py
输出到 results/figs/*.png
"""

import glob
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:\机器学习理论课大作业"
LOG_DIR = os.path.join(ROOT, "results", "logs")
FIG_DIR = os.path.join(ROOT, "results", "figs")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RE_BEST = re.compile(r"Best Iter\(dev\)=\s*(\d+)\s+dev=\((.*?)\)")
RE_TEST = re.compile(r"Test After Training:\s*\((.*?)\)")
RE_EPOCH = re.compile(r"Epoch\s+(\d+)\s+loss=([\d.]+)\s+\[([\d.]+)\s*s\]\s+dev=\(([^)]*)\)")
RE_PARAMS = re.compile(r"#params:\s*([\d,]+)")

MODEL_ORDER = ["GRU4Rec", "SASRec", "TiSASRec", "ContraRec", "HyenaRec"]
DS_NAME = {"grocery": "Grocery", "ml1m": "ML-1M"}


def parse_metrics(text):
    return {k: float(v) for k, v in re.findall(r"([A-Za-z]+@\d+):\s*([\d.\-]+)", text)}


def load_log(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m_test = RE_TEST.search(txt)
    if not m_test:
        return None
    rec = {"test": parse_metrics(m_test.group(1))}
    m_best = RE_BEST.search(txt)
    if m_best:
        rec["best_iter"] = int(m_best.group(1))
        rec["dev"] = parse_metrics(m_best.group(2))
    m_p = RE_PARAMS.search(txt)
    rec["params"] = int(m_p.group(1).replace(",", "")) if m_p else None
    rec["curve"] = [(int(e[0]), float(e[1]), float(e[2]), parse_metrics(e[3]))
                    for e in RE_EPOCH.findall(txt)]
    return rec


def collect_matrix():
    """{dataset: {model: [records]}}，文件名形如 Model_ds_s0.txt"""
    data = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(LOG_DIR, "*_s*.txt")):
        base = os.path.basename(path)[:-4]
        m = re.match(r"^(\w+?)_(grocery|ml1m)_s(\d+)$", base)
        if not m:
            continue
        rec = load_log(path)
        if rec:
            rec["seed"] = int(m.group(3))
            data[m.group(2)][m.group(1)].append(rec)
    return data


def fig_main_bars(data):
    """图：两数据集上各模型的 HR@10 与 NDCG@10（mean±std）"""
    metrics = ["HR@10", "NDCG@10"]
    datasets = [d for d in ["grocery", "ml1m"] if d in data]
    fig, axes = plt.subplots(len(metrics), len(datasets),
                             figsize=(5.2 * len(datasets), 3.6 * len(metrics)), squeeze=False)
    for j, ds in enumerate(datasets):
        models = [m for m in MODEL_ORDER if m in data[ds]]
        for i, met in enumerate(metrics):
            ax = axes[i][j]
            means, stds = [], []
            for m in models:
                vals = [r["test"].get(met, np.nan) for r in data[ds][m]]
                means.append(np.nanmean(vals))
                stds.append(np.nanstd(vals))
            colors = ["#8fb8de"] * len(models)
            if "HyenaRec" in models:
                colors[models.index("HyenaRec")] = "#d95f02"
            ax.bar(range(len(models)), means, yerr=stds, capsize=3, color=colors)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, fontsize=8, rotation=15)
            ax.set_title("%s - %s" % (DS_NAME.get(ds, ds), met), fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            lo = min(means) * 0.9
            ax.set_ylim(lo, max(means) * 1.06)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_main_results.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("写出", out)


def fig_k_sensitivity():
    """图：Legendre 基阶数 K 的影响（Grocery, order=2, seed 0）"""
    base = load_log(os.path.join(LOG_DIR, "HyenaRec_grocery_s0.txt"))
    kmap = {4: "ab_K4", 8: "ab_K8", 16: "HyenaRec_grocery_s0", 32: "ab_K32"}
    pts = []
    for k, tag in sorted(kmap.items()):
        rec = base if tag == "HyenaRec_grocery_s0" else load_log(os.path.join(LOG_DIR, "HyenaRec_grocery_%s.txt" % tag))
        if rec:
            pts.append((k, rec["test"].get("HR@10"), rec["test"].get("NDCG@10")))
    if not pts:
        return
    ks = [p[0] for p in pts]
    fig, ax1 = plt.subplots(figsize=(5.2, 3.4))
    ax1.plot(ks, [p[1] for p in pts], "o-", color="#1b9e77", label="HR@10")
    ax1.plot(ks, [p[2] for p in pts], "s--", color="#7570b3", label="NDCG@10")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("Legendre 基阶数 K")
    ax1.set_ylabel("指标值")
    ax1.set_title("K 敏感性（Grocery, order=2, seed 0）", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_k_sensitivity.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("写出", out)


def fig_ablation():
    """图：消融实验结果（Grocery, seed 0），相对默认配置"""
    base = load_log(os.path.join(LOG_DIR, "HyenaRec_grocery_s0.txt"))
    if not base:
        return
    items = [("K=4", "ab_K4"), ("K=8", "ab_K8"), ("K=16\n(默认)", None),
             ("K=32", "ab_K32"), ("O=1", "ab_O1"), ("O=3", "ab_O3"),
             ("自由核", "ab_free"), ("L1 归一", "ab_f1")]
    labels, vals, params = [], [], []
    for label, tag in items:
        rec = base if tag is None else load_log(os.path.join(LOG_DIR, "HyenaRec_grocery_%s.txt" % tag))
        if not rec:
            continue
        labels.append(label)
        vals.append((rec["test"].get("HR@10") - base["test"]["HR@10"]) * 100)
        params.append(rec["params"] or 0)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    colors = ["#d95f02" if v == 0 else ("#1b9e77" if v > 0 else "#7570b3") for v in vals]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("HR@10 相对默认配置的变化（百分点）")
    ax.set_title("消融实验（Grocery, seed 0）", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig5_ablation.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("写出", out)


def fig_efficiency():
    """图：FFT / 直接卷积 / 自注意力随序列长度的 CPU 耗时"""
    csv_path = os.path.join(ROOT, "results", "bench_conv.csv")
    if not os.path.exists(csv_path):
        return
    L, fft, direct, att = [], [], [], []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            L.append(int(parts[0])); fft.append(float(parts[1]))
            direct.append(float(parts[2])); att.append(float(parts[3]))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.loglog(L, fft, "o-", label="因果长卷积 (FFT)")
    ax.loglog(L, direct, "s-", label="因果长卷积 (直接)")
    ax.loglog(L, att, "^-", label="自注意力")
    ax.set_xlabel("序列长度 L")
    ax.set_ylabel("单次前向耗时 (ms, CPU)")
    ax.set_title("复杂度实测（batch=32, d=64, CPU）", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_efficiency.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("写出", out)


def fig_train_curve(ds="grocery"):
    """图：Grocery 上 HyenaRec 与 SASRec 的 dev NDCG@5 训练曲线（seed 0）"""
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    plotted = False
    for model, color in [("SASRec", "#1b9e77"), ("TiSASRec", "#7570b3"), ("HyenaRec", "#d95f02")]:
        path = os.path.join(LOG_DIR, "%s_%s_s0.txt" % (model, ds))
        if not os.path.exists(path):
            continue
        rec = load_log(path)
        if not rec or not rec["curve"]:
            continue
        ep = [c[0] for c in rec["curve"]]
        val = [c[3].get("NDCG@5", np.nan) for c in rec["curve"]]
        ax.plot(ep, val, "-", color=color, label=model)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Epoch")
    ax.set_ylabel("dev NDCG@5")
    ax.set_title("%s 验证集收敛曲线（seed 0）" % DS_NAME.get(ds, ds), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_train_curve_%s.png" % ds)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("写出", out)


def main():
    data = collect_matrix()
    if data:
        fig_main_bars(data)
    fig_k_sensitivity()
    fig_ablation()
    fig_efficiency()
    fig_train_curve("grocery")
    fig_train_curve("ml1m")


if __name__ == "__main__":
    main()
