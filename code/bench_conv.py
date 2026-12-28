# -*- coding: UTF-8 -*-
"""效率基准：因果长卷积不同实现 + 自注意力，随序列长度的耗时曲线。

本机 CUDA 上的 torch.fft 会崩（cuFFT 与驱动不兼容），因此这里全部在 CPU 上测，
只用于说明渐近复杂度，不作为 GPU 绝对性能结论。
输出 results/bench_conv.csv
"""

import csv
import os
import time

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, r"D:\机器学习理论课大作业\code\ReChorus-master\src")
from models.sequential.HyenaRec import causal_conv_fft, causal_conv_direct  # noqa: E402

ROOT = r"D:\机器学习理论课大作业"
OUT = os.path.join(ROOT, "results", "bench_conv.csv")
LENGTHS = [20, 50, 100, 200, 400, 800]
BATCH, DIM, N_REPEAT = 32, 64, 3


def timeit(fn):
    fn()  # 预热
    best = float("inf")
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000  # ms


def self_attention(x):
    q = k = v = x
    scores = torch.softmax(q @ k.transpose(1, 2) / (DIM ** 0.5), dim=-1)
    return scores @ v


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rows = []
    for L in LENGTHS:
        v = torch.randn(BATCH, L, DIM)
        kernel = torch.randn(DIM, L)
        t_fft = timeit(lambda: causal_conv_fft(v, kernel))
        t_dir = timeit(lambda: causal_conv_direct(v, kernel))
        t_att = timeit(lambda: self_attention(v))
        rows.append({"L": L, "fft_ms": round(t_fft, 2), "direct_ms": round(t_dir, 2),
                     "attention_ms": round(t_att, 2)})
        print("L=%-4d fft=%7.2fms  direct=%7.2fms  attention=%7.2fms" % (L, t_fft, t_dir, t_att))

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["L", "fft_ms", "direct_ms", "attention_ms"])
        w.writeheader()
        w.writerows(rows)
    print("已写入", OUT)


if __name__ == "__main__":
    main()
