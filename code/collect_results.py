# -*- coding: UTF-8 -*-
"""扫描 results/logs 下的 ReChorus 日志，抽取指标汇总成 CSV。

用法：
    python collect_results.py            # 扫描全部日志
    python collect_results.py --out xxx.csv
"""

import argparse
import csv
import os
import re

ROOT = r"D:\机器学习理论课大作业"
LOG_DIR = os.path.join(ROOT, "results", "logs")

RE_PARAMS = re.compile(r"#params:\s*([\d,]+)")
RE_EPOCH = re.compile(r"Epoch\s+(\d+)\s+loss=([\d.]+)\s+\[([\d.]+)\s*s\]")
RE_BEST = re.compile(r"Best Iter\(dev\)=\s*(\d+)\s+dev=\((.*?)\)")
RE_TEST = re.compile(r"Test After Training:\s*\((.*?)\)")
RE_END = re.compile(r"END:")


def parse_metrics(text):
    """'(HR@5:0.37,NDCG@5:0.27,...)' -> dict"""
    out = {}
    for k, v in re.findall(r"([A-Za-z]+@\d+):\s*([\d.\-]+)", text):
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def parse_one(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    if not RE_TEST.search(txt):
        return None
    rec = {"file": os.path.basename(path)}
    m = RE_PARAMS.search(txt)
    rec["params"] = int(m.group(1).replace(",", "")) if m else ""
    epochs = RE_EPOCH.findall(txt)
    rec["epochs"] = len(epochs)
    rec["epoch_time"] = round(sum(float(e[2]) for e in epochs) / len(epochs), 2) if epochs else ""
    m = RE_BEST.search(txt)
    if m:
        rec["best_iter"] = int(m.group(1))
        rec.update({"dev_" + k: v for k, v in parse_metrics(m.group(2)).items()})
    rec.update(parse_metrics(RE_TEST.search(txt).group(1)))
    rec["finished"] = bool(RE_END.search(txt))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "summary.csv"))
    ap.add_argument("--dir", default=LOG_DIR, help="日志目录，默认 results/logs")
    args = ap.parse_args()

    rows = []
    for name in sorted(os.listdir(args.dir)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(args.dir, name)
        try:
            rec = parse_one(path)
        except Exception as e:
            print("跳过 %s: %s" % (name, e))
            continue
        if rec:
            rows.append(rec)

    cols = ["file", "params", "epochs", "epoch_time", "best_iter", "finished",
            "dev_HR@5", "dev_NDCG@5",
            "HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20", "HR@50", "NDCG@50"]
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("%-42s %8s %5s %8s %6s %8s %8s" % ("log", "params", "ep", "s/ep", "best", "HR@5", "NDCG@5"))
    for r in sorted(rows, key=lambda x: x["file"]):
        print("%-42s %8s %5s %8s %6s %8s %8s" % (
            r["file"], r["params"], r["epochs"], r["epoch_time"], r.get("best_iter", ""),
            r.get("HR@5", ""), r.get("NDCG@5", "")))
    print("\n共 %d 条，已写入 %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
