# -*- coding: UTF-8 -*-
""" MovieLens-1M 预处理：生成 ReChorus Top-K 任务所需格式

流程与 ReChorus 官方 notebook 保持一致：
    1. 评分 >= 4 视为正反馈；
    2. 迭代 5-core 过滤；
    3. 用户、物品 id 从 1 开始重新编号；
    4. 按时间排序后 leave-one-out 划分：最后一条 -> test，倒数第二条 -> dev，其余 -> train；
    5. dev/test 每条样本采样 99 个负例（排除该用户所有交互过的物品）。

输出（\t 分隔，带表头）：
    train.csv : user_id  item_id  time
    dev.csv   : user_id  item_id  time  neg_items
    test.csv  : user_id  item_id  time  neg_items
"""

import os
import io
import json
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from collections import Counter

ROOT = os.environ.get("ML1M_OUT", r"D:\机器学习理论课大作业\code\ReChorus-master\data\MovieLens_1M")
RAW_DIR = os.environ.get("ML1M_RAW", os.path.join(ROOT, "ml-1m"))
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
NEG_ITEMS = 99
SEED = 0
MIN_RATING = 0   # 0 = 全部评分都算正反馈（论文口径）；改成 4 则只保留好评
TRAIN_PREFIX = int(os.environ.get("ML1M_TRAIN_PREFIX", 20))  # 每个用户只保留最近 N 个前缀样本用于训练（0 表示全量，约 98.7 万条）


def ensure_raw():
    os.makedirs(RAW_DIR, exist_ok=True)
    dat = os.path.join(RAW_DIR, "ratings.dat")
    if os.path.exists(dat):
        print("原始文件已存在，跳过下载")
        return dat
    zpath = os.path.join(ROOT, "ml-1m.zip")
    if not os.path.exists(zpath):
        print("下载 ml-1m.zip ...")
        urllib.request.urlretrieve(URL, zpath)
    print("解压 ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW_DIR)
    # 压缩包内层级可能是 ml-1m/ml-1m/ratings.dat
    if not os.path.exists(dat):
        for base, _, files in os.walk(RAW_DIR):
            if "ratings.dat" in files:
                return os.path.join(base, "ratings.dat")
    return dat


def read_ratings(path):
    rows = []
    with io.open(path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 4:
                continue
            uid, iid, rating, ts = parts
            rows.append((uid, iid, float(rating), int(ts)))
    print("原始评分数：%d" % len(rows))
    return rows


def five_core(rows):
    """迭代做 5-core 过滤，直到用户和物品都满足 >= 5 条正反馈。

    正反馈口径与论文一致：ML-1M 的全部评分都视为正反馈（不设评分阈值），
    论文 Table 2 报告的 6040 用户 / 3416 物品 / 平均序列长 165.5 即由此得到。
    """
    pos = [(u, i, t) for u, i, r, t in rows if r >= MIN_RATING]
    print("正反馈数（rating>=%g，0 表示全部评分）：%d" % (MIN_RATING, len(pos)))
    while True:
        u_cnt = Counter(u for u, _, _ in pos)
        i_cnt = Counter(i for _, i, _ in pos)
        keep_u = {u for u, c in u_cnt.items() if c >= 5}
        keep_i = {i for i, c in i_cnt.items() if c >= 5}
        new_pos = [x for x in pos if x[0] in keep_u and x[1] in keep_i]
        if len(new_pos) == len(pos):
            break
        pos = new_pos
    print("5-core 之后：交互 %d，用户 %d，物品 %d"
          % (len(pos), len({u for u, _, _ in pos}), len({i for _, i, _ in pos})))
    return pos


def main():
    dat = ensure_raw()
    rows = read_ratings(dat)
    pos = five_core(rows)

    # 连续 id（从 1 开始）
    users = sorted({u for u, _, _ in pos}, key=lambda x: int(x))
    items = sorted({i for _, i, _ in pos}, key=lambda x: int(x))
    u2id = {u: k + 1 for k, u in enumerate(users)}
    i2id = {i: k + 1 for k, i in enumerate(items)}

    df = pd.DataFrame([(u2id[u], i2id[i], t) for u, i, t in pos],
                      columns=["user_id", "item_id", "time"])
    df.sort_values(["user_id", "time"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    n_user, n_item = len(users), len(items)

    # leave-one-out
    train_rows, dev_rows, test_rows = [], [], []
    for uid, g in df.groupby("user_id"):
        seq = g[["item_id", "time"]].values.tolist()
        prefixes = seq[:-2]
        if TRAIN_PREFIX > 0:
            prefixes = prefixes[-TRAIN_PREFIX:]
        train_rows.extend([(uid, i, t) for i, t in prefixes])
        dev_rows.append((uid, seq[-2][0], seq[-2][1]))
        test_rows.append((uid, seq[-1][0], seq[-1][1]))

    train_df = pd.DataFrame(train_rows, columns=["user_id", "item_id", "time"])
    print("划分：train %d / dev %d / test %d" % (len(train_df), len(dev_rows), len(test_rows)))

    # 负采样：排除用户全部交互过的物品
    clicked = df.groupby("user_id")["item_id"].apply(lambda s: set(s.tolist())).to_dict()
    rng = np.random.RandomState(SEED)
    all_items = np.arange(1, n_item + 1)

    def sample_neg(records):
        neg = []
        for uid, _, _ in records:
            banned = clicked[uid]
            picked = []
            while len(picked) < NEG_ITEMS:
                cand = int(rng.choice(all_items))
                if cand not in banned and cand not in picked:
                    picked.append(cand)
            neg.append(picked)
        return neg

    dev_df = pd.DataFrame(dev_rows, columns=["user_id", "item_id", "time"])
    test_df = pd.DataFrame(test_rows, columns=["user_id", "item_id", "time"])
    dev_df["neg_items"] = sample_neg(dev_rows)
    test_df["neg_items"] = sample_neg(test_rows)

    out = os.path.join(ROOT, "demo")
    os.makedirs(out, exist_ok=True)
    # 覆盖到 MovieLens_1M 根目录，与 Grocery 的组织方式一致
    train_df.to_csv(os.path.join(ROOT, "train.csv"), sep="\t", index=False)
    dev_df.to_csv(os.path.join(ROOT, "dev.csv"), sep="\t", index=False)
    test_df.to_csv(os.path.join(ROOT, "test.csv"), sep="\t", index=False)

    stats = {"users": n_user, "items": n_item,
             "train": len(train_df), "dev": len(dev_df), "test": len(test_df),
             "interactions": len(df)}
    json.dump(stats, open(os.path.join(ROOT, "stats.json"), "w"), indent=2)
    print("统计：", stats)
    print("已写入：", ROOT)


if __name__ == "__main__":
    main()
