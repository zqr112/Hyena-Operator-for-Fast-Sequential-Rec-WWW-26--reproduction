# HyenaRec 复现 —— 机器学习理论课大作业（第 37 组）

本仓库在 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架中复现论文 **Hyena Operator for Fast Sequential Recommendation**（WWW '26, pp. 6887–6897）提出的 **HyenaRec**，并与框架自带的同类序列推荐模型（GRU4Rec、SASRec、TiSASRec、ContraRec）在 Grocery and Gourmet Food 与 MovieLens-1M 两个数据集上对比。

## 目录结构

```
.
├── code/
│   └── ReChorus-master/                 # 框架源码（含我们新增的文件）
│       ├── src/models/sequential/
│       │   ├── HyenaRec.py              # ★ 复现的模型（新增）
│       │   ├── SASRec.py / TiSASRec.py / GRU4Rec.py / ContraRec.py
│       │   └── __init__.py
│       └── data/
│           ├── Grocery_and_Gourmet_Food/ # 数据集（train/dev/test.csv）
│           └── MovieLens_1M/
│               ├── ratings.dat           # 原始数据
│               └── prepare_ml1m.py       # ★ ML-1M 预处理脚本（新增）
├── tools/
│   ├── collect_results.py               # 日志 → CSV 汇总
│   ├── make_tables.py                   # 日志 → 报告表格
│   ├── make_figures.py                  # 日志 → 图表
│   └── bench_conv.py                    # 卷积 / 注意力复杂度基准
├── results/
│   ├── logs/                            # 全部训练日志（原始记录）
│   ├── figs/                            # 报告用图
│   ├── summary.csv                      # 汇总指标
│   ├── tables.md                        # 报告表格（脚本生成）
│   └── bench_conv.csv                   # 效率基准结果
├── docs/
│   ├── HyenaRec_paper.pdf               # 原论文
│   ├── 报告.pdf                          # 实验报告
│   ├── HyenaRec-选题与实验方案.md
│   └── 环境与运行说明.md
└── README.md
```

## 环境

本项目在 Windows + Python 3.10 + PyTorch 2.2.2 (CUDA 12.1) 下完成，GPU 为 RTX 4060 Laptop 8GB。

```bash
python -m pip install -r requirements.txt
```

主要依赖：`torch==2.2.2+cu121`、`numpy==1.26.4`、`pandas`、`matplotlib`。CPU 亦可运行（`--gpu -1`），只是较慢。

## 数据准备

**Grocery_and_Gourmet_Food** 已随框架提供，直接可用。

**MovieLens-1M** 需要先下载原始 `ml-1m.zip`（https://files.grouplens.org/datasets/movielens/ml-1m.zip），解压后把 `ratings.dat` 放到 `code/ReChorus-master/data/MovieLens_1M/`，然后：

```bash
cd code/ReChorus-master/data/MovieLens_1M
python prepare_ml1m.py
```

脚本逻辑与论文口径对齐：全部评分视为正反馈（不设评分阈值）→ 迭代 5-core 过滤 → id 从 1 重编号 → 按时间排序 leave-one-out 划分（最后一条 test、倒数第二条 dev）→ dev/test 各采 99 个负例。输出 `train.csv` / `dev.csv` / `test.csv` 与 `stats.json`（6040 用户 / 3416 物品 / 平均长度 165.5，与论文 Table 2 一致）。

为了控制计算量，训练集默认只保留每用户最近 20 个前缀样本（约 12.1 万条），dev/test 保持全量。协议二需要全量训练集，可用环境变量另生成一份：

```bash
# Windows PowerShell
$env:ML1M_OUT=".../data/MovieLens_1M_full"; $env:ML1M_TRAIN_PREFIX="0"
python prepare_ml1m.py      # 全量 98.7 万条训练样本
```

`ML1M_OUT` 指定输出目录，`ML1M_RAW` 可指定原始数据目录，`ML1M_TRAIN_PREFIX` 控制前缀样本数（0 为全量）。

## 运行

所有命令在 `code/ReChorus-master/src` 下执行。

HyenaRec（本文模型）：

```bash
python main.py --model_name HyenaRec --dataset Grocery_and_Gourmet_Food \
    --path ../data --gpu 0 --num_workers 0 --random_seed 0 \
    --emb_size 64 --history_max 50 --batch_size 128 --lr 0.0002 \
    --dropout 0.2 --epoch 100 --num_layers 2 --order 2 --poly_order 16 \
    --conv_mode direct --log_file ../../results/logs/HyenaRec_grocery_s0.txt
```

SASRec（其余基线同理，替换 `--model_name` 即可；SASRec / TiSASRec 需加 `--num_layers 2`）：

```bash
python main.py --model_name SASRec --dataset Grocery_and_Gourmet_Food \
    --path ../data --gpu 0 --num_workers 0 --random_seed 0 \
    --emb_size 64 --history_max 50 --batch_size 128 --lr 0.0002 \
    --dropout 0.2 --epoch 100 --num_layers 2 \
    --log_file ../../results/logs/SASRec_grocery_s0.txt
```

ML-1M 只把 `--dataset` 换成 `MovieLens_1M`。

协议二（论文口径，全库交叉熵 + 全库排序 + 全量样本）。先应用 `tools/patch_ce_loss.py` 给框架增加 `--loss_type` 选项（默认 `bpr`，不影响原有行为）：

```bash
python tools/patch_ce_loss.py     # 只执行一次

python main.py --model_name HyenaRec --dataset MovieLens_1M_full \
    --path ../data --gpu 0 --num_workers 0 --random_seed 0 \
    --emb_size 64 --history_max 200 --batch_size 128 --lr 0.001 \
    --dropout 0.2 --epoch 35 --loss_type ce --test_all 1 \
    --num_layers 2 --order 2 --poly_order 64 --conv_mode direct \
    --log_file ../../results/logs/CE_HyenaRec_ml1m_L200.txt
```

`--loss_type ce` 用全库 softmax 交叉熵训练（正样本在第 0 列，其余为全部候选），`--test_all 1` 把评测改成对全部 3416 个物品排序。两个选项对任意 `SequentialModel` 子类生效，可直接换 `--model_name SASRec` 复算基线。

### HyenaRec 专属参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `--order` | 递归阶数 \(O\)（长路径级数） | 2 |
| `--poly_order` | Legendre 展开项数 \(K\) | 16 |
| `--kernel_len` | 卷积核长度，0 表示取序列长度 | 0 |
| `--conv_mode` | `fft` 用 FFT 实现，`direct` 用 `conv1d` | `fft` |
| `--kernel_param` | `legendre` 多项式参数化 / `free` 直接学核 | `legendre` |
| `--kernel_norm` | `f1` 启用逐通道 L1 归一化 / `none` | `none` |

> 注意：部分机器上 cuFFT 与驱动不兼容会触发访问冲突（0xC0000005），此时请用 `--conv_mode direct`，两者数学等价。

## 结果汇总

详见 `results/summary.csv`、`results/tables.md` 与报告。本仓库跑了两套协议：

**协议一（框架默认：BPR + 99 负例 + L=50）**：HyenaRec 在短序列数据集（Grocery，平均长度 10.3）上略低于注意力基线；在长序列数据集（ML-1M，平均长度 165.5）上与 SASRec / TiSASRec 持平或略优（HR@10 0.7466 为最高，NDCG@10 差 0.0013）。

**协议二（对齐论文：全库交叉熵 + 全库排序 + 全量训练样本 + L=200 + K=64 + lr 1e-3）**：

| 模型 | HR@10 | NDCG@10 | 论文 NDCG@10 |
|---|---|---|---|
| HyenaRec | 0.3424 | **0.2006** | 0.2007 |
| SASRec | 0.3225 | 0.1906 | 0.18293 |

HyenaRec 的 NDCG@10 与论文相差 0.0001，复现成立；对 SASRec 领先 HR@10 1.99、NDCG@10 1.00 个百分点（相对 +6.2% / +5.3%，论文报 +9.7%，缺口来自本方基线更强）。**要点：同一对模型只换目标函数与评测口径，结论就从持平变成 HyenaRec 领先**，判决性的是协议而非实现。

## 复现说明

三处实现细节对结果影响较大，均在报告中记录了排查过程：

1. 卷积核方向：`F.conv1d` 是互相关，需 `flip` 核；
2. padding 必须取 `kernel_len - 1` 而非 `seq_len - 1`，否则当 batch 内序列短于核长时输出维度错误；
3. Legendre 基需在 `[-1, 1]` 上按 `linspace` 生成，用三项递推而非显式多项式展开，以避免高维数值不稳定。

## 引用

```bibtex
@inproceedings{liu2026hyena,
  title     = {Hyena Operator for Fast Sequential Recommendation},
  author    = {Liu, Jiahao and Li, Lin and Li, Zhiyuan and Hu, Kaixi and Shi, Kaize and Yuan, Jingling},
  booktitle = {Proceedings of the ACM Web Conference 2026},
  pages     = {6887--6897},
  year      = {2026}
}
```
