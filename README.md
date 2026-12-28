# HyenaRec 复现 —— 机器学习理论课大作业（第 37 组）

本仓库在 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架中复现论文 **Hyena Operator for Fast Sequential Recommendation**（WWW '26, pp. 6887–6897，论文清单第 37 行）提出的 **HyenaRec**，并与框架自带的同类序列推荐模型（SASRec、TiSASRec、GRU4Rec、ContraRec）在 Grocery and Gourmet Food 与 MovieLens-1M 两个数据集上对比。

- 小组编号：37
- 成员：张琦瑞、贺嘉伟
- 报告：`docs/报告.pdf`

## 主要结果

跑了两套协议，判决性的是协议而非实现。

**协议一（框架默认：BPR 排序损失 + 99 负例采样 + 每用户最近 20 个前缀样本 + L=50）**

| 数据集 | 模型 | HR@10 | NDCG@10 |
|---|---|---|---|
| Grocery | ContraRec | **0.4833±0.0022** | **0.3292±0.0012** |
| Grocery | TiSASRec | 0.4737±0.0018 | 0.3139±0.0025 |
| Grocery | SASRec | 0.4715±0.0031 | 0.3167±0.0010 |
| Grocery | HyenaRec | 0.4648±0.0026 | 0.3109±0.0014 |
| Grocery | GRU4Rec | 0.4517±0.0051 | 0.2799±0.0040 |
| ML-1M | HyenaRec | **0.7466±0.0030** | 0.5135±0.0021 |
| ML-1M | TiSASRec | 0.7459±0.0030 | **0.5148±0.0028** |
| ML-1M | SASRec | 0.7420±0.0011 | 0.5122±0.0014 |
| ML-1M | ContraRec | 0.7353±0.0046 | 0.5052±0.0023 |
| ML-1M | GRU4Rec | 0.7073±0.0012 | 0.4643±0.0030 |

**协议二（对齐论文：全库 softmax 交叉熵 + 全库排序 + 全量 98.7 万训练样本 + L=200 + K=64 + lr 1e-3）**

| 模型 | HR@10 | NDCG@10 | 论文 NDCG@10 |
|---|---|---|---|
| HyenaRec | 0.3424 | **0.2006** | 0.2007 |
| SASRec | 0.3225 | 0.1906 | 0.18293 |

HyenaRec 的 NDCG@10 与论文相差 0.0001，绝对值复现成立；对 SASRec 领先 HR@10 1.99、NDCG@10 1.00 个百分点（相对 +6.2% / +5.3%，论文报 +9.7%，缺口来自本方基线更强）。

**结论：同一对模型、同一份数据，只把目标函数与评测口径换掉，结论就从"持平"变成"HyenaRec 领先"。** 排序损失只约束正负例相对序，抹掉了 Hyena 逐级传播的信号幅度信息；99 负例采样又把指标推进饱和区，使真实差距小于种子波动。

## 目录结构

```
.
├── README.md
├── requirements.txt
├── code/                       # 需放进 ReChorus 对应目录后运行
│   ├── HyenaRec.py             ★ 复现的模型      → ReChorus/src/models/sequential/
│   ├── BaseModel.py            框架基类，新增 --loss_type ce 与全库排序 → ReChorus/src/models/
│   ├── patch_ce_loss.py        给原版 BaseModel.py 打同一补丁（二选一）
│   ├── prepare_ml1m.py         ★ ML-1M 预处理    → ReChorus/data/MovieLens_1M/
│   ├── bench_conv.py           FFT / 直接卷积 / 注意力复杂度基准
│   ├── collect_results.py      日志 → summary.csv
│   ├── make_tables.py          日志 → 报告表格
│   └── make_figures.py         日志 → 报告图表
├── results/
│   ├── logs/                   81 份训练日志（原始记录）
│   ├── figs/                   6 张图（报告用了 2 张）
│   ├── summary.csv             协议一指标汇总
│   ├── tables.md               报告表格（脚本生成）
│   └── bench_conv.csv          效率基准原始数据
└── docs/
    ├── 报告.pdf                实验报告（6 页）
    ├── 报告.docx               可编辑版本
    ├── 提交说明.md             提交物清单与设置差异说明
    ├── 环境与运行说明.md       环境搭建与踩坑记录
    └── 项目信息.md             小组信息
```

## 环境

Windows + Python 3.10.11 + PyTorch 2.2.2 (CUDA 12.1)，GPU 为 RTX 4060 Laptop 8GB。CPU 亦可运行（`--gpu -1`），只是较慢。

```bash
pip install -r requirements.txt
# torch cu121 需要指定 wheel 源
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
```

实测版本：torch 2.2.2+cu121、numpy 1.26.4、pandas 2.0.3、matplotlib 3.10.9。

## 接入 ReChorus

1. 下载框架：`git clone https://github.com/THUwangcy/ReChorus`；
2. 把 `code/HyenaRec.py` 放到 `src/models/sequential/`，`code/BaseModel.py` 覆盖 `src/models/BaseModel.py`（或只执行 `code/patch_ce_loss.py` 打补丁），`code/prepare_ml1m.py` 放到 `data/MovieLens_1M/`；
3. 框架按 glob 扫描 `models/sequential/`，新模型文件放进去即自动注册，可用 `--model_name HyenaRec` 调用。

`BaseModel.py` 的改动只新增两个参数，默认关闭，原有的 BPR 行为不变：

- `--loss_type {bpr,ce}`：`ce` 为全库 softmax 交叉熵（正样本在第 0 列，其余为全部候选）；
- `--test_all 1`：评测改为对全部物品排序（原为 99 负例采样）。

## 数据准备

**Grocery_and_Gourmet_Food** 随框架提供，直接可用。

**MovieLens-1M** 需先下载原始 `ml-1m.zip`（https://files.grouplens.org/datasets/movielens/ml-1m.zip），解压后把 `ratings.dat` 放到 `data/MovieLens_1M/`，然后：

```bash
cd data/MovieLens_1M
python prepare_ml1m.py
```

脚本口径与论文对齐：全部评分视为正反馈（不设评分阈值）→ 迭代 5-core → id 从 1 重编号 → 按时间 leave-one-out（最后一条 test、倒数第二条 dev）→ dev/test 各采 99 个负例；输出 6040 用户 / 3416 物品 / 99.96 万交互 / 平均长度 165.5（与论文 Table 2 一致）。

为控算力，训练集默认只保留每用户最近 20 个前缀样本（约 12.1 万条），dev/test 保持全量。协议二需要全量训练集：

```bash
# Windows PowerShell
$env:ML1M_OUT=".../data/MovieLens_1M_full"; $env:ML1M_TRAIN_PREFIX="0"
python prepare_ml1m.py     # 987,531 条训练样本
```

`ML1M_OUT` 指定输出目录，`ML1M_RAW` 可指定原始数据目录，`ML1M_TRAIN_PREFIX` 控制前缀样本数（0 为全量）。

## 运行

所有命令在 ReChorus 的 `src` 目录下执行。HyenaRec（协议一）：

```bash
python main.py --model_name HyenaRec --dataset Grocery_and_Gourmet_Food \
    --path ../data --gpu 0 --num_workers 0 --random_seed 0 \
    --emb_size 64 --history_max 50 --batch_size 128 --lr 0.0002 \
    --dropout 0.2 --epoch 100 --num_layers 2 --order 2 --poly_order 16 \
    --conv_mode direct --log_file ../../results/logs/HyenaRec_grocery_s0.txt
```

基线同理，替换 `--model_name`（SASRec / TiSASRec 需加 `--num_layers 2`），ML-1M 把 `--dataset` 换成 `MovieLens_1M`。

协议二（论文口径）：

```bash
python main.py --model_name HyenaRec --dataset MovieLens_1M_full \
    --path ../data --gpu 0 --num_workers 0 --random_seed 0 \
    --emb_size 64 --history_max 200 --batch_size 128 --lr 0.001 \
    --dropout 0.2 --epoch 35 --loss_type ce --test_all 1 \
    --num_layers 2 --order 2 --poly_order 64 --conv_mode direct \
    --log_file ../../results/logs/CE_HyenaRec_ml1m_L200.txt
```

### HyenaRec 专属参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `--order` | 递归阶数 O（长路径级数） | 2 |
| `--poly_order` | Legendre 展开项数 K | 16 |
| `--kernel_len` | 卷积核长度，0 表示取序列长度 | 0 |
| `--conv_mode` | `fft` 用 FFT 实现，`direct` 用 conv1d | `fft` |
| `--kernel_param` | `legendre` 多项式参数化 / `free` 直接学核 | `legendre` |
| `--kernel_norm` | `f1` 启用逐通道 L1 归一化 / `none` | `none` |

## 复现过程中修掉的三个 bug

三处都不报错，只让结果悄悄变差或维度错位：

1. **卷积核方向**：`F.conv1d` 算的是互相关，核需 `flip(-1)`，否则实现的是镜像形式；
2. **padding 与核长解耦**：padding 必须取 `kernel_len - 1` 而非 `seq_len - 1`，否则 batch 内序列短于核长时输出维度错误（ML-1M 上触发 `size of tensor a (12) must match b (21)`）；
3. **数值对齐**：用循环参考实现在 (L,K) = (21,50)/(50,50)/(64,32)/(12,50) 上验证，误差约 1e-6。

另外，本机 CUDA 上 `torch.fft.rfft` 会触发访问冲突（0xC0000005，cuFFT 与驱动不兼容），训练统一使用数学等价的 `--conv_mode direct`。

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

复现基于 [ReChorus](https://github.com/THUwangcy/ReChorus)（Wang et al., ReChorus: A Flexible and Efficient Library for Recommender Systems）。
