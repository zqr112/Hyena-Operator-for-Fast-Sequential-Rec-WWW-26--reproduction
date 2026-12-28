# -*- coding: UTF-8 -*-
""" HyenaRec for sequential recommendation

Reference:
    "Hyena Operator for Fast Sequential Recommendation"
    Liu et al., WWW'2026.

本实现把论文的 Hyena 算子落到 ReChorus 的 SequentialModel 接口上：
    1. 短路径：逐流线性投影 + 因果短卷积 + sigmoid 门控，生成长路径的调制信号；
    2. 长路径：多级因果深度可分离卷积，卷积核用 Legendre 正交多项式基展开（只学 K 个系数）；
    3. 输出：最后一级隐状态与首流调制相乘后投影。
因果卷积用 FFT 实现，复杂度 O(L log L)，与原文的"亚二次"主张一致。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


def legendre_basis(poly_order, length, dtype=torch.float32):
    """生成 Legendre 多项式基矩阵 [K, L]，自变量取 linspace(-1, 1, L)。

    用三项递推 (n+1)P_{n+1}(x) = (2n+1)xP_n(x) - nP_{n-1}(x) 逐阶展开。
    """
    x = torch.linspace(-1, 1, length, dtype=dtype)
    basis = [torch.ones_like(x)]
    if poly_order > 1:
        basis.append(x.clone())
    for n in range(1, poly_order - 1):
        basis.append(((2 * n + 1) * x * basis[n] - n * basis[n - 1]) / (n + 1))
    return torch.stack(basis[:poly_order], dim=0)  # [K, L]


def causal_conv_fft(v, kernel):
    """沿序列维做因果卷积（FFT 实现，复杂度 O(L log L)）。

    :param v: [B, L, d] 输入
    :param kernel: [d, K] 每通道一个长 K 的卷积核（K 可以大于 L）
    :return: [B, L, d]，第 t 位只依赖 v[:, :t+1, :]

    思路：把 v 与 kernel 补零到长度 L+K-1 做循环卷积，取前 L 个输出即为线性卷积的因果部分。
    """
    batch_size, seq_len, _ = v.shape
    kernel_len = kernel.shape[-1]
    n_fft = seq_len + kernel_len - 1
    v_f = torch.fft.rfft(v.permute(0, 2, 1), n=n_fft, dim=-1)      # [B, d, n/2+1]
    k_f = torch.fft.rfft(kernel, n=n_fft, dim=-1)                  # [d, n/2+1]
    y = torch.fft.irfft(v_f * k_f.unsqueeze(0), n=n_fft, dim=-1)   # [B, d, n]
    return y[..., :seq_len].permute(0, 2, 1)


def causal_conv_direct(v, kernel):
    """沿序列维做因果卷积（直接卷积实现，复杂度 O(L*K)，与 FFT 版数学等价）。

    本机 torch 2.2.2+cu121 的 cuFFT 在驱动 616.56 上会触发访问冲突（0xC0000005），
    因此 CUDA 训练默认走这条路径；FFT 版用于 CPU 端的一致性校验与复杂度对比。

    注意 padding 必须取 K-1（核长）而非 L-1：评估时一个 batch 内的有效序列长度
    可能短于 history_max，核比序列长时若按 L-1 补零，输出长度会小于 L。
    """
    batch_size, seq_len, _ = v.shape
    kernel_len = kernel.shape[-1]
    # conv1d 计算的是互相关，需把核翻转后才是卷积：y[t] = sum_j k[j] * v[t-j]
    weight = kernel.flip(-1).unsqueeze(1)                          # [d, 1, K]
    y = F.conv1d(v.permute(0, 2, 1), weight, padding=kernel_len - 1, groups=v.shape[-1])
    return y[..., :seq_len].permute(0, 2, 1)


def causal_conv(v, kernel, mode='direct'):
    if mode == 'fft':
        return causal_conv_fft(v, kernel)
    return causal_conv_direct(v, kernel)


class HyenaBlock(nn.Module):
    """一个 Hyena 块：门控长卷积 + FFN，结构与 Transformer block 对齐。"""

    def __init__(self, emb_size, order, poly_order, kernel_len, dropout, conv_mode='direct',
                 kernel_param='legendre', kernel_norm='none'):
        super().__init__()
        self.emb_size = emb_size
        self.order = order
        self.poly_order = poly_order
        self.conv_mode = conv_mode
        self.kernel_param = kernel_param
        self.kernel_norm = kernel_norm

        # Legendre 基只依赖 (K, L)，作为 buffer 随模型迁移设备，不参与训练
        self.register_buffer('basis', legendre_basis(poly_order, kernel_len), persistent=False)

        # 通道扩张：D -> D*(O+1)，前 O 份是调制流，最后一份是长路径初始状态
        self.in_proj = nn.Linear(emb_size, emb_size * (order + 1))

        # 短路径：线性投影 + 因果短卷积 + 门控
        self.short_lin = nn.ModuleList([nn.Linear(emb_size, emb_size) for _ in range(order)])
        self.short_gate = nn.ModuleList([nn.Linear(emb_size, emb_size) for _ in range(order)])
        self.short_conv = nn.ModuleList([
            nn.Conv1d(emb_size, emb_size, kernel_size=3, padding=2, groups=emb_size)
            for _ in range(order)
        ])

        # 长路径的核系数：Legendre 参数化时每级只学 [d, K]，核本身由 basis 展开得到；
        # 消融实验可用 kernel_param='free' 退回直接学习 [d, L] 的完整卷积核。
        if kernel_param == 'free':
            self.raw_kernel = nn.ParameterList([
                nn.Parameter(torch.randn(emb_size, kernel_len) * 0.01) for _ in range(order)
            ])
            self.coef = None
        else:
            self.raw_kernel = None
            self.coef = nn.ParameterList([
                nn.Parameter(torch.randn(emb_size, poly_order) * 0.01) for _ in range(order)
            ])

        self.out_proj = nn.Linear(emb_size, emb_size)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.ffn1 = nn.Linear(emb_size, emb_size)
        self.ffn2 = nn.Linear(emb_size, emb_size)
        self.dropout = nn.Dropout(dropout)

    def _kernel(self, stage):
        """把 Legendre 系数展开成卷积核 [d, L]（或直接返回自由核）。"""
        if self.kernel_param == 'free':
            kernel = self.raw_kernel[stage]
        else:
            kernel = self.coef[stage] @ self.basis        # [d, K] @ [K, L] = [d, L]
        if self.kernel_norm == 'f1':
            # 论文式(13)：逐通道 L1 归一化，使 sum_t |k(t)| = 1，抑制深层信号爆炸/衰减
            kernel = kernel / (kernel.abs().sum(-1, keepdim=True) + 1e-8)
        return kernel

    def forward(self, seq, valid_mask):
        residual = seq
        batch_size, seq_len, _ = seq.shape

        u = self.in_proj(seq)                                     # [B, L, D*(O+1)]
        parts = torch.chunk(u, self.order + 1, dim=-1)
        streams, state = parts[:self.order], parts[-1]

        # 短路径：门控调制信号
        modulations = []
        for i in range(self.order):
            a = self.short_lin[i](streams[i])
            a = self.short_conv[i](a.transpose(1, 2))[..., :seq_len].transpose(1, 2)
            g = torch.sigmoid(self.short_gate[i](streams[i]))
            modulations.append(a * g * valid_mask)

        # 长路径：逐级因果长卷积
        for i in range(self.order):
            state = causal_conv(state * modulations[i], self._kernel(i), self.conv_mode)
            state = state * valid_mask

        out = self.out_proj(state * modulations[0]) * valid_mask
        out = self.norm1(residual + self.dropout(out))

        ffn = self.ffn2(F.gelu(self.ffn1(out)))
        out = self.norm2(out + self.dropout(ffn))
        return out * valid_mask


class HyenaRec(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'num_layers', 'order', 'poly_order']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of embedding vectors.')
        parser.add_argument('--num_layers', type=int, default=2,
                            help='Number of Hyena blocks.')
        parser.add_argument('--order', type=int, default=2,
                            help='Recurrence order (number of gated long-conv stages).')
        parser.add_argument('--poly_order', type=int, default=8,
                            help='Order of the Legendre polynomial basis.')
        parser.add_argument('--kernel_len', type=int, default=0,
                            help='Length of long conv kernel, 0 means use history_max.')
        parser.add_argument('--conv_mode', type=str, default='direct', choices=['direct', 'fft'],
                            help='Implementation of the causal long conv. "fft" is O(L log L) but '
                                 'crashes on cuFFT of this machine, "direct" is O(L^2) and equivalent.')
        parser.add_argument('--kernel_param', type=str, default='legendre', choices=['legendre', 'free'],
                            help='Kernel parameterization: "legendre" (paper) or "free" (ablation).')
        parser.add_argument('--kernel_norm', type=str, default='none', choices=['none', 'f1'],
                            help='Per-channel kernel normalization of Eq.(13), "f1" enables it.')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.num_layers = args.num_layers
        self.order = args.order
        self.poly_order = args.poly_order
        self.max_his = self.history_max
        self.kernel_len = args.kernel_len if args.kernel_len > 0 else self.max_his
        self.conv_mode = args.conv_mode
        self.kernel_param = args.kernel_param
        self.kernel_norm = args.kernel_norm
        self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
        self._define_params()
        self.apply(self.init_weights)

    def _define_params(self):
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
        self.blocks = nn.ModuleList([
            HyenaBlock(self.emb_size, self.order, self.poly_order, self.kernel_len,
                       self.dropout, self.conv_mode, self.kernel_param, self.kernel_norm)
            for _ in range(self.num_layers)
        ])

    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']            # [B, -1]
        history = feed_dict['history_items']    # [B, L]
        lengths = feed_dict['lengths']          # [B]
        batch_size, seq_len = history.shape

        valid_his = (history > 0).float()
        valid_mask = valid_his[:, :, None]

        his_vectors = self.i_embeddings(history)
        position = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his.long()
        his_vectors = his_vectors + self.p_embeddings(position)
        his_vectors = his_vectors * valid_mask

        for block in self.blocks:
            his_vectors = block(his_vectors, valid_mask)

        his_vector = his_vectors[torch.arange(batch_size), lengths - 1, :]
        i_vectors = self.i_embeddings(i_ids)
        prediction = (his_vector[:, None, :] * i_vectors).sum(-1)
        return {'prediction': prediction.view(batch_size, -1)}
