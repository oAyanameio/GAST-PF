from functools import partial  # partial：把 Mamba 的 layer_idx 等参数预先绑定，生成可调用的 mixer 工厂
from typing import Optional  # Optional：表示某个参数/返回值可以为 None

import torch  # PyTorch 主库，提供张量与基础运算
import torch.nn as nn  # 神经网络模块基类，用于自定义 Module 与 nn.Identity
from timm.models.layers import DropPath  # timm 提供的随机深度（stochastic depth）正则化层
from torch import Tensor  # Tensor 类型标注，说明 hidden_states/residual 是张量

from mamba_ssm.modules.mamba_simple import Mamba  # Mamba SSM 混合器：本 block 的核心 token 混合算子
from mamba_ssm.ops.triton.layernorm import RMSNorm, rms_norm_fn  # Triton 实现的 RMSNorm 模块与函数式接口


class MambaBlock(nn.Module):
    """单个 Mamba 残差块：RMSNorm 预归一化 + Mamba 混合 + 残差连接。"""

    def __init__(self, dim, mixer_cls, drop_path=0.0):
        # dim：输入/输出特征维度（通道数），同时作为 mixer 与 RMSNorm 的维度
        # mixer_cls：mixer 的构造工厂（可调用对象），传入 dim 后返回一个 mixer 模块
        # drop_path：随机深度的丢弃概率；0.0 表示不启用，退化为恒等映射
        super().__init__()
        self.residual_in_fp32 = True  # 残差流用 fp32 累加，提升数值稳定性（Mamba 惯例）
        self.mixer = mixer_cls(dim)  # 用工厂按 dim 构造 Mamba 混合器，作为本块的主算子
        self.norm = RMSNorm(dim, eps=1e-5)  # RMSNorm 归一化层：dim 为归一化维度，eps 防除零
        # drop_path>0 时用 timm 的 DropPath 做随机深度正则；否则用恒等映射保持原样
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        hidden_states: Tensor,  # 输入的 token 特征，形状通常为 [B, L, D]（批大小、序列长、特征维度）
        residual: Optional[Tensor] = None,  # 上一块传来的残差流；None 表示本块是首块，尚无可累加残差
        inference_params=None,  # 推理（自回归生成）时的缓存参数；训练时为 None
    ):
        # 先做带残差的 RMSNorm 预归一化（prenorm=True）：
        # - 若 residual 为 None，先对 hidden_states 施加 drop_path 再归一化，并把结果作为新残差；
        # - 若 residual 存在，则把本块输入与历史残差按 fp32 累加后再归一化。
        # 返回更新后的 hidden_states（已归一化）与 residual（供后续块继续使用）。
        hidden_states, residual = rms_norm_fn(
            hidden_states if residual is None else self.drop_path(hidden_states),  # 归一化输入：首块用原输入，其余块先随机深度
            self.norm.weight,  # RMSNorm 的可学习缩放参数（逐通道 gamma）
            self.norm.bias,  # RMSNorm 的偏置参数（此处通常为 None）
            residual=residual,  # 传入的历史残差流，函数内部与其累加
            prenorm=True,  # 采用预归一化：先归一化再送入 mixer
            residual_in_fp32=self.residual_in_fp32,  # 残差是否用 fp32 累加
            eps=self.norm.eps,  # 归一化的防除零小常数，与 self.norm 保持一致
        )
        # 归一化后的特征送入 Mamba 混合器；inference_params 在自回归推理时提供缓存状态
        hidden_states = self.mixer(
            hidden_states, inference_params=inference_params
        )
        # 返回两个值：混合后的 hidden_states（不含残差相加，由外层/下一块处理）与更新后的 residual
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        # 为自回归推理预分配状态缓存，直接委托给 Mamba mixer 实现
        # batch_size：批大小，决定缓存的第一维
        # max_seqlen：最大序列长度，决定缓存需要容纳的时间步数
        # dtype：缓存张量的数据类型；None 时由 mixer 使用默认类型
        # **kwargs：其他透传给 mixer 的缓存参数
        return self.mixer.allocate_inference_cache(
            batch_size, max_seqlen, dtype=dtype, **kwargs
        )


def create_mamba_block(d_model=128, layer_idx=None, drop_path=0.0):
    # 工厂函数：构造一个绑定好 layer_idx 的 MambaBlock
    # d_model：模型特征维度，默认 128，传给 MambaBlock 的 dim
    # layer_idx：该块在整个堆叠模型中的层号，供 Mamba 内部（如状态/缓存管理）使用
    # drop_path：随机深度丢弃概率，默认 0.0（不启用）
    mixer_cls = partial(Mamba, layer_idx=layer_idx)  # 绑定 layer_idx，生成 mixer 工厂（调用时只需传 dim）
    block = MambaBlock(d_model, mixer_cls, drop_path=drop_path)  # 用工厂和维度构造完整的 Mamba 残差块
    block.layer_idx = layer_idx  # 把层号挂在 block 上，便于外层按层索引访问
    return block  # 返回构造好的 MambaBlock 实例
