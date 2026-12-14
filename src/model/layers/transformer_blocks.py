from typing import Optional
import torch
import torch.nn as nn
from timm.models.layers import DropPath
from torch import Tensor


class Mlp(nn.Module):
    """逐 token 的两层前馈网络；输入末维为特征维，其他维度原样保留。"""

    def __init__(
        self,
        in_features,  # MLP 输入特征维度。
        hidden_features=None,  # MLP 中间隐藏层维度；None 时沿用输入维度。
        out_features=None,  # MLP 输出维度；None 时沿用输入维度。
        act_layer=nn.GELU,  # 激活层构造器，默认 GELU。
        drop=0.2,  # 两个线性层后的 dropout 概率。
    ):
        super().__init__()
        out_features = out_features or in_features  # 未指定输出维度时设为输入维度。
        hidden_features = hidden_features or in_features  # 未指定隐藏维度时设为输入维度。

        self.fc1 = nn.Linear(in_features, hidden_features)  # 第一个线性投影：输入维 -> 隐藏维。
        self.act = act_layer()  # 非线性激活层实例。
        self.drop1 = nn.Dropout(drop)  # 第一层后的 dropout。
        self.fc2 = nn.Linear(hidden_features, out_features)  # 第二个线性投影：隐藏维 -> 输出维。
        self.drop2 = nn.Dropout(drop)  # 输出投影后的 dropout。

    def forward(self, x):  # x：形状 [..., in_features] 的 token 特征。
        x = self.fc1(x)  # 投影到隐藏维度。
        x = self.act(x)  # 激活隐藏特征。
        x = self.drop1(x)  # 正则化隐藏表示。
        x = self.fc2(x)  # 投影到 out_features。
        x = self.drop2(x)  # 正则化最终输出。
        return x  # 返回 [..., out_features]。


class Cross_Block(nn.Module):
    """Pre-Norm 交叉注意力块：query 序列读取 context，再经注意力与 MLP 两次残差更新。"""

    def __init__(
        self,
        dim=128,  # token 特征维度。
        num_heads=8,  # 多头交叉注意力的头数。
        mlp_ratio=4.0,  # MLP 隐藏维度相对 dim 的扩展倍率。
        qkv_bias=False,  # 是否启用 MultiheadAttention 的可学习 key/value bias 向量。
        drop=0.2,  # MLP 中 dropout 概率。
        attn_drop=0.2,  # 注意力权重 dropout 概率。
        drop_path=0.2,  # 残差分支随机深度概率。
        act_layer=nn.GELU,  # MLP 使用的激活层类型。
        norm_layer=nn.LayerNorm,  # 归一化层类型。
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)  # 共享用于 query 与 context 的第一层归一化。
        self.attn = torch.nn.MultiheadAttention(
            dim,
            num_heads=num_heads,
            add_bias_kv=qkv_bias,
            dropout=attn_drop,
            batch_first=True,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()  # 注意力残差分支随机深度。

        self.norm2 = norm_layer(dim)  # MLP 前的第二层归一化。
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()  # MLP 残差分支随机深度。

    def forward_pre(
        self,
        src,  # Query token 序列，更新后的表示以它为主体。
        src_kv,  # Key/Value 上下文序列，可与 query 序列不同。
        mask: Optional[Tensor] = None,  # 注意力位置偏置/屏蔽矩阵，可选。
        key_padding_mask: Optional[Tensor] = None,  # Key/Value padding 掩码，True 表示忽略该位置。
    ):
        src2 = self.norm1(src)  # 归一化 Query 输入。
        src2_kv = self.norm1(src_kv)  # 归一化 Key/Value 上下文。
        # Query 来自 src，Key/Value 来自 src_kv；因此可用模式 token 查询 actor 上下文。
        src2 = self.attn(
            query=src2,
            key=src2_kv,
            value=src2_kv,
            attn_mask=mask,
            key_padding_mask=key_padding_mask,
        )[0]
        src = src + self.drop_path1(src2)  # 注意力输出经随机深度后加回 query 残差。
        src = src + self.drop_path2(self.mlp(self.norm2(src)))  # MLP 残差更新。
        return src  # 输出更新后的 query 表示；context 序列本身不被修改。

    def forward(
        self,
        src,  # Query token 序列，更新后的表示以它为主体。
        src_kv,  # Key/Value 上下文序列，可与 query 序列不同。
        mask: Optional[Tensor] = None,  # 注意力位置偏置/屏蔽矩阵，可选。
        key_padding_mask: Optional[Tensor] = None,  # Key/Value padding 掩码，True 表示忽略该位置。
    ):

        return self.forward_pre(src=src, src_kv=src_kv, mask=mask, key_padding_mask=key_padding_mask)
