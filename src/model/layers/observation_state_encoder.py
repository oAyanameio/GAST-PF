"""MAST 观测感知编码器的内部实现。

公开名称与实现类对应关系：
- 观测感知编码器（OAE）：ObservationAwareEncoder
- 空间交互感知模块：SpatialInteractionAwareModule
- 时序缺失感知 Mamba：TemporalMissingAwareMamba
- └ 输入调制环节：ObservationPriorStrengthMamba
- └ 历史状态聚合环节：ObservationPriorStrengthHistoryAggregation

类名是代码实现标识，论文正文使用左侧名称。实例属性名与类名保持语义
一致（``spatial_interaction`` / ``temporal_missing_mamba``）；更早的属性名由
``_LEGACY_STATE_DICT_PREFIXES`` 在加载时自动归一，旧 checkpoint 仍可直接加载。
"""

import torch
import torch.nn as nn
from mamba_ssm.ops.triton.layernorm import RMSNorm, rms_norm_fn

from .mamba.mamba_block import create_mamba_block


def build_observation_prior(
    valid_mask: torch.Tensor,  # [B,N,T] 历史观测掩码，True 表示存在真实观测。
    tau: torch.Tensor | float,  # 先验强度随缺失间隔衰减的正系数。
    key_padding: torch.Tensor | None = None,  # [B,N] padding actor 掩码，True 表示无效补齐位置。
):
    """Construct observation eligibility, interval, and prior-strength tensors.

    The interval counts steps since the latest valid observation. Before the
    first valid observation, it counts from the window start using ``t + 1``.
    """
    observed = valid_mask.bool()  # 转为布尔型的观测有效标记。
    if key_padding is not None:
        observed = observed & ~key_padding.bool().unsqueeze(-1)
    steps = torch.arange(  # 构造时间索引，后续沿最后一维寻找最近有效观测。
        observed.shape[-1], device=observed.device, dtype=torch.long
    ).view(*([1] * (observed.ndim - 1)), -1)
    last_observed = torch.where(observed, steps, -1).cummax(dim=-1).values  # 各时刻之前最近的有效观测帧号。
    observation_interval_steps = torch.where(  # 当前帧距最近有效帧的步数；首个有效帧之前从窗口起点计数。
        last_observed >= 0, steps - last_observed, steps + 1
    )
    tau_tensor = torch.as_tensor(tau, dtype=torch.float32, device=observed.device)  # 与观测张量设备一致的衰减系数。
    observation_prior_strength = torch.where(  # 有效观测强度为 1，缺失处按 exp(-tau*间隔) 衰减。
        observed,
        torch.ones_like(observation_interval_steps, dtype=torch.float32),
        torch.exp(-tau_tensor * observation_interval_steps.float()),
    )
    if key_padding is not None:
        observation_prior_strength = (
            observation_prior_strength * (~key_padding.bool()).unsqueeze(-1)
        )
    return (
        observed.to(torch.float32),
        observation_prior_strength,
        observation_interval_steps.to(torch.float32),
    )


def build_framewise_interaction_features(
    positions: torch.Tensor,  # [B,N,T,2] 行人历史坐标。
    valid_mask: torch.Tensor,  # [B,N,T] 有效观测掩码。
):
    """Return pairwise actor interaction features [B,T,N,N,7]."""
    batch_size, actors, steps, _ = positions.shape  # B：批次；N：行人；T：帧数；末维为二维坐标。
    observed = valid_mask.bool()  # 布尔观测标记。
    positions = torch.where(
        observed.unsqueeze(-1), positions, torch.zeros_like(positions)
    )
    time = torch.arange(steps, device=positions.device).view(1, 1, steps)  # 每帧的时间下标。
    candidates = torch.where(observed, time, -1)  # 有观测处保留帧号，缺失处设为 -1。
    previous = torch.cat(  # 将“此前最近有效帧”序列右移一位，保证速度不使用当前帧自身。
        [
            torch.full_like(candidates[..., :1], -1),
            candidates[..., :-1].cummax(dim=-1).values,
        ],
        dim=-1,
    )
    safe_previous = previous.clamp(min=0)
    previous_position = positions.gather(  # 取每个 actor 在当前帧之前最近有效观测的位置。
        2, safe_previous.unsqueeze(-1).expand(batch_size, actors, steps, 2)
    )
    gap = (time - safe_previous).clamp(min=1).to(positions.dtype)
    velocity = (positions - previous_position) / gap.unsqueeze(-1)  # 跨缺口位移按实际帧间隔归一化。
    has_previous = (previous >= 0) & observed  # 只有当前有效且存在前序观测时，速度才有效。
    velocity = velocity * has_previous.unsqueeze(-1).to(positions.dtype)  # 无效帧或首个观测帧速度清零。

    position_t = positions.permute(0, 2, 1, 3)
    velocity_t = velocity.permute(0, 2, 1, 3)
    query_position = position_t.unsqueeze(-2)
    source_position = position_t.unsqueeze(-3)
    relative_position = source_position - query_position  # 每个 query actor 到 source actor 的相对位移。
    distance = torch.linalg.vector_norm(relative_position, dim=-1, keepdim=True)  # 行人间距离标量。
    relative_velocity = velocity_t.unsqueeze(-3) - velocity_t.unsqueeze(-2)  # 行人对的相对速度。
    heading = torch.atan2(velocity_t[..., 1], velocity_t[..., 0])  # 由速度向量得到朝向角。
    heading_difference = heading.unsqueeze(-1) - heading.unsqueeze(-2)  # 行人对的朝向差。
    pair_valid = observed.permute(0, 2, 1)  # 转为 [B,T,N]，用于构造有效 actor 对掩码。
    pair_valid = pair_valid.unsqueeze(-1) & pair_valid.unsqueeze(-2)
    features = torch.cat(  # 拼成 7 维关系特征：相对位置(2)、log 距离(1)、相对速度(2)、朝向差 cos/sin(2)。
        [
            relative_position,
            torch.log1p(distance),
            relative_velocity,
            torch.cos(heading_difference).unsqueeze(-1),
            torch.sin(heading_difference).unsqueeze(-1),
        ],
        dim=-1,
    )
    features = features * pair_valid.unsqueeze(-1).to(features.dtype)  # 无效 query/source actor 对的关系特征清零。
    return features


def aggregate_history_by_observation_prior_strength(
    hidden: torch.Tensor,  # [B,N,T,C] 每帧时序隐藏状态。
    observation_prior_strength: torch.Tensor,  # [B,N,T] 每帧观测先验强度。
    content_scores: torch.Tensor,  # [B,N,T,1] 内容相关性打分。
    beta: torch.Tensor | float = 1.0,  # 先验强度在聚合 logits 中的权重。
    eps: float = 1e-8,  # 对数计算中强度的最小截断值，防止 log(0)。
    use_observation_prior_strength_weighting: bool = True,  # 是否把先验强度并入历史注意力权重。
):
    """Aggregate temporal states using content scores and observation-prior strength."""
    logits = content_scores.squeeze(-1)  # 去掉末尾单维，得到每个历史时刻的内容分数。
    if use_observation_prior_strength_weighting:
        logits = logits + torch.as_tensor(
            beta, dtype=hidden.dtype, device=hidden.device
        ) * torch.log(observation_prior_strength.to(hidden.dtype).clamp_min(eps))
    weights = torch.softmax(logits, dim=-1)  # 在历史时间维归一化，得到聚合权重。
    weighted_history = torch.sum(weights.unsqueeze(-1) * hidden, dim=-2)  # 按权重求和得到历史摘要。
    if not use_observation_prior_strength_weighting:
        return weighted_history, weights  # 关闭先验加权时只返回内容注意力汇总及其权重。
    terminal_observation_prior_strength = (
        observation_prior_strength[..., -1].unsqueeze(-1).to(hidden.dtype)
    )
    output = (  # 末帧先验强时偏向末帧状态，末帧缺失时更多依赖加权历史摘要。
        terminal_observation_prior_strength * hidden[..., -1, :]
        + (1.0 - terminal_observation_prior_strength) * weighted_history
    )
    return output, weights


class SpatialInteractionAwareModule(nn.Module):
    """空间交互感知模块。

    在每个历史时刻建模行人之间的空间交互，并围绕“谁可以作为交互消息源”
    做三件事：
    1. 由当前帧各行人观测资格经可学习嵌入后池化，构造缺失上下文令牌（Missing Context Token, MCT），
       使缺失行人仍可作为查询参与交互，同时保留场景的缺失结构；
    2. 按观测资格筛选普通消息源，缺失行人不再作为消息源；
    3. 将相对位置、相对速度与朝向关系映射为多头注意力偏置。

    输入 ``[B,T,N,C_in]``，输出 ``[B,T,N,C]``。
    """

    def __init__(
        self,
        input_dim: int,  # 每帧输入特征维度。
        model_dim: int,  # 空间交互输出的嵌入维度。
        num_heads: int,  # 多头注意力头数。
        operator: str = "max",  # MCT 对 actor 维的池化方式。
        p_dropout: float = 0.2,  # embedding/attention/FFN 的 dropout 比例。
        use_interaction_bias: bool = True,  # 是否启用基于相对运动的注意力偏置。
        use_source_filter: bool = True,  # 是否仅允许有效观测 actor 作为消息源。
    ):
        super().__init__()
        if operator not in {"mean", "sum", "max"}:
            raise ValueError(f"unsupported interaction operator={operator!r}")
        self.operator = operator  # 保存 MCT 池化算子名称。
        self.use_interaction_bias = bool(use_interaction_bias)  # 保存交互偏置开关。
        self.use_source_filter = bool(use_source_filter)  # 保存消息源筛选开关。
        self.patch_embed = nn.Sequential(  # 将每帧运动特征投影到 model_dim。
            nn.Linear(input_dim, model_dim, bias=False),
            nn.LayerNorm(model_dim),
            nn.LeakyReLU(),
            nn.Dropout(p_dropout),
        )
        self.attn_layer = nn.MultiheadAttention(  # 在同一帧 actor 与 MCT token 间做多头注意力。
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=p_dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(model_dim)  # 注意力输入的预归一化。
        self.norm2 = nn.LayerNorm(model_dim)  # FFN 输入归一化。
        self.norm3 = nn.LayerNorm(model_dim)  # 空间交互模块最终输出归一化。
        self.ffn = nn.Sequential(  # 注意力之后的逐 token 前馈网络。
            nn.Linear(model_dim, model_dim, bias=False),
            nn.LeakyReLU(),
            nn.Linear(model_dim, model_dim, bias=False),
            nn.Dropout(p_dropout),
        )
        self.mask_embed = nn.Sequential(  # 将 actor 的观测资格模式编码成 MCT 的输入特征。
            nn.Linear(model_dim, model_dim, bias=False),
            nn.LayerNorm(model_dim),
            nn.LeakyReLU(),
            nn.Dropout(p_dropout),
        )
        self.interaction_bias = (  # 把 7 维 actor 对关系特征映射为每个 attention head 的 bias。
            nn.Sequential(
                nn.Linear(7, max(model_dim // 4, 16)),
                nn.GELU(),
                nn.Linear(max(model_dim // 4, 16), num_heads),
            )
            if self.use_interaction_bias
            else None
        )
        if self.interaction_bias is not None:
            nn.init.zeros_(self.interaction_bias[-1].weight)
            nn.init.zeros_(self.interaction_bias[-1].bias)
        self.apply(self._init_weights)
        if self.interaction_bias is not None:
            nn.init.zeros_(self.interaction_bias[-1].weight)
            nn.init.zeros_(self.interaction_bias[-1].bias)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _missing_context_token(
        self,
        mask_bt_n: torch.Tensor,  # [B*T,N] 当前各 actor 的观测资格。
        key_padding_bt: torch.Tensor,  # [B*T,N] True 表示 padding actor。
    ) -> torch.Tensor:
        """Pool valid-actor observation masks into one missing-context token."""
        keep = (~key_padding_bt).float().unsqueeze(-1)  # [B*T,N,1]，1 表示非 padding actor。
        mask_bt_n = mask_bt_n.float() * keep.squeeze(-1)  # padding 行置 0
        c = self.mask_embed[0].in_features  # 缺失状态嵌入的通道维度 C。
        mask_c = mask_bt_n.unsqueeze(-1).expand(-1, -1, c)  # 将每个 actor 的有效标记扩成 C 维输入。
        mask_emb = self.mask_embed(mask_c) * keep  # [B*T,N,C]
        if self.operator == "mean":
            denom = keep.sum(dim=1, keepdim=True).clamp(min=1.0)
            return mask_emb.sum(dim=1, keepdim=True) / denom
        if self.operator == "sum":
            return mask_emb.sum(dim=1, keepdim=True)
        # max — exclude padding rather than multiplying it by zero: a zero
        # padding value must not win against a valid negative embedding.
        masked = mask_emb.masked_fill(~keep.bool(), torch.finfo(mask_emb.dtype).min)
        return masked.max(dim=1, keepdim=True).values

    def forward(
        self,
        x: torch.Tensor,  # [B,T,N,C_in] 每帧每个 actor 的运动特征。
        mask: torch.Tensor,  # [B,T,N] 有效观测标记，1 表示有效。
        key_padding: torch.Tensor,  # [B,N] True 表示该 actor 是 batch padding。
        positions: torch.Tensor,  # [B,N,T,2] 坐标，用于构造相对运动关系。
        source_eligibility: torch.Tensor,  # [B,N,T] 观测资格，用于消息源筛选与关系特征。
    ) -> torch.Tensor:
        """x [B,T,N,C_in]，mask [B,T,N]（有效=1），key_padding [B,N]（True=padding）。

        返回 [B,T,N,C]。
        """
        B, T, N, _ = x.shape  # 批次大小、历史帧数、actor 数和输入特征维度。
        h = self.patch_embed(x)  # 将输入特征投影至模型维度，形状 [B,T,N,C]。

        # MCT：padding actor 不参与池化
        mask_bt_n = mask.reshape(B * T, N)
        kp_bt = key_padding.unsqueeze(1).expand(B, T, N).reshape(B * T, N)
        mct = self._missing_context_token(mask_bt_n, kp_bt)  # [B*T,1,C]

        tokens = torch.cat([mct, h.reshape(B * T, N, -1)], dim=1)  # [B*T, N+1, C]

        qkv = self.norm1(tokens)  # 归一化 actor 与 MCT token，作为注意力的 query/key/value。
        if self.use_interaction_bias:
            interactions = build_framewise_interaction_features(
                positions, source_eligibility.bool()
            )
            interaction_bias = self.interaction_bias(interactions).permute(  # 将关系特征映射为每个注意力头的偏置。
                0, 1, 4, 2, 3
            )
            interaction_bias = interaction_bias.reshape(
                B * T * self.attn_layer.num_heads, N, N
            )
            interaction_bias = interaction_bias.to(dtype=qkv.dtype)
        else:
            interaction_bias = qkv.new_zeros(
                B * T * self.attn_layer.num_heads, N, N
            )
        actor_sources = (  # 确定每帧哪些 actor 可作为注意力消息源。
            source_eligibility.bool().permute(0, 2, 1)
            if self.use_source_filter
            else torch.ones(B, T, N, dtype=torch.bool, device=x.device)
        )
        source_allowed = torch.cat(  # MCT 永远允许作为消息源，actor 来源按资格和 padding 筛选。
            [
                torch.ones(B, T, 1, dtype=torch.bool, device=x.device),
                actor_sources & ~key_padding.unsqueeze(1),
            ],
            dim=-1,
        ).reshape(B * T, N + 1)
        attn_mask = (
            qkv.new_zeros(B * T, N + 1, N + 1)
            .reshape(B * T, 1, N + 1, N + 1)
            .expand(B * T, self.attn_layer.num_heads, N + 1, N + 1)
            .clone()
        )
        attn_mask[..., 1:, 1:] = interaction_bias.reshape(
            B * T, self.attn_layer.num_heads, N, N
        )
        attn_mask = attn_mask.masked_fill(
            ~source_allowed[:, None, None, :], float("-inf")
        )
        attn_out, _ = self.attn_layer(  # 执行多头自注意力；无需返回注意力权重矩阵。
            qkv,
            qkv,
            qkv,
            attn_mask=attn_mask.reshape(
                B * T * self.attn_layer.num_heads, N + 1, N + 1
            ),
            need_weights=False,
        )
        x_attn = attn_out
        x_attn = self.ffn(self.norm2(x_attn)) + x_attn  # 前馈网络残差更新。
        y = self.norm3(x_attn)[:, 1:, :].reshape(B, T, N, -1)  # 去掉 MCT，只保留 actor 输出并还原形状。
        return y


class ObservationPriorStrengthMamba(nn.Module):
    """观测先验强度加权时序聚合内部的 Mamba 输入调制环节。"""

    def __init__(
        self,
        model_dim: int,  # Mamba 输入/隐藏维度。
        depth: int = 4,  # 堆叠的 Mamba block 数量。
        p_dropout: float = 0.2,  # 输入 MLP 的 dropout 比例。
        drop_path: float = 0.2,  # Mamba block 随机深度比例。
        use_observation_prior_strength_modulation: bool = True,  # 是否按先验强度缩放时序输入。
    ):
        super().__init__()
        self.use_observation_prior_strength_modulation = bool(
            use_observation_prior_strength_modulation
        )  # 保存 Mamba 输入调制开关。
        self.mlp = nn.Sequential(  # 将交互特征变换到 Mamba 使用的表示空间。
            nn.Linear(model_dim, model_dim),
            nn.LayerNorm(model_dim),
            nn.LeakyReLU(),
            nn.Dropout(p_dropout),
        )
        self.mamba_blocks = self._stack(model_dim, depth, drop_path, 0)  # 按层号创建 Mamba block 列表。
        self.mamba_norm = RMSNorm(model_dim, eps=1e-5)  # block 堆叠后的 RMSNorm。

    @staticmethod
    def _stack(model_dim, depth, drop_path, offset):  # model_dim：通道数；depth：层数；drop_path：随机深度；offset：层号起点。
        return nn.ModuleList(
            [
                create_mamba_block(
                    d_model=model_dim,
                    layer_idx=offset + i,
                    drop_path=drop_path,
                )
                for i in range(depth)
            ]
        )

    def _run(self, x):  # x：[B*N,T,C] 的单方向时序输入。
        residual = None  # 初始没有前一层残差流。
        for blk in self.mamba_blocks:  # 依次通过每个 Mamba 残差块。
            x, residual = blk(x, residual)  # 更新时序表示及残差流。
        return rms_norm_fn(
            x,
            self.mamba_norm.weight,
            self.mamba_norm.bias,
            eps=self.mamba_norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )

    def forward(
        self,
        x_b_t_n_c: torch.Tensor,
        observation_prior_strength: torch.Tensor,
    ):
        """Return forward-only temporal states with shape ``[B,N,T,C]``."""
        B, T, N, C = x_b_t_n_c.shape  # B：批次；T：历史帧；N：actor 数；C：隐藏通道。
        x_forw = self.mlp(x_b_t_n_c).permute(0, 2, 1, 3).reshape(B * N, T, C)  # 合并 batch 与 actor，供 Mamba 按行人建模时间。
        if self.use_observation_prior_strength_modulation:
            strength_flat = observation_prior_strength.reshape(B * N, T, 1).to(  # 先验强度对齐为 Mamba 输入布局。
                x_forw.dtype
            )
            x_forw = x_forw * strength_flat  # 按每个时刻的观测先验强度缩放进入 Mamba 的特征。
        hidden = self._run(x_forw)  # 计算每个 actor 的时序隐藏状态。
        return hidden.reshape(B, N, T, C)  # 恢复为 [B,N,T,C] 布局。

class ObservationPriorStrengthHistoryAggregation(nn.Module):
    """观测先验强度加权时序聚合内部的历史状态聚合环节。"""

    def __init__(
        self,
        embed_dim: int,  # 历史隐藏状态的特征维度。
        use_observation_prior_strength_history_aggregation: bool = True,  # 是否启用先验强度加权聚合。
    ):
        super().__init__()
        self.use_observation_prior_strength_history_aggregation = bool(
            use_observation_prior_strength_history_aggregation
        )  # 保存先验强度历史聚合开关。
        self.score = nn.Linear(embed_dim, 1)  # 将每个时刻的 C 维状态压成一个历史内容分数。
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        self.register_buffer("beta", torch.tensor(1.0))  # 聚合中先验强度项的系数，不作为可训练参数。

    def forward(
        self,
        hidden: torch.Tensor,
        observation_prior_strength: torch.Tensor,
    ):
        return aggregate_history_by_observation_prior_strength(
            hidden,
            observation_prior_strength,
            self.score(hidden),
            beta=self.beta,
            use_observation_prior_strength_weighting=(
                self.use_observation_prior_strength_history_aggregation
            ),
        )


class TemporalMissingAwareMamba(nn.Module):
    """时序缺失感知 Mamba。

    组合两个连续环节：先以观测先验强度缩放 Mamba 输入，再依据内容分数
    与观测先验强度聚合各时刻隐状态，并根据末帧强度融合末帧与历史摘要。
    输入调制只作用于 Mamba 的输入特征，不是状态转移门控；注释仅描述计算，
    不预设其对预测精度的影响。

    内部由 :class:`ObservationPriorStrengthMamba` 与
    :class:`ObservationPriorStrengthHistoryAggregation` 实现。
    """

    def __init__(
        self,
        embed_dim: int,  # 时序模块的隐藏维度。
        depth: int,  # Mamba block 层数。
        p_dropout: float = 0.2,  # 时序输入变换中的 dropout 比例。
        drop_path: float = 0.2,  # Mamba block 的随机深度比例。
        use_observation_prior_strength_modulation: bool = True,  # 是否以先验强度缩放 Mamba 输入。
        use_observation_prior_strength_history_aggregation: bool = True,  # 是否在历史汇总时使用先验强度。
    ):
        super().__init__()
        self.mamba = ObservationPriorStrengthMamba(  # 输入调制与 Mamba 时序编码部分。
            embed_dim,
            depth=depth,
            p_dropout=p_dropout,
            drop_path=drop_path,
            use_observation_prior_strength_modulation=(
                use_observation_prior_strength_modulation
            ),
        )
        self.history_aggregation = ObservationPriorStrengthHistoryAggregation(  # 对逐帧隐藏状态做加权历史聚合。
            embed_dim,
            use_observation_prior_strength_history_aggregation=(
                use_observation_prior_strength_history_aggregation
            ),
        )

    def forward(
        self,
        interaction_states: torch.Tensor,
        observation_prior_strength: torch.Tensor,
    ):
        hidden = self.mamba(  # 根据交互状态和观测先验强度得到逐时刻隐藏状态。
            interaction_states,
            observation_prior_strength=observation_prior_strength,
        )
        return self.history_aggregation(hidden, observation_prior_strength)  # 返回 actor 汇总表示及时间权重。


class ObservationPriorEncoder(nn.Module):
    """实现观测先验感知时空编码器及观测先验强度加权时序聚合。"""

    # 旧 checkpoint 参数前缀 -> 当前前缀。按顺序应用，可链式匹配：
    # 最早的 state_strength_* 先归一为 observation_prior_strength_*，
    # 再进一步归一为当前的 temporal_missing_mamba。
    _LEGACY_STATE_DICT_PREFIXES = (
        ("temporal_gap_mamba.", "temporal_missing_mamba."),
        ("state_strength_decay_logit", "observation_prior_strength_decay_logit"),
        ("state_strength_aggregation.", "observation_prior_strength_aggregation."),
        (
            "observation_prior_strength_aggregation.history_readout.",
            "observation_prior_strength_aggregation.history_aggregation.",
        ),
        ("framewise_interaction.", "spatial_interaction."),
        (
            "observation_prior_strength_aggregation.",
            "temporal_missing_mamba.",
        ),
    )

    def __init__(
        self,
        input_dim: int = 4,
        embed_dim: int = 128,
        num_heads: int = 8,
        depth: int = 4,
        operator: str = "max",
        p_dropout: float = 0.2,
        drop_path: float = 0.2,
        use_interaction_bias: bool = True,
        use_source_filter: bool = True,
        use_observation_prior_strength_modulation: bool = True,
        use_observation_prior_strength_history_aggregation: bool = True,
    ):
        super().__init__()
        self.spatial_interaction = SpatialInteractionAwareModule(
            input_dim,
            embed_dim,
            num_heads,
            operator=operator,
            p_dropout=p_dropout,
            use_interaction_bias=use_interaction_bias,
            use_source_filter=use_source_filter,
        )
        self.observation_prior_strength_decay_logit = nn.Parameter(
            torch.tensor(-2.2521685)
        )
        self.temporal_missing_mamba = (
            TemporalMissingAwareMamba(
                embed_dim,
                depth=depth,
                p_dropout=p_dropout,
                drop_path=drop_path,
                use_observation_prior_strength_modulation=(
                    use_observation_prior_strength_modulation
                ),
                use_observation_prior_strength_history_aggregation=(
                    use_observation_prior_strength_history_aggregation
                ),
            )
        )

    @property
    def observation_prior_strength_decay(self):
        return torch.nn.functional.softplus(self.observation_prior_strength_decay_logit)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Preserve loading of checkpoints created before the terminology rename.
        for old_name, new_name in self._LEGACY_STATE_DICT_PREFIXES:
            old_prefix = f"{prefix}{old_name}"
            new_prefix = f"{prefix}{new_name}"
            for old_key in tuple(state_dict):
                if not old_key.startswith(old_prefix):
                    continue
                new_key = f"{new_prefix}{old_key[len(old_prefix):]}"
                if new_key not in state_dict:
                    state_dict[new_key] = state_dict[old_key]
                state_dict.pop(old_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        hist_feat: torch.Tensor,
        valid_mask: torch.Tensor,
        key_padding: torch.Tensor,
        positions: torch.Tensor,
    ):
        x = hist_feat.permute(0, 2, 1, 3)
        mask = valid_mask.permute(0, 2, 1).float()
        padding = key_padding

        source_eligibility, observation_prior_strength, _ = build_observation_prior(
            valid_mask, self.observation_prior_strength_decay, padding
        )
        interaction_states = self.spatial_interaction(
            x,
            mask,
            padding,
            positions=positions,
            source_eligibility=source_eligibility,
        )
        output, _ = self.temporal_missing_mamba(
            interaction_states, observation_prior_strength
        )

        return output * (~padding).unsqueeze(-1).to(output.dtype)
