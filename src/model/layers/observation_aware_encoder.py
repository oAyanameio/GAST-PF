"""观测感知编码器（Observation-Aware Encoder, OAE）。

本模块是 GAST 编码侧的对外统一接口。它把原先分散在三个类里的四个环节
收拢到一个具名模块中，并以 ``prior_state`` 作为显式的先验载体向下游传递：

    ObservationAwareEncoder
    ├── prior construction        观测先验构造（资格 s、间隔 δ、强度 γ）
    ├── spatial_interaction  SpatialInteractionAwareModule
    │   空间交互（含缺失上下文令牌 GCT 与消息源筛选）
    └── TemporalGapAwareMamba
                                  强度加权时序编码与历史状态聚合

对外只暴露 ``forward(...) -> OAEOuput``，其中 ``actor_tokens`` 与原
``ObservationPriorEncoder.forward`` 的返回值逐位一致；``prior_state`` 是
新增的显式输出，供解码器直接消费锚定信息。

命名约定（论文与代码对应）：
- 观测感知编码器 → ObservationAwareEncoder (OAE)
- 终点引导解码器 → GoalGuidedDecoder (GED)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .observation_state_encoder import (
    SpatialInteractionAwareModule,
    TemporalGapAwareMamba,
    build_observation_prior,
)


@dataclass
class PriorState:
    """观测先验的显式载体。

    Attributes:
        eligibility: 观测资格 ``s``，形状 ``[B,N,T]``，1 表示可直接观测。
        interval: 观测间隔 ``δ``，形状 ``[B,N,T]``，距最近有效观测的步数。
        strength: 观测先验强度 ``γ``，形状 ``[B,N,T]``，有效处为 1，
            缺失处随间隔按 ``exp(-τδ)`` 衰减。
        anchor: 目标行人的末次有效观测位置，形状 ``[B,2]``。
        anchor_index: 末次有效观测在历史窗口中的下标，形状 ``[B]``。
        gap_steps: 末次有效观测到首个未来采样位置的步数，形状 ``[B]``。
        valid_ratio: 有效历史比例 ``ρ``，形状 ``[B]``。
        terminal_missing: 末端缺失标记 ``m``，形状 ``[B]``。
    """

    eligibility: torch.Tensor
    interval: torch.Tensor
    strength: torch.Tensor
    anchor: torch.Tensor
    anchor_index: torch.Tensor
    gap_steps: torch.Tensor
    valid_ratio: torch.Tensor
    terminal_missing: torch.Tensor

    def as_decoder_state(self) -> torch.Tensor:
        """拼接为解码器锚定状态向量 ``[c, v, g/T, ρ, m_T]`` 的输入部分。

        速度 ``v`` 需要位置信息，由调用方补充；此处返回其余四项。
        """
        raise NotImplementedError(
            "use ObservationAwareEncoder.build_anchor_state() instead"
        )


@dataclass
class OAEOutput:
    """观测感知编码器的前向输出。

    Attributes:
        actor_tokens: 每个行人的历史聚合表示，形状 ``[B,N,C]``。
        prior_state: 观测先验载体，见 :class:`PriorState`。
        interaction_states: 逐帧交互后的中间表示，形状 ``[B,T,N,C]``，
            供消融与可视化使用。
    """

    actor_tokens: torch.Tensor
    prior_state: PriorState
    interaction_states: torch.Tensor


class ObservationAwareEncoder(nn.Module):
    """观测感知编码器（OAE）。

    输入带缺失标记的历史观测，输出每个行人的历史聚合表示以及显式的观测
    先验状态。缺失信息不经过坐标插补，而是以观测先验的形式参与空间交互、
    时序编码与历史聚合三个环节。

    Args:
        input_dim: 逐帧运动特征维度，默认 4（位置差分 x/y、标量速度变化、观测资格）。
        embed_dim: 隐藏维度。
        num_heads: 空间交互的注意力头数。
        depth: Mamba 时序编码块数。
        operator: 缺失上下文令牌（GCT）的行人维池化算子，``mean`` / ``sum`` / ``max``。
        p_dropout: dropout 比例。
        drop_path: 随机深度比例。
        use_interaction_bias: 是否启用相对关系特征构造的注意力偏置。
        use_source_filter: 是否按观测资格筛选普通消息源。
        use_observation_prior_strength_modulation: 是否用先验强度调制时序输入。
        use_observation_prior_strength_history_aggregation: 是否用先验强度参与历史聚合。
    """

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
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        # 环节一：逐帧空间交互（内部构造缺失上下文令牌（Gap Context Token, GCT） 并做消息源筛选）
        self.spatial_interaction = SpatialInteractionAwareModule(
            input_dim,
            embed_dim,
            num_heads,
            operator=operator,
            p_dropout=p_dropout,
            use_interaction_bias=use_interaction_bias,
            use_source_filter=use_source_filter,
        )

        # 环节二：先验强度加权的时序编码与历史聚合
        self.temporal_gap_mamba = (
            TemporalGapAwareMamba(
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

        # 可学习的先验衰减系数 θ_τ，实际使用 τ = softplus(θ_τ) > 0
        self.observation_prior_strength_decay_logit = nn.Parameter(
            torch.tensor(-2.2521685)
        )

    # 旧 checkpoint 中的参数名前缀 -> 当前参数名前缀。
    # 术语重命名后仍需能严格加载历史权重。
    _LEGACY_STATE_DICT_PREFIXES = (
        ("state_strength_decay_logit", "observation_prior_strength_decay_logit"),
        ("state_strength_aggregation.", "observation_prior_strength_aggregation."),
        (
            "observation_prior_strength_aggregation.history_readout.",
            "observation_prior_strength_aggregation.history_aggregation.",
        ),
        ("framewise_interaction.", "spatial_interaction."),
        (
            "observation_prior_strength_aggregation.",
            "temporal_gap_mamba.",
        ),
    )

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
        """兼容术语重命名前保存的 checkpoint。"""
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

    @property
    def observation_prior_strength_decay(self) -> torch.Tensor:
        """观测先验衰减系数 ``τ = softplus(θ_τ)``，恒为正。"""
        return torch.nn.functional.softplus(
            self.observation_prior_strength_decay_logit
        )

    # ------------------------------------------------------------------
    # 先验构造
    # ------------------------------------------------------------------
    def build_prior(
        self,
        valid_mask: torch.Tensor,
        key_padding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """构造观测资格、先验强度与观测间隔。

        Args:
            valid_mask: 观测资格掩码 ``[B,N,T]``，1 表示有效观测。
            key_padding: padding 掩码 ``[B,N]``，True 表示该行人是 padding。

        Returns:
            ``(eligibility, strength, interval)``，形状均为 ``[B,N,T]``。
        """
        return build_observation_prior(
            valid_mask,
            self.observation_prior_strength_decay,
            key_padding,
        )

    def build_anchor_state(
        self,
        positions: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """由目标行人（序列第 0 位）的观测构造锚定状态。

        Args:
            positions: 历史位置 ``[B,N,T,2]``。
            valid_mask: 观测资格掩码 ``[B,N,T]``。

        Returns:
            ``(anchor, velocity, gap_steps, valid_ratio, terminal_missing)``。
        """
        target_positions = positions[:, 0]
        target_valid = valid_mask[:, 0].bool()
        batch_size, history_steps = target_valid.shape
        indices = torch.arange(history_steps, device=target_valid.device).expand(
            batch_size, history_steps
        )

        last_index = torch.where(target_valid, indices, -1).amax(dim=-1).clamp(min=0)
        previous_index = torch.where(
            target_valid & (indices < last_index[:, None]), indices, -1
        ).amax(dim=-1)

        gather = torch.arange(batch_size, device=target_valid.device)
        anchor = target_positions[gather, last_index]
        previous = target_positions[gather, previous_index.clamp(min=0)]
        elapsed = (last_index - previous_index).clamp(min=1).to(positions.dtype)
        velocity = (anchor - previous) / elapsed[:, None]
        velocity = velocity * (previous_index >= 0).to(positions.dtype)[:, None]

        gap_steps = (history_steps - last_index).clamp(min=1)
        valid_ratio = target_valid.to(positions.dtype).mean(dim=-1)
        terminal_missing = (~target_valid[:, -1]).to(positions.dtype)
        return anchor, velocity, gap_steps, valid_ratio, terminal_missing

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def forward(
        self,
        hist_feat: torch.Tensor,
        valid_mask: torch.Tensor,
        key_padding: torch.Tensor,
        positions: torch.Tensor,
        return_prior_state: bool = True,
    ) -> OAEOutput | torch.Tensor:
        """编码不完整历史。

        Args:
            hist_feat: 逐帧运动特征 ``[B,N,T,input_dim]``。
            valid_mask: 观测资格掩码 ``[B,N,T]``，1 表示有效观测。
            key_padding: padding 掩码 ``[B,N]``，True 表示 padding 行人。
            positions: 历史位置 ``[B,N,T,2]``。
            return_prior_state: 为 False 时只返回 ``actor_tokens``，
                以兼容旧调用点。

        Returns:
            ``OAEOutput``，或当 ``return_prior_state=False`` 时返回
            ``actor_tokens`` 张量。
        """
        x = hist_feat.permute(0, 2, 1, 3)  # [B,T,N,C_in]
        mask = valid_mask.permute(0, 2, 1).float()  # [B,T,N]

        # 环节一：构造观测先验（资格、强度、间隔）
        source_eligibility, prior_strength, interval = self.build_prior(
            valid_mask, key_padding
        )

        # 环节二：逐帧空间交互，以观测资格筛选消息源
        interaction_states = self.spatial_interaction(
            x,
            mask,
            key_padding,
            positions=positions,
            source_eligibility=source_eligibility,
        )

        # 环节三：先验强度调制的时序编码与历史状态聚合
        actor_tokens, _ = self.temporal_gap_mamba(
            interaction_states, prior_strength
        )
        actor_tokens = actor_tokens * (~key_padding).unsqueeze(-1).to(
            actor_tokens.dtype
        )

        if not return_prior_state:
            return actor_tokens

        anchor, velocity, gap_steps, valid_ratio, terminal_missing = (
            self.build_anchor_state(positions, valid_mask)
        )
        prior_state = PriorState(
            eligibility=source_eligibility,
            interval=interval,
            strength=prior_strength,
            anchor=anchor,
            anchor_index=torch.zeros(
                anchor.shape[0], dtype=torch.long, device=anchor.device
            ),
            gap_steps=gap_steps,
            valid_ratio=valid_ratio,
            terminal_missing=terminal_missing,
        )
        return OAEOutput(
            actor_tokens=actor_tokens,
            prior_state=prior_state,
            interaction_states=interaction_states,
        )
