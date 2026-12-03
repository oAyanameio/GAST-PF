"""缺失感知锚点解码器（Gap-Aware Anchor Decoder, GAAD）。

GAAD 是 GAST 的解码侧模块。与现有轨迹预测方法默认以名义历史末帧作为预测
起点不同，GAAD 将预测起点回退到目标行人的**末次有效观测**，并令轨迹残差
的衰减速率由该观测到各未来采样位置的实际间隔决定，使预测基准随缺失结构
自适应调整。

与现有终点条件方法的区别：终点条件（PECNet / Y-Net / Control Points）解决
的是"往哪里去"，其起点仍假定为名义末帧；GAAD 解决的是"从哪里出发、走多
远"，即在末端缺失下重新定义预测基准。

命名约定（论文与代码对应）：
- 观测感知编码器 → ObservationAwareEncoder (OAE)
- 缺失感知锚点解码器 → GapAwareAnchorDecoder (GAAD)

历史名称：本类原为 ``GoalGuidedDecoder``（终点引导解码器）。该名称描述的是
终点预测这一非独有环节，容易与 PECNet 等方法混淆，故更名。旧名保留为别名，
以便旧 checkpoint 与旧导入路径继续工作。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_blocks import Cross_Block


class GapAwareAnchorDecoder(nn.Module):
    """缺失感知锚点解码器（GAAD）。

    以末次有效观测为锚点，按实际预测跨度生成时间条件化的多模态未来轨迹。

    Args:
        future_steps: 预测步数 ``H``。
        dim: 隐藏维度。
        num_modes: 候选模式数 ``K``。
        num_heads: 交叉注意力头数。
        dt: 相邻帧的时间间隔（秒）。
        use_goal_guidance: 是否预测模式终点并以终点为条件生成轨迹。
            关闭后直接回归相对锚点的位移，用于隔离终点预测的作用。
        use_last_valid_anchor: 是否以末次有效观测为锚点。
            - True（默认）：锚点取末次有效观测，预测跨度随末端缺失增大。
            - False：锚点取名义末帧，跨度固定为 1（传统假设），
              用于隔离锚点回退本身的作用。
    """

    def __init__(
        self,
        future_steps: int,
        dim: int,
        num_modes: int,
        num_heads: int = 8,
        dt: float = 0.4,
        use_goal_guidance: bool = True,
        use_last_valid_anchor: bool = True,
    ) -> None:
        super().__init__()
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.dt = dt
        self.use_goal_guidance = bool(use_goal_guidance)
        # 关闭后回退到传统假设：名义末帧为起点、跨度固定。
        self.use_last_valid_anchor = bool(use_last_valid_anchor)
        self.mode_embedding = nn.Embedding(num_modes, dim)
        self.anchor_state_encoder = nn.Sequential(
            nn.Linear(7, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.mode_context_layers = nn.ModuleList(
            Cross_Block(
                dim=dim,
                num_heads=num_heads,
                drop=0.0,
                attn_drop=0.0,
                drop_path=0.0,
            )
            for _ in range(2)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.endpoint_head = (
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
            if self.use_goal_guidance
            else None
        )
        self.endpoint_embedding = (
            nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
            if self.use_goal_guidance
            else None
        )
        self.trajectory_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2)
        )
        self.trajectory_scale_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2)
        )
        score_input_dim = dim * (3 if self.use_goal_guidance else 2)
        self.mode_score_head = nn.Sequential(
            nn.Linear(score_input_dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def _anchor_state(self, data: dict):
        """由目标行人的观测构造锚定状态。

        Returns:
            ``(anchor, state, gap_steps, anchor_index)``。其中 ``anchor`` 为
            预测起点，``state`` 为解码器条件向量 ``[c, v, g/T, ρ, m_T]``，
            ``gap_steps`` 为锚点到首个未来采样位置的步数。
        """
        positions = data["x_positions"][:, 0]
        valid = data["x_valid_mask"][:, 0].bool()
        batch_size, history_steps = valid.shape
        indices = torch.arange(history_steps, device=valid.device).expand(
            batch_size, history_steps
        )

        if self.use_last_valid_anchor:
            # 锚定在末次有效观测，跨度随缺口增大。
            last_index = torch.where(valid, indices, -1).amax(dim=-1).clamp(min=0)
        else:
            # 传统假设：无论掩码如何都认为末帧可用。
            last_index = torch.full_like(
                valid[:, 0].long(), history_steps - 1
            )
        previous_index = torch.where(
            valid & (indices < last_index[:, None]), indices, -1
        ).amax(dim=-1)
        anchor = positions[torch.arange(batch_size, device=valid.device), last_index]
        previous = positions[
            torch.arange(batch_size, device=valid.device), previous_index.clamp(min=0)
        ]
        elapsed = (last_index - previous_index).clamp(min=1).to(positions.dtype)
        velocity = (anchor - previous) / elapsed[:, None]
        velocity = velocity * (previous_index >= 0).to(positions.dtype)[:, None]

        if self.use_last_valid_anchor:
            gap_steps = (history_steps - last_index).clamp(min=1)
        else:
            # 名义末帧到首个未来采样位置恰为一步，与无缺失设定一致。
            gap_steps = torch.ones_like(last_index).clamp(min=1)
        valid_ratio = valid.to(positions.dtype).mean(dim=-1)
        terminal_missing = (~valid[:, -1]).to(positions.dtype)
        state = torch.cat(
            [
                anchor,
                velocity,
                gap_steps.to(positions.dtype).div(history_steps)[:, None],
                valid_ratio[:, None],
                terminal_missing[:, None],
            ],
            dim=-1,
        )
        return anchor, state, gap_steps, last_index

    def forward(
        self,
        encoding: torch.Tensor,
        data: dict,
        actor_padding_mask: torch.Tensor | None = None,
    ) -> dict:
        anchor, anchor_state, gap_steps, anchor_index = self._anchor_state(data)
        state_embedding = self.anchor_state_encoder(anchor_state)

        mode_ids = torch.arange(self.num_modes, device=encoding.device)
        modes = (
            encoding[:, 0, None, :]
            + state_embedding[:, None, :]
            + self.mode_embedding(mode_ids)[None, :, :]
        )
        for layer in self.mode_context_layers:
            modes = layer(
                modes,
                encoding,
                key_padding_mask=actor_padding_mask,
            )

        if self.use_goal_guidance:
            goal_delta = self.endpoint_head(modes)
            endpoints = anchor[:, None, :] + goal_delta
            endpoint_features = self.endpoint_embedding(goal_delta)
        else:
            goal_delta = None
            endpoints = None
            endpoint_features = None

        future_index = torch.arange(self.future_steps, device=encoding.device)
        future_steps = gap_steps[:, None] + future_index[None, :]
        future_time_seconds = future_steps.to(encoding.dtype) * self.dt
        time_features = self.time_embedding(future_time_seconds.unsqueeze(-1))
        trajectory_queries = modes[:, :, None, :] + time_features[:, None, :, :]
        if endpoint_features is not None:
            trajectory_queries = trajectory_queries + endpoint_features[:, :, None, :]

        relative_time = future_steps.to(encoding.dtype)
        residual = self.trajectory_head(trajectory_queries)
        if self.use_goal_guidance:
            # 进度按实际预测跨度归一化：末端缺失越大，残差衰减越慢。
            progress = relative_time / relative_time[:, -1:].clamp(min=1.0)
            progress = progress[:, None, :, None]
            linear_path = (
                anchor[:, None, None, :] + progress * goal_delta[:, :, None, :]
            )
            trajectories = linear_path + residual * (1.0 - progress)
        else:
            trajectories = anchor[:, None, None, :] + residual

        scale = F.elu(self.trajectory_scale_head(trajectory_queries)) + 1.0001
        trajectory_summary = trajectory_queries.mean(dim=2)
        score_parts = [modes, trajectory_summary]
        if endpoint_features is not None:
            score_parts.insert(1, endpoint_features)
        score_features = torch.cat(score_parts, dim=-1)
        scores = self.mode_score_head(score_features).squeeze(-1)

        return {
            "trajectories": trajectories,
            "scores": scores,
            "scales": scale,
            "endpoints": endpoints,
            "anchor": anchor,
            "anchor_index": anchor_index,
            "goal_delta": goal_delta,
            "future_time_seconds": future_time_seconds,
        }


# 旧名别名：保持既有导入与 checkpoint 可用。
GoalGuidedDecoder = GapAwareAnchorDecoder
