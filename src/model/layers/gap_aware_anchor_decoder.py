"""缺失感知锚点解码器（Missing-Aware Anchor Decoder, MAAD）。

MAAD 是 MAST 的解码侧模块。它根据目标行人的观测掩码确定末次有效观测，
并使用该观测到未来采样位置的实际间隔构造时间条件，随后生成多模态未来轨迹。
该说明描述当前实现的数据流，不单独构成论文创新主张。

命名约定（论文与代码对应）：
- 观测感知编码器 → ObservationAwareEncoder (OAE)
- 缺失感知锚点解码器 → MissingAwareAnchorDecoder (MAAD)

历史名称 ``GoalGuidedDecoder`` 和 ``MissingAwareAnchorDecoder`` 均作为兼容别名保留，以支持既有 checkpoint 与导入路径。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_blocks import Cross_Block


class MissingAwareAnchorDecoder(nn.Module):
    """缺失感知锚点解码器（MAAD）。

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
        future_steps: int,  # 未来预测步数 H。
        dim: int,  # 解码器隐状态/嵌入维度。
        num_modes: int,  # 每个 focal 行人生成的候选轨迹模式数 K。
        num_heads: int = 8,  # 模式与 actor 上下文交叉注意力头数。
        dt: float = 0.4,  # 相邻轨迹帧的时间间隔，单位秒。
        use_goal_guidance: bool = True,  # 是否先预测终点，再以终点引导整条轨迹。
        use_last_valid_anchor: bool = True,  # 是否从历史最后一个有效观测而非名义末帧起步。
    ) -> None:
        super().__init__()
        self.future_steps = future_steps  # 保存预测时间步数，控制时间嵌入和轨迹输出长度。
        self.num_modes = num_modes  # 保存候选模式数，控制模式嵌入数量。
        self.dt = dt  # 保存采样时间间隔，用于把步数转换成秒。
        self.use_goal_guidance = bool(use_goal_guidance)  # 保存终点引导开关。
        # 关闭后回退到传统假设：名义末帧为起点、跨度固定。
        self.use_last_valid_anchor = bool(use_last_valid_anchor)  # 保存锚点回退开关。
        self.mode_embedding = nn.Embedding(num_modes, dim)  # 为每个候选运动模式学习一个嵌入向量。
        # 锚点状态编码器：把 7 维状态 [x,y,vx,vy,g/T,有效比例,末帧缺失] 投影到 dim 维。
        self.anchor_state_encoder = nn.Sequential(
            nn.Linear(7, dim),  # 将 7 维锚点状态映射到隐藏维度。
            nn.GELU(),  # 引入非线性。
            nn.Linear(dim, dim),  # 输出解码器使用的状态嵌入。
        )
        # 模式上下文层：每个候选模式作为 query，从所有 actor 编码中读取交互上下文。
        self.mode_context_layers = nn.ModuleList(
            Cross_Block(
                dim=dim,  # token 特征维度。
                num_heads=num_heads,  # 交叉注意力头数。
                drop=0.0,  # MLP dropout；当前解码器关闭。
                attn_drop=0.0,  # 注意力 dropout；当前解码器关闭。
                drop_path=0.0,  # 随机深度；当前解码器关闭。
            )
            for _ in range(2)  # 堆叠两个上下文交互层。
        )
        # 时间编码器：将每个未来采样点距离锚点的秒数映射为时间条件向量。
        self.time_embedding = nn.Sequential(
            nn.Linear(1, dim),  # 输入一个标量时间。
            nn.GELU(),  # 时间特征非线性变换。
            nn.Linear(dim, dim),  # 输出 dim 维时间嵌入。
        )
        # 终点预测头：每个模式预测相对锚点的二维终点位移 goal_delta。
        self.endpoint_head = (
            nn.Sequential(
                nn.Linear(dim, dim),  # 模式嵌入到终点预测隐藏层。
                nn.GELU(),  # 终点预测非线性。
                nn.Linear(dim, 2),  # 输出二维位移 (dx, dy)。
            )
            if self.use_goal_guidance
            else None  # 关闭终点引导时不创建该分支。
        )
        # 终点条件编码器：把预测的二维终点位移重新编码并注入每个时间查询。
        self.endpoint_embedding = (
            nn.Sequential(
                nn.Linear(2, dim),  # 输入二维 goal_delta。
                nn.GELU(),  # 终点条件非线性。
                nn.Linear(dim, dim),  # 输出可与模式/时间嵌入相加的向量。
            )
            if self.use_goal_guidance
            else None
        )
        # 轨迹残差头：根据模式、时间和终点条件，预测每个未来点的二维残差。
        self.trajectory_head = nn.Sequential(
            nn.Linear(dim, dim),  # 查询向量进入隐藏层。
            nn.GELU(),  # 残差预测非线性。
            nn.Linear(dim, 2),  # 输出二维坐标残差。
        )
        # 尺度头：为每个轨迹点输出二维尺度量；当前损失与指标不将其解释为
        # 概率或校准不确定性。
        self.trajectory_scale_head = nn.Sequential(
            nn.Linear(dim, dim),  # 尺度预测隐藏层。
            nn.GELU(),  # 尺度预测非线性。
            nn.Linear(dim, 2),  # 输出二维尺度参数。
        )
        score_input_dim = dim * (3 if self.use_goal_guidance else 2)  # 模式评分输入维度：模式+时间摘要+可选终点。
        # 模式评分头：把每个候选模式的综合特征映射为一个标量 score。
        self.mode_score_head = nn.Sequential(
            nn.Linear(score_input_dim, dim),  # 综合特征进入评分隐藏层。
            nn.GELU(),  # 评分非线性。
            nn.Linear(dim, 1),  # 输出一个模式分数。
        )

    def _anchor_state(self, data: dict):
        """由目标行人的观测构造锚定状态。

        Returns:
            ``(anchor, state, gap_steps, anchor_index)``。其中 ``anchor`` 为
            预测起点，``state`` 为解码器条件向量 ``[c, v, g/T, ρ, m_T]``，
            ``gap_steps`` 为锚点到首个未来采样位置的步数。
        """
        positions = data["x_positions"][:, 0]  # focal 行人的历史局部坐标，[B,T,2]。
        valid = data["x_valid_mask"][:, 0].bool()  # focal 历史有效帧掩码，[B,T]。
        batch_size, history_steps = valid.shape  # 批次大小 B 与历史长度 T。
        indices = torch.arange(history_steps, device=valid.device).expand(
            batch_size, history_steps
        )  # 每个样本共享的历史帧下标矩阵 [B,T]。

        if self.use_last_valid_anchor:
            # 锚定在末次有效观测，跨度随缺口增大。
            last_index = torch.where(valid, indices, -1).amax(dim=-1).clamp(min=0)  # 每个样本最后有效历史帧的下标。
        else:
            # 传统假设：无论掩码如何都认为末帧可用。
            last_index = torch.full_like(
                valid[:, 0].long(), history_steps - 1
            )
        previous_index = torch.where(
            valid & (indices < last_index[:, None]), indices, -1
        ).amax(dim=-1)  # 锚点之前最近的有效帧下标；不存在时为 -1。
        anchor = positions[torch.arange(batch_size, device=valid.device), last_index]  # 每条样本的预测起点坐标。
        previous = positions[
            torch.arange(batch_size, device=valid.device), previous_index.clamp(min=0)
        ]  # 取锚点前一有效位置；没有前一帧时临时取第 0 帧，随后由 mask 清零。
        elapsed = (last_index - previous_index).clamp(min=1).to(positions.dtype)  # 两个有效观测之间的实际帧间隔。
        velocity = (anchor - previous) / elapsed[:, None]  # 跨缺口平均速度。
        velocity = velocity * (previous_index >= 0).to(positions.dtype)[:, None]  # 只有存在前一有效帧时才保留速度。

        if self.use_last_valid_anchor:
            gap_steps = (history_steps - last_index).clamp(min=1)
        else:
            # 名义末帧到首个未来采样位置恰为一步，与无缺失设定一致。
            gap_steps = torch.ones_like(last_index).clamp(min=1)
        valid_ratio = valid.to(positions.dtype).mean(dim=-1)  # 历史窗口中有效观测所占比例。
        terminal_missing = (~valid[:, -1]).to(positions.dtype)  # 名义历史末帧是否缺失。
        state = torch.cat(  # 拼接 7 维锚点状态：[anchor(2), velocity(2), 归一化跨度(1), 有效比例(1), 末帧缺失(1)]。
            [
                anchor,  # 锚点坐标 [B,2]。
                velocity,  # 锚点平均速度 [B,2]。
                gap_steps.to(positions.dtype).div(history_steps)[:, None],  # 归一化预测跨度 [B,1]。
                valid_ratio[:, None],  # 有效历史比例 [B,1]。
                terminal_missing[:, None],  # 末帧缺失标记 [B,1]。
            ],
            dim=-1,
        )
        return anchor, state, gap_steps, last_index  # 锚点、状态特征、真实跨度和锚点帧下标。

    def forward(
        self,
        encoding: torch.Tensor,
        data: dict,
        actor_padding_mask: torch.Tensor | None = None,
    ) -> dict:
        anchor, anchor_state, gap_steps, anchor_index = self._anchor_state(data)  # 构造末次有效观测锚点及状态。
        state_embedding = self.anchor_state_encoder(anchor_state)  # 将锚点位置/速度/缺失状态投影到 dim 维。

        mode_ids = torch.arange(self.num_modes, device=encoding.device)  # 候选模式编号 [0,K)。
        modes = (  # 初始模式 token = focal 编码 + 锚点状态嵌入 + 可学习模式嵌入。
            encoding[:, 0, None, :]  # 只取每个场景第 0 个 focal actor 的编码。
            + state_embedding[:, None, :]  # 将每个样本的锚点状态广播到所有模式。
            + self.mode_embedding(mode_ids)[None, :, :]  # 为 K 个模式加入不同的可学习偏置。
        )
        for layer in self.mode_context_layers:  # 让每个模式从场景 actor 编码中读取交互上下文。
            modes = layer(
                modes,
                encoding,
                key_padding_mask=actor_padding_mask,
            )

        if self.use_goal_guidance:
            goal_delta = self.endpoint_head(modes)  # 每个模式相对锚点的二维终点位移 [B,K,2]。
            endpoints = anchor[:, None, :] + goal_delta  # 将相对终点位移转换为绝对局部坐标。
            endpoint_features = self.endpoint_embedding(goal_delta)  # 终点位移的隐藏条件特征。
        else:
            goal_delta = None
            endpoints = None
            endpoint_features = None

        future_index = torch.arange(self.future_steps, device=encoding.device)  # 预测窗口内部的步序 [0,H)。
        future_steps = gap_steps[:, None] + future_index[None, :]  # 相对锚点的真实未来步数，计入末端缺失跨度。
        future_time_seconds = future_steps.to(encoding.dtype) * self.dt  # 将未来步数换算成秒。
        time_features = self.time_embedding(future_time_seconds.unsqueeze(-1))  # [B,H,dim]，每个未来时刻的时间特征。
        trajectory_queries = modes[:, :, None, :] + time_features[:, None, :, :]  # 形成 [B,K,H,dim] 查询。
        if endpoint_features is not None:
            trajectory_queries = trajectory_queries + endpoint_features[:, :, None, :]  # 将终点条件广播到每个未来时刻。

        relative_time = future_steps.to(encoding.dtype)
        residual = self.trajectory_head(trajectory_queries)  # 回归每个模式、每个未来时刻的轨迹残差。
        if self.use_goal_guidance:
            # 进度按实际预测跨度归一化：末端缺失越大，残差衰减越慢。
            progress = relative_time / relative_time[:, -1:].clamp(min=1.0)  # 将实际未来步数归一化到 0~1 进度。
            progress = progress[:, None, :, None]  # 扩展为 [B,1,H,1] 以广播到模式和坐标维。
            linear_path = (  # 从锚点到预测终点的线性基准路径。
                anchor[:, None, None, :] + progress * goal_delta[:, :, None, :]
            )
            trajectories = linear_path + residual * (1.0 - progress)  # 越接近终点，残差影响越小。
        else:
            trajectories = anchor[:, None, None, :] + residual

        scale = F.elu(self.trajectory_scale_head(trajectory_queries)) + 1.0001  # 产生正值尺度参数。
        trajectory_summary = trajectory_queries.mean(dim=2)  # 沿未来时间聚合查询，形成模式级摘要。
        score_parts = [modes, trajectory_summary]  # 模式本身与未来查询摘要作为评分输入。
        if endpoint_features is not None:
            score_parts.insert(1, endpoint_features)
        score_features = torch.cat(score_parts, dim=-1)
        scores = self.mode_score_head(score_features).squeeze(-1)  # 每个候选模式的打分。

        return {
            "trajectories": trajectories,  # [B,K,H,2] 多模态未来轨迹。
            "scores": scores,  # [B,K] 每个模式的分数。
            "scales": scale,  # [B,K,H,2] 每个预测点的尺度输出。
            "endpoints": endpoints,  # [B,K,2] 预测终点；关闭终点引导时为 None。
            "anchor": anchor,  # [B,2] 实际预测锚点。
            "anchor_index": anchor_index,  # [B] 锚点对应历史帧下标。
            "goal_delta": goal_delta,  # [B,K,2] 相对锚点的终点位移。
            "future_time_seconds": future_time_seconds,  # [B,H] 每个预测点相对锚点的秒数。
        }


# 历史名称别名：保持旧导入路径与 checkpoint 兼容。
GoalGuidedDecoder = MissingAwareAnchorDecoder
# 兼容旧名：GapAwareAnchorDecoder 是历史公开名称。
GapAwareAnchorDecoder = MissingAwareAnchorDecoder
