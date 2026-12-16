import torch
import torch.nn as nn
from .layers.gap_aware_anchor_decoder import MissingAwareAnchorDecoder
from .layers.observation_aware_encoder import ObservationAwareEncoder


# Actor-centric trajectory forecaster.
class TrajectoryForecaster(nn.Module):
    """组装 MAST：基于观测先验的时空缺失感知的行人轨迹预测模型。"""

    def __init__(
        self,
        embed_dim=128,  # 编码器/解码器共享的特征嵌入维度
        num_heads=8,  # 多头注意力的注意力头数
        mlp_ratio=4.0,  # 兼容配置的 MLP 扩展倍率；当前构造函数未使用此参数
        qkv_bias=False,  # 兼容配置的 Q/K/V 偏置开关；当前构造函数未传入子模块
        drop_path=0.2,  # 随机深度概率，用于正则化编码器层
        future_steps: int = 12,  # 每条预测轨迹包含的未来时间步数
        num_modes: int = 20,  # 每个行人产生的候选未来轨迹数量
        dt: float = 0.4,  # 相邻轨迹帧的时间间隔，单位秒
        obs_len: int = 8,  # 输入历史轨迹的时间步数
        encoder_depth: int = 4,  # 观测编码器的层数
        interaction_operator: str = "max",  # 邻居交互特征的聚合算子，如 max
        others_loss_weight: float = 0.1,  # 非 focal 行人辅助预测损失的权重
        use_interaction_bias: bool = True,  # 是否在交互注意力中加入交互偏置
        use_source_filter: bool = True,  # 是否启用消息来源筛选机制
        use_observation_prior_strength_modulation: bool = True,  # 是否按观测先验强度调制时序输入
        use_observation_prior_strength_history_aggregation: bool = True,  # 是否按先验强度聚合历史信息
        use_goal_guidance: bool = True,  # 是否使用目标点引导解码未来轨迹
        use_last_valid_anchor: bool = True,  # 是否以最后一个有效历史位置作为解码锚点
    ) -> None:
        super().__init__()
        self.future_steps = future_steps  # 保存预测时间步数，供输出头和解码器使用
        self.num_modes = num_modes  # 保存多模态候选轨迹数
        self.dt = dt  # 保存帧间隔（秒）
        self.obs_len = obs_len  # 保存历史观测步数
        self.others_loss_weight = float(others_loss_weight)  # 转为浮点数，供损失函数加权
        self.use_interaction_bias = bool(use_interaction_bias)  # 保存交互偏置开关
        self.use_source_filter = bool(use_source_filter)  # 保存来源筛选开关
        self.use_observation_prior_strength_modulation = bool(
            use_observation_prior_strength_modulation
        )  # 保存观测先验强度调制开关
        self.use_observation_prior_strength_history_aggregation = bool(
            use_observation_prior_strength_history_aggregation
        )  # 保存基于先验强度的历史聚合开关
        self.use_goal_guidance = bool(use_goal_guidance)  # 保存目标引导开关
        self.use_last_valid_anchor = bool(use_last_valid_anchor)  # 保存末个有效观测锚点开关
        hist_input_dim = 4  # 历史输入特征维度：二维位移、速度差和有效帧标记

        # 邻居辅助预测头：把每个邻居的嵌入映射为 future_steps 个二维坐标；
        # 其预测用于辅助监督编码器表示。
        self.neighbor_prediction_head = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.GELU(), nn.Linear(256, future_steps * 2)
        )
        encoder_rng_state = torch.random.get_rng_state()

        # 缺失感知锚点解码器（MAAD）。
        self.anchor_decoder = MissingAwareAnchorDecoder(
            future_steps=future_steps,
            dim=embed_dim,
            num_modes=num_modes,
            num_heads=num_heads,
            dt=dt,
            use_goal_guidance=use_goal_guidance,
            use_last_valid_anchor=use_last_valid_anchor,
        )
        self.initialize_weights()

        # Keep encoder initialization independent from the decoder architecture.
        rng_state = torch.random.get_rng_state()
        torch.random.set_rng_state(encoder_rng_state)
        self.observation_encoder = ObservationAwareEncoder(
            input_dim=hist_input_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=encoder_depth,
            operator=interaction_operator,
            p_dropout=0.2,
            drop_path=drop_path,
            use_interaction_bias=use_interaction_bias,
            use_source_filter=use_source_filter,
            use_observation_prior_strength_modulation=(
                self.use_observation_prior_strength_modulation
            ),
            use_observation_prior_strength_history_aggregation=(
                self.use_observation_prior_strength_history_aggregation
            ),
        )
        torch.random.set_rng_state(rng_state)

    def initialize_weights(self):  # 对当前模块及所有子模块统一初始化参数。
        self.apply(self._init_weights)  # 递归调用初始化函数。

    def _init_weights(self, m):  # m：apply 遍历到的单个子模块。
        if isinstance(m, nn.Linear):  # 线性层使用 Xavier 均匀分布初始化权重。
            torch.nn.init.xavier_uniform_(m.weight)  # 初始化线性层权重。
            if isinstance(m, nn.Linear) and m.bias is not None:  # 仅在线性层存在 bias 时初始化。
                torch.nn.init.constant_(m.bias, 0)  # 将 bias 初始化为零。
        elif isinstance(m, nn.LayerNorm):  # LayerNorm 使用标准的单位缩放/零偏置。
            nn.init.constant_(m.bias, 0)  # LayerNorm 偏置初始化为零。
            nn.init.constant_(m.weight, 1.0)  # LayerNorm 缩放参数初始化为 1。

    # 旧 checkpoint 的顶层键前缀 -> 当前前缀。
    _LEGACY_TOP_LEVEL_PREFIXES = (
        ("goal_guided_decoder.", "anchor_decoder."),
    )

    def _load_from_state_dict(
        self,
        state_dict,  # 待加载的参数字典。
        prefix,  # 当前模块在完整 state_dict 中的键前缀。
        local_metadata,  # PyTorch 保存的局部元数据。
        strict,  # 是否严格要求键完全匹配。
        missing_keys,  # 记录缺失参数键的列表。
        unexpected_keys,  # 记录多余参数键的列表。
        error_msgs,  # 记录加载错误信息的列表。
    ):
        """兼容解码器属性重命名前保存的 checkpoint。"""
        for old_name, new_name in self._LEGACY_TOP_LEVEL_PREFIXES:  # 遍历旧名称到新名称的兼容映射。
            old_prefix = f"{prefix}{old_name}"  # 旧 checkpoint 使用的参数前缀。
            new_prefix = f"{prefix}{new_name}"  # 当前模型使用的参数前缀。
            for old_key in tuple(state_dict):  # tuple 防止遍历时修改字典键集合。
                if not old_key.startswith(old_prefix):
                    continue
                new_key = f"{new_prefix}{old_key[len(old_prefix):]}"  # 根据后缀生成新键。
                if new_key not in state_dict:  # 新键不存在时才复制，避免覆盖现有参数。
                    state_dict[new_key] = state_dict[old_key]
                state_dict.pop(old_key)  # 删除旧键，交给父类按当前名称加载。
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def load_from_checkpoint(self, ckpt_path):  # 从 Lightning checkpoint 文件载入网络参数。
        ckpt = torch.load(ckpt_path, map_location="cpu")["state_dict"]  # 在 CPU 上读取 checkpoint 的 state_dict。
        state_dict = {  # 去掉 Lightning 外层的 net. 前缀。
            k[len("net.") :]: v for k, v in ckpt.items() if k.startswith("net.")
        }
        incompatible = self.load_state_dict(state_dict=state_dict, strict=False)  # 执行参数加载并取得兼容性报告。
        missing = set(incompatible.missing_keys)  # 当前模型需要但 checkpoint 没有的键。
        unexpected = set(incompatible.unexpected_keys)  # checkpoint 有但当前模型不需要的键。
        if missing or unexpected:
            raise RuntimeError(
                "checkpoint/model mismatch: "
                f"missing={sorted(missing)[:10]} "
                f"unexpected={sorted(unexpected)[:10]}"
            )
        return incompatible


    def forward(self, data):  # data：包含历史特征、mask 和目标相关辅助信息的批次字典。
        # data 是 DataLoader 产出的批次字典；首维为 batch，第二维为场景内 actor。
        hist_valid_mask = data["x_valid_mask"]  # [B, N, T]：每个行人每帧是否有真实观测
        hist_key_valid_mask = data["x_key_valid_mask"]  # [B, N]：该行人是否至少有一帧有效历史

        # 拼接历史运动特征：二维位移 + 标量速度变化 + 有效帧标记，末维共 4 个特征。
        hist_feat = torch.cat([
            data["x_positions_diff"],
            data["x_velocity_diff"][..., None],
            hist_valid_mask[..., None],
        ], dim=-1)

        B, N = hist_feat.shape[:2]  # B=batch 中的场景数，N=每个场景 padding 后的 actor 数

        # 对每个场景的 actor 历史进行缺失感知编码；无有效历史的 actor 作为 padding 屏蔽。
        encoder_out = self.observation_encoder(
            hist_feat,
            hist_valid_mask,
            ~hist_key_valid_mask,
            positions=data["x_positions"],
        )
        # 观测感知编码器（OAE）同时返回 actor 表示和结构化先验记录。
        # 为兼容仍返回裸张量的旧编码器（消融变体与旧 checkpoint），
        # 此处同时接受两种返回。
        if hasattr(encoder_out, "actor_tokens"):  # 新编码器返回带先验状态的结构化结果。
            x_encoder = encoder_out.actor_tokens  # 每个 actor 的编码表示。
            prior_state = encoder_out.prior_state  # 观测先验记录，随模型输出返回供分析使用。
        else:
            x_encoder = encoder_out  # 兼容旧编码器直接返回的 actor 表示。
            prior_state = None  # 旧编码器没有显式先验状态。

        # Neighbor predictions also supervise the encoder representations
        # (handle N=1: no other agents).
        x_others = x_encoder[:, 1:N]  # 去掉 actor 维第 0 个 focal，只保留邻居表示。
        if x_others.size(1) > 0:  # 场景中存在邻居时执行辅助预测。
            y_hat_others = self.neighbor_prediction_head(x_others).view(
                B, x_others.size(1), -1, 2  # 重排为 [batch, neighbor, future_step, xy]。
            )
        else:
            y_hat_others = x_encoder.new_zeros((B, 0, self.future_steps, 2))  # N=1 时保持空邻居维度。


        # 解码器从原始观测数据计算末次有效观测与实际预测间隔。
        goal_out = self.anchor_decoder(
            x_encoder,  # actor 编码表示。
            data,  # 原始批次数据，提供锚点、时间间隔等解码信息。
            actor_padding_mask=~hist_key_valid_mask,  # 无有效历史的 actor 作为 padding 屏蔽。
        )
        # 返回预测轨迹、模式分数、尺度与调试/评估用锚点信息。
        return {
            "y_hat": goal_out["trajectories"],  # 主预测结果：[B, N, K, future_steps, 2]。
            "pi": goal_out["scores"],  # 候选模式分数。
            "scal": goal_out["scales"],  # 解码器输出的逐点尺度量。
            "dense_predict": None,
            "y_hat_others": y_hat_others,  # 邻居辅助预测结果。
            "new_y_hat": goal_out["trajectories"],
            "new_pi": goal_out["scores"],
            "scal_new": goal_out["scales"],
            "goal_endpoints": goal_out["endpoints"],
            "goal_anchor": goal_out["anchor"],
            "goal_anchor_index": goal_out["anchor_index"],
            "goal_delta": goal_out["goal_delta"],
            "goal_future_time_seconds": goal_out["future_time_seconds"],
            "prior_state": prior_state,
        }
