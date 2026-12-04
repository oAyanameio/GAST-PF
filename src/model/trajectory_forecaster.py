import torch
import torch.nn as nn
from .layers.gap_aware_anchor_decoder import GapAwareAnchorDecoder
from .layers.observation_aware_encoder import ObservationAwareEncoder


# Actor-centric trajectory forecaster.
class TrajectoryForecaster(nn.Module):
    """组装 GAST：基于观测先验的时空缺失感知的行人轨迹预测模型。"""

    def __init__(
        self,
        embed_dim=128,
        num_heads=8,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop_path=0.2,
        future_steps: int = 12,
        num_modes: int = 20,
        dt: float = 0.4,
        obs_len: int = 8,
        encoder_depth: int = 4,
        interaction_operator: str = "max",
        others_loss_weight: float = 0.1,
        use_interaction_bias: bool = True,
        use_source_filter: bool = True,
        use_observation_prior_strength_modulation: bool = True,
        use_observation_prior_strength_history_aggregation: bool = True,
        use_goal_guidance: bool = True,
        use_last_valid_anchor: bool = True,
    ) -> None:
        super().__init__()
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.dt = dt
        self.obs_len = obs_len
        self.others_loss_weight = float(others_loss_weight)
        self.use_interaction_bias = bool(use_interaction_bias)
        self.use_source_filter = bool(use_source_filter)
        self.use_observation_prior_strength_modulation = bool(
            use_observation_prior_strength_modulation
        )
        self.use_observation_prior_strength_history_aggregation = bool(
            use_observation_prior_strength_history_aggregation
        )
        self.use_goal_guidance = bool(use_goal_guidance)
        self.use_last_valid_anchor = bool(use_last_valid_anchor)
        hist_input_dim = 4

        self.neighbor_prediction_head = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.GELU(), nn.Linear(256, future_steps * 2)
        )
        encoder_rng_state = torch.random.get_rng_state()

        # 缺失感知锚点解码器（GAAD）。
        self.anchor_decoder = GapAwareAnchorDecoder(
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

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # 旧 checkpoint 的顶层键前缀 -> 当前前缀。
    _LEGACY_TOP_LEVEL_PREFIXES = (
        ("goal_guided_decoder.", "anchor_decoder."),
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
        """兼容解码器属性重命名前保存的 checkpoint。"""
        for old_name, new_name in self._LEGACY_TOP_LEVEL_PREFIXES:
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

    def load_from_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        state_dict = {
            k[len("net.") :]: v for k, v in ckpt.items() if k.startswith("net.")
        }
        incompatible = self.load_state_dict(state_dict=state_dict, strict=False)
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(
                "checkpoint/model mismatch: "
                f"missing={sorted(missing)[:10]} "
                f"unexpected={sorted(unexpected)[:10]}"
            )
        return incompatible


    def forward(self, data):
        hist_valid_mask = data["x_valid_mask"]
        hist_key_valid_mask = data["x_key_valid_mask"]

        hist_feat = torch.cat([
            data["x_positions_diff"],
            data["x_velocity_diff"][..., None],
            hist_valid_mask[..., None],
        ], dim=-1)

        B, N = hist_feat.shape[:2]

        encoder_out = self.observation_encoder(
            hist_feat,
            hist_valid_mask,
            ~hist_key_valid_mask,
            positions=data["x_positions"],
        )
        # 观测感知编码器（OAE）以 prior_state 显式承载观测先验，
        # actor_tokens 与原编码器输出逐位一致。为兼容仍返回裸张量的
        # 旧编码器（消融变体与旧 checkpoint），此处同时接受两种返回。
        if hasattr(encoder_out, "actor_tokens"):
            x_encoder = encoder_out.actor_tokens
            prior_state = encoder_out.prior_state
        else:
            x_encoder = encoder_out
            prior_state = None

        # Neighbor predictions also supervise the encoder representations
        # (handle N=1: no other agents).
        x_others = x_encoder[:, 1:N]
        if x_others.size(1) > 0:
            y_hat_others = self.neighbor_prediction_head(x_others).view(
                B, x_others.size(1), -1, 2
            )
        else:
            y_hat_others = x_encoder.new_zeros((B, 0, self.future_steps, 2))


        # The endpoint-guided decoder uses the last valid observation and
        # the actual forecast gap.
        goal_out = self.anchor_decoder(
            x_encoder,
            data,
            actor_padding_mask=~hist_key_valid_mask,
        )
        return {
            "y_hat": goal_out["trajectories"],
            "pi": goal_out["scores"],
            "scal": goal_out["scales"],
            "dense_predict": None,
            "y_hat_others": y_hat_others,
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
