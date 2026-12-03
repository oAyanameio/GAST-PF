"""Restore legacy checkpoint compatibility in ObservationAwareEncoder.

The refactor moved the encoder from ObservationPriorEncoder to
ObservationAwareEncoder, which dropped the `_load_from_state_dict` hook that
rewrites pre-rename parameter names. This re-adds the same mapping so that
checkpoints saved before the terminology rename still load strictly.
"""
PATH = "src/model/layers/observation_aware_encoder.py"
src = open(PATH, encoding="utf-8").read()

old = '''    @property
    def observation_prior_strength_decay(self) -> torch.Tensor:
        """观测先验衰减系数 ``τ = softplus(θ_τ)``，恒为正。"""
        return torch.nn.functional.softplus(
            self.observation_prior_strength_decay_logit
        )'''

new = '''    # 旧 checkpoint 中的参数名前缀 -> 当前参数名前缀。
    # 术语重命名后仍需能严格加载历史权重。
    _LEGACY_STATE_DICT_PREFIXES = (
        ("state_strength_decay_logit", "observation_prior_strength_decay_logit"),
        ("state_strength_aggregation.", "observation_prior_strength_aggregation."),
        (
            "observation_prior_strength_aggregation.history_readout.",
            "observation_prior_strength_aggregation.history_aggregation.",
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
        )'''

assert old in src, "anchor point not found"
src = src.replace(old, new, 1)
open(PATH, "w", encoding="utf-8").write(src)
print("patched", PATH)
