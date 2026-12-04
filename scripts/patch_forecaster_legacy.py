"""Add checkpoint key remapping to TrajectoryForecaster.

Old checkpoints store keys under `goal_guided_decoder.*`; the attribute is now
`anchor_decoder`. The encoder-side renames are already handled by
ObservationAwareEncoder._load_from_state_dict, but that hook only sees keys
below its own prefix, so the decoder rename must be handled here.
"""
P = "src/model/trajectory_forecaster.py"
src = open(P, encoding="utf-8").read()

anchor = '''    def load_from_checkpoint(self, ckpt_path):'''
new = '''    # 旧 checkpoint 的顶层键前缀 -> 当前前缀。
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

    def load_from_checkpoint(self, ckpt_path):'''

assert anchor in src, "load_from_checkpoint not found"
src = src.replace(anchor, new, 1)
open(P, "w", encoding="utf-8").write(src)
print("patched", P)
