"""Rename three attributes so they match their class names, with checkpoint
back-compat mapping.

- framewise_interaction                   -> spatial_interaction
- observation_prior_strength_aggregation  -> temporal_gap_mamba
- goal_guided_decoder (forecaster)        -> anchor_decoder

Checkpoint compatibility: the encoder keeps a `_load_from_state_dict` hook that
rewrites legacy key prefixes. Because `observation_prior_strength_aggregation`
was itself a target of an earlier rename, the mapping table must now chain:
old-on-disk names -> canonical intermediate names -> current names.
"""
import re

# ---------------------------------------------------------------- encoder file
OSE = "src/model/layers/observation_state_encoder.py"
src = open(OSE, encoding="utf-8").read()

# 1) attribute assignments and uses
src = src.replace(
    "        self.framewise_interaction = SpatialInteractionAwareModule(",
    "        self.spatial_interaction = SpatialInteractionAwareModule(",
)
src = src.replace(
    "        self.observation_prior_strength_aggregation = (",
    "        self.temporal_gap_mamba = (",
)
src = src.replace(
    "        interaction_states = self.framewise_interaction(",
    "        interaction_states = self.spatial_interaction(",
)
src = src.replace(
    "        output, _ = self.observation_prior_strength_aggregation(",
    "        output, _ = self.temporal_gap_mamba(",
)

# 2) rewrite the legacy mapping table with the full chain
old_table = '''    _LEGACY_STATE_DICT_PREFIXES = (
        ("state_strength_decay_logit", "observation_prior_strength_decay_logit"),
        ("state_strength_aggregation.", "observation_prior_strength_aggregation."),
        (
            "observation_prior_strength_aggregation.history_readout.",
            "observation_prior_strength_aggregation.history_aggregation.",
        ),
    )'''
new_table = '''    # 旧 checkpoint 参数前缀 -> 当前前缀。按顺序应用，可链式匹配：
    # 最早的 state_strength_* 先归一为 observation_prior_strength_*，
    # 再进一步归一为当前的 temporal_gap_mamba。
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
    )'''
assert old_table in src, "encoder legacy table not found"
src = src.replace(old_table, new_table, 1)

# 3) update the module docstring note about preserved attribute names
src = src.replace(
    """类名是代码实现标识，论文正文使用左侧名称。实例属性名
（``framewise_interaction`` / ``observation_prior_strength_aggregation``）
保留历史命名，以保证既有 checkpoint 的键不变、可直接加载。""",
    """类名是代码实现标识，论文正文使用左侧名称。实例属性名与类名保持语义
一致（``spatial_interaction`` / ``temporal_gap_mamba``）；更早的属性名由
``_LEGACY_STATE_DICT_PREFIXES`` 在加载时自动归一，旧 checkpoint 仍可直接加载。""",
)

open(OSE, "w", encoding="utf-8").write(src)
print("patched", OSE)

# ---------------------------------------------------------------- OAE file
OAE = "src/model/layers/observation_aware_encoder.py"
src = open(OAE, encoding="utf-8").read()

src = src.replace(
    "        self.framewise_interaction = SpatialInteractionAwareModule(",
    "        self.spatial_interaction = SpatialInteractionAwareModule(",
)
src = src.replace(
    "        self.observation_prior_strength_aggregation = (",
    "        self.temporal_gap_mamba = (",
)
src = src.replace(
    "        interaction_states = self.framewise_interaction(",
    "        interaction_states = self.spatial_interaction(",
)
src = src.replace(
    "        actor_tokens, _ = self.observation_prior_strength_aggregation(",
    "        actor_tokens, _ = self.temporal_gap_mamba(",
)

old_table = '''    _LEGACY_STATE_DICT_PREFIXES = (
        ("state_strength_decay_logit", "observation_prior_strength_decay_logit"),
        ("state_strength_aggregation.", "observation_prior_strength_aggregation."),
        (
            "observation_prior_strength_aggregation.history_readout.",
            "observation_prior_strength_aggregation.history_aggregation.",
        ),
    )'''
new_table = '''    _LEGACY_STATE_DICT_PREFIXES = (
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
    )'''
assert old_table in src, "OAE legacy table not found"
src = src.replace(old_table, new_table, 1)

# docstring tree line
src = src.replace(
    "    ├── SpatialInteractionAwareModule 逐帧空间交互（含缺失上下文令牌（GCT）与消息源筛选）",
    "    ├── spatial_interaction  SpatialInteractionAwareModule\n"
    "    │   空间交互（含缺失上下文令牌 GCT 与消息源筛选）",
)
open(OAE, "w", encoding="utf-8").write(src)
print("patched", OAE)

# ---------------------------------------------------------------- forecaster
TF = "src/model/trajectory_forecaster.py"
src = open(TF, encoding="utf-8").read()
src = src.replace(
    """        # 缺失感知锚点解码器（GAAD）。属性名保持 goal_guided_decoder，
        # 以便旧 checkpoint 的键无需重映射即可加载。
        self.goal_guided_decoder = GapAwareAnchorDecoder(""",
    "        # 缺失感知锚点解码器（GAAD）。\n"
    "        self.anchor_decoder = GapAwareAnchorDecoder(",
)
src = src.replace(
    "        goal_out = self.goal_guided_decoder(",
    "        goal_out = self.anchor_decoder(",
)
open(TF, "w", encoding="utf-8").write(src)
print("patched", TF)
