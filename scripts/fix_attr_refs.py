"""Update every remaining reference to the three renamed attributes."""
import re

EDITS = {
    "src/utils/grad_monitor.py": [
        ('("observation_encoder.framewise_interaction", "enc.interaction")',
         '("observation_encoder.spatial_interaction", "enc.interaction")'),
        ('"observation_encoder.observation_prior_strength_aggregation.history_aggregation"',
         '"observation_encoder.temporal_gap_mamba.history_aggregation"'),
        ('("observation_encoder.observation_prior_strength_aggregation.mamba", "enc.mamba")',
         '("observation_encoder.temporal_gap_mamba.mamba", "enc.mamba")'),
        ('("goal_guided_decoder", "decoder")',
         '("anchor_decoder", "decoder")'),
    ],
    "tests/test_gast_encoder.py": [
        ('assert isinstance(gast.framewise_interaction, SpatialInteractionAwareModule)',
         'assert isinstance(gast.spatial_interaction, SpatialInteractionAwareModule)'),
        ('assert hasattr(gast.framewise_interaction, "interaction_bias")',
         'assert hasattr(gast.spatial_interaction, "interaction_bias")'),
        ('gast.observation_prior_strength_aggregation.history_aggregation',
         'gast.temporal_gap_mamba.history_aggregation'),
        ('blocks = gast.observation_prior_strength_aggregation.mamba.mamba_blocks',
         'blocks = gast.temporal_gap_mamba.mamba.mamba_blocks'),
        ('assert gast.framewise_interaction.use_source_filter is False',
         'assert gast.spatial_interaction.use_source_filter is False'),
        ('assert gast.framewise_interaction.interaction_bias is None',
         'assert gast.spatial_interaction.interaction_bias is None'),
        ('gast.observation_prior_strength_aggregation.mamba',
         'gast.temporal_gap_mamba.mamba'),
        ('assert hasattr(model, "goal_guided_decoder")',
         'assert hasattr(model, "anchor_decoder")'),
        # legacy-rename test expects the on-disk old names to map through
        ('"observation_encoder.observation_prior_strength_aggregation.history_aggregation."',
         '"observation_encoder.observation_prior_strength_aggregation.history_aggregation."'),
    ],
    "tests/test_grad_monitor.py": [
        ("self.observation_encoder.framewise_interaction = torch.nn.Linear(4, 4)",
         "self.observation_encoder.spatial_interaction = torch.nn.Linear(4, 4)"),
        ("self.observation_encoder.observation_prior_strength_aggregation = torch.nn.Module()",
         "self.observation_encoder.temporal_gap_mamba = torch.nn.Module()"),
        ("self.observation_encoder.observation_prior_strength_aggregation.mamba = torch.nn.Linear(4, 4)",
         "self.observation_encoder.temporal_gap_mamba.mamba = torch.nn.Linear(4, 4)"),
        ("self.observation_encoder.observation_prior_strength_aggregation.history_aggregation = torch.nn.Linear(4, 4)",
         "self.observation_encoder.temporal_gap_mamba.history_aggregation = torch.nn.Linear(4, 4)"),
        ("self.goal_guided_decoder = torch.nn.Linear(4, 4)",
         "self.anchor_decoder = torch.nn.Linear(4, 4)"),
        ('"observation_encoder.observation_prior_strength_aggregation.mamba.mamba_blocks.0.mixer.A_log"',
         '"observation_encoder.temporal_gap_mamba.mamba.mamba_blocks.0.mixer.A_log"'),
        ('"observation_encoder.observation_prior_strength_aggregation.history_aggregation.score.weight"',
         '"observation_encoder.temporal_gap_mamba.history_aggregation.score.weight"'),
        ('assert group_of("goal_guided_decoder.x.weight") == "decoder"',
         'assert group_of("anchor_decoder.x.weight") == "decoder"'),
    ],
    "scripts/verify_gaad.py": [
        ('type(model.goal_guided_decoder).__name__',
         'type(model.anchor_decoder).__name__'),
    ],
    "scripts/list_modules_full.py": [
        ('["observation_encoder.framewise_interaction"]',
         '["observation_encoder.spatial_interaction"]'),
        ('["observation_encoder.observation_prior_strength_aggregation"]',
         '["observation_encoder.temporal_gap_mamba"]'),
        ('"goal_guided_decoder.mode_embedding"', '"anchor_decoder.mode_embedding"'),
        ('"goal_guided_decoder.anchor_state_encoder"', '"anchor_decoder.anchor_state_encoder"'),
        ('"goal_guided_decoder.mode_context_layers"', '"anchor_decoder.mode_context_layers"'),
        ('"goal_guided_decoder.time_embedding"', '"anchor_decoder.time_embedding"'),
        ('"goal_guided_decoder.endpoint_head"', '"anchor_decoder.endpoint_head"'),
        ('"goal_guided_decoder.endpoint_embedding"', '"anchor_decoder.endpoint_embedding"'),
        ('"goal_guided_decoder.trajectory_head"', '"anchor_decoder.trajectory_head"'),
        ('"goal_guided_decoder.trajectory_scale_head"', '"anchor_decoder.trajectory_scale_head"'),
        ('"goal_guided_decoder.mode_score_head"', '"anchor_decoder.mode_score_head"'),
    ],
}

for path, pairs in EDITS.items():
    src = open(path, encoding="utf-8").read()
    before = src
    for old, new in pairs:
        src = src.replace(old, new)
    if src != before:
        open(path, "w", encoding="utf-8").write(src)
        print(f"patched {path}")
    else:
        print(f"unchanged {path}")

# report leftovers (excluding historical patch scripts)
print()
import subprocess
out = subprocess.run(
    ["grep", "-rn", "framewise_interaction|goal_guided_decoder",
     "--include=*.py", "src/", "tests/", "scripts/"],
    capture_output=True, text=True,
).stdout
for line in out.splitlines():
    if "rename_" in line or "patch_" in line or "rename_attrs" in line:
        continue
    print("LEFT:", line[:130])
