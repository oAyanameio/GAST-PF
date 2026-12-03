"""Minimal, reviewable patch: make TrajectoryForecaster use ObservationAwareEncoder.

Kept as a script so the edit is explicit and reproducible.
"""
import re
import sys

PATH = "src/model/trajectory_forecaster.py"
src = open(PATH, encoding="utf-8").read()

# 1) import
old_import = "from .layers.observation_state_encoder import ObservationPriorEncoder"
new_import = "from .layers.observation_aware_encoder import ObservationAwareEncoder"
assert old_import in src, "import line not found"
src = src.replace(old_import, new_import)

# 2) constructor call
old_ctor = "        self.observation_encoder = ObservationPriorEncoder("
new_ctor = "        self.observation_encoder = ObservationAwareEncoder("
assert old_ctor in src, "constructor call not found"
src = src.replace(old_ctor, new_ctor)

# 3) forward: consume OAEOutput, keep behaviour identical
old_call = """        x_encoder = self.observation_encoder(
            hist_feat,
            hist_valid_mask,
            ~hist_key_valid_mask,
            positions=data["x_positions"],
        )"""
new_call = """        encoder_out = self.observation_encoder(
            hist_feat,
            hist_valid_mask,
            ~hist_key_valid_mask,
            positions=data["x_positions"],
        )
        # 观测感知编码器（OAE）以 prior_state 显式承载观测先验，
        # actor_tokens 与原编码器输出逐位一致。
        x_encoder = encoder_out.actor_tokens
        prior_state = encoder_out.prior_state"""
assert old_call in src, "forward call not found"
src = src.replace(old_call, new_call)

# 4) expose prior_state in the returned dict
old_ret = '            "goal_future_time_seconds": goal_out["future_time_seconds"],\n        }'
new_ret = ('            "goal_future_time_seconds": goal_out["future_time_seconds"],\n'
           '            "prior_state": prior_state,\n        }')
assert old_ret in src, "return dict tail not found"
src = src.replace(old_ret, new_ret)

open(PATH, "w", encoding="utf-8").write(src)
print("patched", PATH)
