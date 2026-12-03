"""Harden the forward path so it accepts both OAEOutput and a bare tensor.

Rationale: ablation variants and older checkpoints may still swap in the
legacy encoder class, which returns a plain tensor. Accepting both keeps the
call site total without branching on class identity.
"""
import re

PATH = "src/model/trajectory_forecaster.py"
src = open(PATH, encoding="utf-8").read()

old = '''        encoder_out = self.observation_encoder(
            hist_feat,
            hist_valid_mask,
            ~hist_key_valid_mask,
            positions=data["x_positions"],
        )
        # 观测感知编码器（OAE）以 prior_state 显式承载观测先验，
        # actor_tokens 与原编码器输出逐位一致。
        x_encoder = encoder_out.actor_tokens
        prior_state = encoder_out.prior_state'''

new = '''        encoder_out = self.observation_encoder(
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
            prior_state = None'''

assert old in src, "forward block not found"
src = src.replace(old, new)
open(PATH, "w", encoding="utf-8").write(src)
print("patched", PATH)
