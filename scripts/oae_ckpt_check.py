"""Verify a real trained checkpoint loads into a model built with OAE.

Proves the refactor does not invalidate existing weights.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.trajectory_forecaster import TrajectoryForecaster
from src.model.layers.observation_aware_encoder import ObservationAwareEncoder

CKPT = "outputs/trajgap_bench_gast_bestof20_seed2026/GAST_ETH-M_trajgap-bench_seed2026_uni/train/checkpoints/epoch=33.ckpt"

raw = torch.load(CKPT, map_location="cpu")
state = raw["state_dict"]
net_keys = {k[len("net."):]: v for k, v in state.items() if k.startswith("net.")}
print("net.* params:", len(net_keys))
enc_keys = [k for k in net_keys if "observation_encoder" in k]
print("observation_encoder params:", len(enc_keys))
print("sample:", enc_keys[:3])

# Build a standalone OAE and map the checkpoint's encoder weights onto it.
enc_sd = {}
prefix = "observation_encoder."
for k, v in net_keys.items():
    if k.startswith(prefix):
        enc_sd[k[len(prefix):]] = v

oae = ObservationAwareEncoder(input_dim=4, embed_dim=128, num_heads=8, depth=4)
res = oae.load_state_dict(enc_sd, strict=True)
print()
print("OAE strict load from real checkpoint: OK")
print("  missing:", res.missing_keys)
print("  unexpected:", res.unexpected_keys)

# And the full model.
model = TrajectoryForecaster()
full = model.load_state_dict(net_keys, strict=True)
print("TrajectoryForecaster strict load from real checkpoint: OK")
