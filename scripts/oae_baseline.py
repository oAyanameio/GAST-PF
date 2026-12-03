"""Baseline snapshot of the current ObservationPriorEncoder forward pass.

Run BEFORE refactoring; writes tensors to /tmp/oae_baseline.pt so the
post-refactor implementation can be compared bit-for-bit.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.layers.observation_state_encoder import ObservationPriorEncoder

torch.manual_seed(2024)
device = "cuda" if torch.cuda.is_available() else "cpu"

B, N, T = 2, 6, 8
C_IN = 4

enc = ObservationPriorEncoder(input_dim=C_IN, embed_dim=64, num_heads=8, depth=2)
enc = enc.to(device).eval()

hist_feat = torch.randn(B, N, T, C_IN, device=device)
valid_mask = (torch.rand(B, N, T, device=device) > 0.35).float()
# guarantee at least one valid step at the head so interval logic is exercised
valid_mask[:, :, 0] = 1.0
key_padding = torch.zeros(B, N, dtype=torch.bool, device=device)
key_padding[0, -1] = True
positions = torch.randn(B, N, T, 2, device=device)

with torch.no_grad():
    out = enc(hist_feat, valid_mask, key_padding, positions=positions)

print("output shape:", tuple(out.shape))
print("sum:", out.sum().item())
print("mean:", out.mean().item())
print("std:", out.std().item())

torch.save(
    {
        "hist_feat": hist_feat.cpu(),
        "valid_mask": valid_mask.cpu(),
        "key_padding": key_padding.cpu(),
        "positions": positions.cpu(),
        "out": out.cpu(),
        "state_dict": {k: v.cpu() for k, v in enc.state_dict().items()},
    },
    "/tmp/oae_baseline.pt",
)
print("saved /tmp/oae_baseline.pt")
