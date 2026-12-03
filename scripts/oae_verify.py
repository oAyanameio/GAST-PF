"""Verify ObservationAwareEncoder reproduces ObservationPriorEncoder bit-for-bit.

Loads the baseline tensors + state_dict saved by scripts/oae_baseline.py,
re-instantiates the new module with the same weights, and compares outputs.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.layers.observation_state_encoder import ObservationPriorEncoder
from src.model.layers.observation_aware_encoder import ObservationAwareEncoder

device = "cuda" if torch.cuda.is_available() else "cpu"
blob = torch.load("/tmp/oae_baseline.pt", map_location=device)

hist_feat = blob["hist_feat"].to(device)
valid_mask = blob["valid_mask"].to(device)
key_padding = blob["key_padding"].to(device)
positions = blob["positions"].to(device)
expected = blob["out"].to(device)

# --- reference: old class ---
old = ObservationPriorEncoder(input_dim=4, embed_dim=64, num_heads=8, depth=2)
old = old.to(device).eval()
missing, unexpected = old.load_state_dict(blob["state_dict"], strict=False)
print(f"[old] load_state_dict: missing={list(missing)} unexpected={list(unexpected)}")

with torch.no_grad():
    ref = old(hist_feat, valid_mask, key_padding, positions=positions)

# --- candidate: new class ---
new = ObservationAwareEncoder(input_dim=4, embed_dim=64, num_heads=8, depth=2)
new = new.to(device).eval()

old_keys = set(blob["state_dict"].keys())
new_keys = set(new.state_dict().keys())
only_old = sorted(old_keys - new_keys)
only_new = sorted(new_keys - old_keys)
print(f"keys only in old: {only_old}")
print(f"keys only in new: {only_new}")

if only_old or only_new:
    print("=> state_dict key sets differ; cannot claim drop-in replacement")
    sys.exit(2)

res = new.load_state_dict(blob["state_dict"], strict=True)
print("[new] strict load OK")

with torch.no_grad():
    out = new(hist_feat, valid_mask, key_padding, positions=positions)

got = out.actor_tokens
print()
print("expected sum/mean/std:", expected.sum().item(), expected.mean().item(), expected.std().item())
print("got      sum/mean/std:", got.sum().item(), got.mean().item(), got.std().item())
print("shape match:", tuple(got.shape) == tuple(expected.shape))

identical = torch.equal(got, expected)
max_diff = (got - expected).abs().max().item()
print()
print("bitwise identical:", identical)
print("max abs diff:", max_diff)

# prior_state sanity
ps = out.prior_state
print()
print("prior_state shapes:")
for name in ("eligibility", "interval", "strength"):
    t = getattr(ps, name)
    print(f"  {name}: {tuple(t.shape)} min={t.min().item():.4f} max={t.max().item():.4f}")
for name in ("anchor", "gap_steps", "valid_ratio", "terminal_missing"):
    t = getattr(ps, name)
    print(f"  {name}: {tuple(t.shape)}")

if identical:
    print()
    print("PASS: OAE output is bit-identical to ObservationPriorEncoder")
    sys.exit(0)
else:
    print()
    print("FAIL: outputs differ")
    sys.exit(1)
