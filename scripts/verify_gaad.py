"""Verify GAAD is numerically identical to the old GoalGuidedDecoder,
and that existing checkpoints still load without key remapping.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.layers.gap_aware_anchor_decoder import (
    GapAwareAnchorDecoder,
    GoalGuidedDecoder as AliasClass,
)
from src.model.layers.goal_guided_decoder import (
    GoalGuidedDecoder as LegacyClass,
)
from src.model.trajectory_forecaster import TrajectoryForecaster

device = "cuda" if torch.cuda.is_available() else "cpu"
ok = True

# 1) alias points at the new class
print("=== alias check ===")
print("  GAAD alias is new class:", AliasClass is GapAwareAnchorDecoder)
print("  legacy class still importable:", LegacyClass.__name__)

# 2) numeric equivalence between GAAD and the legacy class
print()
print("=== numeric equivalence ===")
torch.manual_seed(11)
B, N, T, H, K, D = 2, 3, 8, 12, 4, 64
encoding = torch.randn(B, N, D, device=device)
positions = torch.randn(B, N, T, 2, device=device)
valid = torch.ones(B, N, T, device=device)
valid[1, :, -2:] = 0.0
data = {
    "x_positions": positions,
    "x_valid_mask": valid,
    "x_key_valid_mask": torch.ones(B, N, dtype=torch.bool, device=device),
}

new = GapAwareAnchorDecoder(future_steps=H, dim=D, num_modes=K).to(device).eval()
old = LegacyClass(future_steps=H, dim=D, num_modes=K).to(device).eval()

# legacy class must accept the new class's weights
sd = new.state_dict()
res = old.load_state_dict(sd, strict=True)
print("  legacy accepts GAAD state_dict:", not res.missing_keys and not res.unexpected_keys)

with torch.no_grad():
    out_new = new(encoding, data)
    out_old = old(encoding, data)

for key in ("trajectories", "scores", "scales", "anchor", "anchor_index"):
    same = torch.equal(out_new[key], out_old[key])
    print(f"  {key}: identical={same}")
    if not same:
        ok = False

# 3) real checkpoint still loads through the forecaster
print()
print("=== checkpoint compatibility ===")
CKPT = ("outputs/trajgap_bench_gast_bestof20_seed2026/"
        "GAST_ETH-M_trajgap-bench_seed2026_uni/train/checkpoints/epoch=33.ckpt")
if os.path.exists(CKPT):
    raw = torch.load(CKPT, map_location="cpu")
    net_keys = {k[len("net."):]: v for k, v in raw["state_dict"].items()
                if k.startswith("net.")}
    model = TrajectoryForecaster()
    r = model.load_state_dict(net_keys, strict=True)
    print("  TrajectoryForecaster strict load: OK")
    print("  missing:", r.missing_keys)
    print("  unexpected:", r.unexpected_keys)
    print("  decoder class:", type(model.goal_guided_decoder).__name__)
else:
    print("  checkpoint not found, skipped")

# 4) forward still runs
print()
print("=== forward smoke test ===")
model = TrajectoryForecaster(embed_dim=64, num_heads=8, future_steps=12,
                             num_modes=4, obs_len=8, encoder_depth=2).to(device).eval()
batch = {
    "x_positions": torch.randn(2, 4, 8, 2, device=device),
    "x_positions_diff": torch.randn(2, 4, 8, 2, device=device),
    "x_velocity_diff": torch.randn(2, 4, 8, device=device),
    "x_valid_mask": torch.ones(2, 4, 8, device=device),
    "x_key_valid_mask": torch.ones(2, 4, dtype=torch.bool, device=device),
}
with torch.no_grad():
    out = model(batch)
print("  y_hat:", tuple(out["y_hat"].shape))
print("  anchor_index:", out["goal_anchor_index"].tolist())

print()
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
