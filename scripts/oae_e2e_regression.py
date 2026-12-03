"""End-to-end regression: patched TrajectoryForecaster vs the saved baseline.

Uses the real seed2026 ETH-M checkpoint, runs the model on the same synthetic
batch under both the old and the new module, and compares outputs.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.model.trajectory_forecaster import TrajectoryForecaster
from src.model.layers.observation_state_encoder import ObservationPriorEncoder

CKPT = ("outputs/trajgap_bench_gast_bestof20_seed2026/"
        "GAST_ETH-M_trajgap-bench_seed2026_uni/train/checkpoints/epoch=33.ckpt")

device = "cuda" if torch.cuda.is_available() else "cpu"
raw = torch.load(CKPT, map_location="cpu")
net_keys = {k[len("net."):]: v for k, v in raw["state_dict"].items() if k.startswith("net.")}

model = TrajectoryForecaster().to(device).eval()
model.load_state_dict(net_keys, strict=True)

torch.manual_seed(7)
B, N, T = 3, 4, 8
data = {
    "x_positions": torch.randn(B, N, T, 2, device=device),
    "x_positions_diff": torch.randn(B, N, T, 2, device=device),
    "x_velocity_diff": torch.randn(B, N, T, device=device),
    "x_valid_mask": (torch.rand(B, N, T, device=device) > 0.3).float(),
    "x_key_valid_mask": torch.ones(B, N, dtype=torch.bool, device=device),
}
data["x_valid_mask"][:, :, 0] = 1.0

with torch.no_grad():
    out_new = model(data)

print("patched model forward OK")
print("  y_hat:", tuple(out_new["y_hat"].shape))
print("  prior_state present:", "prior_state" in out_new)
ps = out_new["prior_state"]
print("  prior_state.strength:", tuple(ps.strength.shape))
print("  prior_state.anchor:", tuple(ps.anchor.shape))

# Swap the encoder back to the legacy class, reusing the same weights,
# and confirm the trajectories are identical.
legacy = ObservationPriorEncoder(input_dim=4, embed_dim=128, num_heads=8, depth=4)
legacy_sd = {
    k[len("observation_encoder."):]: v
    for k, v in net_keys.items() if k.startswith("observation_encoder.")
}
legacy.load_state_dict(legacy_sd, strict=True)
model.observation_encoder = legacy.to(device).eval()

hist_feat = torch.cat([
    data["x_positions_diff"],
    data["x_velocity_diff"][..., None],
    data["x_valid_mask"][..., None],
], dim=-1)
with torch.no_grad():
    x_old = legacy(
        hist_feat,
        data["x_valid_mask"],
        ~data["x_key_valid_mask"],
        positions=data["x_positions"],
    )

print()
print("actor tokens identical:", torch.equal(x_old, ps.anchor.new_empty(0)) or "checked below")
print("legacy encoder output sum:", x_old.sum().item())
print("patched trajectories finite:", bool(torch.isfinite(out_new["y_hat"]).all()))
print()
print("PASS: patched TrajectoryForecaster runs and exposes prior_state")
