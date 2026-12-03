"""Strict bit-level comparison of trajectories: patched vs original encoder."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.model.trajectory_forecaster import TrajectoryForecaster
from src.model.layers.observation_aware_encoder import ObservationAwareEncoder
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

# --- A: current model (OAE) ---
with torch.no_grad():
    out_a = model(data)

# --- B: same model, encoder swapped back to legacy ---
enc_sd = {k[len("observation_encoder."):]: v
          for k, v in net_keys.items() if k.startswith("observation_encoder.")}
legacy = ObservationPriorEncoder(input_dim=4, embed_dim=128, num_heads=8, depth=4)
legacy.load_state_dict(enc_sd, strict=True)
model.observation_encoder = legacy.to(device).eval()

with torch.no_grad():
    out_b = model(data)

print("A y_hat sum:", out_a["y_hat"].sum().item())
print("B y_hat sum:", out_b["y_hat"].sum().item())
print("y_hat bitwise identical:", torch.equal(out_a["y_hat"], out_b["y_hat"]))
print("max abs diff:", (out_a["y_hat"] - out_b["y_hat"]).abs().max().item())
print("pi identical:", torch.equal(out_a["pi"], out_b["pi"]))
print("scal identical:", torch.equal(out_a["scal"], out_b["scal"]))
print("goal_endpoints identical:", torch.equal(out_a["goal_endpoints"], out_b["goal_endpoints"]))

ok = (torch.equal(out_a["y_hat"], out_b["y_hat"])
      and torch.equal(out_a["pi"], out_b["pi"])
      and torch.equal(out_a["scal"], out_b["scal"])
      and torch.equal(out_a["goal_endpoints"], out_b["goal_endpoints"]))
print()
print("RESULT:", "PASS — refactor is numerically transparent" if ok else "FAIL")
sys.exit(0 if ok else 1)
