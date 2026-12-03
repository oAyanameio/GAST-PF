"""Check the OAE drop-in paths and the full TrajectoryForecaster still work."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.layers.observation_aware_encoder import ObservationAwareEncoder
from src.model.trajectory_forecaster import TrajectoryForecaster

device = "cuda" if torch.cuda.is_available() else "cpu"
B, N, T = 2, 5, 8

enc = ObservationAwareEncoder(input_dim=4, embed_dim=64, num_heads=8, depth=2).to(device).eval()
hist_feat = torch.randn(B, N, T, 4, device=device)
valid_mask = (torch.rand(B, N, T, device=device) > 0.3).float()
valid_mask[:, :, 0] = 1.0
key_padding = torch.zeros(B, N, dtype=torch.bool, device=device)
positions = torch.randn(B, N, T, 2, device=device)

with torch.no_grad():
    full = enc(hist_feat, valid_mask, key_padding, positions=positions)
    legacy = enc(hist_feat, valid_mask, key_padding, positions=positions,
                 return_prior_state=False)

print("OAEOutput type:", type(full).__name__)
print("legacy returns tensor:", isinstance(legacy, torch.Tensor))
print("legacy == actor_tokens:", torch.equal(legacy, full.actor_tokens))

# anchor state consistency with the decoder's own computation
from src.model.layers.goal_guided_decoder import GoalGuidedDecoder
dec = GoalGuidedDecoder(future_steps=12, dim=64, num_modes=20).to(device).eval()
data = {
    "x_positions": positions,
    "x_valid_mask": valid_mask,
    "x_key_valid_mask": ~key_padding,
}
with torch.no_grad():
    anchor_dec, state_dec, gap_dec = dec._anchor_state(data)
ps = full.prior_state
print()
print("decoder anchor matches prior_state.anchor:", torch.equal(anchor_dec, ps.anchor))
print("decoder gap matches prior_state.gap_steps:", torch.equal(gap_dec, ps.gap_steps))

# full model forward
model = TrajectoryForecaster(embed_dim=64, num_heads=8, future_steps=12,
                             num_modes=20, obs_len=8, encoder_depth=2).to(device).eval()
data_full = {
    "x_positions": positions,
    "x_positions_diff": torch.randn(B, N, T, 2, device=device),
    "x_velocity_diff": torch.randn(B, N, T, device=device),
    "x_valid_mask": valid_mask,
    "x_key_valid_mask": ~key_padding,
    "target": torch.randn(B, N, 12, 2, device=device),
    "target_mask": torch.ones(B, N, 12, dtype=torch.bool, device=device),
}
with torch.no_grad():
    out = model(data_full)
print()
print("TrajectoryForecaster OK. y_hat:", tuple(out["y_hat"].shape))
print("pi:", tuple(out["pi"].shape), "scal:", tuple(out["scal"].shape))
print("goal_endpoints:", tuple(out["goal_endpoints"].shape))
