"""Verify the attribute rename is transparent to existing checkpoints.

Two checks:
1. A checkpoint saved with the OLD key names (goal_guided_decoder.*,
   observation_encoder.framewise_interaction.*,
   observation_encoder.observation_prior_strength_aggregation.*) still loads
   strictly into the renamed model.
2. A freshly saved checkpoint round-trips.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.trajectory_forecaster import TrajectoryForecaster

device = "cuda" if torch.cuda.is_available() else "cpu"
ok = True

CKPT = ("outputs/trajgap_bench_gast_bestof20_seed2026/"
        "GAST_ETH-M_trajgap-bench_seed2026_uni/train/checkpoints/epoch=33.ckpt")

print("=== 1. real checkpoint (old key names on disk) ===")
if not os.path.exists(CKPT):
    print("  checkpoint missing, skip")
    sys.exit(2)

raw = torch.load(CKPT, map_location="cpu")
disk_keys = {k[len("net."):] for k, v in raw["state_dict"].items()
             if k.startswith("net.")}
print(f"  keys on disk: {len(disk_keys)}")
print("  has goal_guided_decoder.*:",
      any(k.startswith("goal_guided_decoder.") for k in disk_keys))
print("  has framewise_interaction.*:",
      any("framewise_interaction" in k for k in disk_keys))
print("  has observation_prior_strength_aggregation.*:",
      any("observation_prior_strength_aggregation" in k for k in disk_keys))

model = TrajectoryForecaster()
try:
    model.load_from_checkpoint(CKPT)
    print("  load_from_checkpoint: OK")
except Exception as e:
    print("  load_from_checkpoint FAILED:", e)
    ok = False

# direct state_dict path (bypasses load_from_checkpoint's own strict check)
net = {k[len("net."):]: v for k, v in raw["state_dict"].items()
       if k.startswith("net.")}
m2 = TrajectoryForecaster()
res = m2.load_state_dict(net, strict=True)
print("  load_state_dict(strict=True): OK")
print("    missing:", res.missing_keys)
print("    unexpected:", res.unexpected_keys)

# confirm the new attribute names are what is actually populated
print("  decoder attr present:", hasattr(m2, "anchor_decoder"))
print("  encoder.spatial_interaction:", hasattr(m2.observation_encoder, "spatial_interaction"))
print("  encoder.temporal_gap_mamba:", hasattr(m2.observation_encoder, "temporal_gap_mamba"))

print()
print("=== 2. round-trip with new key names ===")
new_sd = m2.state_dict()
print("  new keys:",
      "anchor_decoder." in " ".join(list(new_sd)[:5]) or
      any(k.startswith("anchor_decoder.") for k in new_sd))
print("  spatial_interaction keys:",
      any("spatial_interaction" in k for k in new_sd))
print("  temporal_gap_mamba keys:",
      any("temporal_gap_mamba" in k for k in new_sd))

m3 = TrajectoryForecaster()
m3.load_state_dict(new_sd, strict=True)
print("  reload into fresh model: OK")

# numeric equality after round trip
for p1, p2 in zip(m2.parameters(), m3.parameters()):
    if not torch.equal(p1, p2):
        print("  PARAM MISMATCH after round-trip")
        ok = False
        break
else:
    print("  all parameters identical after round-trip")

print()
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
