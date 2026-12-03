"""Verify GAST-no-anchoring behaves as intended.

Checks:
1. Full GAST anchors at the last VALID observation; gap grows with terminal gaps.
2. no-anchoring anchors at the nominal final frame; gap is fixed at 1.
3. Both still produce finite, correctly-shaped trajectories.
4. With no terminal missingness the two agree (same anchor, same gap).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.layers.goal_guided_decoder import GoalGuidedDecoder

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

B, N, T = 2, 3, 8
H = 12

positions = torch.randn(B, N, T, 2, device=device)
valid = torch.ones(B, N, T, device=device)

# sample 0: fully observed
# sample 1: last 3 frames missing (terminal gap = 3)
valid[1, :, -3:] = 0.0

data = {
    "x_positions": positions,
    "x_valid_mask": valid,
    "x_key_valid_mask": torch.ones(B, N, dtype=torch.bool, device=device),
}
encoding = torch.randn(B, N, 64, device=device)

def run(use_anchor):
    dec = GoalGuidedDecoder(
        future_steps=H, dim=64, num_modes=4,
        use_goal_guidance=True, use_last_valid_anchor=use_anchor,
    ).to(device).eval()
    with torch.no_grad():
        out = dec(encoding, data)
    return dec, out

print("=== full GAST (use_last_valid_anchor=True) ===")
_, out_full = run(True)
anchor_full, state_full, gap_full, idx_full = None, None, None, None
dec_full = GoalGuidedDecoder(future_steps=H, dim=64, num_modes=4, use_last_valid_anchor=True).to(device).eval()
with torch.no_grad():
    a, s, g, i = dec_full._anchor_state(data)
print("  anchor_index:", i.tolist())
print("  gap_steps   :", g.tolist())
print("  anchor[0]   :", a[0].tolist())
print("  anchor[1]   :", a[1].tolist())

print()
print("=== GAST-no-anchoring (use_last_valid_anchor=False) ===")
dec_no = GoalGuidedDecoder(future_steps=H, dim=64, num_modes=4, use_last_valid_anchor=False).to(device).eval()
with torch.no_grad():
    a2, s2, g2, i2 = dec_no._anchor_state(data)
print("  anchor_index:", i2.tolist())
print("  gap_steps   :", g2.tolist())
print("  anchor[0]   :", a2[0].tolist())
print("  anchor[1]   :", a2[1].tolist())

print()
print("=== checks ===")
ok = True

# 1. full model: index 7 for sample0, 4 for sample1
if i.tolist() != [7, 4]:
    print("  FAIL anchor_index (expected [7,4])"); ok = False
else:
    print("  OK  full anchors at last valid observation")

# 2. gap = T - idx => [1, 4]
if g.tolist() != [1.0, 4.0]:
    print(f"  FAIL gap_steps {g.tolist()} (expected [1,4])"); ok = False
else:
    print("  OK  gap grows with terminal missingness")

# 3. no-anchoring: index 7 for both, gap 1 for both
if i2.tolist() != [7, 7]:
    print(f"  FAIL no-anchoring index {i2.tolist()}"); ok = False
else:
    print("  OK  no-anchoring uses nominal final frame")
if g2.tolist() != [1.0, 1.0]:
    print(f"  FAIL no-anchoring gap {g2.tolist()}"); ok = False
else:
    print("  OK  no-anchoring keeps fixed span")

# 4. sample 0 (no terminal gap) must agree between the two
if not torch.allclose(a[0], a2[0]):
    print("  FAIL anchors differ on fully observed sample"); ok = False
else:
    print("  OK  identical anchor when nothing is missing")

# 5. sample 1 anchors differ (this is the whole point)
if torch.allclose(a[1], a2[1]):
    print("  FAIL anchors identical on gapped sample - switch has no effect"); ok = False
else:
    print("  OK  anchors diverge on gapped sample (switch works)")

# 6. trajectories finite and shaped right
print()
print("=== forward shapes ===")
for name, use in (("full", True), ("no-anchoring", False)):
    _, o = run(use)
    tr = o["trajectories"]
    finite = bool(torch.isfinite(tr).all())
    print(f"  {name}: {tuple(tr.shape)} finite={finite}")
    if not finite or tuple(tr.shape) != (B, 4, H, 2):
        ok = False

print()
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
