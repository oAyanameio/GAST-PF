"""Enumerate every module in GAST with parameter counts."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.trajectory_forecaster import TrajectoryForecaster

model = TrajectoryForecaster()
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"TOTAL params: {total:,}  trainable: {trainable:,}")
print()

# top-level children
print("=== TOP-LEVEL CHILDREN ===")
for name, mod in model.named_children():
    n = sum(p.numel() for p in mod.parameters())
    print(f"  {name:32s} {type(mod).__name__:40s} {n:>10,}")
print()

# full tree, depth <= 4, only modules with own params
print("=== MODULE TREE (leaf-ish, params > 0) ===")
rows = []
for name, mod in model.named_modules():
    if name.count(".") > 3:
        continue
    own = sum(p.numel() for p in mod.parameters(recurse=False))
    if own > 0:
        rows.append((name, type(mod).__name__, own))
for name, cls, own in rows:
    print(f"  {name:70s} {cls:26s} {own:>8,}")
print()
print(f"leaf modules with own params: {len(rows)}")
