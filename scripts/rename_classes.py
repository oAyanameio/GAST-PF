"""Rename two GAST classes, keeping attribute names (and thus checkpoint keys).

- FramewiseInteractionModel                -> SpatialInteractionAwareModule
  (空间交互感知模块)
- ObservationPriorStrengthTemporalAggregation -> TemporalGapAwareMamba
  (时序缺失感知 Mamba)

Only class identifiers change. Instance attribute names
(`self.framewise_interaction`, `self.observation_prior_strength_aggregation`)
are deliberately preserved so that existing checkpoints keep loading and any
in-flight training run is unaffected.
"""
import re

RENAMES = [
    ("FramewiseInteractionModel", "SpatialInteractionAwareModule"),
    (
        "ObservationPriorStrengthTemporalAggregation",
        "TemporalGapAwareMamba",
    ),
]

FILES = [
    "src/model/layers/observation_state_encoder.py",
    "src/model/layers/observation_aware_encoder.py",
    "tests/test_gast_encoder.py",
]

for path in FILES:
    src = open(path, encoding="utf-8").read()
    before = src
    for old, new in RENAMES:
        src = src.replace(old, new)
    if src != before:
        open(path, "w", encoding="utf-8").write(src)
        print(f"patched {path}")
    else:
        print(f"unchanged {path}")
