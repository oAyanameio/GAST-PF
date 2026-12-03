"""Register GAST-no-anchoring in both the training and evaluation variant tables."""
import re

# ---------- training entry ----------
TPATH = "scripts/训练与评估/run_trajimpute_experiments.py"
t = open(TPATH, encoding="utf-8").read()

old = '''    "use_goal_guidance": True,
}'''
new = '''    "use_goal_guidance": True,
    "use_last_valid_anchor": True,
}'''
assert old in t, "training base dict not found"
t = t.replace(old, new, 1)

old = '''    "GAST-no-goal-guidance": {**_GAST_BASE, "use_goal_guidance": False},
}'''
new = '''    "GAST-no-goal-guidance": {**_GAST_BASE, "use_goal_guidance": False},
    "GAST-no-anchoring": {**_GAST_BASE, "use_last_valid_anchor": False},
}'''
assert old in t, "training variants dict not found"
t = t.replace(old, new, 1)
open(TPATH, "w", encoding="utf-8").write(t)
print("patched", TPATH)

# ---------- evaluation entry ----------
EPATH = "scripts/结果分析/evaluate_trajimpute_direct.py"
e = open(EPATH, encoding="utf-8").read()

# add the switch to the full GAST entry and to each existing variant entry
e = e.replace('        "use_goal_guidance": True,\n    },',
              '        "use_goal_guidance": True,\n        "use_last_valid_anchor": True,\n    },')
e = e.replace('        "use_goal_guidance": True,\n    },',
              '        "use_goal_guidance": True,\n        "use_last_valid_anchor": True,\n    },')
e = e.replace('"use_goal_guidance": True,\n    },',
              '"use_goal_guidance": True,\n        "use_last_valid_anchor": True,\n    },')

# insert the new variant right after GAST-no-goal-guidance
m = re.search(r'(    "GAST-no-goal-guidance": \{.*?\n    \},\n)', e, re.S)
assert m, "eval GAST-no-goal-guidance entry not found"
block = m.group(1)
new_block = block + '''    "GAST-no-anchoring": {
        "encoder_depth": 4, "interaction_operator": "max",
        "others_loss_weight": 0.1,
        "use_interaction_bias": True, "use_source_filter": True,
        "use_observation_prior_strength_modulation": True, "use_observation_prior_strength_history_aggregation": True,
        "use_goal_guidance": True, "use_last_valid_anchor": False,
    },
'''
e = e.replace(block, new_block, 1)
open(EPATH, "w", encoding="utf-8").write(e)
print("patched", EPATH)
