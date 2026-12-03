"""Thread `use_last_valid_anchor` through TrajectoryForecaster."""
PATH = "src/model/trajectory_forecaster.py"
src = open(PATH, encoding="utf-8").read()

# 1) constructor arg
old = '''        use_goal_guidance: bool = True,
    ) -> None:'''
new = '''        use_goal_guidance: bool = True,
        use_last_valid_anchor: bool = True,
    ) -> None:'''
assert old in src, "ctor arg not found"
src = src.replace(old, new)

# 2) store it
old = '''        self.use_goal_guidance = bool(use_goal_guidance)
        hist_input_dim = 4'''
new = '''        self.use_goal_guidance = bool(use_goal_guidance)
        self.use_last_valid_anchor = bool(use_last_valid_anchor)
        hist_input_dim = 4'''
assert old in src, "attribute assignment not found"
src = src.replace(old, new)

# 3) pass to decoder
old = '''            dt=dt,
            use_goal_guidance=use_goal_guidance,
        )'''
new = '''            dt=dt,
            use_goal_guidance=use_goal_guidance,
            use_last_valid_anchor=use_last_valid_anchor,
        )'''
assert old in src, "decoder ctor call not found"
src = src.replace(old, new)

# 4) expose anchor_index in the returned dict
old = '''            "goal_anchor": goal_out["anchor"],'''
new = '''            "goal_anchor": goal_out["anchor"],
            "goal_anchor_index": goal_out["anchor_index"],'''
assert old in src, "return dict anchor not found"
src = src.replace(old, new)

open(PATH, "w", encoding="utf-8").write(src)
print("patched", PATH)
