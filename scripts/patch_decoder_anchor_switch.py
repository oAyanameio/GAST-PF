"""Add the `use_last_valid_anchor` switch to GoalGuidedDecoder.

When True (default) the decoder anchors at the last *valid* observation and
lets the prediction span grow with terminal missingness. When False it falls
back to the conventional assumption: the nominal final history frame is the
start, and the span is fixed. This isolates the anchoring contribution.
"""
PATH = "src/model/layers/goal_guided_decoder.py"
src = open(PATH, encoding="utf-8").read()

# 1) constructor signature
old = '''        dt: float = 0.4,
        use_goal_guidance: bool = True,
    ) -> None:
        super().__init__()
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.dt = dt
        self.use_goal_guidance = bool(use_goal_guidance)'''
new = '''        dt: float = 0.4,
        use_goal_guidance: bool = True,
        use_last_valid_anchor: bool = True,
    ) -> None:
        super().__init__()
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.dt = dt
        self.use_goal_guidance = bool(use_goal_guidance)
        # When False, fall back to the nominal final history frame as the
        # prediction start with a fixed span (the conventional assumption).
        self.use_last_valid_anchor = bool(use_last_valid_anchor)'''
assert old in src, "constructor block not found"
src = src.replace(old, new)

# 2) _anchor_state: respect the switch
old = '''        last_index = torch.where(valid, indices, -1).amax(dim=-1).clamp(min=0)
        previous_index = torch.where(
            valid & (indices < last_index[:, None]), indices, -1
        ).amax(dim=-1)'''
new = '''        if self.use_last_valid_anchor:
            # Anchor at the last observed position; the span grows with the gap.
            last_index = torch.where(valid, indices, -1).amax(dim=-1).clamp(min=0)
        else:
            # Nominal anchor: assume the final frame is usable regardless of
            # the mask, which is what methods without anchoring do implicitly.
            last_index = torch.full_like(
                valid[:, 0].long(), history_steps - 1
            )
        previous_index = torch.where(
            valid & (indices < last_index[:, None]), indices, -1
        ).amax(dim=-1)'''
assert old in src, "_anchor_state last_index block not found"
src = src.replace(old, new)

# 3) gap_steps: fixed span when anchoring is disabled
old = '''        gap_steps = (history_steps - last_index).clamp(min=1)
        valid_ratio = valid.to(positions.dtype).mean(dim=-1)'''
new = '''        if self.use_last_valid_anchor:
            gap_steps = (history_steps - last_index).clamp(min=1)
        else:
            # One step between the nominal final frame and the first future
            # sample, matching the no-missing setting.
            gap_steps = torch.ones_like(last_index).clamp(min=1)
        valid_ratio = valid.to(positions.dtype).mean(dim=-1)'''
assert old in src, "gap_steps block not found"
src = src.replace(old, new)

# 4) return last_index so callers can inspect the anchor choice
old = '''        return anchor, state, gap_steps'''
new = '''        return anchor, state, gap_steps, last_index'''
assert old in src, "return statement not found"
src = src.replace(old, new)

# 5) forward: unpack the extra value
old = '''        anchor, anchor_state, gap_steps = self._anchor_state(data)'''
new = '''        anchor, anchor_state, gap_steps, anchor_index = self._anchor_state(data)'''
assert old in src, "forward unpack not found"
src = src.replace(old, new)

# 6) expose anchor_index in the output dict
old = '''            "anchor": anchor,
            "goal_delta": goal_delta,'''
new = '''            "anchor": anchor,
            "anchor_index": anchor_index,
            "goal_delta": goal_delta,'''
assert old in src, "output dict not found"
src = src.replace(old, new)

open(PATH, "w", encoding="utf-8").write(src)
print("patched", PATH)
