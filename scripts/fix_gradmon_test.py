"""Fix the remaining stale key string in test_grad_monitor.py."""
P = "tests/test_grad_monitor.py"
src = open(P, encoding="utf-8").read()

old = '''    assert group_of("observation_encoder.framewise_interaction.patch_embed.0.weight") == "enc.interaction"'''
new = '''    assert group_of("observation_encoder.spatial_interaction.patch_embed.0.weight") == "enc.interaction"'''
assert old in src, "stale key not found"
src = src.replace(old, new, 1)

# also assert the legacy on-disk name still routes to enc.other (not a crash),
# documenting that remapping happens at load time, not in group_of
old2 = '''    assert group_of("something_else") == "other"'''
new2 = '''    assert group_of("something_else") == "other"
    # 旧键名由 checkpoint 加载钩子归一，group_of 本身不做映射
    assert group_of("observation_encoder.framewise_interaction.patch_embed.0.weight") == "enc.other"'''
assert old2 in src, "tail assertion not found"
src = src.replace(old2, new2, 1)

open(P, "w", encoding="utf-8").write(src)
print("patched", P)
