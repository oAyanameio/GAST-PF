"""Adapt oae_verify.py to the renamed attributes.

The baseline snapshot was saved from the OLD encoder class, whose state_dict
keys use the pre-rename names. We remap those keys before comparing, and we
compare *numerically* rather than requiring identical key strings.
"""
P = "scripts/oae_verify.py"
src = open(P, encoding="utf-8").read()

old = '''if only_old or only_new:
    print("=> state_dict key sets differ; cannot claim drop-in replacement")
    sys.exit(2)'''
new = '''if only_old or only_new:
    # Attribute renames mean key strings differ by design; remap the baseline
    # keys onto the current names before loading.
    REMAP = [
        ("framewise_interaction.", "spatial_interaction."),
        ("observation_prior_strength_aggregation.", "temporal_gap_mamba."),
    ]
    remapped = {}
    for k, v in blob["state_dict"].items():
        nk = k
        for a, b in REMAP:
            if a in nk:
                nk = nk.replace(a, b)
        remapped[nk] = v
    blob["state_dict"] = remapped
    only_old = sorted(set(remapped) - new_keys)
    only_new = sorted(new_keys - set(remapped))
    print(f"  remapped baseline keys; residual diff old={only_old} new={only_new}")
    if only_old or only_new:
        print("=> key sets still differ after remap")
        sys.exit(2)'''
assert old in src, "guard block not found"
src = src.replace(old, new, 1)
open(P, "w", encoding="utf-8").write(src)
print("patched", P)
