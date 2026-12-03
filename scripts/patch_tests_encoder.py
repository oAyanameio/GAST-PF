"""Update tests/test_gast_encoder.py for the new no-anchoring variant."""
p = "tests/test_gast_encoder.py"
s = open(p, encoding="utf-8").read()

old = '''        "GAST-no-goal-guidance",
    }
    assert train_variants.keys() == eval_variants.keys()'''
new = '''        "GAST-no-goal-guidance",
        "GAST-no-anchoring",
    }
    assert train_variants.keys() == eval_variants.keys()'''
assert old in s, "expected set not found"
s = s.replace(old, new, 1)

old = '''                "use_goal_guidance",
            )
        )'''
new = '''                "use_goal_guidance",
                "use_last_valid_anchor",
            )
        )'''
assert old in s, "switch list not found"
s = s.replace(old, new, 1)

old = '''    assert train_variants["GAST-no-goal-guidance"]["use_goal_guidance"] is False'''
new = '''    assert train_variants["GAST-no-goal-guidance"]["use_goal_guidance"] is False
    assert train_variants["GAST-no-anchoring"]["use_last_valid_anchor"] is False
    assert train_variants["GAST-no-anchoring"]["use_goal_guidance"] is True'''
assert old in s, "goal guidance assertion not found"
s = s.replace(old, new, 1)

old = '''        "use_goal_guidance",
    ):
        assert model[switch] is True'''
new = '''        "use_goal_guidance",
        "use_last_valid_anchor",
    ):
        assert model[switch] is True'''
assert old in s, "yaml switch list not found"
s = s.replace(old, new, 1)

open(p, "w", encoding="utf-8").write(s)
print("patched", p)
