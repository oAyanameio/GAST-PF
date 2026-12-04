"""Rename ghost token -> Gap Context Token (GCT, 缺失上下文令牌).

The token is a single pooled slot that summarises which actors were actually
observed in the current frame. It is always available as a message source, so
missing actors can still attend without being treated as ordinary sources.

`_ghost` is a private method and `ghost` a local variable, so no checkpoint
keys change; existing weights keep loading unchanged.
"""
import io

FILES = [
    "src/model/layers/observation_state_encoder.py",
    "src/model/layers/observation_aware_encoder.py",
]

REPLACEMENTS = [
    # method rename
    ("def _ghost(", "def _gap_context_token("),
    ("self._ghost(", "self._gap_context_token("),
    # docstrings / comments (English)
    ('"""Pool valid-actor observation masks into one ghost token."""',
     '"""Pool valid-actor observation masks into one gap context token."""'),
    ("# ghost：padding actor 不参与池化",
     "# GCT：padding actor 不参与池化"),
    # local variable
    ("ghost = self._gap_context_token(mask_bt_n, kp_bt)  # [B*T,1,C]",
     "gct = self._gap_context_token(mask_bt_n, kp_bt)  # [B*T,1,C]"),
    ("tokens = torch.cat([ghost, h.reshape(B * T, N, -1)], dim=1)",
     "tokens = torch.cat([gct, h.reshape(B * T, N, -1)], dim=1)"),
    # Chinese prose
    ("构造 ghost token", "构造缺失上下文令牌（Gap Context Token, GCT）"),
    ("含 ghost token 与消息源筛选", "含缺失上下文令牌（GCT）与消息源筛选"),
    ("ghost token 的行人维池化算子", "缺失上下文令牌（GCT）的行人维池化算子"),
    ("内部构造 ghost token 并做消息源筛选", "内部构造缺失上下文令牌（GCT）并做消息源筛选"),
]

for path in FILES:
    src = open(path, encoding="utf-8").read()
    before = src
    for old, new in REPLACEMENTS:
        src = src.replace(old, new)
    if src != before:
        open(path, "w", encoding="utf-8").write(src)
        print(f"patched {path}")
    else:
        print(f"unchanged {path}")

# report any remaining occurrences
print()
for path in FILES:
    src = open(path, encoding="utf-8").read()
    for i, line in enumerate(src.splitlines(), 1):
        if "ghost" in line.lower():
            print(f"REMAINING {path}:{i}: {line.strip()[:110]}")
