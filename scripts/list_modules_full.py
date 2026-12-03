"""Full module inventory including deep/third-party submodules."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.trajectory_forecaster import TrajectoryForecaster

model = TrajectoryForecaster()

def count(mod):
    return sum(p.numel() for p in mod.parameters())

print("=== 完整模块树（含参数，深度不限）===")
print(f"{'module':72s} {'class':30s} {'params':>10s}")
print("-" * 116)

def walk(mod, prefix="", depth=0, max_depth=6):
    for name, child in mod.named_children():
        full = f"{prefix}.{name}" if prefix else name
        own = sum(p.numel() for p in child.parameters(recurse=False))
        total = count(child)
        # print a node if it has params of its own, or is a container with many
        if total > 0 and depth < max_depth:
            marker = ""
            if own == 0:
                marker = "  [container]"
            print(f"{full:72s} {type(child).__name__:30s} {total:>10,}{marker}")
            walk(child, full, depth + 1, max_depth)

walk(model)

print()
print("=== 按功能分组汇总 ===")
groups = {
    "OAE: 逐帧空间交互": ["observation_encoder.framewise_interaction"],
    "OAE: 时序编码与历史聚合": ["observation_encoder.observation_prior_strength_aggregation"],
    "OAE: 先验衰减系数": ["observation_encoder.observation_prior_strength_decay_logit"],
    "GAAD: 模式查询与上下文": ["goal_guided_decoder.mode_embedding",
                                "goal_guided_decoder.anchor_state_encoder",
                                "goal_guided_decoder.mode_context_layers"],
    "GAAD: 时间与终点": ["goal_guided_decoder.time_embedding",
                        "goal_guided_decoder.endpoint_head",
                        "goal_guided_decoder.endpoint_embedding"],
    "GAAD: 轨迹与分数输出": ["goal_guided_decoder.trajectory_head",
                            "goal_guided_decoder.trajectory_scale_head",
                            "goal_guided_decoder.mode_score_head"],
    "辅助: 邻居预测头": ["neighbor_prediction_head"],
}
total = 0
for label, paths in groups.items():
    s = 0
    for p in paths:
        node = model
        try:
            for part in p.split("."):
                node = getattr(node, part)
            s += count(node)
        except AttributeError:
            pass
    total += s
    print(f"  {label:34s} {s:>10,}")
print(f"  {'合计':34s} {total:>10,}")
print(f"  {'模型总参数':34s} {count(model):>10,}")
