"""Update docstrings to reflect the new class names."""
P = "src/model/layers/observation_state_encoder.py"
src = open(P, encoding="utf-8").read()

old = '''"""GAST 观测先验编码器的实现。

公开名称与实现类对应关系：
- 观测先验感知时空编码器：ObservationPriorEncoder
- 逐帧交互建模：SpatialInteractionAwareModule
- 观测先验强度加权的时序聚合：TemporalGapAwareMamba

以上类名是代码实现标识，公开说明使用左侧名称。
"""'''
new = '''"""GAST 观测感知编码器的内部实现。

公开名称与实现类对应关系：
- 观测感知编码器（OAE）：ObservationAwareEncoder
- 空间交互感知模块：SpatialInteractionAwareModule
- 时序缺失感知 Mamba：TemporalGapAwareMamba
- └ 输入调制环节：ObservationPriorStrengthMamba
- └ 历史状态聚合环节：ObservationPriorStrengthHistoryAggregation

类名是代码实现标识，论文正文使用左侧名称。实例属性名
（``framewise_interaction`` / ``observation_prior_strength_aggregation``）
保留历史命名，以保证既有 checkpoint 的键不变、可直接加载。
"""'''
assert old in src, "module docstring not found"
src = src.replace(old, new, 1)

old = '''class SpatialInteractionAwareModule(nn.Module):
    """实现“逐帧交互建模”阶段。"""'''
new = '''class SpatialInteractionAwareModule(nn.Module):
    """空间交互感知模块。

    在每个历史时刻建模行人之间的空间交互，并围绕“谁可以作为交互消息源”
    做三件事：
    1. 由当前帧各行人观测资格经可学习嵌入后池化，构造 ghost token，
       使缺失行人仍可作为查询参与交互，同时保留场景的缺失结构；
    2. 按观测资格筛选普通消息源，缺失行人不再作为消息源；
    3. 将相对位置、相对速度与朝向关系映射为多头注意力偏置。

    输入 ``[B,T,N,C_in]``，输出 ``[B,T,N,C]``。
    """'''
assert old in src, "SAIM docstring not found"
src = src.replace(old, new, 1)

old = '''class TemporalGapAwareMamba(nn.Module):
    """实现“观测先验强度加权的时序聚合”，组合输入调制与历史状态聚合。"""'''
new = '''class TemporalGapAwareMamba(nn.Module):
    """时序缺失感知 Mamba。

    组合两个连续环节：
    1. 输入调制：以随观测间隔衰减的观测先验强度调制 Mamba 的输入，
       使跨越较长缺口形成的状态与直接观测支持的状态得到区分；
    2. 历史状态聚合：按内容分数与观测先验强度加权汇总各时刻隐状态，
       并依窗口末端的先验强度融合末帧状态与历史汇总状态。

    内部由 :class:`ObservationPriorStrengthMamba` 与
    :class:`ObservationPriorStrengthHistoryAggregation` 实现。
    """'''
assert old in src, "TGAM docstring not found"
src = src.replace(old, new, 1)

open(P, "w", encoding="utf-8").write(src)
print("patched docstrings")
