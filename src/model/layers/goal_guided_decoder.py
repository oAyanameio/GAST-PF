"""已更名的解码器模块，保留以兼容旧导入路径。

解码器现名为 ``GapAwareAnchorDecoder``（缺失感知锚点解码器，GAAD），
实现位于 :mod:`src.model.layers.gap_aware_anchor_decoder`。

更名原因：原“终点引导解码器”描述的是终点预测这一非独有环节（PECNet、
Y-Net、Control Points 均以终点为条件），容易掩盖真正的设计差异——把预测
起点回退到末次有效观测、并让跨度随末端缺失自适应。新名称落在这一差异上。

本文件仅做转发，不包含独立实现。
"""

from .gap_aware_anchor_decoder import (  # noqa: F401
    GapAwareAnchorDecoder,
    GapAwareAnchorDecoder as GoalGuidedDecoder,
)

__all__ = ["GapAwareAnchorDecoder", "GoalGuidedDecoder"]
