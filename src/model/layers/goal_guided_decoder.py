"""已更名的解码器模块，保留以兼容旧导入路径。

解码器现名为 ``MissingAwareAnchorDecoder``（缺失感知锚点解码器，MAAD），
实现位于 :mod:`src.model.layers.gap_aware_anchor_decoder`。

该模块仅转发到当前解码器实现，以兼容旧导入路径；本文档不声明其机制新颖性。

本文件仅做转发，不包含独立实现。
"""

from .gap_aware_anchor_decoder import (  # noqa: F401
    MissingAwareAnchorDecoder,
    MissingAwareAnchorDecoder as GoalGuidedDecoder,
    MissingAwareAnchorDecoder as GapAwareAnchorDecoder,
)

__all__ = ["MissingAwareAnchorDecoder", "GoalGuidedDecoder", "GapAwareAnchorDecoder"]
