import torch
import torch.nn.functional as F


# Keep this stable for experiment contracts; the paper-facing name is
# "Regression Loss".
TRAJECTORY_LOSS_IMPL = "best-of-k-coverage-v2"  # 实验契约使用的损失实现版本标识。
TRAJECTORY_LOSS_NAME = "Regression Loss"  # 对外展示/论文使用的损失名称。


def _masked_smooth_l1(
    prediction: torch.Tensor,  # 模型预测坐标，通常形状为 [..., 2]。
    target: torch.Tensor,  # 真实坐标，与 prediction 形状兼容。
    mask: torch.Tensor,  # 有效点掩码；True 的轨迹点参与损失。
) -> torch.Tensor:
    """Average Smooth L1 over valid trajectory points."""
    per_point = F.smooth_l1_loss(  # 逐元素计算 Smooth L1，不立即求平均。
        prediction,
        target,
        reduction="none",
    ).mean(dim=-1)  # 对最后的二维坐标维求平均，得到每个轨迹点一个损失。
    mask = mask.to(dtype=per_point.dtype)  # 将布尔掩码转成可参与乘法的浮点类型。
    return (per_point * mask).sum() / mask.sum().clamp_min(1.0)  # 只平均有效点，避免除零。


def trajectory_regression_loss(
    out: dict,  # 模型输出字典，至少包含候选轨迹和邻居辅助预测。
    data: dict,  # 数据批次字典，包含目标轨迹和有效掩码。
    others_loss_weight: float = 0.1,  # 邻居辅助预测损失在总损失中的权重。
    tag: str = "",  # 输出统计量名称的可选前缀。
):
    """Train one best-of-K trajectory selected by minimum ADE.

    The selected mode is used only for assignment. The differentiable loss is
    a masked Smooth L1 on that mode, matching the best-of-K evaluation setup.
    Neighbor prediction remains an explicitly weighted auxiliary task.
    """
    if others_loss_weight < 0:
        raise ValueError("others_loss_weight must be non-negative")

    prediction = (  # 选择新解码分支；没有新分支时退回旧 y_hat。
        out["new_y_hat"] if out.get("new_y_hat") is not None else out["y_hat"]
    )
    target = data["target"][:, 0, ..., :2]  # 取每个场景 focal actor 的未来二维坐标。
    focal_mask = data["target_mask"][:, 0].bool()  # focal actor 未来各时间步是否有效。

    # Use the same candidate set as minADE/minFDE. Probability and scale
    # outputs are intentionally not involved because K=20 evaluates all modes.
    point_error = torch.linalg.vector_norm(  # 每个候选模式、每个未来时间点的欧氏位置误差。
        prediction[..., :2] - target[:, None],
        dim=-1,
    )
    point_mask = focal_mask[:, None].to(dtype=point_error.dtype)  # 扩展掩码以匹配模式维度。
    valid_point_count = focal_mask.sum(dim=-1).clamp_min(1).to(  # 每个样本有效未来点数量。
        dtype=point_error.dtype
    )
    ade_by_mode = (point_error * point_mask).sum(dim=-1) / valid_point_count[:, None]  # 每个模式的 ADE。

    fde_by_mode = torch.linalg.vector_norm(  # 每个候选模式最后一个预测点的终点误差。
        prediction[:, :, -1, :2] - target[:, None, -1, :],
        dim=-1,
    )
    fde_by_mode = fde_by_mode * focal_mask[:, -1, None].to(  # 若末帧无效，则屏蔽终点误差。
        dtype=fde_by_mode.dtype
    )

    best_mode = ade_by_mode.argmin(dim=-1)  # 为每个样本选择 ADE 最小的候选模式。
    batch_indices = torch.arange(target.shape[0], device=target.device)  # 批次索引，用于高级索引。
    best_prediction = prediction[batch_indices, best_mode, :, :2]  # 取出每个样本被选中的二维轨迹。

    regression_loss = _masked_smooth_l1(  # 对 focal 的最佳模式计算可微 Smooth L1 损失。
        best_prediction,
        target,
        focal_mask,
    )

    target_others = data["target"][:, 1:, ..., :2]  # 场景中非 focal 行人的未来目标。
    prediction_others = out.get("y_hat_others")  # 邻居辅助预测头的输出。
    others_mask = data["target_mask"][:, 1:].bool()  # 非 focal 目标的有效点掩码。
    if (
        prediction_others is not None
        and prediction_others.numel() > 0
        and others_mask.any()
    ):
        others_reg_loss = _masked_smooth_l1(  # 计算邻居辅助任务的有效点回归损失。
            prediction_others[..., :2],
            target_others,
            others_mask,
        )
    else:
        others_reg_loss = prediction.new_zeros(())  # 没有邻居或有效目标时，辅助损失为零。

    loss = regression_loss + others_loss_weight * others_reg_loss  # 主损失加权合成总损失。
    selected_ade = ade_by_mode[batch_indices, best_mode]  # 记录被选模式的 ADE。
    selected_fde = fde_by_mode[batch_indices, best_mode]  # 记录被选模式的 FDE。
    disp_dict = {  # 返回给 Lightning 记录的可显示指标字典。
        f"{tag}loss": loss.detach(),
        f"{tag}regression_loss": regression_loss.detach(),
        f"{tag}others_reg_loss": others_reg_loss.detach(),
        f"{tag}assignment_ade": selected_ade.mean().detach(),
        f"{tag}assignment_fde": selected_fde.mean().detach(),
    }
    return loss, disp_dict
