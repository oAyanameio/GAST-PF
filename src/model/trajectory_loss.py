import torch
import torch.nn.functional as F


# Bump this when the mathematical objective changes so experiment contracts
# cannot accidentally resume with a different training target.
TRAJECTORY_LOSS_IMPL = "best-of-k-coverage-v2"


def _masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Average Smooth L1 over valid trajectory points."""
    per_point = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
    ).mean(dim=-1)
    mask = mask.to(dtype=per_point.dtype)
    return (per_point * mask).sum() / mask.sum().clamp_min(1.0)


def metric_aligned_coverage_loss(
    out: dict,
    data: dict,
    others_loss_weight: float = 0.1,
    tag: str = "",
):
    """Train one best-of-K trajectory selected by minimum ADE.

    The selected mode is used only for assignment. The differentiable loss is
    a masked Smooth L1 on that mode, matching the best-of-K evaluation setup.
    Neighbor prediction remains an explicitly weighted auxiliary task.
    """
    if others_loss_weight < 0:
        raise ValueError("others_loss_weight must be non-negative")

    prediction = (
        out["new_y_hat"] if out.get("new_y_hat") is not None else out["y_hat"]
    )
    target = data["target"][:, 0, ..., :2]
    focal_mask = data["target_mask"][:, 0].bool()

    # Use the same candidate set as minADE/minFDE. Probability and scale
    # outputs are intentionally not involved because K=20 evaluates all modes.
    point_error = torch.linalg.vector_norm(
        prediction[..., :2] - target[:, None],
        dim=-1,
    )
    point_mask = focal_mask[:, None].to(dtype=point_error.dtype)
    valid_point_count = focal_mask.sum(dim=-1).clamp_min(1).to(
        dtype=point_error.dtype
    )
    ade_by_mode = (point_error * point_mask).sum(dim=-1) / valid_point_count[:, None]

    fde_by_mode = torch.linalg.vector_norm(
        prediction[:, :, -1, :2] - target[:, None, -1, :],
        dim=-1,
    )
    fde_by_mode = fde_by_mode * focal_mask[:, -1, None].to(
        dtype=fde_by_mode.dtype
    )

    best_mode = ade_by_mode.argmin(dim=-1)
    batch_indices = torch.arange(target.shape[0], device=target.device)
    best_prediction = prediction[batch_indices, best_mode, :, :2]

    coverage_loss = _masked_smooth_l1(
        best_prediction,
        target,
        focal_mask,
    )

    target_others = data["target"][:, 1:, ..., :2]
    prediction_others = out.get("y_hat_others")
    others_mask = data["target_mask"][:, 1:].bool()
    if (
        prediction_others is not None
        and prediction_others.numel() > 0
        and others_mask.any()
    ):
        others_reg_loss = _masked_smooth_l1(
            prediction_others[..., :2],
            target_others,
            others_mask,
        )
    else:
        others_reg_loss = prediction.new_zeros(())

    loss = coverage_loss + others_loss_weight * others_reg_loss
    selected_ade = ade_by_mode[batch_indices, best_mode]
    selected_fde = fde_by_mode[batch_indices, best_mode]
    disp_dict = {
        f"{tag}loss": loss.detach(),
        f"{tag}coverage_loss": coverage_loss.detach(),
        # Keep the historical dashboard key as an alias for the main
        # regression term; it is not an additional loss.
        f"{tag}reg_loss": coverage_loss.detach(),
        f"{tag}others_reg_loss": others_reg_loss.detach(),
        f"{tag}assignment_ade": selected_ade.mean().detach(),
        f"{tag}assignment_fde": selected_fde.mean().detach(),
    }
    return loss, disp_dict
