import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.layers.goal_guided_decoder import GoalGuidedDecoder
from src.model.trajectory_loss import metric_aligned_coverage_loss


def _goal_batch():
    positions = torch.zeros(2, 3, 8, 2)
    positions[0, 0, 0] = torch.tensor([1.0, -2.0])
    positions[1, 0, 0] = torch.tensor([0.0, 0.0])
    positions[1, 0, 5] = torch.tensor([5.0, 0.0])
    valid = torch.zeros(2, 3, 8, dtype=torch.bool)
    valid[0, 0, 0] = True
    valid[1, 0, [0, 5]] = True
    valid[:, 1:, :] = True
    return {"x_positions": positions, "x_valid_mask": valid}


def test_goal_guided_decoder_handles_single_observation_and_exact_endpoint():
    torch.manual_seed(7)
    decoder = GoalGuidedDecoder(
        future_steps=4, dim=16, num_modes=3, num_heads=4, dt=0.4
    ).eval()
    encoding = torch.randn(2, 3, 16)
    actor_padding_mask = torch.zeros(2, 3, dtype=torch.bool)

    output = decoder(encoding, _goal_batch(), actor_padding_mask)

    assert output["trajectories"].shape == (2, 3, 4, 2)
    assert output["endpoints"].shape == (2, 3, 2)
    assert torch.isfinite(output["trajectories"]).all()
    assert torch.isfinite(output["scores"]).all()
    assert torch.allclose(
        output["trajectories"][:, :, -1], output["endpoints"], atol=1e-6
    )
    assert torch.allclose(
        output["future_time_seconds"],
        torch.tensor([[3.2, 3.6, 4.0, 4.4], [1.2, 1.6, 2.0, 2.4]]),
    )


def test_goal_guidance_can_be_disabled_for_direct_trajectory_decoding():
    torch.manual_seed(17)
    decoder = GoalGuidedDecoder(
        future_steps=4,
        dim=16,
        num_modes=3,
        num_heads=4,
        dt=0.4,
        use_goal_guidance=False,
    ).eval()
    output = decoder(
        torch.randn(2, 3, 16),
        _goal_batch(),
        actor_padding_mask=torch.zeros(2, 3, dtype=torch.bool),
    )

    assert output["trajectories"].shape == (2, 3, 4, 2)
    assert output["endpoints"] is None
    assert output["goal_delta"] is None
    assert torch.isfinite(output["trajectories"]).all()
    assert torch.isfinite(output["scores"]).all()
    assert torch.isfinite(output["scales"]).all()


def test_metric_aligned_loss_backpropagates_through_trajectory_but_not_scale_or_scores():
    decoder = GoalGuidedDecoder(
        future_steps=3, dim=16, num_modes=2, num_heads=4, dt=0.4
    )
    encoding = torch.randn(2, 3, 16)
    output = decoder(
        encoding,
        _goal_batch(),
        actor_padding_mask=torch.zeros(2, 3, dtype=torch.bool),
    )
    data = {
        "target": torch.randn(2, 3, 3, 2),
        "target_mask": torch.ones(2, 3, 3, dtype=torch.bool),
    }
    loss, _ = metric_aligned_coverage_loss(
        {
            "y_hat": output["trajectories"],
            "new_y_hat": None,
            "y_hat_others": torch.zeros(2, 2, 3, 2),
        },
        data,
    )
    loss.backward()

    assert decoder.endpoint_head[-1].weight.grad is not None
    assert decoder.trajectory_head[-1].weight.grad is not None
    assert decoder.trajectory_scale_head[-1].weight.grad is None
    assert decoder.mode_score_head[-1].weight.grad is None


def test_metric_aligned_loss_uses_ade_for_mode_assignment():
    target = torch.zeros(1, 1, 4, 2)
    prediction = torch.tensor(
        [[
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [2.0, 0.0]],
            [[0.8, 0.0], [0.8, 0.0], [0.8, 0.0], [0.0, 0.0]],
        ]]
    )
    data = {
        "target": target,
        "target_mask": torch.ones(1, 1, 4, dtype=torch.bool),
    }
    loss, logs = metric_aligned_coverage_loss(
        {
            "y_hat": prediction,
            "new_y_hat": None,
            "y_hat_others": torch.zeros(1, 0, 4, 2),
            "pi": torch.tensor([[100.0, -100.0]]),
            "scal": torch.full((1, 2, 4, 2), 999.0),
        },
        data,
    )

    expected = F.smooth_l1_loss(
        prediction[:, 0],
        target[:, 0],
        reduction="none",
    ).mean()
    assert torch.allclose(loss, expected)
    assert torch.allclose(logs["assignment_ade"], torch.tensor(0.5))
    assert torch.allclose(logs["assignment_fde"], torch.tensor(2.0))


def test_metric_aligned_loss_ignores_probability_and_scale_outputs():
    torch.manual_seed(11)
    target = torch.randn(2, 1, 4, 2)
    prediction = torch.randn(2, 3, 4, 2)
    data = {
        "target": target,
        "target_mask": torch.ones(2, 1, 4, dtype=torch.bool),
    }
    base = {
        "y_hat": prediction,
        "new_y_hat": None,
        "y_hat_others": torch.zeros(2, 0, 4, 2),
    }
    first, _ = metric_aligned_coverage_loss(
        {
            **base,
            "pi": torch.randn(2, 3),
            "scal": torch.rand(2, 3, 4, 2),
        },
        data,
    )
    second, _ = metric_aligned_coverage_loss(
        {
            **base,
            "pi": torch.randn(2, 3) * 100.0,
            "scal": torch.full((2, 3, 4, 2), 1e-6),
        },
        data,
    )
    assert torch.allclose(first, second)


def test_metric_aligned_loss_trains_neighbor_auxiliary_prediction_and_handles_empty_neighbors():
    prediction = torch.randn(2, 2, 4, 2, requires_grad=True)
    others = torch.randn(2, 1, 4, 2, requires_grad=True)
    data = {
        "target": torch.randn(2, 2, 4, 2),
        "target_mask": torch.ones(2, 2, 4, dtype=torch.bool),
    }
    loss, logs = metric_aligned_coverage_loss(
        {
            "y_hat": prediction,
            "new_y_hat": None,
            "y_hat_others": others,
        },
        data,
        others_loss_weight=0.1,
    )
    loss.backward()
    assert prediction.grad is not None
    assert others.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert torch.isfinite(others.grad).all()
    assert logs["others_reg_loss"].item() > 0

    empty_loss, empty_logs = metric_aligned_coverage_loss(
        {
            "y_hat": prediction.detach(),
            "new_y_hat": None,
            "y_hat_others": torch.zeros(2, 0, 4, 2),
        },
        {
            "target": data["target"][:, :1],
            "target_mask": data["target_mask"][:, :1],
        },
    )
    assert torch.isfinite(empty_loss)
    assert empty_logs["others_reg_loss"].item() == 0.0
