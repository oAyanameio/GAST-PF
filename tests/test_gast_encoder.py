import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.model.layers.observation_state_encoder import (  # noqa: E402
    SpatialInteractionAwareModule,
    ObservationPriorEncoder,
    aggregate_history_by_observation_prior_strength,
    build_framewise_interaction_features,
    build_observation_prior,
)


def test_observation_prior_tracks_interval_prior_strength_and_padding():
    valid = torch.tensor([[[1, 0, 0], [1, 1, 1]]], dtype=torch.bool)
    padding = torch.tensor([[False, True]])
    observed, prior_strength, observation_interval_steps = build_observation_prior(
        valid, tau=0.5, key_padding=padding
    )
    assert observed[0, 0].tolist() == [1.0, 0.0, 0.0]
    assert observation_interval_steps[0, 0].tolist() == [0.0, 1.0, 2.0]
    assert torch.allclose(
        prior_strength[0, 0],
        torch.tensor([1.0, torch.exp(torch.tensor(-0.5)), torch.exp(torch.tensor(-1.0))]),
    )
    assert not observed[0, 1].any()
    assert not prior_strength[0, 1].any()


def test_actor_relation_features_ignore_missing_placeholders():
    valid = torch.tensor([[[1, 0], [1, 1]]], dtype=torch.bool)
    positions = torch.tensor(
        [[[[1.0, 1.0], [1000.0, 1000.0]], [[2.0, 0.0], [3.0, 0.0]]]]
    )
    changed = positions.clone()
    changed[0, 0, 1] = torch.tensor([-9000.0, 8000.0])
    first = build_framewise_interaction_features(positions, valid)
    second = build_framewise_interaction_features(changed, valid)
    assert first.shape == (1, 2, 2, 2, 7)
    assert torch.equal(first, second)


def test_history_aggregation_uses_terminal_state_when_history_is_complete():
    hidden = torch.randn(2, 3, 4, 8)
    prior_strength = torch.ones(2, 3, 4)
    scores = torch.randn(2, 3, 4, 1)
    output, weights = aggregate_history_by_observation_prior_strength(
        hidden, prior_strength, scores
    )
    assert torch.equal(output, hidden[..., -1, :])
    assert torch.isfinite(weights).all()


def test_content_only_history_aggregation_uses_scores_without_prior_strength_weights():
    hidden = torch.tensor([[[[0.0], [10.0]]]])
    prior_strength = torch.tensor([[[1.0, 0.01]]])
    scores = torch.tensor([[[[0.0], [1.0]]]])
    output, weights = aggregate_history_by_observation_prior_strength(
        hidden,
        prior_strength,
        scores,
        use_observation_prior_strength_weighting=False,
    )
    expected_weights = torch.softmax(scores.squeeze(-1), dim=-1)
    expected = torch.sum(expected_weights.unsqueeze(-1) * hidden, dim=-2)

    assert torch.allclose(weights, expected_weights)
    assert torch.allclose(output, expected)


def test_mast_uses_complete_observation_prior_stages():
    gast = ObservationPriorEncoder(embed_dim=16, num_heads=4, depth=1)
    assert isinstance(gast.spatial_interaction, SpatialInteractionAwareModule)
    assert hasattr(gast.spatial_interaction, "interaction_bias")
    assert hasattr(
        gast.temporal_missing_mamba.history_aggregation,
        "score",
    )
    blocks = gast.temporal_missing_mamba.mamba.mamba_blocks
    assert len(blocks) == 1


def test_mast_structural_switches_disable_their_target_components():
    gast = ObservationPriorEncoder(
        embed_dim=16,
        num_heads=4,
        depth=1,
        use_interaction_bias=False,
        use_source_filter=False,
        use_observation_prior_strength_modulation=False,
        use_observation_prior_strength_history_aggregation=False,
    )

    assert gast.spatial_interaction.use_source_filter is False
    assert gast.spatial_interaction.interaction_bias is None
    assert (
        gast.temporal_missing_mamba.mamba
        .use_observation_prior_strength_modulation
        is False
    )
    assert (
        gast.temporal_missing_mamba.history_aggregation
        .use_observation_prior_strength_history_aggregation
        is False
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MAST Mamba forward requires CUDA")
def test_observation_prior_encoder_outputs_are_finite_and_zero_padding_actors():
    device = torch.device("cuda")
    torch.manual_seed(4)
    encoder = ObservationPriorEncoder(
        input_dim=4,
        embed_dim=16,
        num_heads=4,
        depth=1,
        p_dropout=0,
        drop_path=0,
    ).to(device).eval()
    valid = torch.tensor(
        [[[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]]], dtype=torch.bool
    )
    padding = torch.tensor([[False, False, True]], device=device)
    valid = valid.to(device)
    features = torch.randn(1, 3, 4, 4, device=device)
    positions = torch.randn(1, 3, 4, 2, device=device)
    positions = positions * valid.unsqueeze(-1)
    with torch.no_grad():
        output = encoder(features, valid, padding, positions)
    assert output.shape == (1, 3, 16)
    assert torch.isfinite(output).all()
    assert torch.equal(output[:, 2], torch.zeros_like(output[:, 2]))



def test_old_temporal_gap_checkpoint_prefix_loads_into_missing_named_module():
    from src.model.layers.observation_state_encoder import ObservationPriorEncoder

    model = ObservationPriorEncoder(embed_dim=16, num_heads=4, depth=1)
    current = model.state_dict()
    legacy = {}
    for key, value in current.items():
        old_key = key.replace("temporal_missing_mamba.", "temporal_gap_mamba.")
        legacy[old_key] = value.clone()
    result = model.load_state_dict(legacy, strict=True)
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_training_and_evaluation_expose_matching_structural_ablations():
    from scripts.训练与评估.run_trajimpute_experiments import (
        DEFAULT_VARIANT,
        VARIANTS as train_variants,
    )
    from scripts.结果分析.evaluate_trajimpute_direct import VARIANTS as eval_variants

    assert DEFAULT_VARIANT == "MAST"
    assert set(train_variants) == {
        "MAST",
        "MAST-no-interaction-bias",
        "MAST-no-source-filter",
        "MAST-no-state-strength-modulation",
        "MAST-content-only-history-aggregation",
    }
    assert train_variants.keys() == eval_variants.keys()
    assert train_variants["MAST"] == eval_variants["MAST"]
    assert train_variants["MAST"]["encoder_depth"] == 4
    for variant in train_variants.values():
        assert all(
            key in variant
            for key in (
                "use_source_filter",
                "use_interaction_bias",
                "use_observation_prior_strength_modulation",
                "use_observation_prior_strength_history_aggregation",
                "use_goal_guidance",
                "use_last_valid_anchor",
            )
        )
    assert train_variants["MAST-no-interaction-bias"]["use_interaction_bias"] is False
    assert train_variants["MAST-no-source-filter"]["use_source_filter"] is False
    assert train_variants["MAST-no-state-strength-modulation"]["use_observation_prior_strength_modulation"] is False
    assert (
        train_variants["MAST-content-only-history-aggregation"][
            "use_observation_prior_strength_history_aggregation"
        ]
        is False
    )

def test_mast_yaml_uses_full_method_by_default():
    import yaml

    config = yaml.safe_load(
        (REPO / "conf/model/mast_model_forecast.yaml").read_text()
    )
    model = config["target"]["model"]
    assert model["encoder_depth"] == 4
    assert model["interaction_operator"] == "max"
    for switch in (
        "use_interaction_bias",
        "use_source_filter",
        "use_observation_prior_strength_modulation",
        "use_observation_prior_strength_history_aggregation",
        "use_goal_guidance",
        "use_last_valid_anchor",
    ):
        assert model[switch] is True


def test_forecaster_builds_only_the_mast_components():
    from src.model.trajectory_forecaster import TrajectoryForecaster

    model = TrajectoryForecaster(num_modes=4)
    assert hasattr(model, "observation_encoder")
    assert hasattr(model, "anchor_decoder")
    assert not hasattr(model, "mast_scene_tail")


def test_legacy_gast_checkpoint_loads_into_mast(tmp_path):
    from scripts.结果分析.evaluate_trajimpute_direct import (
        build_model,
        load_checkpoint,
    )
    source_model = build_model("MAST", num_modes=4)
    state_dict = {
        f"net.{key}": value for key, value in source_model.state_dict().items()
    }
    checkpoint = {
        "state_dict": state_dict,
        "hyper_parameters": {
            "model": {
                **{
                    "num_modes": 4,
                    "others_loss_weight": 0.1,
                }
            }
        },
        "meta": {"variant": "GAST"},
    }
    checkpoint_path = tmp_path / "mast.ckpt"
    torch.save(checkpoint, checkpoint_path)

    current_model = build_model("MAST", num_modes=4)
    missing, unexpected = load_checkpoint(current_model, checkpoint_path)
    assert missing == []
    assert unexpected == []


def test_legacy_gast_checkpoint_loads_after_history_aggregation_rename(tmp_path):
    from scripts.结果分析.evaluate_trajimpute_direct import (
        build_model,
        load_checkpoint,
    )

    source_model = build_model("MAST-content-only-history-aggregation", num_modes=4)
    legacy_state_dict = {}
    for key, value in source_model.state_dict().items():
        key = key.replace(
            "observation_encoder.observation_prior_strength_decay_logit",
            "observation_encoder.state_strength_decay_logit",
        )
        key = key.replace(
            "observation_encoder.observation_prior_strength_aggregation.history_aggregation.",
            "observation_encoder.state_strength_aggregation.history_readout.",
        )
        key = key.replace(
            "observation_encoder.observation_prior_strength_aggregation.",
            "observation_encoder.state_strength_aggregation.",
        )
        legacy_state_dict[f"net.{key}"] = value.clone()
    checkpoint = {
        "state_dict": legacy_state_dict,
        "hyper_parameters": {
            "model": {
                "num_modes": 4,
                "use_state_strength_modulation": True,
                "use_state_strength_readout": False,
            }
        },
        "meta": {"variant": "GAST-content-only-readout"},
    }
    checkpoint_path = tmp_path / "legacy-gast.ckpt"
    torch.save(checkpoint, checkpoint_path)

    current_model = build_model("MAST-content-only-history-aggregation", num_modes=4)
    missing, unexpected = load_checkpoint(current_model, checkpoint_path)
    assert missing == []
    assert unexpected == []
    expected_key = "observation_encoder.observation_prior_strength_decay_logit"
    assert torch.equal(
        current_model.state_dict()[expected_key],
        source_model.state_dict()[expected_key],
    )

    pretrained_model = build_model("MAST-content-only-history-aggregation", num_modes=4)
    incompatible = pretrained_model.load_from_checkpoint(checkpoint_path)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert torch.equal(
        pretrained_model.state_dict()[expected_key],
        source_model.state_dict()[expected_key],
    )
