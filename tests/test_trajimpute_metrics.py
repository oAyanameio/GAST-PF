"""TrajImpute 直接预测评估器测试（任务书 §十二 16–18, 11）。"""

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.evaluation.trajimpute_direct import (  # noqa: E402
    classify_missing_severity, missing_percentage, evaluate_predictions,
    DirectEvaluator,
)
from src.datamodule.trajimpute_dataset import (  # noqa: E402
    TRAJIMPUTE_ROOT, TrajImputeDataset,
)

HAVE_RELEASE = Path(TRAJIMPUTE_ROOT).exists()
needs_release = pytest.mark.skipif(not HAVE_RELEASE, reason="release 未下载")


# ---------------------------------------------------------------- 16. 人工构造预测
def test_minade_minfde_on_manual_predictions():
    """K=3 人工预测：minADE/minFDE 语义正确。"""
    B, K, T = 1, 3, 4
    target = torch.zeros(B, T, 2)
    target[0, :, 0] = torch.tensor([0.0, 0.0, 1.0, 2.0])  # x 随 t
    pred = torch.zeros(B, K, T, 2)
    pred[0, 0] = target[0]                                  # 完美模式
    pred[0, 1] = target[0] + 1.0                            # 每帧偏移 (1,1)
    pred[0, 2] = target[0] + 3.0                            # 每帧偏移 (3,3)
    prob = torch.tensor([[0.2, 0.5, 0.3]])                  # 模式 1 概率最高
    res = evaluate_predictions(pred, prob, target)
    # 普通 min 指标在全部 K 个模式上取最小值，不按模式分数加权。
    assert torch.isclose(res["minADE3"][0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(res["minFDE3"][0], torch.tensor(0.0), atol=1e-6)
    assert set(res) == {"minADE3", "minFDE3"}


def test_min_over_same_k_set():
    """minADE_K 与 minFDE_K 用同一组 K 条预测（不允许各自挑最优）。"""
    B, K, T = 2, 4, 3
    torch.manual_seed(0)
    target = torch.randn(B, T, 2)
    pred = torch.randn(B, K, T, 2)
    prob = torch.randn(B, K)
    res = evaluate_predictions(pred, prob, target)
    d = torch.norm(pred - target.unsqueeze(1), dim=-1)
    ade = d.mean(-1)
    fde = d[..., -1]
    assert torch.allclose(res["minADE4"], ade.min(-1).values, atol=1e-6)
    assert torch.allclose(res["minFDE4"], fde.min(-1).values, atol=1e-6)


def test_standard_min_metrics_do_not_depend_on_mode_scores():
    torch.manual_seed(4)
    pred = torch.randn(2, 5, 4, 2)
    target = torch.randn(2, 4, 2)
    first = evaluate_predictions(pred, torch.randn(2, 5), target)
    second = evaluate_predictions(pred, torch.randn(2, 5), target)
    assert torch.equal(first["minADE5"], second["minADE5"])
    assert torch.equal(first["minFDE5"], second["minFDE5"])


def test_evaluator_grouping_manual():
    ev = DirectEvaluator()
    target = torch.zeros(1, 4, 2)
    pred = torch.zeros(1, 2, 4, 2)
    prob = torch.ones(1, 2)
    ev.update(pred, prob, target, "ETH-M", "Easy", "test", 0)
    pred2 = pred.clone()
    pred2[..., -1] += 10.0
    ev.update(pred2, prob, target, "ETH-M", "Easy", "test", 4)
    out = ev.compute()
    assert out["by_group"]["ETH-M/Easy/test/missing=0"]["n"] == 1
    assert out["by_group"]["ETH-M/Easy/test/missing=4"]["minFDE2"] > 0
    assert out["overall"]["n"] == 2
    assert out["aggregation"] == "unweighted mean over focal samples"
    assert set(out["overall"]) == {"minADE2", "minFDE2", "n"}
    assert classify_missing_severity(0) == "near_complete"
    assert classify_missing_severity(2) == "near_complete"
    assert classify_missing_severity(3) == "moderate"
    assert classify_missing_severity(5) == "severe"
    assert classify_missing_severity(6) == "severe"
    assert classify_missing_severity(7) is None
    assert (
        out["by_severity"]["ETH-M/Easy/test/severity=near_complete"][
            "missing_levels"
        ]
        == [0]
    )
    assert (
        out["by_severity"]["ETH-M/Easy/test/severity=moderate"][
            "missing_levels"
        ]
        == [4]
    )


def test_clean_evaluator_omits_missingness_severity_summary():
    evaluator = DirectEvaluator(include_severity=False)
    target = torch.zeros(1, 4, 2)
    pred = torch.zeros(1, 2, 4, 2)
    prob = torch.ones(1, 2)
    evaluator.update(pred, prob, target, "ETH", "Clean", "test", 0)

    result = evaluator.compute()

    assert result["by_severity"] == {}
    assert result["by_group"]["ETH/Clean/test/missing=0"]["n"] == 1


def test_missing_severity_is_defined_by_percentage_of_eight_history_frames():
    assert missing_percentage(2) == pytest.approx(25.0)
    assert missing_percentage(3) == pytest.approx(37.5)
    assert missing_percentage(4) == pytest.approx(50.0)
    assert missing_percentage(5) == pytest.approx(62.5)
    assert missing_percentage(7) == pytest.approx(87.5)
    assert classify_missing_severity(2) == "near_complete"
    assert classify_missing_severity(3) == "moderate"
    assert classify_missing_severity(4) == "moderate"
    assert classify_missing_severity(5) == "severe"
    assert classify_missing_severity(7) is None
    with pytest.raises(ValueError):
        missing_percentage(8)


def test_evaluator_observation_dimension_grouping_manual():
    ev = DirectEvaluator()
    target = torch.zeros(1, 4, 2)
    pred = torch.zeros(1, 2, 4, 2)
    prob = torch.ones(1, 2)
    ev.update(
        pred, prob, target, "ETH-M", "Hard", "test", 6,
        valid_count=2, anchor_lag=3, forecast_gap=4,
    )
    out = ev.compute()
    dims = out["by_dimension"]
    assert dims["missing_count"]["6"]["n"] == 1
    assert dims["valid_count"]["2"]["n"] == 1
    assert dims["anchor_lag"]["3"]["n"] == 1
    assert dims["forecast_gap"]["4"]["n"] == 1
    assert dims["terminal_missing"]["true"]["n"] == 1


def test_severity_bin_weights_exact_missing_levels_equally():
    evaluator = DirectEvaluator()
    target = torch.zeros(1, 4, 2)
    prob = torch.ones(1, 2)
    for missing_count, offset in ((0, 1.0), (1, 3.0), (2, 5.0)):
        pred = torch.zeros(1, 2, 4, 2)
        pred[..., 0] = offset
        evaluator.update(
            pred, prob, target, "ETH-M", "TrajGap", "test", missing_count
        )

    result = evaluator.compute()
    severity = result["by_severity"][
        "ETH-M/TrajGap/test/severity=near_complete"
    ]
    assert severity["n"] == 3
    assert severity["minADE2"] == pytest.approx(3.0)
    assert severity["minFDE2"] == pytest.approx(3.0)
    assert severity["minFDE2_delta_vs_missing0"] == pytest.approx(2.0)
    assert severity["minFDE2_relative_vs_missing0_pct"] == pytest.approx(200.0)


def test_severe_bin_excludes_single_observed_frame_level():
    evaluator = DirectEvaluator()
    target = torch.zeros(1, 4, 2)
    prob = torch.ones(1, 2)
    for missing_count, offset in ((5, 5.0), (6, 7.0), (7, 11.0)):
        pred = torch.zeros(1, 2, 4, 2)
        pred[..., 0] = offset
        evaluator.update(
            pred, prob, target, "ETH-M", "TrajGap", "test", missing_count
        )

    severity = evaluator.compute()["by_severity"][
        "ETH-M/TrajGap/test/severity=severe"
    ]
    assert severity["missing_levels"] == [5, 6]
    assert severity["expected_missing_levels"] == [5, 6]
    assert severity["label"] == "Severe (>50–75%)"
    assert severity["missing_percentage_range"] == ">50–75%"
    assert severity["minFDE2"] == pytest.approx((5.0 + 7.0) / 2.0)
    assert "ETH-M/TrajGap/test/missing=7" in evaluator.compute()["by_group"]


# ---------------------------------------------------------------- 17/18. Easy/Hard 分组统计
@needs_release
def test_easy_test_missing_count_groups_0_to_4():
    ds = TrajImputeDataset(TRAJIMPUTE_ROOT, "ETH-M", "Easy", "test")
    counts = ds.missing_counts.tolist()
    # 5 块：缺失数恰为 0/1/2/3/4（每块 = 全部测试轨迹，行数 N/5）
    import collections
    hist = collections.Counter(counts)
    assert set(hist.keys()) == {0, 1, 2, 3, 4}
    n_per_block = len(counts) // 5
    for k in range(5):
        assert hist[k] == n_per_block, f"missing={k} block size {hist[k]} != {n_per_block}"
    # 场景组数应为原始组数×5（seq_start_end 修复后覆盖全部行）
    total_rows = sum(e - s for s, e in ds.seq_start_end)
    assert total_rows == len(counts)


@needs_release
def test_hard_test_missing_count_groups_4_to_7():
    ds = TrajImputeDataset(TRAJIMPUTE_ROOT, "ETH-M", "Hard", "test")
    counts = ds.missing_counts.tolist()
    import collections
    hist = collections.Counter(counts)
    assert set(hist.keys()) == {4, 5, 6, 7}
    n_per_block = len(counts) // 4
    for k in range(4, 8):
        assert hist[k] == n_per_block, f"missing={k} block size {hist[k]} != {n_per_block}"
    total_rows = sum(e - s for s, e in ds.seq_start_end)
    assert total_rows == len(counts)


@needs_release
def test_evaluator_real_data_grouping_end_to_end():
    """用未训练随机模型 + 2 个 batch 的分组评估（管线端到端，结果无意义）。"""
    if not torch.cuda.is_available():
        pytest.skip("需要 GPU")
    from src.model.trajectory_forecaster import TrajectoryForecaster
    from src.datamodule.trajimpute_dataset import trajimpute_collate_fn
    ds = TrajImputeDataset(TRAJIMPUTE_ROOT, "ETH-M", "Hard", "test")
    model = TrajectoryForecaster(num_modes=6).cuda().eval()
    ev = DirectEvaluator()
    with torch.no_grad():
        items = [ds[i] for i in range(0, 12)]
        # 分 3 批 collate
        for j in range(0, 12, 4):
            batch = trajimpute_collate_fn(items[j:j + 4])
            batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(batch)
            pred = out["new_y_hat"][..., :2].float().cpu()
            prob = out["new_pi"].float().cpu()
            tgt = batch["target"][:, 0].cpu()
            for i in range(pred.shape[0]):
                ev.update(pred[i:i+1], prob[i:i+1], tgt[i:i+1],
                          "ETH-M", "Hard", "test", int(batch["missing_count"][i]))
    res = ev.compute()
    assert res["overall"]["n"] == 12
    assert len(res["by_group"]) >= 1
    for g, entry in res["by_group"].items():
        assert entry["n"] > 0
        assert all(0 <= v < 1e6 for v in entry.values() if isinstance(v, float))
