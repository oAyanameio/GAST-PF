import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.训练与评估.run_trajimpute_experiments import (
    DEFAULT_PROTOCOL,
    PROTOCOLS,
)
from scripts.结果分析.summarize_trajimpute import agg, protocol_label


def test_formal_protocols_are_clean_easy_hard():
    assert DEFAULT_PROTOCOL == "clean"
    assert set(PROTOCOLS) == {"clean", "easy", "hard"}
    assert PROTOCOLS["clean"]["condition"] == "Clean"
    assert PROTOCOLS["easy"]["condition"] == "Easy"
    assert PROTOCOLS["hard"]["condition"] == "Hard"


def test_summary_preserves_new_condition_protocol_metadata():
    assert protocol_label({"protocol": "easy"}, {}) == "easy"
    assert protocol_label({"protocol": "clean"}, {}) == "clean"


def test_summary_reads_protocol_from_results_when_manifest_is_missing():
    assert protocol_label({}, {"protocol": "hard"}) == "hard"


def test_summary_aggregation_does_not_require_backbone_metadata():
    from scripts.结果分析.summarize_trajimpute import METRICS

    assert METRICS == ["minADE20", "minFDE20"]
    row = {
        "protocol": "TrajGap-Bench",
        "variant": "GAST",
        "seed": 2024,
        "K": 20,
        "scene": "ETH",
        "minADE20": 0.2,
        "minFDE20": 0.4,
    }

    result = agg([row], ["protocol", "variant", "seed", "K"])

    assert len(result) == 1
    assert result[0]["minADE20_mean"] == 0.2
    assert result[0]["minFDE20_mean"] == 0.4
    assert "backbone" not in result[0]
