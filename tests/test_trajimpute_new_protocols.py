"""Regression tests for the Clean/Easy/Hard GAST experiment contract."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.训练与评估.run_trajimpute_experiments import (  # noqa: E402
    PROTOCOLS,
    protocol_source_paths,
)
from src.datamodule.ethucy_clean_dataset import (  # noqa: E402
    CLEAN_FOLDS,
    CLEAN_SCENES,
    EthUcyCleanDataset,
)

CLEAN_ROOT = "/home/lbh/datasets/trajectory_prediction/eth_ucy/original"


@pytest.mark.parametrize(
    "fold,expected_test",
    [("ETH", 181), ("HOTEL", 1053), ("UNIV", 24334),
     ("ZARA1", 2253), ("ZARA2", 5833)],
)
def test_clean_test_uses_canonical_held_out_split(fold, expected_test):
    dataset = EthUcyCleanDataset(CLEAN_ROOT, fold, "test")
    assert len(dataset) == expected_test
    assert {item["condition"] for item in dataset.sample_metadata} == {"Clean"}
    assert {item["scene"] for item in dataset.sample_metadata} == {fold}


def test_clean_train_and_val_use_only_the_other_four_scenes():
    dataset = EthUcyCleanDataset(CLEAN_ROOT, "ETH", "train")
    assert set(dataset.source_scenes) == {"HOTEL", "UNIV", "ZARA1", "ZARA2"}
    assert "ETH" not in dataset.source_scenes
    assert len(dataset) > 0
    assert all(Path(path).is_file() for path in dataset.source_files)
    assert all("ETHUCY_benchmark_rebuilt" not in path for path in dataset.source_files)


def test_clean_samples_match_gast_batch_contract():
    dataset = EthUcyCleanDataset(CLEAN_ROOT, "ETH", "test")
    sample = dataset[0]
    assert sample["condition"] == "Clean"
    assert sample["missing_count"] == 0
    assert bool(sample["x_valid_mask"].all())
    assert tuple(sample["target"].shape[-2:]) == (12, 2)
    assert tuple(sample["x_positions"].shape[-2:]) == (8, 2)


def test_formal_protocols_do_not_include_retired_trajgap_bench():
    assert set(PROTOCOLS) == {"clean", "easy", "hard"}
    assert all(config["dataset"] != "trajgap" for config in PROTOCOLS.values())
    assert all("Mixed" not in str(config) for config in PROTOCOLS.values())
    assert CLEAN_FOLDS == tuple(CLEAN_SCENES)


def test_clean_protocol_source_paths_use_raw_scene_pkls():
    train_paths = protocol_source_paths(CLEAN_ROOT, PROTOCOLS["clean"], "ETH", "train")
    val_paths = protocol_source_paths(CLEAN_ROOT, PROTOCOLS["clean"], "ETH", "val")
    test_paths = protocol_source_paths(CLEAN_ROOT, PROTOCOLS["clean"], "ETH", "test")

    assert {path.name for path in train_paths} == {
        "hotel_train.pkl", "univ_train.pkl", "zara1_train.pkl", "zara2_train.pkl"
    }
    assert {path.name for path in val_paths} == {
        "hotel_val.pkl", "univ_val.pkl", "zara1_val.pkl", "zara2_val.pkl"
    }
    assert [path.name for path in test_paths] == ["eth_test.pkl"]
    assert all(path.is_file() for path in train_paths + val_paths + test_paths)


@pytest.mark.parametrize("protocol", ["easy", "hard"])
def test_missing_condition_sources_point_only_to_official_pkl(protocol):
    config = PROTOCOLS[protocol]
    paths = protocol_source_paths(config["data_root"], config, "ETH", "test")
    assert len(paths) == 1
    assert paths[0].as_posix().endswith(f"ETH-M/{config['condition']}/data_test.pkl")
    assert paths[0].is_file()


def test_missing_dataset_exposes_source_provenance():
    from src.datamodule.trajimpute_dataset import TrajImputeDataset

    dataset = TrajImputeDataset(
        "/home/lbh/TrajImpute/dataset/TrajImpute", "ETH-M", "Easy", "test"
    )

    assert dataset.source_scenes == ("ETH-M",)
    assert dataset.source_files == [
        "/home/lbh/TrajImpute/dataset/TrajImpute/ETH-M/Easy/data_test.pkl"
    ]
