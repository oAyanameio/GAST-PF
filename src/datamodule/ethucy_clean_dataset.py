"""Canonical ETH/UCY complete-history LOO data for GAST."""

from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from .trajimpute_dataset import build_sample

CLEAN_SCENES = ("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2")
CLEAN_FOLDS = CLEAN_SCENES
FOLD_DIRS = {scene: scene.lower() for scene in CLEAN_SCENES}
SPLITS = ("train", "val", "test")
EXPECTED_TEST_COUNTS = {
    "ETH": 181,
    "HOTEL": 1053,
    "UNIV": 24334,
    "ZARA1": 2253,
    "ZARA2": 5833,
}
CANONICAL_CLEAN_ROOT = "/home/lbh/datasets/trajectory_prediction/eth_ucy/original"


class EthUcyCleanDataset(Dataset):
    """Read raw ETH/UCY scene pkls as a five-fold LOO dataset.

    For each held-out fold, train and validation concatenate the corresponding
    in-scene split from the other four scenes. Test uses only the held-out
    scene's test pkl. The raw pkl files are complete-history ETH/UCY data;
    no Easy/Hard samples or derived window cache is used here.
    """

    def __init__(self, data_root, fold, split, obs_len=8, pred_len=12):
        if fold not in CLEAN_FOLDS:
            raise ValueError(f"unknown Clean fold {fold!r}; expected {CLEAN_FOLDS}")
        if split not in SPLITS:
            raise ValueError(f"unknown Clean split {split!r}; expected {SPLITS}")
        self.data_root = Path(data_root).expanduser().resolve()
        self.fold = fold
        self.scene = fold
        self.split = split
        self.condition = "Clean"
        self.difficulty = "Clean"
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.source_scenes = (fold,) if split == "test" else tuple(
            scene for scene in CLEAN_SCENES if scene != fold
        )
        self.source_files = []
        self._sources = []
        self.samples = []
        self.sample_metadata = []
        expected_length = self.obs_len + self.pred_len

        for scene in self.source_scenes:
            scene_dir = FOLD_DIRS[scene]
            path = self.data_root / scene_dir / f"{scene_dir}_{split}.pkl"
            if not path.is_file():
                raise FileNotFoundError(f"canonical Clean split not found: {path}")
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            if not isinstance(payload, dict) or not {"traj", "seq_start_end"}.issubset(payload):
                raise ValueError(f"invalid canonical ETH/UCY pickle schema: {path}")

            trajectories = torch.from_numpy(
                np.ascontiguousarray(payload["traj"])
            ).float()
            if trajectories.ndim != 3 or tuple(trajectories.shape[1:]) != (
                expected_length,
                2,
            ):
                raise ValueError(
                    f"{path}: traj shape {tuple(trajectories.shape)} "
                    f"must be [N,{expected_length},2]"
                )
            if not torch.isfinite(trajectories).all():
                raise ValueError(f"{path}: canonical Clean contains non-finite coordinates")

            groups = [(int(start), int(end)) for start, end in payload["seq_start_end"]]
            self._validate_groups(path, groups, len(trajectories))
            if "num_peds_in_seq" in payload:
                counts = [int(value) for value in payload["num_peds_in_seq"]]
                if counts != [end - start for start, end in groups]:
                    raise ValueError(f"{path}: num_peds_in_seq disagrees with seq_start_end")

            source_index = len(self._sources)
            self._sources.append({
                "scene": scene,
                "path": path,
                "trajectories": trajectories,
                "groups": groups,
            })
            self.source_files.append(str(path))
            for sequence_index, (start, end) in enumerate(groups):
                for focal_row in range(start, end):
                    self.samples.append((source_index, sequence_index, start, end, focal_row))
                    self.sample_metadata.append({
                        "condition": "Clean",
                        "scene": scene,
                        "fold": fold,
                        "split": split,
                        "sample_index": focal_row,
                        "missing_count": 0,
                    })

        if split == "test" and len(self.samples) != EXPECTED_TEST_COUNTS[fold]:
            raise ValueError(
                f"{fold} canonical test count {len(self.samples)} != "
                f"expected {EXPECTED_TEST_COUNTS[fold]}"
            )
        self._sample_cache = {}
        print(
            f"EthUcyCleanDataset fold={fold} split={split}: {len(self.samples)} "
            f"focal samples from {len(self.source_scenes)} source scenes",
            flush=True,
        )

    @staticmethod
    def _validate_groups(path, groups, n_rows):
        if not groups:
            raise ValueError(f"{path}: empty seq_start_end")
        cursor = 0
        for start, end in groups:
            if start != cursor or end <= start:
                raise ValueError(
                    f"{path}: seq_start_end is not a contiguous partition at "
                    f"({start},{end}), expected start {cursor}"
                )
            cursor = end
        if cursor != n_rows:
            raise ValueError(f"{path}: seq_start_end ends at {cursor}, but traj has {n_rows} rows")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        cached = self._sample_cache.get(index)
        if cached is not None:
            return cached
        source_index, sequence_index, start, end, focal_row = self.samples[index]
        source = self._sources[source_index]
        block = source["trajectories"][start:end]
        focal_local = focal_row - start
        order = [focal_local] + [i for i in range(end - start) if i != focal_local]
        block = block[order]
        n_actors = len(order)
        sample = build_sample(
            block[:, :self.obs_len],
            block[:, self.obs_len:],
            torch.ones((n_actors, self.obs_len), dtype=torch.bool),
            scene_id=f"{source['scene']}-Clean-{self.split}-seq_{sequence_index}",
            track_id=focal_row,
            obs_len=self.obs_len,
            pred_len=self.pred_len,
        )
        sample["condition"] = "Clean"
        sample["source_scene"] = source["scene"]
        sample["held_out_scene"] = self.fold
        sample["seq_index"] = sequence_index
        sample["num_actors"] = n_actors
        self._sample_cache[index] = sample
        return sample
