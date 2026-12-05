"""Lightning DataModule for canonical ETH/UCY Clean LOO folds."""

from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

from .ethucy_clean_dataset import EthUcyCleanDataset
from .trajimpute_dataset import trajimpute_collate_fn


class EthUcyCleanDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: str,
        fold: str,
        obs_len: int = 8,
        pred_len: int = 12,
        train_batch_size: int = 64,
        val_batch_size: int = 64,
        test_batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
        test: bool = False,
    ):
        super().__init__()
        self.data_root = data_root
        self.fold = fold
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.test = test

    def setup(self, stage=None):
        if self.test:
            self.test_dataset = EthUcyCleanDataset(
                self.data_root, self.fold, "test", self.obs_len, self.pred_len
            )
        else:
            self.train_dataset = EthUcyCleanDataset(
                self.data_root, self.fold, "train", self.obs_len, self.pred_len
            )
            self.val_dataset = EthUcyCleanDataset(
                self.data_root, self.fold, "val", self.obs_len, self.pred_len
            )

    def _kwargs(self):
        kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": trajimpute_collate_fn,
        }
        if self.num_workers > 0:
            kwargs.update(persistent_workers=True, prefetch_factor=2)
        return kwargs

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.train_batch_size,
            shuffle=True, **self._kwargs()
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.val_batch_size,
            shuffle=False, **self._kwargs()
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, batch_size=self.test_batch_size,
            shuffle=False, **self._kwargs()
        )
