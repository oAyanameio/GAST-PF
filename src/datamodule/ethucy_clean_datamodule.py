"""Lightning DataModule for canonical ETH/UCY Clean LOO folds."""

from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

from .ethucy_clean_dataset import EthUcyCleanDataset
from .trajimpute_dataset import trajimpute_collate_fn


class EthUcyCleanDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: str,  # ETH/UCY 数据集根目录
        fold: str,  # 留一法评测折：指定测试场景/划分，具体名称由数据集实现定义
        obs_len: int = 8,  # 输入历史轨迹帧数
        pred_len: int = 12,  # 需要预测的未来轨迹帧数
        train_batch_size: int = 64,  # 训练 DataLoader 的批大小
        val_batch_size: int = 64,  # 验证 DataLoader 的批大小
        test_batch_size: int = 64,  # 测试 DataLoader 的批大小
        num_workers: int = 4,  # 并行加载数据的 worker 进程数；0 表示主进程加载
        pin_memory: bool = True,  # 是否锁页内存，以优化向 GPU 传输数据
        test: bool = False,  # True 时 setup 只创建测试集，否则创建训练集和验证集
    ):
        super().__init__()
        self.data_root = data_root  # 保存数据集根目录，供 setup 构造数据集
        self.fold = fold  # 保存当前留一法评测折
        self.obs_len = obs_len  # 保存历史观测帧数
        self.pred_len = pred_len  # 保存未来预测帧数
        self.train_batch_size = train_batch_size  # 保存训练批大小
        self.val_batch_size = val_batch_size  # 保存验证批大小
        self.test_batch_size = test_batch_size  # 保存测试批大小
        self.num_workers = num_workers  # 保存数据加载 worker 数
        self.pin_memory = pin_memory  # 保存是否启用锁页内存
        self.test = test  # 保存是否只运行测试集流程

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
