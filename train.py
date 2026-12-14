import json
import os
import sys
from pathlib import Path

import hydra
import pytorch_lightning as pl
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger

import torch

# TF32（RTX 5880 Ada 张量核心，PyTorch warning 提示）。只影响新启动的进程；
# bf16 AMP 训练下数值影响局限于 autocast 外的 fp32 matmul。
torch.set_float32_matmul_precision("high")


def optimizer_signature(
    trainer,  # Lightning Trainer，提供配置完成后的优化器参数组。
    module,  # 已实例化的 Lightning 模型，用于读取参数名称和形状。
):
    """Named optimizer signature: group order, decay policy and tensor shapes."""
    # 参数对象 id 到参数名称的映射，用于把优化器中的张量还原成可读名称。
    name_by_id = {id(parameter): name for name, parameter in module.named_parameters()}
    signature = []  # 保存每个优化器参数组的结构签名。
    for group in trainer.optimizers[0].param_groups:  # 逐个读取第一个优化器的参数组。
        signature.append({
            "weight_decay": float(group["weight_decay"]),  # 当前参数组的权重衰减系数。
            "parameters": [
                {
                    "name": name_by_id[id(parameter)],  # 参数在模型中的完整名称。
                    "shape": list(parameter.shape),  # 参数张量的形状。
                }
                for parameter in group["params"]  # 当前参数组中的每个可训练参数。
            ],
        })
    return signature  # 返回用于恢复/续训一致性校验的签名。


class RunContractCallback(pl.Callback):
    """Stamp the run contract and optimizer signature into every checkpoint.

    The runner refuses to resume any checkpoint whose stamped contract differs
    from the current experiment, so a historical run can never be resumed as a
    different model, protocol, optimizer policy or checkpoint monitor.
    """

    def __init__(self, manifest_path):  # manifest_path：本次实验契约 JSON 文件路径。
        self.manifest_path = Path(manifest_path)  # 本次运行契约 manifest 文件的路径。

    def _manifest(self):
        manifest_text = self.manifest_path.read_text()  # 读取 manifest 的原始 JSON 文本。
        manifest = json.loads(manifest_text)  # 将 JSON 文本解析为 Python 字典。
        return manifest  # 返回当前运行的契约配置。

    def on_fit_start(self, trainer, pl_module):  # trainer：训练器；pl_module：当前 Lightning 模型。
        # Lightning configures optimizers during setup; when they are already
        # available, fail fast on any drift between the live model and the
        # manifest this run was launched with.
        if not getattr(trainer, "optimizers", None):
            return
        self._verify_signature(trainer, pl_module)

    def _verify_signature(self, trainer, pl_module):  # 比较运行时优化器与 manifest 中的签名。
        manifest = self._manifest()  # 读取当前实验保存的运行契约。
        expected = manifest.get("optimizer_signature")  # manifest 中记录的预期优化器签名。
        actual = optimizer_signature(trainer, pl_module)  # 根据当前模型/优化器生成实际签名。
        if actual != expected:
            raise RuntimeError(
                "run contract mismatch: live optimizer parameter names/order/shapes "
                "differ from the manifest this run was launched with"
            )

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):  # checkpoint：即将保存的检查点字典。
        self._verify_signature(trainer, pl_module)  # 保存前再次确认模型与运行契约一致。
        manifest = self._manifest()  # 读取本次运行的完整契约。
        checkpoint["trajgap_run_contract"] = manifest["resume_contract"]  # 写入续训契约。
        checkpoint["trajgap_optimizer_signature"] = manifest["optimizer_signature"]  # 写入优化器签名。


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(conf):  # conf：Hydra 解析后的本次实验配置。
    # conf 是 Hydra 根据 conf/config.yaml 合并得到的完整实验配置对象。
    pl.seed_everything(conf.seed, workers=True)  # 固定随机种子，并为 DataLoader worker 设置种子。
    output_dir = HydraConfig.get().runtime.output_dir  # Hydra 为本次运行生成的输出目录。

    logger = CSVLogger(save_dir=output_dir, name="logs")  # 将训练指标写入 output_dir/logs。

    callbacks = [  # Lightning 训练期间执行的回调列表。
        ModelCheckpoint(
            dirpath=os.path.join(output_dir, "checkpoints"),  # checkpoint 保存目录。
            filename="{epoch}",  # checkpoint 文件名模板，包含 epoch 编号。
            monitor=f"{conf.monitor}",  # 用于选择最佳模型的监控指标名称。
            mode="min",  # 监控指标越小越好。
            save_top_k=conf.save_top_k,  # 保留指标最优的 checkpoint 数量。
            save_last=True,  # 额外保存最后一个训练状态。
        ),
        LearningRateMonitor(logging_interval="epoch"),  # 每个 epoch 记录学习率。
    ]
    # 可选的运行契约文件路径；没有该配置时不启用契约回调。
    run_manifest_path = conf.get("run_manifest_path", None) if hasattr(conf, "get") else None
    if run_manifest_path:
        callbacks.append(RunContractCallback(run_manifest_path))  # 加入续训一致性校验回调。

    # 梯度范数监控：默认每 50 个 step 采样一次，按 epoch 平均写入 metrics.csv。
    # GRAD_LOG_EVERY_N_STEPS=0 可完全关闭（零开销）。
    grad_every = int(os.environ.get("GRAD_LOG_EVERY_N_STEPS", "50"))  # 梯度监控采样间隔；0 表示关闭。
    if grad_every > 0:
        from src.utils.grad_monitor import GradientNormMonitor
        callbacks.append(GradientNormMonitor(every_n_steps=grad_every))  # 加入梯度范数监控回调。

    trainer = pl.Trainer(
        logger=logger,  # 训练日志记录器。
        gradient_clip_val=conf.gradient_clip_val,  # 梯度裁剪阈值。
        gradient_clip_algorithm=conf.gradient_clip_algorithm,  # 梯度裁剪算法。
        max_epochs=conf.epochs,  # 最大训练 epoch 数。
        accelerator="gpu",  # 使用 GPU 加速。
        devices=conf.gpus,  # 使用的 GPU 数量或设备列表。
        strategy="auto",  # 由 Lightning 自动选择训练策略。
        callbacks=callbacks,  # 注册 checkpoint、学习率等回调。
        limit_train_batches=conf.limit_train_batches,  # 每个 epoch 使用的训练批次数限制。
        limit_val_batches=conf.limit_val_batches,  # 每个验证阶段使用的验证批次数限制。
        sync_batchnorm=conf.sync_bn,  # 是否在多卡间同步 BatchNorm 统计量。
        precision=conf.precision,  # 训练数值精度，如 32 或混合精度。
    )

    model = instantiate(conf.model.target)  # 按 Hydra 配置实例化 Lightning 模型。
    os.system('cp -a %s %s' % ('conf', output_dir))  # 复制配置目录，保存本次实验的配置快照。
    os.system('cp -a %s %s' % ('src', output_dir))  # 复制源码目录，保存本次实验的代码快照。
    with open(f'{output_dir}/model.txt', 'w') as f:
        original_stdout = sys.stdout  # 暂存终端标准输出对象。
        sys.stdout = f  # 临时把标准输出重定向到模型结构文件。
        print(model)  # 将模型结构写入 model.txt。
        sys.stdout = original_stdout  # 恢复终端标准输出。
    datamodule = instantiate(conf.datamodule.target)  # 按配置实例化数据模块。
    trainer.fit(model, datamodule, ckpt_path=conf.checkpoint)  # 训练；可从指定 checkpoint 续训。
    # 验证必须显式加载 runner 选中的 best checkpoint；直接验证内存权重会给出
    # 与最终选点不一致的“最后 epoch”结果，容易被误读为最佳模型指标。
    trainer.validate(
        model,
        datamodule.val_dataloader(),  # 构造验证 DataLoader。
        ckpt_path="best",  # 显式加载 checkpoint 回调选出的最佳模型。
    )


if __name__ == "__main__":
    main()
