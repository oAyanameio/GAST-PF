import pytorch_lightning as pl
import torch
import torch.nn as nn
from torchmetrics import MetricCollection
from src.metrics import minADE, minFDE
from src.utils.optim import WarmupCosLR
from .trajectory_forecaster import TrajectoryForecaster
from .trajectory_loss import trajectory_regression_loss


class ForecastingLightningModule(pl.LightningModule):
    def __init__(
        self,
        model: dict,  # 模型配置字典；type 指定模型类，其余键作为模型构造参数
        pretrained_weights: str = None,  # 预训练权重/检查点路径；None 表示不加载
        lr: float = 1e-3,  # AdamW 的初始学习率
        warmup_epochs: int = 10,  # 学习率预热轮数
        epochs: int = 60,  # 训练总轮数，传给学习率调度器
        weight_decay: float = 1e-4,  # AdamW 权重衰减系数（decay 参数组使用）
    ) -> None:
        super().__init__()
        self.warmup_epochs = warmup_epochs  # 保存预热轮数，供学习率调度器使用
        self.epochs = epochs  # 保存训练总轮数，供学习率调度器使用
        self.lr = lr  # 保存初始学习率，供 AdamW 和调度器使用
        self.weight_decay = weight_decay  # 保存权重衰减系数，供 AdamW 参数组使用
        self.save_hyperparameters()

        model_type = model.pop('type')  # 从配置字典取出模型类型，并从其余参数中移除。

        self.net = self.get_model(model_type)(**model)  # 根据类型创建底层轨迹预测网络。

        if pretrained_weights is not None:  # 若指定路径，则载入预训练网络参数。
            self.net.load_from_checkpoint(pretrained_weights)  # 从 checkpoint 恢复底层网络。
            print('Pretrained weights have been loaded.')

        num_modes = model.get('num_modes', 6)  # 读取多模态轨迹数量，缺省为 6。

        metrics = MetricCollection(  # 创建一组验证指标。
            {
                f"minADE{num_modes}": minADE(k=num_modes),
                f"minFDE{num_modes}": minFDE(k=num_modes),
            }
        )
        self.val_metrics = metrics.clone(prefix="val_")  # 标准验证指标，名称带 val_ 前缀。
        self.val_metrics_new = metrics.clone(prefix="val_new_")  # 新分支验证指标，名称带 val_new_ 前缀。

    def get_model(self, model_type):  # 根据模型类型字符串返回对应模型类。
        model_dict = {
            'TrajectoryForecaster': TrajectoryForecaster,  # 配置名到模型类的映射。
        }
        assert model_type in model_dict, f"Unknown model type: {model_type}"  # 防止配置写错模型名。
        return model_dict[model_type]  # 返回选中的模型类。

    def forward(self, data):  # data：数据模块 collate 后的批次字典。
        return self.net(data)  # 将批次交给底层 TrajectoryForecaster。

    def _cal_loss_trajectory_regression(self, out, data, tag=''):  # 计算轨迹回归损失。
        return trajectory_regression_loss(
            out=out,  # 模型前向输出，包含候选轨迹和辅助预测。
            data=data,  # 当前批次的真实目标与掩码。
            others_loss_weight=self.net.others_loss_weight,  # 邻居辅助损失权重。
            tag=tag,  # 指标名称前缀。
        )

    def cal_loss(self, out, data, tag=''):  # 对外统一的损失计算入口。
        return self._cal_loss_trajectory_regression(out, data, tag=tag)

    def training_step(self, data, batch_idx):  # Lightning 单个训练批次的执行函数。
        out = self(data)  # 前向推理得到预测结果。
        loss, loss_dict = self.cal_loss(out, data)  # 计算总损失及可记录的分项损失。

        for k, v in loss_dict.items():  # 逐个记录损失名称和值。
            self.log(
                f"train/{k}",  # 在日志中加入 train/ 前缀。
                v,  # 当前损失或统计量的张量值。
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=False,  # 单卡无 all-reduce；多卡再改回 True
            )

        return loss

    def validation_step(self, data, batch_idx):  # Lightning 单个验证批次的执行函数。
        out = self(data)  # 前向计算验证集预测。
        _, loss_dict = self.cal_loss(out, data)  # 计算验证损失（此处只使用其副作用/兼容性）。
        metrics = self.val_metrics(out, data['target'][:, 0])  # 计算 focal 行人的 ADE/FDE 指标。
        if out['new_y_hat'] is not None:  # 若模型提供新解码分支，则同步评估该分支。
            out['y_hat'] = out['new_y_hat']  # 将新分支轨迹作为统一评估输入。
            out['pi'] = out['new_pi']  # 将新分支模式分数作为统一评估输入。
            metrics_new = self.val_metrics_new(out, data['target'][:, 0])  # 计算新分支指标。

        self.log_dict(
            metrics,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=True,
        )
        if out['new_y_hat'] is not None:
            self.log_dict(
                metrics_new,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
                sync_dist=True,
            )

    def on_test_start(self) -> None:  # 测试阶段开始时创建测试指标集合。
        self.test_metrics = self.val_metrics.clone(prefix="test_")  # 复用指标定义并改用 test_ 前缀。

    def test_step(self, data, batch_idx) -> None:  # Lightning 单个测试批次的执行函数。
        out = self(data)  # 前向计算测试集预测。
        if out['new_y_hat'] is not None:  # 若有新分支，则用新分支进行测试。
            out['y_hat'] = out['new_y_hat']  # 替换统一轨迹字段。
            out['pi'] = out['new_pi']  # 替换统一模式分数字段。
        metrics = self.test_metrics(out, data['target'][:, 0])  # 计算测试 ADE/FDE。
        self.log_dict(
            metrics,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=1,
        )

    def on_test_end(self) -> None:  # 测试阶段结束时汇总并打印指标。
        print("TEST METRICS:", self.test_metrics.compute())  # compute() 返回整个测试集的累计结果。

    def configure_optimizers(self):  # 创建优化器和学习率调度器。
        # Enumerate module-local parameters so custom mixer/RMSNorm weights
        # are covered even when they are not in the standard decay whitelist.
        decay = set()  # 需要应用 weight decay 的参数名称集合。
        no_decay = set()  # 不应用 weight decay 的参数名称集合。
        whitelist_weight_modules = (  # 允许对 weight 做衰减的标准层类型。
            nn.Linear,
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            nn.MultiheadAttention,
            nn.LSTM,
            nn.GRU,
        )
        for module_name, module in self.named_modules():  # 遍历当前 Lightning 模块及所有子模块。
            for param_name, param in module.named_parameters(recurse=False):  # 只处理当前模块直接持有的参数。
                if not param.requires_grad:  # 冻结参数不参与优化器。
                    continue
                full_param_name = (  # 拼接参数在整个模型中的完整名称。
                    "%s.%s" % (module_name, param_name) if module_name else param_name
                )
                if "bias" in param_name:  # 偏置参数不做权重衰减。
                    no_decay.add(full_param_name)
                elif "weight" in param_name:  # 权重根据所在层类型决定是否衰减。
                    if isinstance(module, whitelist_weight_modules):  # 标准线性/卷积/循环层权重。
                        decay.add(full_param_name)
                    else:
                        # Custom mixers/RMSNorms are not all covered by the
                        # module lists; trainable weights must never be omitted.
                        no_decay.add(full_param_name)
                elif not ("weight" in param_name or "bias" in param_name):  # 其他可训练参数也纳入优化器，不做衰减。
                    no_decay.add(full_param_name)
        param_dict = {  # 完整参数名到 Parameter 对象的映射，供构造优化器参数组。
            param_name: param for param_name, param in self.named_parameters()
        }
        inter_params = decay & no_decay  # 同时落入两组的参数，属于分组冲突。
        union_params = decay | no_decay  # 两组参数名称的合集。
        if inter_params:
            raise RuntimeError(
                f"AdamW parameter groups overlap: {sorted(inter_params)}"
            )
        trainable_params = {  # 当前模型中所有需要训练的参数名称。
            name for name, param in self.named_parameters() if param.requires_grad
        }
        if union_params != trainable_params:  # 确保每个可训练参数恰好进入一个参数组。
            raise RuntimeError(
                "AdamW parameter groups must cover every trainable parameter exactly once; "
                f"missing={sorted(trainable_params - union_params)}, "
                f"unexpected={sorted(union_params - trainable_params)}"
            )

        optim_groups = [  # AdamW 的两个参数组：衰减组与非衰减组。
            {
                "params": [
                    param_dict[param_name] for param_name in sorted(list(decay))  # 按名称排序，保证组内顺序稳定。
                ],
                "weight_decay": self.weight_decay,  # 衰减组使用配置的系数。
            },
            {
                "params": [
                    param_dict[param_name] for param_name in sorted(list(no_decay))  # 稳定顺序的非衰减参数。
                ],
                "weight_decay": 0.0,  # 明确关闭这一组的权重衰减。
            },
        ]

        optimizer = torch.optim.AdamW(  # 使用 AdamW 更新模型参数。
            optim_groups, lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = WarmupCosLR(  # 创建带预热阶段的余弦学习率调度器。
            optimizer=optimizer,  # 调度器要调整的优化器。
            lr=self.lr,  # 学习率峰值。
            min_lr=1e-5,  # 调度结束时的最小学习率。
            warmup_epochs=self.warmup_epochs,  # 预热持续的 epoch 数。
            epochs=self.epochs,  # 总调度周期。
        )
        return [optimizer], [scheduler]  # Lightning 需要的优化器/调度器列表。
