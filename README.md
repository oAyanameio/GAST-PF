# GAST-PF

GAST-PF 是面向**缺失历史直接未来预测**的研究代码库，核心方法为 **GAST**。当前正式实验使用 TrajImpute 官方 Easy/Hard release，并计划加入 canonical ETH/UCY Clean LOO 参照；不再把 TrajGap-Bench 作为正式协议或论文贡献。

| 项目 | 说明 |
|---|---|
| 方法 | `GAST`（Gap-Aware Spatio-Temporal Pedestrian Forecaster） |
| 论文题目 | GAST：基于观测先验的时空缺失感知的行人轨迹预测 |
| 数据集 | TrajImpute 官方 release：Easy / Hard；另有 canonical ETH/UCY Clean LOO 参照 |
| 实验任务 | GAST direct prediction：直接使用缺失历史和有效性掩码，不使用外部插补器 |
| 任务 | 8 帧历史（显式缺失掩码）→ 12 帧未来，`K=20` |
| 指标 | `minADE20` / `minFDE20` |

方法与当前实验设计见 [选题与研究方案](docs/research/选题.md) 和 [TrajImpute direct 实验设计](docs/superpowers/specs/2026-12-04-trajimpute-official-direct-experiment-design.md)。

## 方法概览

GAST 由观测感知编码器（`ObservationAwareEncoder`）和缺失感知锚点解码器（`GapAwareAnchorDecoder`）组成。编码器根据有效性掩码和缺失时长构造观测先验及其强度，并把两者分别用于空间侧的源资格约束和时间侧的输入调制与历史状态聚合：

```text
GAST
├── 观测感知编码器        ObservationAwareEncoder
│   ├── 逐帧交互建模        几何偏置 + 源资格掩码的关系注意力
│   └── 观测先验强度加权的时序聚合
│       ├── 强度调制的因果 Mamba
│       └── 强度加权历史状态聚合
└── 缺失感知锚点解码器    GapAwareAnchorDecoder
    ├── 锚点状态：末次有效观测 + 实际预测间隔
    ├── 模式查询 → 场景交叉注意力 → 终点偏移
    ├── 时间条件化轨迹生成（线性路径 + 衰减残差）
    └── 基于 ADE winner 指派的 Best-of-K Regression Loss + 邻居辅助预测
```

锚点条件化解码与轨迹级模式排序是 GAST 的内置设计。当前仓库实现 GAST 及其**单因素结构消融**，见下表；正式 Clean/Easy/Hard runner 和结果汇总正在按当前实验计划迁移。

| `--variant` | 关闭的组件 |
|---|---|
| `GAST` | —（完整方法） |
| `GAST-no-interaction-bias` | 逐帧几何偏置 |
| `GAST-no-source-filter` | 源资格掩码 |
| `GAST-no-state-strength-modulation` | Mamba 输入强度调制 |
| `GAST-content-only-history-aggregation` | 历史聚合中的强度加权 |
| `GAST-no-goal-guidance` | 终点引导分支 |

## 环境安装

```bash
conda create -n gast-pf python=3.10
conda activate gast-pf
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Mamba（标准 mamba-ssm，需与本机 torch/CUDA 版本匹配）
pip install causal-conv1d
pip install mamba-ssm
```

代码使用 `mamba_ssm.modules.mamba_simple.Mamba` 与 `mamba_ssm.ops.triton.layernorm`，对应 **mamba-ssm 1.x** 的接口；2.x 把该模块改名为 `layer_norm`，直接升级会 import 失败，需同步修改导入路径。

训练与评估脚本需要 `PYTHONPATH=.`；推荐加 `PYTHONNOUSERSITE=1` 避免用户级 `~/.local` 包覆盖环境内依赖。若报 `GLIBC_2.32 not found`，说明 `selective_scan_cuda` 与系统 glibc 不匹配，需在目标机器上重新编译 `mamba-ssm`。

## 数据准备

正式缺失历史数据位于 `/home/lbh/TrajImpute/dataset/TrajImpute`。官方 release 覆盖 ETH-M、HOTEL-M、UNIV-M、ZARA1-M、ZARA2-M 五个场景及 Easy/Hard 的 train/val/test 划分。当前 direct 实验要求 Easy 与 Hard 分别训练、验证和测试，不使用 Mixed 合并训练。

`direct` 表示模型直接使用带缺失掩码的历史进行预测，不使用外部插补，也不用未来真值填补历史。TrajGap-Bench 及其 Mixed 结果只保留在 [历史归档](docs/archive/trajgap/README.md) 中。

## 训练与评估

```bash
# 单场景 Easy smoke
PYTHONPATH=. python train.py --config-name=config_missing_aware_trajimpute \
    scene=ETH-M \
    difficulty=Easy \
    train_difficulties='[Easy]' \
    val_difficulties='[Easy]' \
    hydra.run.dir=outputs/trajimpute_easy_smoke/GAST_ETH-M

# 单场景 Easy smoke。Hard 条件需将 difficulty/train_difficulties/val_difficulties 改为 Hard。
PYTHONNOUSERSITE=1 PYTHONPATH=. /home/lbh/.conda/envs/DeMo/bin/python train.py \
    --config-name=config_missing_aware_trajimpute \
    scene=ETH-M difficulty=Easy \
    train_difficulties='[Easy]' val_difficulties='[Easy]' \
    model_version=GAST \
    hydra.run.dir=outputs/trajimpute_easy_smoke/GAST_ETH-M

# 通用 checkpoint 评估
python eval.py checkpoint='/path/to/ckpt' test=true
```

上面的单场景命令只用于 smoke，不代表正式实验入口。Clean/Easy/Hard 统一 runner、direct evaluator 和结果生成器尚未完成迁移；旧 `--protocol trajgap-bench` 入口不应用于新主结果。checkpoint 文件名含 `=`（如 `epoch=73.ckpt`）时 Hydra override 需整体加引号。

## 目录结构

```text
conf/                 Hydra 配置（支持 TrajImpute Easy/Hard 单场景训练）
src/model/            TrajectoryForecaster、loss 与 LightningModule
src/model/layers/     observation_aware_encoder.py（观测先验、逐帧交互建模、强度加权时序聚合）
                      gap_aware_anchor_decoder.py（缺失感知锚点解码器）
                      mamba/mamba_block.py（因果 Mamba 块）
src/datamodule/       TrajImpute 官方 release 数据管线与历史 TrajGap 兼容适配器
src/evaluation/       direct 评估器（无未来泄漏，仅报 minADE/minFDE）
src/metrics/          minADE / minFDE / MR
src/utils/            Laplace NLL（旧实验兼容）、优化器、梯度监控
scripts/              训练与评估 / 结果分析 / 审计与校验
tests/                数据集、编码器、解码器、loss 与优化器契约单元测试
docs/                 研究方案、实验总汇总、数据审计、文献与图
outputs/              训练与评估产物（逐场景 results.json）
```

## 文档与图表

- 研究方案：`docs/research/选题.md`
- 当前实验设计：`docs/superpowers/specs/2026-12-04-trajimpute-official-direct-experiment-design.md`
- 实施计划：`docs/superpowers/plans/2026-12-04-trajimpute-official-direct-experiment-plan.md`
- 结果总索引：`docs/results/README.md`
- 数据审计：`docs/audits/trajimpute_release_审计.md`
- 历史 TrajGap 文档与结果：`docs/archive/trajgap/`
- 定性可视化：`docs/figures/trajgap_qualitative_gast/`
- 场景底图：`docs/figures/scene_maps/`

## 当前结果

新的 `Clean / Easy / Hard` direct 结果矩阵尚在迁移和验收阶段。旧 TrajGap-Bench/Mixed 数字仅保留在 [历史归档](docs/archive/trajgap/README.md)，不代表当前正式实验结果。

## 方法名称

```text
GAST = Gap-Aware Spatio-Temporal Pedestrian Forecaster
中文：缺失间隔感知时空行人轨迹预测模型
GAST 为完整方法唯一名称；缺失感知锚点解码与轨迹级模式排序属于其内置设计
TrajImpute 是官方数据来源；本文正式实验条件为 Clean / Easy / Hard direct
`GAST-PF` 是代码仓库名；本文方法统一称为 GAST
```

致谢：[mamba-ssm](https://github.com/state-spaces/mamba)、[Forecast-MAE](https://github.com/jchengai/forecast-mae)、[StreamPETR](https://github.com/exiawsh/StreamPETR)
