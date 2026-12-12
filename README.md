# GAST-PF

GAST-PF 是面向**缺失历史直接未来预测**的研究代码库，核心方法为 **GAST**。正式实验为 `Clean / Easy / Hard` 三条件矩阵：`Clean` 使用 canonical ETH/UCY leave-one-scene-out（LOO）完整历史数据作参照，`Easy / Hard` 使用 TrajImpute 官方 release 的对应缺失构造模式；三条件均为 direct 预测（不使用外部插补器）。旧 TrajGap-Bench / Mixed 结果仅作历史归档，不作为正式协议或论文贡献。

| 项目 | 说明 |
|---|---|
| 方法 | `GAST`（Gap-Aware Spatio-Temporal Pedestrian Forecaster） |
| 论文题目 | GAST：基于观测先验的时空缺失感知的行人轨迹预测 |
| 数据集 | TrajImpute 官方 release 的 Easy / Hard；canonical ETH/UCY Clean LOO 作完整历史参照 |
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

锚点条件化解码与轨迹级模式排序是 GAST 的内置设计。当前仓库实现 GAST 及其**单因素结构消融**，见下表；正式 Clean/Easy/Hard 统一 runner、direct 评估器与结果汇总均已就位（见「训练与评估」）。

| `--variant` | 关闭的组件 |
|---|---|
| `GAST` | —（完整方法） |
| `GAST-no-interaction-bias` | 逐帧几何偏置 |
| `GAST-no-source-filter` | 源资格掩码 |
| `GAST-no-state-strength-modulation` | Mamba 输入强度调制 |
| `GAST-content-only-history-aggregation` | 历史聚合中的强度加权 |
| `GAST-no-goal-guidance` | 终点引导分支 |
| `GAST-no-anchoring` | 末次有效观测锚点状态 |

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

缺失历史数据位于 `/home/lbh/TrajImpute/dataset/TrajImpute`，官方 release 覆盖 ETH-M、HOTEL-M、UNIV-M、ZARA1-M、ZARA2-M 五个场景及 Easy/Hard 的 train/val/test 划分；Easy 与 Hard 分别训练、验证和测试，不使用 Mixed 合并训练。Clean 参照使用独立的 canonical ETH/UCY LOO pkl，根目录为 `/home/lbh/datasets/trajectory_prediction/eth_ucy/original`，场景名为 ETH/HOTEL/UNIV/ZARA1/ZARA2（不带 `-M` 后缀）。

`direct` 表示模型直接使用带缺失掩码的历史进行预测，不使用外部插补，也不用未来真值填补历史。TrajGap-Bench 及其 Mixed 结果只保留在 [历史归档](docs/archive/trajgap/README.md) 中。

## 训练与评估

统一入口为 `scripts/训练与评估/run_trajimpute_experiments.py`，按 `--protocol clean|easy|hard` 分别训练、验证选点与测试；每个场景独立从头训练，使用 `K=20`，并按最终预测头验证指标 `val_new_minFDE20` 选 checkpoint，每个实验写入独立 manifest。

```bash
# 正式实验：三条件矩阵（Clean / Easy / Hard 各跑一次）
PYTHONNOUSERSITE=1 PYTHONPATH=. python scripts/训练与评估/run_trajimpute_experiments.py \
    --protocol easy --variant GAST \
    --scenes ETH HOTEL UNIV ZARA1 ZARA2 \
    --seed 2024 --gpu 2 \
    --output-root outputs/gast_conditions_easy

# Clean 条件（canonical ETH/UCY LOO）：改 --protocol clean 即可，数据根目录默认指向
#   /home/lbh/datasets/trajectory_prediction/eth_ucy/original
# Hard 条件：改 --protocol hard，数据来自 TrajImpute 官方 release 的 hard 缺失构造

# 消融：换 --variant 即可，如 --variant GAST-no-source-filter
# smoke 试跑：加 --smoke，默认只跑 2 个 batch（--limit-batches 控制）
```

评估与汇总：

```bash
# 逐场景 direct 评估（runner 内部已自动调用；单独重跑时用）
python scripts/结果分析/evaluate_trajimpute_direct.py \
    --data-root /home/lbh/TrajImpute/dataset/TrajImpute \
    --scene ETH-M --difficulty Easy --condition Easy --protocol easy \
    --split test --variant GAST --K 20 --seed 2024 \
    --checkpoint <path/to/checkpoint.ckpt> \
    --output-root <output_dir>

# 结果汇总（Clean/Easy/Hard 矩阵）
python scripts/结果分析/summarize_trajimpute.py --root outputs/gast_conditions

# 通用 checkpoint 评估
python eval.py checkpoint='/path/to/ckpt' test=true
```

`Clean / Easy / Hard` 三条件的数据来源与训练条件不同（Clean 为 canonical ETH/UCY LOO，Easy/Hard 为官方 TrajImpute release 的缺失构造模式），结果矩阵并列展示但不可混读，也不合并排名。checkpoint 文件名含 `=`（如 `epoch=73.ckpt`）时 Hydra override 需整体加引号。

## 目录结构

```text
conf/                 Hydra 配置（config_clean.yaml 为 Clean 主配置；支持 Clean/Easy/Hard 三条件）
src/model/            TrajectoryForecaster、loss 与 LightningModule
src/model/layers/     observation_aware_encoder.py（观测先验、逐帧交互建模、强度加权时序聚合）
                      gap_aware_anchor_decoder.py（缺失感知锚点解码器）
                      mamba/mamba_block.py（因果 Mamba 块）
src/datamodule/       TrajImpute 官方 release 数据管线、Clean LOO 数据模块（ethucy_clean_*）与历史 TrajGap 兼容适配器
src/evaluation/       direct 评估器（无未来泄漏，仅报 minADE/minFDE）
src/metrics/          minADE / minFDE / MR
src/utils/            Laplace NLL（旧实验兼容）、优化器、梯度监控
scripts/              训练与评估 / 结果分析 / 审计与校验
tests/                数据集、编码器、解码器、loss 与优化器契约单元测试
docs/                 研究方案、实验设计与计划、数据审计、文献与图；archive/trajgap/ 为历史归档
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

下表采用 TrajImpute 论文（NeurIPS 2024 D&B）的对比实验格式，报告 Clean / Easy / Hard 三条件下各方法的 `minADE20/minFDE20`（米，越低越好）。前六列为 TrajImpute 官方论文报告的基线结果；`MoFlow` 的 Clean 为原论文 Table 1 报告值（ETH-UCY LOO），Easy/Hard 为本项目在 SAITS 插补历史上重训的结果（impute-then-predict）；`GAST (ours)` 为本文方法，`--` 表示对应实验尚未完成，将随训练推进持续更新。

| 场景 | 条件 | GraphTern | LBEBM-ET | SGCN-ET | EQmotion | TUTR | GPGraph | MoFlow | GAST (ours) |
|---|---|---|---|---|---|---|---|---|---|
| ETH | Clean | 0.42/0.58 | 0.36/**0.53** | 0.36/0.57 | 0.40/0.61 | 0.40/0.61 | 0.43/0.63 | 0.40/0.57 | **0.34**/**0.53** |
| ETH | Easy-impute | 0.77/0.74 | **0.37**/**0.55** | 0.42/0.71 | 0.46/0.62 | 0.54/0.73 | 0.45/0.75 | 0.49/0.70 | 0.46/0.72 |
| ETH | Hard-impute | 0.78/0.77 | 0.85/1.07 | 1.07/1.44 | **0.47**/**0.63** | 1.12/1.53 | 0.92/0.93 | 0.97/1.24 | 0.70/0.96 |
| Hotel | Clean | 0.14/0.23 | 0.12/0.19 | 0.13/0.21 | 0.12/0.18 | **0.11**/0.18 | 0.18/0.30 | **0.11**/**0.17** | 0.13/0.20 |
| Hotel | Easy-impute | 0.15/0.25 | **0.13**/**0.20** | 0.14/0.23 | 0.65/0.68 | 1.31/1.66 | 0.19/0.31 | 0.26/0.38 | 0.14/0.22 |
| Hotel | Hard-impute | 1.68/1.42 | 3.31/4.13 | 3.21/3.92 | 0.72/0.74 | 3.36/3.95 | 1.89/1.70 | 0.59/0.84 | **0.39**/**0.59** |
| UNV | Clean | 0.26/0.45 | 0.24/0.43 | 0.24/0.43 | 0.23/0.43 | 0.23/0.42 | 0.24/0.42 | 0.23/0.39 | **0.18**/**0.29** |
| UNV | Easy-impute | 0.27/0.47 | 0.30/0.51 | 0.29/0.51 | 0.37/0.61 | 0.31/0.49 | **0.25**/0.44 | 0.28/0.47 | **0.25**/**0.43** |
| UNV | Hard-impute | 0.50/0.51 | 0.64/1.01 | 0.77/1.21 | **0.39**/0.70 | 0.59/0.85 | 0.53/**0.50** | 0.52/0.80 | 0.44/0.67 |
| ZARA1 | Clean | 0.21/0.37 | 0.19/0.33 | 0.20/0.35 | 0.18/0.32 | 0.18/0.34 | 0.17/0.31 | **0.15**/**0.26** | 0.16/0.28 |
| ZARA1 | Easy-impute | 0.22/0.38 | 0.20/0.35 | 0.22/0.38 | 0.27/0.43 | 0.24/0.41 | **0.18**/**0.32** | 0.19/0.33 | 0.20/0.34 |
| ZARA1 | Hard-impute | 0.96/1.25 | 0.37/0.60 | 0.61/0.97 | **0.28**/**0.44** | 0.50/0.77 | 0.58/0.45 | 0.35/0.52 | 0.34/0.52 |
| ZARA2 | Clean | 0.17/0.29 | 0.14/0.24 | 0.15/0.26 | 0.13/0.23 | 0.13/0.25 | 0.15/0.29 | 0.12/0.22 | **0.11**/**0.18** |
| ZARA2 | Easy-impute | 0.18/0.30 | 0.16/0.27 | 0.17/0.29 | 0.36/0.54 | 0.25/0.37 | 0.29/0.30 | **0.14**/**0.24** | 0.15/0.26 |
| ZARA2 | Hard-impute | 0.37/0.44 | 0.27/0.43 | 0.41/0.63 | 0.37/0.55 | 0.33/0.50 | 0.36/**0.34** | **0.25**/0.37 | **0.25**/0.38 |

**口径说明**

- 每行对 ADE 与 FDE 分别排名：**加粗**为该指标最优；数值相同者并列加粗。`--` 表示实验尚未完成。
- 条件定义：Clean 为完整历史（GAST 侧为 canonical ETH/UCY LOO）；Easy-impute 为 `0≤missing≤4`；Hard-impute 为 `4≤missing≤7`。
- 指标为 `K=20` 候选轨迹上的 minADE20 / minFDE20（米，越低越好）。
- 本表由 `scripts/结果分析/gen_readme_comparison.py` 生成；GAST 实验完成后重新运行该脚本即可刷新表格。

### 多种子结果（seed 2024 / 2025 / 2026）

三个独立随机种子在 Clean / Easy / Hard 三条件下均完成全部五个场景，宏平均 `minADE20/minFDE20`（米，越低越好）如下：

| 种子 | Clean | Easy | Hard |
|---|---|---|---|
| seed 2024 | **0.1837 / 0.2958** | 0.2398 / 0.3935 | 0.4242 / 0.6250 |
| seed 2025 | 0.1833 / **0.2900** | 0.2461 / 0.4117 | 0.4363 / 0.6429 |
| seed 2026 | 0.1963 / 0.3190 | **0.2437 / 0.4032** | **0.4188 / 0.6170** |
| **三均值** | **0.1878 / 0.3016** | **0.2432 / 0.4028** | **0.4264 / 0.6283** |

种子稳定性（三场景极差）：

| 条件 | ADE 均值 | ADE 极差 | FDE 均值 | FDE 极差 |
|---|---:|---:|---:|---:|
| Clean | 0.1878 | 7.1% | 0.3016 | 10.0% |
| Easy | 0.2432 | 2.6% | 0.4028 | 4.6% |
| Hard | 0.4264 | 4.2% | 0.6283 | 4.2% |

- easy/hard 的种子间波动均小于 5%，结果稳定；clean 波动略大（FDE 10%），主要来自 seed 2026（0.3190）。
- 退化趋势清晰：Clean → Easy（FDE +34%）→ Hard（FDE +108%）。
- 上表的 `GAST (ours)` 列展示 seed 2024 的逐场景结果；完整多种子产物位于 `outputs/formal_gast_seed2024_gpu2/` 与 `outputs/formal_gast_seed{2025,2026}_multigpu/`。

## 方法名称

```text
GAST = Gap-Aware Spatio-Temporal Pedestrian Forecaster
中文：缺失间隔感知时空行人轨迹预测模型
GAST 为完整方法唯一名称；缺失感知锚点解码与轨迹级模式排序属于其内置设计
TrajImpute 是官方数据来源；本文正式实验条件为 Clean / Easy / Hard direct
`GAST-PF` 是代码仓库名；本文方法统一称为 GAST
```

致谢：[mamba-ssm](https://github.com/state-spaces/mamba)、[Forecast-MAE](https://github.com/jchengai/forecast-mae)、[StreamPETR](https://github.com/exiawsh/StreamPETR)
