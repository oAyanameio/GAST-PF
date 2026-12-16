# MAST-PF

MAST-PF 是面向**缺失历史直接未来预测**的研究代码库，核心方法为 **MAST**。正式实验为 `Clean / Easy / Hard` 三条件矩阵：`Clean` 使用 canonical ETH/UCY leave-one-scene-out（LOO）完整历史数据作参照，`Easy / Hard` 使用 TrajImpute 官方 release 的对应缺失构造模式；三条件均为 direct 预测（不使用外部插补器）。旧 TrajGap-Bench / Mixed 结果仅作历史归档，不作为正式协议或论文贡献。

| 项目 | 说明 |
|---|---|
| 方法 | `MAST`（Missingness-Aware Spatio-Temporal Trajectory Prediction） |
| 论文题目 | MAST：基于观测先验的缺失感知时空轨迹预测 |
| 数据集 | TrajImpute 官方 release 的 Easy / Hard；canonical ETH/UCY Clean LOO 作完整历史参照 |
| 实验任务 | MAST direct prediction：直接使用缺失历史和有效性掩码，不使用外部插补器 |
| 任务 | 8 帧历史（显式缺失掩码）→ 12 帧未来，`K=20` |
| 指标 | `minADE20` / `minFDE20` |

方法与当前实验设计见 [选题与研究方案](docs/research/选题.md) 和 [TrajImpute direct 实验设计](docs/superpowers/specs/2026-12-04-trajimpute-official-direct-experiment-design.md)。

## 方法概览

MAST 由观测感知编码器（`ObservationAwareEncoder`）和缺失感知锚点解码器（`MissingAwareAnchorDecoder`）组成。编码器根据有效性掩码和缺失时长构造观测先验及其强度，并把两者分别用于空间侧的源资格约束和时间侧的输入调制与历史状态聚合：

```text
MAST
├── 观测感知编码器        ObservationAwareEncoder
│   ├── 逐帧交互建模        几何偏置 + 源资格掩码的关系注意力
│   └── 观测先验强度加权的时序聚合
│       ├── 强度调制的因果 Mamba
│       └── 强度加权历史状态聚合
└── 缺失感知锚点解码器    MissingAwareAnchorDecoder
    ├── 锚点状态：末次有效观测 + 实际预测间隔
    ├── 模式查询 → 场景交叉注意力 → 终点偏移
    ├── 时间条件化轨迹生成（线性路径 + 衰减残差）
    └── 基于 ADE winner 指派的 Best-of-K Regression Loss + 邻居辅助预测
```

锚点条件化解码与轨迹级模式排序是 MAST 的内置设计。当前消融仅针对观测感知编码器，解码器保持完整配置，不做解码器消融；正式 Clean/Easy/Hard direct runner、评估器与结果汇总见「训练与评估」。

| `--variant` | 关闭的组件 |
|---|---|
| `MAST` | —（完整方法） |
| `MAST-no-interaction-bias` | 逐帧几何偏置 |
| `MAST-no-source-filter` | 源资格掩码 |
| `MAST-no-state-strength-modulation` | Mamba 输入强度调制 |
| `MAST-content-only-history-aggregation` | 历史聚合中的强度加权 |

## 环境安装

```bash
conda create -n mast-pf python=3.10
conda activate mast-pf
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
    --protocol easy --variant MAST \
    --scenes ETH HOTEL UNIV ZARA1 ZARA2 \
    --seed 2024 --gpu 2 \
    --output-root outputs/mast_conditions_easy

# Clean 条件（canonical ETH/UCY LOO）：改 --protocol clean 即可，数据根目录默认指向
#   /home/lbh/datasets/trajectory_prediction/eth_ucy/original
# Hard 条件：改 --protocol hard，数据来自 TrajImpute 官方 release 的 hard 缺失构造

# 消融：换 --variant 即可，如 --variant MAST-no-source-filter
# smoke 试跑：加 --smoke，默认只跑 2 个 batch（--limit-batches 控制）
```

评估与汇总：

```bash
# 逐场景 direct 评估（runner 内部已自动调用；单独重跑时用）
python scripts/结果分析/evaluate_trajimpute_direct.py \
    --data-root /home/lbh/TrajImpute/dataset/TrajImpute \
    --scene ETH-M --difficulty Easy --condition Easy --protocol easy \
    --split test --variant MAST --K 20 --seed 2024 \
    --checkpoint <path/to/checkpoint.ckpt> \
    --output-root <output_dir>

# 结果汇总（Clean/Easy/Hard 矩阵）
python scripts/结果分析/summarize_trajimpute.py --root outputs/mast_conditions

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

## Direct 实验结果

指标为 minADE20 / minFDE20（米，越低越好）。

当前表仅列出改名之前以 GAST 标识保存的 direct 历史结果，不代表 MAST 新名称下重新训练或重新评估的结果，也不进行模型间排名。历史单元格来自 revision `81e9a9c` 下 seed 2025/2026 两次正式实验；目录、artifact 与生成器按原始 GAST 标识保留以确保可追溯。

| 场景 | 条件 | GAST（改名前历史结果） |
|---|---|---:|
| ETH | Clean | 0.3571/0.5516 |
| ETH | Easy | 0.4838/0.7785 |
| ETH | Hard | 0.6867/0.9348 |
| Hotel | Clean | 0.1271/0.1987 |
| Hotel | Easy | 0.1379/0.2140 |
| Hotel | Hard | 0.4275/0.6444 |
| UNV | Clean | 0.1756/0.2837 |
| UNV | Easy | 0.2552/0.4445 |
| UNV | Hard | 0.4451/0.6849 |
| ZARA1 | Clean | 0.1658/0.2760 |
| ZARA1 | Easy | 0.1998/0.3485 |
| ZARA1 | Hard | 0.3378/0.5206 |
| ZARA2 | Clean | 0.1237/0.2125 |
| ZARA2 | Easy | 0.1476/0.2518 |
| ZARA2 | Hard | 0.2407/0.3650 |

#### 五场景等权平均

每个场景等权；指标越低越好。

| 条件 | GAST（改名前历史结果） |
|---|---:|
| Clean | 0.1898/0.3045 |
| Easy | 0.2449/0.4074 |
| Hard | 0.4275/0.6299 |

**口径说明**

- 表中 GAST 是改名之前写入的历史 artifact 标签；本文当前方法名称为 MAST。Clean 为完整历史参照，Easy/Hard 为 TrajImpute 官方缺失构造模式。
- 历史 GAST 结果使用 revision `81e9a9c` 下 seed 2025/2026 的两种子均值；逐场景和五场景等权均值均从原始 `results.json` 生成。
- 本表由 `scripts/结果分析/gen_readme_comparison.py` 生成，校验时依赖原始 GAST artifact 元数据。

## 历史多种子

三个 seed 均有 Clean / Easy / Hard 完整五场景结果。seed 2024 的结果来自旧且不完全统一的 revision，以下数字仅作历史记录；跨 revision 的差异不能解释为纯 seed 方差，因此不据此报告稳定性结论。当前 direct 对比仅使用统一 revision 下的 seed 2025/2026。

| 种子 | Clean | Easy | Hard |
|---|---|---|---|
| seed 2024 | **0.1837 / 0.2958** | 0.2398 / 0.3935 | 0.4242 / 0.6250 |
| seed 2025 | 0.1833 / **0.2900** | 0.2461 / 0.4117 | 0.4363 / 0.6429 |
| seed 2026 | 0.1963 / 0.3190 | **0.2437 / 0.4032** | **0.4188 / 0.6170** |
- 多种子产物位于 `outputs/formal_gast_seed2024_gpu2/` 与 `outputs/formal_gast_seed{2025,2026}_multigpu/`。

## 方法名称

```text
MAST = Missingness-Aware Spatio-Temporal Trajectory Prediction
中文：缺失感知时空轨迹预测模型
MAST 为完整方法唯一名称；缺失感知锚点解码与轨迹级模式排序属于其内置设计
TrajImpute 是官方数据来源；本文正式实验条件为 Clean / Easy / Hard direct
`MAST-PF` 是代码仓库名；本文方法统一称为 MAST
```

致谢：[mamba-ssm](https://github.com/state-spaces/mamba)、[Forecast-MAE](https://github.com/jchengai/forecast-mae)、[StreamPETR](https://github.com/exiawsh/StreamPETR)
