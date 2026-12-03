# GAST-PF

GAST-PF 是面向**缺失历史直接未来预测**的研究代码库，包含本文方法 **GAST** 与 **TrajGap-Bench** 评测协议。仓库覆盖 ETH/UCY 完整数据与 TrajImpute 缺失历史数据，统一采用无地图/车道的 actor-only 设置。

| 项目 | 说明 |
|---|---|
| 方法 | `GAST`（Gap-Aware Spatio-Temporal Pedestrian Forecaster） |
| 论文题目 | GAST：基于观测先验的时空缺失感知的行人轨迹预测 |
| 数据集 | `TrajGap`：基于 TrajImpute 官方发布整理的缺失历史行人轨迹数据集 |
| 评测协议 | `TrajGap-Bench`：面向不插补直接预测的统一任务与评测规则 |
| 任务 | 8 帧历史（显式缺失掩码）→ 12 帧未来，`K=20` |
| 指标 | `minADE20` / `minFDE20` |

方法完整定义、协议细节与结果见 [TrajGap-Bench.md](TrajGap-Bench.md)。

## 方法概览

GAST 由观测先验感知时空编码器（`ObservationPriorEncoder`）和终点引导解码器（`GoalGuidedDecoder`）组成。编码器根据有效性掩码和缺失时长构造观测先验及其强度，并把两者分别用于空间侧的源资格约束和时间侧的输入调制与历史状态聚合：

```text
GAST
├── 观测先验感知时空编码器  ObservationPriorEncoder
│   ├── 逐帧交互建模        几何偏置 + 源资格掩码的关系注意力
│   └── 观测先验强度加权的时序聚合
│       ├── 强度调制的因果 Mamba
│       └── 强度加权历史状态聚合
└── 终点引导解码器          GoalGuidedDecoder
    ├── 锚点状态：末次有效观测 + 实际预测间隔
    ├── 模式查询 → 场景交叉注意力 → 终点偏移
    ├── 时间条件化轨迹生成（线性路径 + 衰减残差）
    └── 基于 ADE winner 指派的 Best-of-K Regression Loss + 邻居辅助预测
```

终点引导解码与轨迹级模式排序是 GAST 的内置设计。当前仓库的自有训练与评估入口只实现 GAST 及其**单因素结构消融**，见下表。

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

正式缺失历史数据位于 `/home/lbh/TrajImpute/dataset/TrajImpute`。TrajGap 覆盖 ETH-M、HOTEL-M、UNIV-M、ZARA1-M、ZARA2-M 五个场景及其 train/val/test 划分。

**TrajGap** 是数据集名称，**TrajGap-Bench** 是围绕它建立的评测协议。数据沿用 TrajImpute 官方场景与划分；`direct` 表示模型直接使用带缺失掩码的历史进行预测，不使用外部插补，也不用未来真值填补历史。

配置中的 `difficulty: TrajGap` 是数据加载器与历史 checkpoint 的内部兼容标签，不是难度分级。

## 训练与评估

```bash
# 单场景 smoke
PYTHONPATH=. python train.py --config-name=config_missing_aware_trajimpute \
    scene=ETH-M \
    hydra.run.dir=outputs/trajgap_smoke/GAST_ETH-M

# 五场景 TrajGap-Bench 统一训练入口
PYTHONNOUSERSITE=1 PYTHONPATH=. python scripts/训练与评估/run_trajimpute_experiments.py \
    --protocol trajgap-bench --variant GAST \
    --scenes ETH-M HOTEL-M UNIV-M ZARA1-M ZARA2-M \
    --seed 2024 --gpu 0 \
    --output-root outputs/trajgap_bench_gast_seed2024

# 单因素消融（换 --variant 即可）
PYTHONNOUSERSITE=1 PYTHONPATH=. python scripts/训练与评估/run_trajimpute_experiments.py \
    --protocol trajgap-bench --variant GAST-no-source-filter \
    --scenes ETH-M --gpu 0 --output-root outputs/ablation_no_source_filter

# 逐场景 direct 评估
python scripts/结果分析/evaluate_trajimpute_direct.py \
    --data-root /home/lbh/TrajImpute/dataset/TrajImpute \
    --scene ETH-M --split test \
    --variant GAST --K 20 --seed 2024 \
    --checkpoint <path/to/checkpoint.ckpt> --output-root <output_dir>

# 通用 checkpoint 评估
python eval.py checkpoint='/path/to/ckpt' test=true
```

注意：checkpoint 文件名含 `=`（如 `epoch=73.ckpt`）时 Hydra override 需整体加引号；`eval.py` 输出目录已存在 `model.log` 会报 `FileExistsError`，重跑前先删除该目录。

## 目录结构

```text
conf/                 Hydra 配置（config_missing_aware_trajimpute.yaml 为 TrajGap-Bench 主配置）
src/model/            TrajectoryForecaster、loss 与 LightningModule
src/model/layers/     observation_state_encoder.py（观测先验、逐帧交互建模、强度加权时序聚合）
                      goal_guided_decoder.py（终点引导解码器）
                      mamba/mamba_block.py（因果 Mamba 块）
src/datamodule/       TrajGap 数据管线（TrajGapDataset）
src/evaluation/       direct 评估器（无未来泄漏，仅报 minADE/minFDE）
src/metrics/          minADE / minFDE / MR
src/utils/            Laplace NLL（旧实验兼容）、优化器、梯度监控
scripts/              训练与评估 / 结果分析 / 审计与校验
tests/                数据集、编码器、解码器、loss 与优化器契约单元测试
docs/                 研究方案、实验总汇总、数据审计、文献与图
outputs/              训练与评估产物（逐场景 results.json）
```

## 文档与图表

- 基准定义与复现：`TrajGap-Bench.md`
- 结果总索引：`docs/results/README.md`
- 唯一权威实验总汇总：`docs/results/实验总汇总.md`
- TrajGap-Bench 榜单：`docs/results/trajgap_bench_leaderboard.md`
- 数据审计：`docs/audits/trajimpute_release_审计.md`
- 定性可视化：`docs/figures/trajgap_qualitative_gast/`
- 场景底图：`docs/figures/scene_maps/`

## 当前结果

截至 2026-12-03，新版 Regression Loss 实现（内部标识为 `best-of-k-coverage-v2`）已完成 4 个确认 seed 的五场景复验。主结果报告 seed 间均值；seed=2026 的单轮结果作为最佳确认轮次单独保留，不作为无偏主结果。

| 方法 | Macro `minADE20` | Macro `minFDE20` | 完成度 |
|---|---:|---:|---:|
| **GAST（4-seed 均值）** | **0.3176** | **0.4889** | 4 × 5/5 |
| GAST（最佳单轮，seed=2026） | 0.3103 | 0.4777 | 5/5 |
| MoFlow | 0.3496 | 0.5227 | 5/5 |
| AgentFormer | 0.3911 | 0.6144 | 5/5 |
| Re | 0.6382 | 0.9775 | 5/5 |
| MS-TIP（插补感知） | 1.1838 | 1.3929 | 5/5 |
| Social-STGCNN | 1.3471 | 2.2861 | 5/5 |

缺失程度三级分层（宏平均 `minFDE20`，按缺失帧数 0–2 / 3–4 / 5–6 划分；缺失 7 帧只剩单个观测，无法计算运动差分，单独列在榜单附表中）：

| 分层 | 缺失比例 | GAST | MoFlow | AgentFormer |
|---|---:|---:|---:|---:|
| 近完整观测 | ≤25% | **0.3752** | 0.3884 | 0.4704 |
| 中度缺失 | >25–50% | **0.3951** | 0.4297 | 0.4934 |
| 重度缺失 | >50–75% | **0.4346** | 0.5115 | 0.5757 |

4 个确认 seed 的宏平均为 `minADE20=0.3176±0.0055`、`minFDE20=0.4889±0.0083`。相对 MoFlow，均值结果改善约 9.1% / 6.5%；相对旧版 `final_consistent` 历史结果 `0.3168/0.4831`，均值结果并未形成稳定提升。

逐场景数字、汇总全部样本的平均与精确缺失等级见 `docs/results/trajgap_bench_leaderboard.md`；完整汇总见 `docs/results/实验总汇总.md`。

## 方法名称

```text
GAST = Gap-Aware Spatio-Temporal Pedestrian Forecaster
中文：缺失间隔感知时空行人轨迹预测模型
GAST 为完整方法唯一名称；终点引导解码与轨迹级模式排序属于其内置设计
TrajGap 是数据集名称，TrajGap-Bench 是评测协议名称
`GAST-PF` 是代码仓库名；本文方法统一称为 GAST
```

致谢：[mamba-ssm](https://github.com/state-spaces/mamba)、[Forecast-MAE](https://github.com/jchengai/forecast-mae)、[StreamPETR](https://github.com/exiawsh/StreamPETR)
