# 当前实验结果索引

当前正式实验口径为 **TrajImpute 官方数据上的 direct 预测**，不再使用 TrajGap-Bench 或 Mixed 作为正式主实验。

## 当前方案

- [最新实验设计](../superpowers/specs/2026-12-04-trajimpute-official-direct-experiment-design.md)：Clean / Easy / Hard 三条件、direct 输入边界和结果表规则。
- [实施计划](../superpowers/plans/2026-12-04-trajimpute-official-direct-experiment-plan.md)：release 审计、Clean LOO、runner、评估器和结果生成器迁移步骤。
- [TrajImpute release 审计](../audits/trajimpute_release_审计.md)：官方 30 个 Easy/Hard pkl 的来源和字段核验。

## 正式结果

- [GAST direct 实验结果](../../README.md#direct-实验结果)：收录统一代码 revision 下 GAST seed 2025/2026 的逐场景均值与五场景等权平均；当前暂不进行模型间排名，论文 impute-then-predict 数值作为独立参考。
- [历史多种子结果](../../README.md#历史多种子)：收录 seed 2024/2025/2026 的完整五场景结果；seed 2024 跨旧 revision，不用于当前 direct 主表或纯 seed 方差解释。
- 正式结果仍须能追溯到带有 `condition`、`protocol`、`split`、`seed`、`K` 和代码 revision 的 `results.json` 及对应 manifest。

## 历史归档

旧版 TrajGap-Bench 协议、榜单、实验汇总、数据分布和完整数据参考已移至 [TrajGap 历史归档](../archive/trajgap/README.md)，仅用于追溯，不进入新的正式结果汇总。
