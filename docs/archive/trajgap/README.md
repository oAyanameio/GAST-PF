# TrajGap 历史归档

本目录保存旧版 TrajGap / TrajGap-Bench 实验协议、结果汇总和相关设计文档，仅用于追溯历史实验，不属于当前正式实验口径。

当前正式方案改用官方 TrajImpute release：

- `Easy` 与 `Hard` 分别进行 direct 训练、验证选点和测试；
- `Clean` 使用独立的 canonical ETH/UCY LOO 数据；
- 不使用外部插补器，不使用未来真值填补历史；
- 旧 TrajGap-Bench / Mixed artifact 不进入新的正式结果汇总。

目录内容：

- [TrajGap-Bench 协议](TrajGap-Bench.md)
- [TrajGap-Bench 设计](benchmark创新设计.md)
- [实验总汇总](实验总汇总.md)
- [TrajGap-Bench 榜单](trajgap_bench_leaderboard.md)
- [榜单 LaTeX](trajgap_bench_leaderboard.tex)
- [TrajGap 数据集分布](trajgap_dataset_distribution.md)
- [旧完整数据基线对比](完整数据基线对比.md)
