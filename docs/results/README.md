# 实验结果索引

结果按主题保留单一权威文档；原始运行产物仍在各实验目录。旧筛选路线、旧难度分组主榜和重复过程记录已清理。

## 文档清单

| 文档 | 内容 | 当前结果 |
|---|---|---|
| [实验总汇总](实验总汇总.md) | GAST 五场景结果、六个外部方法对比与三档缺失程度分层 | GAST 的 0.3103/0.4777 为当前 Regression Loss 实现（`best-of-k-coverage-v2`）的完整五场景确认轮次（seed 2026，择优） |
| [TrajGap-Bench 榜单](trajgap_bench_leaderboard.md) | 从各方法 `results.json` 生成的逐场景、Avg、三档分层与精确等级附录 | 当前生成脚本仅接受内部标识为 `best-of-k-coverage-v2` 的 Regression Loss 结果；现有表格仍是旧基线 |
| [TrajGap 数据集分布](trajgap_dataset_distribution.md) | 五个场景的 TrajGap train/test/validation focal 轨迹样本数 | 含可复现的 PNG/PDF 分组柱状图和逐场景计数 |
| [完整数据基线对比](完整数据基线对比.md) | ETH/UCY Clean GAST 结果及公开文献参考；和 TrajGap-Bench 缺失历史主榜分开 | GAST Clean Avg 0.2260/0.3927 |

## 结果图

- [TrajGap 数据集分布（PNG）](../figures/results/trajgap_dataset_distribution.png) · [PDF](../figures/results/trajgap_dataset_distribution.pdf)：五个场景中 TrajGap 训练、测试与验证 focal 轨迹样本数。
- [五场景基准对比（PNG）](../figures/results/scene_benchmark.png) · [PDF](../figures/results/scene_benchmark.pdf)：逐场景指标与 Avg，低误差方法排在上方。
- [缺失程度分层退化图（PNG）](../figures/results/missing_severity_degradation.png) · [PDF](../figures/results/missing_severity_degradation.pdf)：三档分层相对 `missing=0` 的 minFDE20 退化率。
- [精确缺失等级诊断曲线（PNG）](../figures/results/missing_degradation_exact.png) · [PDF](../figures/results/missing_degradation_exact.pdf)：`missing=0…7` 的 minFDE20 相对退化比值，仅作详细诊断。
- [GAST 定性轨迹汇总（PNG）](../figures/trajgap_qualitative_gast/gast_trajectory_samples.png) · [PDF](../figures/trajgap_qualitative_gast/gast_trajectory_samples.pdf)：五场景 × 三类缺失程度（0、1–4、≥5）；从固定种子候选池筛选预测、GT 和历史轨迹都清晰可见的样本，用于形态展示而非随机代表样本或性能比较。黄色为基于 GT 终点选出的 best-of-20 oracle 预测。
- [本次附件图像的轨迹可视化](../figures/trajgap_qualitative/UNIV-M_attached_redcap_m3.png)：UNIV-M 测试样本，锚点与红帽行人位置按像素匹配，缺失 3 帧。
- GAST 单样本高清图共 15 张，位于 `docs/figures/trajgap_qualitative_gast/`。背景使用原版静态场景图；本地没有逐时刻同步视频帧。

## 口径约束

- 缺失历史主结果统一采用 TrajGap 数据集上的 TrajGap-Bench 评测协议；主文按 8 帧历史中的缺失比例分为 ≤25%、>25–50%、>50–75% 三档。`missing=7`（只剩一帧有效历史）不进入三级分层汇总，仅保留为附录逐等级诊断。
- direct 与插补感知方法保留各自方法属性；表格注明测试协议，不把方法类别混同。
- train-adapt 与 zero-shot 分开报告；协议定义见《[选题](../research/选题.md)》，数据来源见《[TrajImpute release 审计](../audits/trajimpute_release_审计.md)》。
