# 文献调研：缺失历史预测与缺失感知时序建模

> 本文件仅收录正式发表且符合 CCF 第七版 A 类正式论文（Full/Regular paper）或 2025 年中科院升级版计算机科学大类一区的工作。文献按任务和研究目标组织，不把跨领域机制参照说成行人轨迹的同任务方法。

## 一、行人及多主体轨迹中的不完整历史

| 工作 | 发表 | 研究目标 | 方法要点 | 与 GAST 的边界 |
|---|---|---|---|---|
| 插补后预测（范式） | 不对应单篇论文 | 先恢复缺失历史，再输入未来预测器 | 独立插补后执行预测 | 与直接预测同属不完整历史下的未来预测，区别在是否设置历史坐标恢复步骤 |
| GC-VRNN | CVPR 2023 | 多主体历史插补与未来预测 | 多空间图神经网络、Conditional VRNN、Temporal Decay 联合学习 | 包含历史坐标恢复目标；GAST 直接预测未来 |
| MS-TIP | ICML 2024 | 行人历史插补和未来预测 | masked self-attention 插补、多尺度超图、场景注意力 | 联合恢复与预测；任务本身与 GAST 同属不完整历史预测 |
| Sports-Traj | ICLR 2025 | 体育多主体轨迹预测、插补与恢复 | Ghost Spatial Masking、双向 Temporal Mamba、BTS 间隔调制 | 掩码轨迹生成与缺失间隔调制已有正式先例；领域和协议不同 |
| UniMTD | ICCV 2025 | 多主体轨迹预测、插补和恢复 | 以观测/掩码区域统一扩散建模 | 统一轨迹生成已有先例；比较需按恢复目标区分 |
| U2Diff | CVPR 2025 | 不确定性相关的多主体扩散轨迹建模 | 统一补全与预测 | 主要体育多主体设定，不等同于行人 direct 对照 |
| Collaborative Observation Imputation and Trajectory Prediction | IEEE TMC | 协同插补与未来预测 | 以一致性评估联合历史恢复和未来预测 | CCF A 类期刊工作；其恢复目标与 GAST 不同 |
| Recover to Predict | CVPR 2026 | 变长历史条件下的轨迹预测 | 渐进恢复省略的历史片段 | 恢复后预测路线，数据对象为自动驾驶轨迹 |
| BCDiff | NeurIPS 2023 | 极少观测下的过去和未来生成 | 双向扩散生成未观测过去与未来 | 显式生成未观测历史；GAST 不设置历史重建目标 |
| SingularTrajectory | CVPR 2024 | 统一多类轨迹预测任务 | 奇异空间、场景自适应 anchor、级联扩散 | anchor 用于场景地图上的运动原型调整，不等同于 GAST 的末次有效观测条件 |

| Momentary Observation | CVPR 2022 | 极少观测下的行人未来预测 | 研究有效观测很少时的未来推断 | 输入数量受限，不等同于缺失坐标恢复 |
| How Many Observations Are Enough? | CVPR 2022 | 用少量末端观测维持轨迹预测 | 知识蒸馏适配有限观测数量 | 关注可用观测数量 |
| TOTP | ICCV 2025 | 可变观测条件下的在线行人未来预测 | 观测长度适应与跨设置迁移 | direct forecasting 近邻，侧重在线适应和任务迁移 |

### 任务比较原则

“不完整历史预测”不是单一方法范式。可按缺失坐标是否被显式恢复区分：

1. 先插补历史，再预测未来；
2. 在统一框架中联合插补与预测；
3. 不以缺失坐标恢复为显式目标，直接依据不完整历史预测未来。

这三类仍然是在处理不完整历史条件下的未来预测问题。GAST 与前两类的差异是恢复目标和信息流，不应写成完全不同的任务。极少帧、长度偏移和掩码轨迹生成可作为相邻设定，需说明各自控制的变量。

## 二、有限观测长度与变化

实验数据使用 TrajImpute 官方 Easy/Hard release；该 release 仅作为数据来源，不列为学术方法文献。

| 工作 | 发表 | 关注点 | 与 GAST 的边界 |
|---|---|---|---|
| LaKD | NeurIPS 2024 | 任意长度观测下的知识迁移 | 重点是长度变化适应 |
| FlexiLength | CVPR 2024 | 观测长度偏移及位置编码/归一化适应 | 重点是 train-test length shift |
| CLLS | CVPR 2025 | 不同观测长度下的表示一致性 | 长度稳健性与逐槽缺失位置是相关但不同的分析维度 |

## 三、缺失感知时序机制参照

以下工作研究多变量时间序列，不是行人轨迹同任务：

| 工作 | 发表 | 方法要点 | 可用于何种比较 |
|---|---|---|---|
| GIL: Gradient Importance Learning for Incomplete Observations | ICLR 2022 | 直接从不完整输入学习预测，不将插补作为必需预处理 | 支撑跨领域 direct-from-missing 学习范式 |
| Raindrop | ICLR 2022 | 以观测关系图建模不规则多变量序列 | 逐观测关系表示的跨域先例 |
| BiTGraph | ICLR 2024 | 将缺失模式信息注入图时序预测 | 缺失模式进入预测器的跨域先例 |
| t-PatchGNN | ICML 2024 | 以可变 patch 建模不规则观测 | 不规则采样表示的跨域先例 |
| S4M | ICLR 2025 | 状态空间模型中的缺失感知双流结构 | mask-aware SSM 的跨域先例 |
| ProFITi | AAAI 2025 | 缺失不规则时序的条件流预测 | 流模型处理缺失序列的跨域先例 |
| Prediction Models that Learn to Avoid Missing Values | ICML 2025 | 训练预测器规避缺失特征 | 不依赖显式插补的跨域先例 |
| MOSES | ICLR 2026 | 缺失不规则时序的边缘化一致预测 | 缺失下概率时序预测的跨域先例 |

这些工作不能用作行人同任务的直接比较，也不能据此对行人领域作优先权主张。

## 四、代码实现与文字表述边界

- 观测先验由观测资格、观测间隔和衰减权重构成；衰减权重不等于概率或不确定性估计。
- `prior_state` 由编码器输出并随预测结果返回；当前 decoder 从原始观测数据重算 anchor 和 gap，不能描述成同一先验对象由 encoder 传给 decoder。
- 输入调制只影响进入 Mamba 的特征幅度，不是 selective scan 的硬状态门控，也不跳过缺失时间步。
- 贡献应围绕不完整历史直接预测的目标与观测状态表征组织；Mamba、mask、间隔调制、注意力和 anchor 均需作为既有机制审视。

## 五、来源

- CCF 第七版正式目录及 Full/Regular paper 范围：<https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml>
- CCF 第七版正式目录文件：<https://ccf.org.cn/ccf/contentcore/resource/download?ID=112CF3BF7E1140ACEB271ADAED12A67ADFABB8FF099E40C2759502A85C8A281F>
- GC-VRNN：<https://openaccess.thecvf.com/content/CVPR2023/html/Xu_Uncovering_the_Missing_Pattern_Unified_Framework_Towards_Trajectory_Imputation_and_CVPR_2023_paper.html>
- MS-TIP：<https://proceedings.mlr.press/v235/chib24a.html>
- TrajImpute 官方数据 release：<https://github.com/Pranav-chib/TrajImpute>
- Sports-Traj：<https://proceedings.iclr.cc/paper_files/paper/2025/hash/03a9a9c1e15850439653bb971a4ad4b3-Abstract-Conference.html>
- TOTP：<https://openaccess.thecvf.com/content/ICCV2025/html/Ren_TOTP_Transferable_Online_Pedestrian_Trajectory_Prediction_with_Temporal-Adaptive_Mamba_Latent_ICCV_2025_paper.html>
- Recover to Predict：<https://openaccess.thecvf.com/content/CVPR2026/html/Zhou_Recover_to_Predict_Progressive_Retrospective_Learning_for_Variable-Length_Trajectory_Prediction_CVPR_2026_paper.html>
- UniMTD：<https://openaccess.thecvf.com/content/ICCV2025/html/Yang_Unified_Multi-Agent_Trajectory_Modeling_with_Masked_Trajectory_Diffusion_ICCV_2025_paper.html>
- U2Diff：<https://openaccess.thecvf.com/content/CVPR2025/html/Capellera_Unified_Uncertainty-Aware_Diffusion_for_Multi-Agent_Trajectory_Modeling_CVPR_2025_paper.html>
- CCF A 时序论文的正式 proceedings 来源见各论文发表会论文集。
