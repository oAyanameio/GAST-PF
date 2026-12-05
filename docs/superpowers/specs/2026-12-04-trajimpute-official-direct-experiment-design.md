# 基于 TrajImpute 官方 release 的 direct 预测实验设计

## 意图与研究问题

本实验重新建立 GAST-PF 的正式实验口径，放弃现有 TrajGap-Bench 作为对外协议名称和 Mixed 训练口径，但保留 direct 预测任务：模型直接接收带缺失观测的历史轨迹及其有效性掩码，预测完整的未来 12 帧，不使用外部插补器，也不使用未来真值填补历史。

- 实验要回答：在权威的 TrajImpute 官方数据发布及其 Easy/Hard 数据构造下，GAST 能否在不恢复缺失坐标的条件下生成可靠的多模态未来轨迹；GAST 在完整历史、Easy 缺失和 Hard 缺失之间的结果如何变化。其他方法不在本轮重跑范围内，只引用 TrajImpute 原文表格数值。

TrajImpute 论文的官方预测实验是 impute-then-predict：先用插补模型恢复历史，再评估预测模型。本文不复现该信息条件。本文使用 TrajImpute 官方 release、官方 easy/hard 缺失构造和官方 train/val/test 划分，另行进行 direct 预测实验。

### 术语口径（对外写作必须遵守）

| 术语 | 论文原义 | 本文用法 |
|---|---|---|
| **TrajImpute** | 数据集名（"an imputation-centric trajectory prediction dataset"） | **直接沿用**，作为数据集名使用，不另造名称 |
| **easy / hard mode** | 数据构造策略（缺失时长不同） | **沿用**，指数据本身的缺失构造 |
| **easy / hard protocol** | 论文中指含插补的完整评测流程 | **不使用**。本文不插补，称 protocol 会被误读为做了插补 |
| **soft / hard imputed** | 论文 Table 3 的两个条件（均经 SAITS 插补） | **不使用**。本文条件名为 Clean / Easy / Hard，信息边界不同 |

因此：数据集名可以、也应当叫 TrajImpute；条件层面一律用 "easy 与 hard 缺失构造模式（modes）"，避免 "protocol" 一词。

## 目标

- 使用 TrajImpute 官方 release，不重新生成缺失数据、不重新切窗、不改写官方 pkl。
- 按官方 Easy 与 Hard 条件分别训练、验证选点和测试，不使用 Mixed 合并训练。
- 增加一个独立的 canonical Clean 实验：使用原始 ETH/UCY 完整历史数据及 canonical leave-one-scene-out（LOO）划分；每个 fold 使用其余四个场景的 train/val，留出一个场景 test，不把 Easy test 中的 `missing=0` 复制块当作 Clean 数据集。
- 让 Clean、Easy、Hard 三个条件在结果表中采用与 TrajImpute 论文 Table 3 一致的场景行与列组织方式；条件名按本文口径书写，并在表注说明与原文 imputed 条件的差异。
- 统一记录数据源、split、输入信息边界、seed、K、checkpoint monitor、代码 revision、checkpoint 和结果 artifact。
- 所有 direct 主结果从实际 `results.json` 程序化生成；论文引用的 impute-then-predict 数字只作为单独 reference block，不能与 direct 结果混合排名。

## 非目标

- 不复现 TrajImpute 论文的 SAITS 插补流程或 Table 3 的 impute-then-predict 数字。
- 不再维护或扩展 TrajGap-Bench/Mixed 作为正式主实验协议。
- 不把 TrajImpute 数据资源贡献、Easy/Hard 官方构造或论文 Table 3 的外部数字重新主张为本文贡献。
- 不把现有 `data/ETHUCY_benchmark_rebuilt` 目录直接视为 canonical Clean 数据源；该目录的 manifest 标记为重建版本，必须通过独立数据审计后才能使用，默认排除。
- 不用测试集选择 seed、训练策略、缺失等级分箱或表格加粗规则。

## 约束与事实依据

- 官方 TrajImpute release 包含五个场景：ETH、HOTEL、UNIV、ZARA1、ZARA2；每个场景含 Easy/Hard 与 train/val/test。
- 历史长度为 8 帧，未来长度为 12 帧，帧间隔为 0.4 s；未来目标完整，缺失只出现在历史观测。
- Easy 缺失帧数为 0、1、2、3、4；Hard 缺失帧数为 4、5、6、7。官方 test 按缺失等级复制原始测试轨迹，以支持固定缺失等级比较。
- 官方论文的训练/验证保持原始轨迹规模，测试集按缺失等级扩展；direct 适配必须保留这一结构。
- 官方 test pkl 的 `seq_start_end` 存在重复块未加 offset 的 release 缺陷；适配器可以在内存中确定性重建分组，但不得修改官方文件，并必须记录修复规则。
- 评估使用 `K=20` 候选轨迹，误差计算沿用官方评估代码对候选轨迹取最小 ADE/FDE。主表沿用论文 Table 3 的场景行与三条件列布局，列名为 `Clean`、`Easy`、`Hard`，单元格为 `ADE/FDE`；不在表名、条件名或单元格中另加 direct 标签。
- **表注必须写明以下三点**（这是 direct 与 impute 结果不可混读的唯一保障）：
  1. 本文直接以带有效性掩码的缺失历史为输入，**不使用任何插补器**；
  2. `Easy` 与 `Hard` 对应 TrajImpute 的 easy / hard **缺失构造模式**，与原文 Table 3 的 soft imputed / hard imputed 条件**信息条件不同**，数值不可直接跨表比较；
  3. 论文 Table 3 的 impute-then-predict 数字仅列于独立 reference block，不参与本文排名与提升率计算。
- Clean 使用原始 ETH/UCY canonical LOO split：每次留出一个场景测试，其余四个场景提供 train/val。Clean 只作为完整历史参照，不与 Easy/Hard 的分别训练结果作严格因果退化比较；Clean 的测试样本数和 split 文件必须在运行前通过审计锁定。

## 方案与取舍

### 方案一：官方 release 上的 Easy/Hard direct + canonical Clean（选定）

Easy 和 Hard 各自拥有独立的 train/val/test 链路；Clean 另用原始 ETH/UCY LOO 链路。结果统一按论文 Table 3 的条件布局呈现，但 direct 指标单独标注为 `minADE20/minFDE20`。

优点是保留 direct 研究问题，同时最大限度继承官方数据、构造规则和划分；Clean 还能提供完整历史参照。代价是 Clean 与 Easy/Hard 的数据来源和训练条件不同，必须在表注中明确其用途是完整历史参照，不把三者差值解释为纯粹缺失效应，也不把三者说成完全同一数据子集；同时须声明本文为 direct prediction，与原文 Table 3 的 imputed 条件不可混读。

### 方案二：只使用 TrajImpute Easy/Hard，Clean 引用论文数字

实现成本较低，但不能提供 GAST 自己的 canonical Clean direct 结果；论文 Table 3 的 Clean 数字属于论文原始方法及其评测流程，不能作为 GAST 的实测结果。该方案不符合当前决定，排除。

### 方案三：完全复现论文 impute-then-predict

可直接对齐论文 Table 3，但违反 direct 任务约束，排除。

## 实验协议

### 条件与数据

| 条件 | 训练 | 验证 | 测试 | 输入 |
|---|---|---|---|---|
| Clean | 其余四场景 canonical LOO train | 其余四场景 canonical LOO val | 留出场景 canonical test | 完整历史 |
| Easy | 官方 Easy train | 官方 Easy val | 官方 Easy test | 缺失历史 + mask，禁止插补 |
| Hard | 官方 Hard train | 官方 Hard val | 官方 Hard test | 缺失历史 + mask，禁止插补 |

Easy 与 Hard 不合并训练。每个条件都使用独立输出根和独立 manifest。Clean 不使用 Easy test 的 zero-missing 复制块替代原始完整数据。

### 模型、选点与评估

- 方法：GAST 主方法及论文 Table 3 中同类对比方法；每个方法只有在其 direct 适配、训练配置和 checkpoint 都实际核验后才能进入 direct 主表。
- 候选数：`K=20`；改变 K 必须重新训练，不允许从其他 K 的 checkpoint 直接评估。
- checkpoint：每个方法只使用其预先声明的验证集选择指标；GAST 使用最终预测头对应的 `val_new_minFDE20`。外部方法如保留原生选点规则，必须在表注中显式披露。
- 主结果：每个场景报告 `minADE20/minFDE20`，并计算五场景 macro average；可同时保留 micro average，但不以 micro 替代 macro。
- Clean、Easy、Hard 的表格布局与论文 Table 3 一致：每个场景列出三种条件，单元格为 `ADE/FDE` 形式；不在表内另加 direct 标识。结果 JSON 仍保留 `minADE20/minFDE20` 的机器可读语义。
- 表注按以下模板书写（可直接用于论文）：

  > 本文直接以带有效性掩码的缺失历史为输入进行多模态轨迹预测，不使用插补器恢复缺失坐标。`Easy` 与 `Hard` 对应 TrajImpute 的 easy 与 hard 缺失构造模式；与原文 Table 3 中经 SAITS 插补后的 soft imputed / hard imputed 条件相比，二者信息条件不同，数值不可直接比较。原文 Table 3 的 impute-then-predict 结果仅作为参考列出，不参与本文排名。指标为 20 条候选轨迹上的 minADE20 / minFDE20（米）。
- 论文原 Table 3 的 GraphTern、LBEBM-ET、SGCN-ET、EQMotion、TUTR、GPGraph 数字单独作为 `impute-then-predict reference`，不参与 direct 排名、加粗或相对提升计算。
- 缺失诊断：保留 Easy/Hard 内的精确缺失等级结果；缺失等级、末端缺失和最长连续缺失用于解释机制，不改变主表条件定义。

### 方法身份与比较边界

direct 主表只能包含以下两类结果：

1. 本仓库或外部方法在同一官方数据条件下重新训练、同一 direct 输入边界下评估的结果；
2. 明确标记为 direct-adapted control 的已核验外部实现。

TrajImpute 论文的 impute-then-predict 结果、论文引用数字和未重训的外部 checkpoint 不得放入 direct 主表。若某个论文 Table 3 方法无法完成 direct 适配，则保留在 reference block 或在比较矩阵中标记为未完成，不用简化实现冒充完整方法。

## Clean 数据验收门槛

在 Clean 训练前必须完成以下只读审计：

- canonical LOO 每个 fold 的 train/val/test 文件来源、hash、样本数和场景归属可追溯；
- 五个留出场景的测试样本数与 canonical 记录一致，不能使用重切窗版本的异常数量；
- train/val/test 不存在未来轨迹泄漏；
- Clean 输入无 NaN、无 missing mask，8 帧历史与 12 帧未来 shape 正确；
- 适配器输出与现有 GAST batch contract 一致，局部坐标、速度和邻居分组在完整历史条件下通过等价性检查；
- manifest 写入数据根、split 文件列表、hash、fold、seed、K、monitor、代码 revision 和 checkpoint 选择规则。

现有 `data/ETHUCY_benchmark_rebuilt` 只能作为历史重建产物，不能因文件存在而通过上述门槛。若 canonical raw source 不可访问，Clean 实验暂停，不能以旧结果或重建目录替代。

## 结果表与 artifact

正式结果至少包含：

- 五个场景的 `Clean / Easy / Hard` 条件表；
- 每个条件的 `minADE20/minFDE20`、样本数、macro average，以及必要的 micro average；
- GAST 与 direct-adapted controls 的方法身份、代码 revision、checkpoint 和选择指标；
- 单独的论文 reference block，注明其 impute-then-predict 信息边界；
- Easy/Hard 精确缺失等级附录；
- 数据审计记录和每个 cell 的 `results.json`。

结果生成器必须按条件、场景、方法、seed、K 和 protocol namespace 过滤，逐方法核验五场景完整性，去重后再聚合。旧 TrajGap-Bench/Mixed artifact 不能因为文件名相似而被纳入新表。

## 执行阶段

1. 只读审计官方 TrajImpute release、当前 direct adapter、旧协议产物和 canonical Clean source。
2. 实现 Easy/Hard 独立 protocol 参数与输出 namespace；保留旧代码但禁止其进入正式新表。
3. 完成 Clean canonical adapter 和最小真实 batch smoke；验证 split、shape、mask、样本数和 manifest。
4. 对 GAST 进行单场景、单 seed、短 epoch 端到端 smoke：训练、验证选点、K=20 评估、`results.json`。
5. 在同一 committed revision 下运行 GAST Clean/Easy/Hard 正式矩阵；按预注册 seed 扩展确认轮次。
6. 逐个接入已选 direct controls，保留方法原生训练/选点差异的审计记录。
7. 程序化生成与论文 Table 3 结构一致的三条件结果表，单独生成 impute reference block。
8. 完成结果完整性、协议元数据、代码 revision、聚合和论文表注审计后，才允许将数字写入正式论文结果。

## 验收标准

- 任何正式结果都能追溯到官方 TrajImpute release 或通过 Clean canonical 审计的原始 ETH/UCY split。
- Easy、Hard、Clean 没有 Mixed 混合训练或 zero-missing 冒充 Clean。
- direct 主表没有插补后输入、未来泄漏、论文引用数字冒充自测结果或简化 baseline。
- 每个方法每个条件都有完整的五场景 cell，结果 JSON 的 protocol、condition、split、seed、K 和 revision 一致。
- 表格结构与论文 Table 3 一致，但 direct 多模态指标和论文单轨 impute 指标被清楚区分。
- 测试集只用于最终报告；checkpoint、seed 和协议选择均在查看测试结果前冻结。
- 旧 TrajGap-Bench/Mixed 结果只作为历史记录，不进入新正式汇总。

## 待实现者决定的细节

- Clean canonical adapter 复用现有已审计实现，还是从 raw ETH/UCY 文件建立新的只读适配层；以能通过上述验收门槛者为准。
- Table 3 六个外部方法中，哪些能在 direct 输入边界下完成真实训练和评估；不能完成者只能保留为 reference，不得用简化替代。
- 正式确认 seed 数量、GPU 分配、每个方法的训练预算和是否报告置信区间；这些在启动长训练前写入 manifest 和执行清单。
