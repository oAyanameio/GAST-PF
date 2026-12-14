# 基于 TrajImpute 官方 release 的 direct 预测实验设计

## 意图与研究问题

本实验重新建立 GAST-PF 的正式实验口径，放弃现有 TrajGap-Bench 作为对外协议名称和 Mixed 训练口径，但保留 direct 预测任务：模型直接接收带缺失观测的历史轨迹及其有效性掩码，预测完整的未来 12 帧，不使用外部插补器，也不使用未来真值填补历史。

- 实验要回答：在 TrajImpute 官方数据发布及其 Easy/Hard 数据构造下，GAST 能否在不恢复缺失坐标的条件下生成多模态未来轨迹；GAST 在完整历史、Easy 缺失和 Hard 缺失之间的结果如何变化。其他方法不在本轮重跑范围内。

本文使用 TrajImpute 官方 release、官方 easy/hard 缺失构造和官方 train/val/test 划分，另行进行 direct 预测实验；外部插补器不进入本实验数据流。

### 术语口径（对外写作必须遵守）

| 术语 | 含义 | 本文用法 |
|---|---|---|
| **TrajImpute** | 数据集名（"an imputation-centric trajectory prediction dataset"） | **直接沿用**，作为数据集名使用，不另造名称 |
| **easy / hard mode** | 数据构造策略（缺失时长不同） | **沿用**，指数据本身的缺失构造 |
| **easy / hard protocol** | 实验协议标签 | **不使用**；条件名指缺失构造模式，不指含插补的评测流程 |

因此：数据集名可以、也应当叫 TrajImpute；条件层面一律用 "easy 与 hard 缺失构造模式（modes）"，避免 "protocol" 一词。

## 目标

- 使用 TrajImpute 官方 release，不重新生成缺失数据、不重新切窗、不改写官方 pkl。
- 按官方 Easy 与 Hard 条件分别训练、验证选点和测试，不使用 Mixed 合并训练。
- 增加一个独立的 canonical Clean 实验：使用原始 ETH/UCY 完整历史数据及 canonical leave-one-scene-out（LOO）划分；每个 fold 使用其余四个场景的 train/val，留出一个场景 test，不把 Easy test 中的 `missing=0` 复制块当作 Clean 数据集。
- 结果表按场景与 Clean、Easy、Hard 条件组织；条件名和单元格指标使用本实验定义。
- 统一记录数据源、split、输入信息边界、seed、K、checkpoint monitor、代码 revision、checkpoint 和结果 artifact。
- 所有 direct 主结果从实际 `results.json` 程序化生成；不嵌入其他信息条件下的外部指标。

## 非目标

- 不将其他信息条件下的外部指标作为 direct 实验结果或对照。
- 不再维护或扩展 TrajGap-Bench/Mixed 作为正式主实验协议。
- 不把 TrajImpute 数据资源或 Easy/Hard 官方构造重新主张为本文贡献。
- 不把现有 `data/ETHUCY_benchmark_rebuilt` 目录直接视为 canonical Clean 数据源；该目录的 manifest 标记为重建版本，必须通过独立数据审计后才能使用，默认排除。
- 不用测试集选择 seed、训练策略、缺失等级分箱或表格加粗规则。

## 约束与事实依据

- 官方 TrajImpute release 包含五个场景：ETH、HOTEL、UNIV、ZARA1、ZARA2；每个场景含 Easy/Hard 与 train/val/test。
- 历史长度为 8 帧，未来长度为 12 帧，帧间隔为 0.4 s；未来目标完整，缺失只出现在历史观测。
- Easy 缺失帧数为 0、1、2、3、4；Hard 缺失帧数为 4、5、6、7。官方 test 按缺失等级复制原始测试轨迹，以支持固定缺失等级比较。
- 官方 release 的训练/验证保持原始轨迹规模，测试集按缺失等级扩展；direct 适配必须保留这一结构。
- 官方 test pkl 的 `seq_start_end` 存在重复块未加 offset 的 release 缺陷；适配器可以在内存中确定性重建分组，但不得修改官方文件，并必须记录修复规则。
- 评估使用 `K=20` 候选轨迹，误差计算对候选轨迹取最小 ADE/FDE。主表按场景分组并列出 `Clean`、`Easy`、`Hard` 条件，单元格报告 `minADE20/minFDE20`。
- **表注必须写明以下两点**：
  1. 本文直接以带有效性掩码的缺失历史为输入，**不使用任何插补器**；
  2. `Easy` 与 `Hard` 对应 TrajImpute 的 easy / hard **缺失构造模式**；Clean 是独立 canonical ETH/UCY LOO 完整历史参照。
- Clean 使用原始 ETH/UCY canonical LOO split：每次留出一个场景测试，其余四个场景提供 train/val。Clean 只作为完整历史参照，不与 Easy/Hard 的分别训练结果作严格因果退化比较；Clean 的测试样本数和 split 文件必须在运行前通过审计锁定。

## 方案与取舍

### 方案一：官方 release 上的 Easy/Hard direct + canonical Clean（选定）

Easy 和 Hard 各自拥有独立的 train/val/test 链路；Clean 另用原始 ETH/UCY LOO 链路。结果表按场景分组，并报告 `minADE20/minFDE20`。

优点是保留 direct 研究问题，同时最大限度继承官方数据、构造规则和划分；Clean 还能提供完整历史参照。代价是 Clean 与 Easy/Hard 的数据来源和训练条件不同，必须在表注中明确其用途是完整历史参照，不把三者差值解释为纯粹缺失效应，也不把三者说成完全同一数据子集。

### 方案二：只使用 TrajImpute Easy/Hard，以外部结果替代 Clean

该方案不能提供 GAST 自己的 canonical Clean direct 结果，也不能用其他方法或协议的数值代替本模型实测结果；该方案不符合当前决定，排除。

### 方案三：对缺失历史先插补再预测

该方案改变了 direct 输入边界，违反当前实验任务约束，排除。

## 实验协议

### 条件与数据

| 条件 | 训练 | 验证 | 测试 | 输入 |
|---|---|---|---|---|
| Clean | 其余四场景 canonical LOO train | 其余四场景 canonical LOO val | 留出场景 canonical test | 完整历史 |
| Easy | 官方 Easy train | 官方 Easy val | 官方 Easy test | 缺失历史 + mask，禁止插补 |
| Hard | 官方 Hard train | 官方 Hard val | 官方 Hard test | 缺失历史 + mask，禁止插补 |

Easy 与 Hard 不合并训练。每个条件都使用独立输出根和独立 manifest。Clean 不使用 Easy test 的 zero-missing 复制块替代原始完整数据。

### 模型、选点与评估

- 方法：GAST 主方法及完成 direct 输入适配、训练配置和 checkpoint 核验的对照方法；学术相关工作与实验对照分别按各自门槛筛选。
- 候选数：`K=20`；改变 K 必须重新训练，不允许从其他 K 的 checkpoint 直接评估。
- checkpoint：每个方法只使用其预先声明的验证集选择指标；GAST 使用最终预测头对应的 `val_new_minFDE20`。外部方法如保留原生选点规则，必须在表注中显式披露。
- 主结果：每个场景报告 `minADE20/minFDE20`，并计算五场景 macro average；可同时保留 micro average，但不以 micro 替代 macro。
- Clean、Easy、Hard 的结果按场景列出，单元格为 `minADE20/minFDE20`；结果 JSON 保留相同机器可读语义。
- 表注按以下模板书写：

  > 本文直接以带有效性掩码的缺失历史为输入进行多模态轨迹预测，不使用插补器恢复缺失坐标。`Easy` 与 `Hard` 对应 TrajImpute 的 easy 与 hard 缺失构造模式；`Clean` 为独立 canonical ETH/UCY LOO 完整历史参照。指标为 20 条候选轨迹上的 minADE20 / minFDE20（米）。
- 缺失诊断：保留 Easy/Hard 内的精确缺失等级结果；缺失等级、末端缺失和最长连续缺失用于解释机制，不改变主表条件定义。

### 方法身份与比较边界

direct 主表只能包含以下两类结果：

1. 本仓库或外部方法在同一官方数据条件下重新训练、同一 direct 输入边界下评估的结果；
2. 明确标记为 direct-adapted control 的已核验外部实现。

未经同协议重训和核验的外部结果及 checkpoint 不得放入 direct 主表。未完成 direct 适配的对照方法不列入实验结果，不用简化实现冒充完整方法。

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
- 实验数据来源说明，明确 TrajImpute release 仅作数据与划分来源；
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
7. 程序化生成 Clean/Easy/Hard direct 结果表，并核验五场景完整性和结果来源。
8. 完成结果完整性、协议元数据、代码 revision、聚合和论文表注审计后，才允许将数字写入正式论文结果。

## 验收标准

- 任何正式结果都能追溯到官方 TrajImpute release 或通过 Clean canonical 审计的原始 ETH/UCY split。
- Easy、Hard、Clean 没有 Mixed 混合训练或 zero-missing 冒充 Clean。
- direct 主表没有插补后输入、未来泄漏、未经同协议评估的外部数值或简化 baseline。
- 每个方法每个条件都有完整的五场景 cell，结果 JSON 的 protocol、condition、split、seed、K 和 revision 一致。
- 结果表只包含同一 direct 输入边界下实际训练和评估的模型结果。
- 测试集只用于最终报告；checkpoint、seed 和协议选择均在查看测试结果前冻结。
- 旧 TrajGap-Bench/Mixed 结果只作为历史记录，不进入新正式汇总。

## 待实现者决定的细节

- Clean canonical adapter 复用现有已审计实现，还是从 raw ETH/UCY 文件建立新的只读适配层；以能通过上述验收门槛者为准。
- 哪些已筛选对照方法能在 direct 输入边界下完成真实训练和评估；未完成者不进入结果表。
- 正式确认 seed 数量、GPU 分配、每个方法的训练预算和是否报告置信区间；这些在启动长训练前写入 manifest 和执行清单。
