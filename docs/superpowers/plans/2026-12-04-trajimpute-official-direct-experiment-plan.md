# TrajImpute 官方 direct 实验迁移实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改动本轮工作区代码的前提下，规划将正式实验从旧 TrajGap-Bench/Mixed 迁移到 TrajImpute 官方 Easy/Hard direct 协议，并加入 GAST 的 canonical Clean LOO 重跑与论文 Table 3 风格结果表。

**Architecture:** 保留现有 TrajImpute pkl 读取和 direct 模型 batch contract，新增显式的 Easy/Hard protocol namespace；Clean 使用独立的 canonical ETH/UCY LOO 数据适配层，不能由 Easy 的 zero-missing 样本替代。训练 runner、评估器和结果生成器通过显式 `condition`、`protocol`、`split`、`K` 和 `manifest` 字段隔离三种条件，旧 TrajGap-Bench/Mixed artifact 只作为历史数据。

**Tech Stack:** Python 3.10 项目环境、PyTorch、PyTorch Lightning、Hydra、官方 TrajImpute pkl、canonical ETH/UCY 原始 txt/预处理样本、pytest、JSON/Markdown 结果生成。

**Spec:** `docs/superpowers/specs/2026-12-04-trajimpute-official-direct-experiment-design.md`

## Global Constraints

- 只使用 TrajImpute 官方 release 的 Easy/Hard 数据文件，不重新生成缺失数据、不重新切窗、不修改官方 pkl。
- Easy 与 Hard 分别训练、验证选点和测试，不使用 Mixed 合并训练。
- Clean 使用原始 ETH/UCY canonical leave-one-scene-out（LOO）split：每个 fold 用其余四个场景 train/val，留出一个场景 test；Easy test 的 `missing=0` 复制块只作诊断，不能替代 Clean。Clean 只作完整历史参照，不作与 Easy/Hard 的严格因果退化对照。
- direct 模型不使用外部插补器，也不使用未来真值填补历史；未来只作为监督和评估目标。
- 所有正式预测实验固定 `K=20`；改变 K 必须重新训练。
- GAST checkpoint 使用最终预测头的 `val_new_minFDE20` 选点；任何外部方法保留原生选点规则时，必须写入 manifest 和表注。
- 主表沿用论文 Table 3 的场景行与三条件列布局，列名为 `Clean`、`Easy`、`Hard`，单元格为 `ADE/FDE`；不在表名、条件名或单元格中另加 direct 标签；机器可读 artifact 仍记录 `minADE20/minFDE20`。
- **术语口径：** 数据集名沿用 **TrajImpute**；`easy` / `hard` 只能称为**缺失构造模式（modes）**，不得称 `protocol`（原文中 protocol 隐含先插补流程）；本文条件名固定为 `Clean` / `Easy` / `Hard`，不使用原文的 `soft imputed` / `hard imputed`。
- **表注必须写明：** (a) 本文直接以带掩码的缺失历史为输入，不使用插补器；(b) Easy/Hard 对应 TrajImpute 的 easy/hard 缺失构造模式，与原文 Table 3 的 imputed 条件信息条件不同，数值不可跨表比较；(c) 原文 impute-then-predict 数字仅列于独立 reference block，不参与排名与提升率计算。
- 论文 Table 3 的 impute-then-predict 数字只放独立 reference block，不参与 direct 排名、加粗或提升率计算。
- 旧 TrajGap-Bench/Mixed 输出不得按文件名相似性进入新正式汇总。
- 任何长训练前必须完成真实数据 smoke、manifest、checkpoint 选点和 `results.json` 验收。

## Review Focus

- **官方 test 的 `seq_start_end` 重复块 offset 缺陷：** 必须只在内存中重建，并证明场景分组连续且最后一个 end 等于样本数；由 Task 1 的 release audit 测试覆盖。
- **Clean 数据身份：** `data/ETHUCY_benchmark_rebuilt` 的 manifest 是历史重建版本，不能默认作为 canonical；由 Task 2 的 source/hash/sample-count 审计覆盖。
- **Clean 与 Easy/Hard 的条件混淆：** 结果和 manifest 必须同时记录 `condition`、`dataset`、`protocol`、`difficulty`、`split`；由 Task 3 的 protocol matrix 测试覆盖。
- **direct 与 impute-then-predict 指标混淆：** Table 3 风格只表示排版结构；reference block 与 direct 主表必须分开，且 `minADE20/minFDE20` 的 metric semantics 写入 JSON；由 Task 5 的 table-generation 测试覆盖。
- **部分方法或部分场景被误报为完整比较：** 聚合器必须按 method × condition 核验五场景完整性并拒绝缺 cell；由 Task 5 的 completeness tests 覆盖。

---

### Task 1: 冻结官方 TrajImpute release 审计与 Easy/Hard direct contract

**Files:**
- Modify: `src/datamodule/trajimpute_dataset.py`（协议标签、manifest-facing metadata、已有 release adapter；保留旧兼容路径直到正式切换完成）
- Modify: `tests/test_trajimpute_dataset.py`（官方 release 结构、样本计数和分组修复测试）
- Modify: `tests/test_trajimpute_metrics.py`（Easy/Hard direct 条件元数据测试，如需要）
- Create: `scripts/审计与校验/audit_trajimpute_official_release.py`
- Create: `docs/audits/trajimpute_direct_protocol_审计.md`

**Interfaces:**
- Consumes: 官方根目录 `/home/lbh/TrajImpute/dataset/TrajImpute`，现有 `load_trajimpute_pkl()`、`rebuild_seq_start_end()`、`TrajImputeDataset`。
- Produces: 可重复运行的 release audit JSON/Markdown；固定的 condition 值 `Easy`、`Hard`，以及包含 `dataset="TrajImpute"`、`task="direct_prediction"`、`condition`、`difficulty`、`split`、`K=20` 的结果元数据契约。不新增合并数据集与任务的名称。

- [ ] **Step 1: 写失败测试，锁定官方 30 文件和 Easy/Hard 分离。**

  在 `tests/test_trajimpute_dataset.py` 中增加测试：五个场景 × 两个 difficulty × 三个 split 共 30 个 pkl；每个 pkl 的 `obs_traj=[N,8,2]`、`pred_traj=[N,12,2]`、`missing_mask=[N,8,2]`；Easy 的样本缺失等级属于 `0..4`，Hard 属于 `4..7`；训练/验证/测试数据不被 adapter 合并。

- [ ] **Step 2: 运行测试确认缺少 contract 或审计输出。**

  Run: `pytest -q tests/test_trajimpute_dataset.py tests/test_trajimpute_metrics.py`

  Expected: 新增的 protocol/manifest 断言至少有一项失败，旧测试结果单独记录；不得以旧 TrajGap 结果代替失败证据。

- [ ] **Step 3: 实现 release audit 和显式 condition metadata。**

  在 `scripts/审计与校验/audit_trajimpute_official_release.py` 中提供：

  - `audit_release(data_root: str) -> dict`：遍历 30 个官方 pkl，校验 shape、NaN-mask 一致性、未来无 NaN、至少一个有效历史帧、Easy/Hard 缺失等级和 split 文件存在性；
  - `audit_seq_groups(...)`：验证 `rebuild_seq_start_end()` 的输出是 `[0,N)` 的连续不重叠分区，最后 end 为 N；
  - 输出 `release_manifest.json` 和人读 Markdown，记录每个文件的 hash、样本数、缺失等级计数、修复规则和 source root；
  - 让 direct 评估结果 metadata 记录 `dataset="TrajImpute"`、`condition`、`difficulty`、`direct_prediction=true`、`imputation=false`、`K=20`、`metric_semantics`，但不要把论文 reference 伪装成 direct artifact。

  runner 的正式 protocol 配置在本任务只规划接口，不删除旧 `trajgap-bench` 兼容项；后续 Task 3 才让正式入口默认拒绝旧 protocol。

- [ ] **Step 4: 运行官方 release audit 和相关测试。**

  Run: `PYTHONPATH=. python scripts/审计与校验/audit_trajimpute_official_release.py --data-root /home/lbh/TrajImpute/dataset/TrajImpute --output docs/audits/trajimpute_direct_release_manifest.json`

  Run: `pytest -q tests/test_trajimpute_dataset.py tests/test_trajimpute_metrics.py`

  Expected: 30/30 文件通过；Easy/Hard 条件和 seq group 修复通过；输出中没有 Mixed 或 TrajGap 作为正式 condition。

- [ ] **Step 5: Commit。**

  ```bash
  git add src/datamodule/trajimpute_dataset.py tests/test_trajimpute_dataset.py tests/test_trajimpute_metrics.py scripts/审计与校验/audit_trajimpute_official_release.py docs/audits/trajimpute_direct_protocol_审计.md
  git commit -m "test: freeze TrajImpute direct release contract"
  ```

---

### Task 2: 建立并验收 canonical Clean ETH/UCY LOO 数据适配

**Files:**
- Create: `src/datamodule/ethucy_clean_dataset.py`
- Create: `src/datamodule/ethucy_clean_datamodule.py`
- Create: `conf/datamodule/ethucy_clean.yaml`
- Modify: `tests/test_ethucy_dataset.py`
- Modify: `tests/test_ethucy_trainer.py`
- Create: `tests/test_ethucy_clean_protocol.py`
- Create: `scripts/审计与校验/audit_ethucy_canonical_loo.py`
- Create: `docs/audits/ethucy_canonical_loo_审计.md`

**Interfaces:**
- Consumes: canonical raw root `/home/lbh/datasets/trajectory_prediction/eth_ucy/original`；当前 `data/ETHUCY_benchmark_rebuilt/manifest.json` 只能作为待核对历史记录，不能直接作为通过依据。
- Produces: `EthUcyCleanDataset(data_root, held_out_scene, split, obs_len=8, pred_len=12)` 和 `EthUcyCleanDataModule(...)`；每个 LOO fold 的 source file list、hash、样本数、held-out scene 和完整历史 batch contract；Clean manifest 标记 `condition="Clean"`、`dataset="ETH/UCY canonical"`、`protocol="canonical-loo-clean"`、`missing_mask=false`。

- [ ] **Step 1: 写失败测试，锁定 canonical LOO 样本与完整历史语义。**

  在 `tests/test_ethucy_clean_protocol.py` 增加测试：

  - 每个 held-out scene 的 test 样本数为 canonical 记录的 `ETH=181`、`HOTEL=1053`、`UNIV=24334`、`ZARA1=2253`、`ZARA2=5833`；其余四个场景只能出现在该 fold 的 train/val；
  - 每个 fold 的 train/val 不包含 held-out test source file；
  - 所有历史坐标有限、没有 missing mask，shape 为 8→12；
  - 生成的 batch keys 与 `trajimpute_collate_fn` 及模型需要的 keys 兼容；
  - 不读取 `/home/lbh/GAST-PF/data/ETHUCY_benchmark_rebuilt` 作为 Clean 数据源。

- [ ] **Step 2: 运行测试确认当前 Clean adapter 不满足新 contract。**

  Run: `pytest -q tests/test_ethucy_clean_protocol.py`

  Expected: FAIL，原因应明确指出当前仓库没有可直接用于新 Clean protocol 的正式 dataset/datamodule 接口，不能把旧结果文档当作通过。

- [ ] **Step 3: 实现 canonical source audit。**

  在 `audit_ethucy_canonical_loo.py` 中实现：

  - 读取 canonical raw source，不重建窗口；
  - 依据 canonical fold manifest 记录 train/val/test source files、sha256、source rows、frames、pedestrians 和 sample counts；
  - 逐 fold 验证留出 scene、文件不重叠、future trajectory 不泄漏和样本数；
  - 明确拒绝 `data/ETHUCY_benchmark_rebuilt` 的 `ethucy_benchmark_v1` 版本，除非其 source hash 和样本数完全通过独立核验；
  - 输出一个固定的 Clean split manifest，后续 runner 只消费该 manifest，不动态猜 split。

- [ ] **Step 4: 实现 `EthUcyCleanDataset` 和 `EthUcyCleanDataModule`。**

  - `EthUcyCleanDataset` 只加载审计 manifest 指定的 source files；每个 fold 的 train/val 为其余四场景，test 为唯一 held-out scene；
  - 使用现有 ETH/UCY 的 8 history + 12 future、actor-centric focal sample 和邻居分组逻辑；
  - 完整历史下的局部 origin、velocity、relative displacement 与现有完整历史实现做等价性测试；
  - 输出 `condition="Clean"`、`held_out_scene`、`fold` 和 sample identity，禁止 `missing_count` 被误填为 Easy/Hard 诊断字段；
  - DataModule 的 train/val/test 只由 fold manifest 决定，不允许通过 `zero_missing_only` 或 TrajImpute pkl fallback 构造 Clean。

- [ ] **Step 5: 运行 Clean audit、dataset tests 和最小真实 batch smoke。**

  Run: `PYTHONPATH=. python scripts/审计与校验/audit_ethucy_canonical_loo.py --data-root /home/lbh/datasets/trajectory_prediction/eth_ucy/original --output docs/audits/ethucy_canonical_loo_manifest.json`

  Run: `pytest -q tests/test_ethucy_clean_protocol.py tests/test_ethucy_dataset.py tests/test_ethucy_trainer.py`

  Expected: 五个 fold 的 canonical test counts 通过；Clean batch 无 NaN/mask；旧 rebuilt 目录不在 source files 中。

- [ ] **Step 6: Commit。**

  ```bash
  git add src/datamodule/ethucy_clean_dataset.py src/datamodule/ethucy_clean_datamodule.py conf/datamodule/ethucy_clean.yaml tests/test_ethucy_clean_protocol.py tests/test_ethucy_dataset.py tests/test_ethucy_trainer.py scripts/审计与校验/audit_ethucy_canonical_loo.py docs/audits/ethucy_canonical_loo_审计.md
  git commit -m "feat: add canonical ETH-UCY clean protocol"
  ```

---

### Task 3: 将训练/评估 runner 改为显式 Clean/Easy/Hard protocol matrix

**Files:**
- Modify: `scripts/训练与评估/run_trajimpute_experiments.py`
- Modify: `conf/config_missing_aware_trajimpute.yaml`
- Modify: `conf/datamodule/trajimpute.yaml`
- Modify: `scripts/结果分析/evaluate_trajimpute_direct.py`
- Create: `tests/test_trajimpute_protocol_matrix.py`
- Modify: `tests/test_trajgap_benchmark_name.py`（确认旧协议只作为历史兼容，不进入新正式入口）

**Interfaces:**
- Consumes: Task 1 的 release contract 和 Task 2 的 Clean split manifest。
- Produces: runner 的显式 `--protocol {easy-direct,hard-direct,clean-loo}` 或等价内部 mapping；每个 run 的 `manifest.json` 和 `results.json` 都带 `condition`、`dataset`、`task="direct_prediction"`、`protocol`、`split`、`K`、`monitor`、`imputation=false`、source files 和 git revision。CLI protocol 值只用于区分运行条件，不构成新的公开数据集或 benchmark 名称。

- [ ] **Step 1: 写失败测试，锁定三条件不会互相串用。**

  在 `tests/test_trajimpute_protocol_matrix.py` 中测试：

  - Easy protocol 的 train/val/test difficulty 均为 `Easy`；
  - Hard protocol 的 train/val/test difficulty 均为 `Hard`；
  - 任一正式 protocol 的 train/val difficulty 不包含 `TrajGap` 或 `[Easy, Hard]`；
  - Clean protocol 只接受 canonical LOO manifest，不接受 TrajImpute `zero_missing_only`；
  - 三个 protocol 使用不同 output root/tag，不能共用一个 run directory；
  - `K != 20`、缺失 checkpoint monitor 或 condition/protocol 不一致时 fail closed。

- [ ] **Step 2: 运行测试确认 runner 当前只允许旧 TrajGap-Bench。**

  Run: `pytest -q tests/test_trajimpute_protocol_matrix.py`

  Expected: FAIL，当前 `PROTOCOLS` 只有 `trajgap-bench`，且 `_run_one_scene_locked()` 明确拒绝非 TrajGap dataset。

- [ ] **Step 3: 实现 protocol mapping 和 manifest contract。**

  - 保留旧 runner 代码作为历史兼容，但正式新 protocol 显式写入 `PROTOCOLS`；
  - Easy/Hard 映射到 `TrajImputeDataModule`，`difficulty/train_difficulties/val_difficulties/test_difficulties` 分别只含对应 difficulty；
  - Clean 映射到 `EthUcyCleanDataModule` 和 fold manifest；
  - 将 `build_manifest()`、`scene_manifest()`、resume contract 和 output tag 的 dataset/condition/protocol 字段统一；
  - Clean 的 checkpoint selection 仍按最终预测头 `val_new_minFDE20`，但 manifest 同时记录 `held_out_scene`/fold；
  - 新正式入口拒绝把 `trajgap-bench`、`mixed-direct` 或 `TrajGap` 作为正式新表输入。

- [ ] **Step 4: 修改 direct evaluator 接受三条件且不改变指标数学。**

  - 继续使用现有 `DirectEvaluator` 的普通 `minADE20/minFDE20`；
  - 将 `difficulty` 与 `condition` 分开，Clean 结果不走 missing severity 分箱；
  - results metadata 写入 `metric_semantics="best-of-20 direct prediction"`、`imputation=false` 和 source manifest；
  - 复用有效 `results.json` 时先验证 protocol/condition/split/K/sample count，错误或 partial output 才删除并重跑。

- [ ] **Step 5: 运行 protocol matrix、CLI help 和静态检查。**

  Run: `PYTHONPATH=. python scripts/训练与评估/run_trajimpute_experiments.py --help`

  Run: `pytest -q tests/test_trajimpute_protocol_matrix.py tests/test_trajimpute_dataset.py tests/test_trajimpute_metrics.py`

  Run: `python -m py_compile scripts/训练与评估/run_trajimpute_experiments.py scripts/结果分析/evaluate_trajimpute_direct.py src/datamodule/trajimpute_dataset.py src/datamodule/ethucy_clean_dataset.py src/datamodule/ethucy_clean_datamodule.py`

  Expected: help 列出三条件 protocol；旧 protocol artifact 不会被新 protocol 自动收集；测试和编译通过。

- [ ] **Step 6: Commit。**

  ```bash
  git add scripts/训练与评估/run_trajimpute_experiments.py conf/config_missing_aware_trajimpute.yaml conf/datamodule/trajimpute.yaml scripts/结果分析/evaluate_trajimpute_direct.py tests/test_trajimpute_protocol_matrix.py tests/test_trajgap_benchmark_name.py
  git commit -m "feat: separate Clean Easy Hard experiment protocols"
  ```

---

### Task 4: 完成 GAST 三条件端到端 smoke，不启动正式长训练

**Files:**
- Modify: `tests/test_trajimpute_protocol_matrix.py`
- Create: `docs/audits/trajimpute_direct_smoke_checklist.md`
- Create: `docs/audits/trajimpute_direct_smoke_results.json`（仅执行 smoke 后生成）

**Interfaces:**
- Consumes: Task 2 的 Clean manifest、Task 3 的三条件 runner、现有 `train.py`/Lightning checkpoint contract 和 direct evaluator。
- Produces: 每个条件至少一个场景的真实 train→val checkpoint selection→K=20 eval→`results.json` artifact；该任务只定义 smoke，不启动正式 seed/五场景长跑。

- [ ] **Step 1: 为三条件 smoke 写验收测试。**

  测试检查每个 smoke artifact：manifest condition/protocol 正确、K=20、monitor 为 `val_new_minFDE20`、checkpoint 路径存在、结果样本数大于 0、所有预测指标 finite、`imputation=false`，并且 Clean 没有 missing severity 条件字段。

- [ ] **Step 2: 用真实数据执行最小 smoke。**

  计划命令形态：

  ```bash
  PYTHONNOUSERSITE=1 PYTHONPATH=. python scripts/训练与评估/run_trajimpute_experiments.py \
    --protocol trajimpute-easy --variant GAST --scenes ETH-M \
    --seed 2024 --gpu 3 --epochs 1 --smoke --limit-batches 2 \
    --output-root outputs/smoke/trajimpute_easy
  ```

  Hard 使用独立 `outputs/smoke/trajimpute_hard`；Clean 使用 canonical LOO 的 ETH held-out fold 和独立 `outputs/smoke/clean_loo_eth`。实际 GPU 必须先按仓库 compute 规则检查，不能静默改 CPU 或抢占其他任务。

- [ ] **Step 3: 验证 smoke artifact 和进程状态。**

  检查 `manifest.json`、`runs_*.json`、checkpoint、metrics.csv、eval `results.json`，并确认训练进程结束且没有 orphan writer。若失败，区分 adapter/protocol 错误、训练错误和 evaluator 错误，不把 smoke failure 当成科学负结果。

- [ ] **Step 4: 运行 smoke tests 和结果 schema audit。**

  Run: `pytest -q tests/test_trajimpute_protocol_matrix.py tests/test_trajimpute_metrics.py`

  Run: `git diff --check`

  Expected: Easy、Hard、Clean 三个独立 smoke cell 均有可读 artifact；旧输出目录未被覆盖。

- [ ] **Step 5: Commit smoke contract/checklist，不提交大型训练产物。**

  ```bash
  git add tests/test_trajimpute_protocol_matrix.py docs/audits/trajimpute_direct_smoke_checklist.md
  git commit -m "test: verify three-condition direct smoke contract"
  ```

---

### Task 5: 重写结果收集器，生成论文 Table 3 风格的 Clean/Easy/Hard direct 表

**Files:**
- Modify: `docs/tools/gen_leaderboard_tables.py` 或 Create: `docs/tools/gen_trajimpute_direct_tables.py`（若现有生成器与旧协议耦合过深则新建）
- Create: `tests/test_trajimpute_direct_tables.py`
- Create: `docs/results/trajimpute_direct_leaderboard.md`
- Create: `docs/results/trajimpute_direct_reference.md`
- Modify: `docs/results/README.md`
- Modify: `docs/目录说明.md`

**Interfaces:**
- Consumes: 每个 method × condition × scene × seed 的验证过的 `results.json`，Task 1/2 的 source manifests，以及论文 Table 3 的 reference values。
- Produces: direct 主表、单独 impute reference block、逐条件/逐场景/五场景 macro 与可选 micro 聚合；缺 cell、重复 artifact、protocol mismatch、K mismatch 或错误信息边界时拒绝写表。

- [ ] **Step 1: 写失败测试，锁定 direct/reference 隔离和完整性。**

  在 `tests/test_trajimpute_direct_tables.py` 中构造临时 results：

  - direct `Clean/Easy/Hard` 三条件均有五场景时，生成 Table 3 风格条件行；
  - 任一 method 缺一个 scene 或 condition 时，聚合器返回错误而不是生成部分 Avg；
  - `protocol="trajgap-bench"`、`mixed-direct`、`imputation=true` 或 `K!=20` 的 artifact 被排除并报告原因；
  - reference JSON/CSV 只能进入 reference block，不能参与 direct best 加粗；
  - macro 是五场景等权，micro 按结果 sample count 加权，二者不互相替代；
  - table footnote 明确 direct `minADE20/minFDE20` 与论文单轨 impute `ADE/FDE` 不同。

- [ ] **Step 2: 运行测试确认旧生成器会错误收集 Mixed/TrajGap 或无法表达 Clean。**

  Run: `pytest -q tests/test_trajimpute_direct_tables.py`

  Expected: FAIL，旧生成器的 `METHODS` 和 `discover_gast_results()` 绑定旧协议，不能满足三条件表。

- [ ] **Step 3: 实现 protocol-aware collector。**

  - 以结构化 identity `(method, condition, scene, split, seed, K, protocol, git_revision)` 过滤；
  - 逐 method/condition 核验五场景恰好一个有效 cell，重复或跨 revision 时 fail closed；
  - Clean 不计算 missing severity；Easy/Hard 保留 exact missing-level appendix；
  - 表格采用论文 Table 3 的 `scene -> Clean/Easy/Hard` 组织，单元格显示 `ADE/FDE`；底层仍从 `minADE20/minFDE20` artifact 生成；
  - 生成器自动输出表注，内容包含：本文为 direct prediction（无插补器）、Easy/Hard 为缺失构造模式而非原文的 imputed 条件、原文数字仅作 reference 不参与排名；
  - 结果表只展示 direct-adapted controls，论文 Table 3 的六个 impute-then-predict 方法写入独立 reference 文档；
  - 所有表格数字来自 artifacts 现算，不能手填旧文档数字。

- [ ] **Step 4: 生成并检查 Markdown/LaTeX（如已有项目流程要求）。**

  Run: `PYTHONPATH=. python docs/tools/gen_trajimpute_direct_tables.py --check`

  Run: `PYTHONPATH=. python docs/tools/gen_trajimpute_direct_tables.py --write`

  Run: `pytest -q tests/test_trajimpute_direct_tables.py`

  Expected: direct leaderboard 与 reference 分离；五场景、三条件、macro/micro 和 metric semantics 均可追溯；旧方法名只在 reference 或 scope 注中出现。

- [ ] **Step 5: Commit table generator and schema tests.**

  ```bash
  git add docs/tools/gen_trajimpute_direct_tables.py tests/test_trajimpute_direct_tables.py docs/results/trajimpute_direct_leaderboard.md docs/results/trajimpute_direct_reference.md docs/results/README.md docs/目录说明.md
  git commit -m "feat: generate TrajImpute direct comparison tables"
  ```

---

### Task 6: 冻结正式矩阵并执行 GAST Clean/Easy/Hard 重跑

**Files:**
- Create: `docs/experiments/trajimpute_direct_execution_manifest.yaml`
- Create: `docs/experiments/trajimpute_direct_run_log.md`
- Modify: `docs/results/trajimpute_direct_leaderboard.md`（仅由生成器更新）
- Create: `outputs/trajimpute_direct/<condition>/<method>/<seed>/...`（运行产物，不纳入代码 commit）

**Interfaces:**
- Consumes: Tasks 1–5 的审计、runner、smoke 和 table generator；用户在启动前明确正式 seed 数量、GPU 分配、epochs/batch/precision 和 direct control 集合。
- Produces: 每个 condition × scene × method × seed 的完整 checkpoint/eval artifact、manifest、`results.json` 和最终表格。

- [ ] **Step 1: 在首次长训练前冻结执行 manifest。**

  写入：`condition ∈ {Clean, Easy, Hard}`、五个 scene、方法集合、seed 集合、K=20、epoch、batch、precision、lr、weight decay、monitor、source manifest hash、代码 revision、GPU lane、输出 root、external method selection rules 和停止/判负规则。正式矩阵不得在看到 test 结果后改变。

- [ ] **Step 2: 先执行 GAST 单条件五场景 screening，再决定确认 seed。**

  每个 condition 使用独立 output root；Clean 每个 held-out scene 遵守 canonical LOO，Easy/Hard 每个 scene 使用对应官方 release。screening 只用于发现 plumbing/训练问题，不能写入论文主表。

- [ ] **Step 3: 按固定 seed 执行确认矩阵。**

  使用 `setsid`/外部 supervisor 的 detached launcher，按 GPU 负载而非 scene 数平衡；每个 output root 单 writer；runner、train child、checkpoint mtime、GPU PID 和 results arrival 必须可监控。不要删除或覆盖旧 TrajGap/Mixed 产物。

- [ ] **Step 4: 逐 cell 验证并追加结果文件。**

  每个 cell 必须有 manifest、选中 checkpoint、validation monitor、eval `results.json`、样本数和 finite metrics；按 method × condition 核验五场景完整后才能生成 Avg。若断点续训时代码或协议 revision 变化，标记 mixed-revision 并重跑，不得静默合并。

- [ ] **Step 5: 生成正式 Table 3 风格 direct 表和 reference 表。**

  Run: `PYTHONPATH=. python docs/tools/gen_trajimpute_direct_tables.py --write`

  Run: `pytest -q tests/test_trajimpute_direct_tables.py`

  Expected: 表格只含新协议 artifact；Clean/Easy/Hard 条件清楚；direct 与 impute reference 不混榜；所有 method/condition 五场景完整。

- [ ] **Step 6: 运行最终仓库验证。**

  Run: `python -m compileall -q src scripts docs/tools`

  Run: `pytest -q`

  Run: `git diff --check`

  Run: `rg -n "TrajGap-Bench|mixed-direct|Mixed" docs/results docs/tools`，只允许历史范围说明或明确 exclusion 注，不允许新主表/新 manifest 使用旧协议。

  Run: `git status --short --branch`，确认只存在本任务允许的代码、审计和文档变更，训练 outputs 不被误提交。

- [ ] **Step 7: Commit formal protocol and documentation changes.**

  ```bash
  git add docs/experiments/trajimpute_direct_execution_manifest.yaml docs/experiments/trajimpute_direct_run_log.md docs/results docs/tools
  git commit -m "docs: freeze TrajImpute direct experiment matrix"
  ```

## Handoff

本计划只定义实施步骤，没有执行代码修改或训练。后续执行前必须先确认：

1. Clean canonical source audit 已通过；
2. 三条件 smoke 已通过；
3. direct control 方法集合和正式 seed/预算已冻结；
4. 用户选择 `superpowers:subagent-driven-development` 或 native `superpowers:executing-plans` 执行本计划。
