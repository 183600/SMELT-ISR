# 设计-准备阶段方法学差距与改进路线（data processing 视角）

本文档归档设计-准备阶段已识别的方法学差距与已落地/待落地的改进项，侧重**数据处理管线**（切分、清洗、审计、血缘、配比）的科研严谨性。与 `../ANALYSIS_IMPROVEMENTS.md` 互补：后者侧重统计推断与结果分析，本文档侧重数据层面的泄露、污染、可复现与功效影响。

> 约束：`.github/` 目录与任何 `README*.md` 不得删除、修改或移动；本文档只增不改，不重命名已有键。

---

## 1. 数据处理管线现状（已落地）

| 模块 | 作用 | 实现文件 |
|------|------|----------|
| 管线完整性探测 | 切分边界连续性、窗口起点可复现、x/y 逐位对齐、值域 [0,256) | `exp/part_007_data_pipeline.py` `probe_data_pipeline()` |
| 数据审计 | 值域、UTF-8/NUL 完整性、字节/二元组/条件 JS 偏移、时间边界漂移、窗口签名扫描、内容定义分块泄露、近重复、退化值、群组重复 | `exp/part_008_data_audit.py`、`exp/part_010_data_gates.py` `audit_data_splits()` |
| 训练集清洗 | 群组级精确去重、跨 split 共享分块、近重复、损坏字节（群组/字节级）、退化群组/连续段 | `exp/part_009_data_cleaning.py` |
| 数据门控 | 泄露硬门、`--strict-data-audit`、评估集重复硬门、测试集标签完整性 | `exp/part_010_data_gates.py` `enforce_*_gate()` |
| 预注册数据块 | 清洗开关、切分比例、群组分隔符、方法论扩展段逐键冻结 | `exp/part_049_data_plan.py` `data_plan_*_block()` |
| 数据卡 | 来源/构成/预处理/局限（auto_hints，只由证据推导，无人为叙述） | `exp/part_063_data_card.py` `build_data_card()` |
| 数据血缘 | raw → split → 清洗 → 有效训练集 → 统计基线 → 模型训练 的 DAG，DOT/Mermaid 导出 | `exp/part_065_data_lineage.py` `build_data_lineage()` |
| 数据清单 | 切分事实（边界、指纹、窗口数、群组数、清洗规则），独立于运行运行归档 | `exp/part_067_data_manifest.py` `build_data_manifest()` |
| 重切分敏感性 | K 个确定性子种子重切分，train↔val JS/未见字节值跨切分波动与 z 分数 | `exp/part_066_resplit_audit.py` |
| 子群体偏移 | 按领域清单分层的字节占比、域内 JS、长度桶构成差、域内未见字节 | `exp/part_064_subpopulation_shift.py` |
| 数据配比 | 目标领域配比反解逐群组权重，达成配比与声明配比的差额披露 | `exp/part_070_data_mixture.py` |
| 清洗消融 | 7 种清洗臂的因子对照，clean_train_against_test 修饰符 | `exp/part_073_cleaning_ablation.py` |
| 位级复现性验证 | 同数据 + 同参数两次构建协议指纹逐位一致性 | `exp/part_007_data_pipeline.py` `verify_data_processing_reproducibility()` |
| 清洗统计功效影响 | 基于 drop_fraction 的 MDE 膨胀因子与额外种子数 | `exp/part_007_data_pipeline.py` `quantify_cleaning_statistical_impact()` |
| 先划分再处理验证 | 清洗区间不越界、test 不参与清洗决策、train_cleaning 记录与开关一致 | `exp/part_007_data_pipeline.py` `verify_split_first_then_process()` |

---

## 2. 已识别差距与改进项（按优先级）

### P0 — 阻断性差距（合入前必须覆盖）

| 编号 | 差距 | 影响 | 改进项 | 责任模块 |
|------|------|------|--------|----------|
| G1 | `docs/design_improvements.md` 缺失，被 `docs/INDEX.md`、`cli_reference.md`、`replication_ladder.md`、`design_preparation.md` 引用 | `doc-references` 门报悬空引用，`make check` 失败 | 补齐本文档，逐项对齐已落地工具 | `docs/design_improvements.md` |
| G2 | 数据处理审计结果无单一可行动的健康分，研究者需逐条翻阅 warnings | 容易漏看关键问题，跨运行可比性差 | 新增数据质量评分卡，把泄露/偏移/噪声/重复/清洗影响聚合为可比度量 | `exp/part_079_data_quality_scorecard.py`（新建） |
| G3 | 训练期数据消耗漂移未监控：固定评估窗口之外，训练窗口随种子/清洗的实际消耗分布未被逐轮跟踪 | 课程学习/数据调度下「实际看到的分布」与「协议声明分布」可能漂移 | 新增训练期数据消耗漂移审计段（`training_consumption_drift`），按 checkpoint 逐段字节/二元组 JS（计划中，尚未实现） |

### P1 — 方法学深化（建议下一批）

| 编号 | 改进项 | 依赖 | 验收标准 |
|------|--------|------|----------|
| G4 | 数据处理指纹与 git 提交强绑定：`data_processing` 记录新增 `source_tree_sha256` 与 `script_sha256`，训练入口核对一致 | `exp/part_038_environment_snapshot.py` | 代码改动后重跑拒绝使用旧数据处理记录 |
| G5 | k 折交叉验证的数据切分鲁棒性：在 resplit 敏感性基础上，加入分层 k 折（按群组/领域分层）的分布偏移与泄露复核 | `exp/part_066_resplit_audit.py` | 输出每折的 train↔val JS 与泄露计数，报告跨折方差 |
| G6 | 数据处理 SLA：定义「数据可用」的最低阈值（如 leakage=0、val 标签噪声=0、JS 偏移 < 阈值），低于 SLA 时 `--design-readiness` 直接拒绝 | 现有 `enforce_*_gate()` | `make check` 的 `--design-readiness` 路径包含数据 SLA 核对 |

### P2 — 报告与可复现性增强

| 编号 | 改进项 | 依赖 | 验收标准 |
|------|--------|------|----------|
| G7 | 数据质量评分卡随 `--data-card` 一并写入 `config.json` 的 `data_quality` 段，随运行归档 | `exp/part_063_data_card.py` | `config.json` 新增 `data_quality` 键，旧运行不受影响 |
| G8 | 清洗/未清洗运行的「可比性声明」：基于 `deletion_bias` 与 `cleaning_statistical_impact` 自动判定两运行是否可直接比较 | `exp/part_007_data_pipeline.py` | `--compare` 报告新增 `[data_comparability]` 小节 |

---

## 3. 工具使用导读（数据处理）

| 你要做的事 | CLI / API | 先读 |
|-----------|-----------|------|
| 验证数据管线完整性（训练前） | `probe_data_pipeline(dataset, ...)` | `exp/part_007_data_pipeline.py` |
| 审计切分/泄露/偏移/噪声 | `audit_data_splits(dataset, include_test=..., ...)` | `exp/part_010_data_gates.py` |
| 拦截跨 split 泄露 | `enforce_data_leakage_gate(report)` | `exp/part_010_data_gates.py` |
| 拦截评估集重复 | `enforce_evaluation_duplicate_gate(report)` | `exp/part_010_data_gates.py` |
| 严格模式拒绝标签噪声 | `enforce_strict_data_audit(report)` | `exp/part_010_data_gates.py` |
| 冻结清洗与切分口径 | `data_plan_cleaning_block(args)` / `data_plan_preregistration_block(args, dataset)` | `exp/part_049_data_plan.py` |
| 生成数据卡 | `build_data_card(dataset, args, data_audit)` | `exp/part_063_data_card.py` |
| 导出数据血缘图 | `build_data_lineage(dataset, args)` + DOT/Mermaid | `exp/part_065_data_lineage.py` |
| 写入/核对数据清单 | `build_data_manifest(dataset, args)` / `data_manifest_id(payload)` | `exp/part_067_data_manifest.py` |
| 审计重切分鲁棒性 | `build_resplit_sensitivity(dataset, count=..., seed=...)` | `exp/part_066_resplit_audit.py` |
| 审计子群体偏移 | `build_subpopulation_shift(dataset, domain_manifest, ...)` | `exp/part_064_subpopulation_shift.py` |
| 反解目标领域配比权重 | `read_mixture_spec(path)` + `solve_group_weights(...)` | `exp/part_070_data_mixture.py` |
| 验证位级复现性 | `verify_data_processing_reproducibility(dataset)` | `exp/part_007_data_pipeline.py` |
| 量化清洗对功效的影响 | `quantify_cleaning_statistical_impact(dataset)` | `exp/part_007_data_pipeline.py` |
| 验证先划分再处理 | `verify_split_first_then_process(dataset, allow_eval_content_for_cleaning=...)` | `exp/part_007_data_pipeline.py` |

---

## 4. 与 ANALYSIS_IMPROVEMENTS.md 的对齐

`../ANALYSIS_IMPROVEMENTS.md` 中已落地的数据相关项与本文档对齐：

- 2026-12-15 批次：`verify_data_processing_reproducibility()`、`quantify_cleaning_statistical_impact()`、`verify_split_first_then_process()` 已并入 `audit_data_splits()` 的 `data_processing_reproducibility` / `cleaning_statistical_impact` / `split_first_then_process` 段（默认启用，只读）。
- 数据卡（P0）与数据血缘（P1）已落地，见 `part_063_data_card.py` / `part_065_data_lineage.py`。
- 预注册 Schema 与机器校验（P2）已落地，见 `schemas/preregistration.v1.json`、`exp/part_034_preregistration_schema.py`。

---

## 5. 实施里程碑

| 里程碑 | 内容 | 预估 | 验收 |
|--------|------|------|------|
| M1 | 补齐 `docs/design_improvements.md`（本文档），修复 `doc-references` 悬空引用 | 0.5 天 | `make check` 的 `doc-references` 门通过 |
| M2 | 新建 `exp/part_079_data_quality_scorecard.py`，注入 `audit_data_splits` 的 `data_quality_scorecard` 段 | 2-3 天 | 新增回归测试，覆盖泄露/偏移/噪声/重复/清洗五维聚合 |
| M3 | 新建训练期数据消耗漂移审计（计划中，尚未实现） | 2-3 天 | `--design-readiness` 路径包含消耗漂移核对 |
| M4 | `config.json` 新增 `data_quality` 段（随 `--data-card` 归档） | 1 天 | 旧运行记录不受影响，新字段只增不改 |

---

> 本文档仅记录方法学差距与改进路线，不直接修改代码。实施时按优先级分批 PR，每批含实现、测试、文档更新，并同步更新 `docs/cli_reference.md`（涉及 CLI 参数时）。
