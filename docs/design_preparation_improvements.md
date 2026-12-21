# SMELT-ISR 实验设计与准备方法学改进建议

本文档基于对现有代码库（`exp/`、`docs/`、`schemas/`、`tests/`）的全面阅读，从**实验设计与准备**角度提出改进建议，与 `docs/design_preparation.md`（已有机制说明）和 `ANALYSIS_IMPROVEMENTS.md`（结果分析阶段）互补。现有框架已具备预注册、设计计划冻结（`plan_id`）、数据计划、6 道就绪度门、成本模型与预算匹配、区组随机化、试点校准、蒙特卡洛设计模拟、显存/墙钟预检、停止规则与排除标准等先进设施，建议在**不破坏现有接口**的前提下增强设计深度。

兼容性原则（与 `ANALYSIS_IMPROVEMENTS.md` 第 6 节一致）：
1. 不破坏现有 CLI：新增参数/字段默认关闭或可选，旧命令行行为完全保持。
2. 不修改 `.github/` 与 `README*.md`。
3. 增量落盘：新字段仅追加到 `config.json`/`design_plan.json`/`preregistration.json`，不重命名/删除旧键。
4. 可选依赖：新增设计准备功能仅在显式开启时引入额外计算。
5. 测试覆盖：每项新增设计准备功能在 `tests/` 增加对应回归测试，并汇入 `tests/test_core.py`（`CoreTestCollectionTests` 会拦截漏汇）。
6. 可复杂性产物同步：新增公共 CLI/Config 字段同步到 `docs/cli_reference.md`、`docs/config_defaults.md`、预注册 schema 与 `preregistration.example.json`。

---

## P0：方法学核心（建议优先实施）

### 1.1 确证性 vs 探索性假设的预先声明

**动机**：预注册的 `comparisons` 列表只声明了哪两个臂对比，没有标记哪些是主假设（confirmatory）、哪些是探索性（exploratory）对比。分析阶段无法区分，容易把探索性发现当作确证性证据（p-hacking / HARKing）。

**现状缺口**：`schemas/preregistration.v1.json` 的 `comparisons` 项只有 `[arm_a, arm_b]`，无 `type`/`confirmatory` 字段；`analysis_degrees_of_freedom` 已登记分析侧自由度，但未把「哪个对比是预先声明的主假设」冻结到设计计划中。

**建议做法**：在预注册中为每个对比/假设增加 `type` 字段（`"primary"` / `"secondary"` / `"exploratory"`，默认 `"exploratory"`），或顶层 `primary_comparisons` 列出主假设对比索引。设计计划 `design_plan.json` 的 `planned_comparisons` 与 `planned_contrasts` 需与之取并集并回显；分析报告按层级控制：primary 按预注册 `alpha`，secondary 按 Holm 校正，exploratory 标记 `[exploratory]` 且不计入 FWER 家族。

**优先级**：P0

**验收标准**：预注册 schema 新增对比 `type` 字段；`--plan-design` 回显 `confirmatory_comparisons`；`--compare` 报告按层级分别给出显著性判定；新增测试覆盖 schema 校验与分析层路由。

### 1.2 数据泄漏防护的全面审计（data leakage audit）

**动机**：现有 `clean_train_against_test` 已防止训练集清洗读取测试内容，但缺少更全面的泄漏审计：跨文档/跨群组的内容重复导致 train/val/test 重叠、目标泄漏（评估标签信息用于训练集清洗决策）、特征泄漏（训练集统计量从 val/test 估计）。这些问题在准备阶段不发现，分析阶段无法补救。

**现状缺口**：`data_plan.json` 有 `split_isolation` 与 `eval_content_access`，但未预先声明并冻结「文档级去重」「清洗决策不得使用评估集内容」「统计量拟合仅基于 train」等泄漏防护规则；训练入口核对的是实际处理结果，缺少准备阶段的泄漏风险声明。

**建议做法**：在 `data_plan.json` 中新增 `data_leakage_audit` 块，预先声明并冻结：(a) 文档级去重口径（同一文档不得同时出现在 train/val/test，按 `group_separator` 界定文档）；(b) 清洗决策不得使用评估集内容（`clean_train_against_test=false` 或显式声明依据）；(c) 统计量拟合范围仅 `train_only`（与 `processing.statistical_fit_scope` 对齐）。训练入口与 `--check-data-plan` 逐项核对，不一致时拒绝启动。

**优先级**：P0

**验收标准**：`data_plan.json` 新增 `data_leakage_audit` 块；`--check-data-plan` 与训练入口核对泄漏防护规则；新增测试覆盖文档级重复检测与清洗决策隔离。

### 1.3 技术重复 vs 独立重复的区分

**动机**：`seeds` 只区分随机种子，未区分「同配置多种子」（技术重复，估计随机初始化/数据顺序噪声）和「独立重复实验」（不同数据切分/不同设备/不同运行，估计泛化误差）。把技术重复当作独立重复会高估有效样本量，功效分析虚高。

**现状缺口**：预注册 `seeds` 仅是整数列表，无 `replication_unit` 归属；设计计划 `seed_plan` 按种子数计算功效，不区分独立重复单元。

**建议做法**：预注册新增 `replication_units` 字段，为每个种子标注所属独立重复单元 ID（`replication_unit_id`）；设计计划按独立重复单元数（而非种子总数）计算有效样本量与功效，技术重复仅用于方差估计。`--plan-design` 输出 `effective_independent_units` 与 `technical_replicates_per_unit`。

**优先级**：P0

**验收标准**：预注册 schema 新增 `replication_units`；设计计划输出独立重复单元数；功效公式按独立单元计算；新增测试。

---

## P1：设计深度与可迁移性

### 1.4 多站点/多设备复现协议

**动机**：显存可行性预检只针对单设备（`device_memory_gb`）。缺少多设备/多环境下的设计协议（不同 GPU 型号、不同集群），结果是否可迁移不明确，导致「在我的设备上能跑」被误读为「设计在任意设备上可复现」。

**现状缺口**：`compute_budget.device_memory_gb` 是单设备声明；`memory_feasibility` 只估计当前可见设备。无多设备复现计划。

**建议做法**：预注册新增 `multi_device_replication` 块，声明计划复现的设备类型列表（GPU 型号、显存、CUDA 版本）、每种设备的显存/算力预算，以及跨设备一致性判定标准（bitwise 一致 vs 统计一致，阈值）。`--design-readiness` 新增多设备预检门，按声明设备逐项核对显存可行性。

**优先级**：P1

**验收标准**：schema 新增 `multi_device_replication`；就绪度报告新增 `multi_device` 门；新增测试。

### 1.5 亚群/子组分析的样本量分配

**动机**：schema 已有 `subgroup_analysis`/`subgroup_definitions`，但设计计划不按子组分配样本量。子组分析常因样本量不足而得出虚假结论（亚群 n 太小、置信区间极宽）。

**现状缺口**：`design_plan.json` 不输出每个预声明子组的可用样本量与功效；子组分析在分析阶段才发现功效不足。

**建议做法**：设计计划中为每个预声明子组计算可用样本量（独立重复单元数 × 该子组覆盖的运行数），与功效需求对比，标记哪些子组功效不足。`--plan-design` 输出 `subgroup_power` 块，含每子组 `n_units`、`achieved_power_at_min_effect`、`mde_relative`、`adequate`。

**优先级**：P1

**验收标准**：`design_plan.json` 新增 `subgroup_power`；`--plan-design` 打印 `[design][subgroup-power]` 摘要；新增测试。

### 1.6 设计变更审计日志（Research Ledger 扩展）

**动机**：`part_069_research_ledgers` 已有设计历史记录，但缺少结构化的「从设计 A 变更为设计 B」审计轨迹（变更原因、变更时间、变更对功效/预算的影响）。旧计划被新计划静默覆盖时，审计者无法追溯为什么种子数/臂集合变了。

**现状缺口**：`design_plan.json` 同一路径已有另一份计划时拒绝覆盖（须换 `--out`），但没有记录前后 plan_id 的变更链；`plan_id` 只覆盖当前快照。

**建议做法**：在 `design_plan.json` 中新增 `design_change_log`，记录每次重新生成设计时的前后 `plan_id`、变更字段、变更理由、变更 UTC 时间。旧计划不得被静默覆盖，必须归档到不同路径；`--plan-design` 发现目标路径已有不同 `plan_id` 的计划时，提示研究者归档旧计划并写入变更日志。

**优先级**：P1

**验收标准**：`design_plan.json` 新增 `design_change_log`；同一路径不同 `plan_id` 时拒绝覆盖并提示归档；新增测试。

### 1.7 数据卡（Data Card）标准化

**动机**：已有 `part_063_data_card`，但未对齐社区标准（Datasheets for Datasets、Model Cards）。数据卡应作为独立可归档产物，供第三方评估数据适用性与已知偏差。

**现状缺口**：`data_plan.json` 是协议冻结（训练前核对），而非数据文档；缺少标准化的数据来源、构建过程、已知偏差、使用限制字段。

**建议做法**：标准化数据卡字段（数据来源与许可、构建过程、清洗口径、已知偏差与局限、使用限制、维护者联系），与 `data_plan.json` 互补。`--write-data-card` 生成独立的 `data_card.json` / `data_card.md`，可随最终报告归档。

**优先级**：P1

**验收标准**：新增 `--write-data-card` 入口；输出标准化数据卡；新增测试；`docs/cli_reference.md` 同步。

---

## P2：补充与可选

### 1.8 计算碳足迹与算力浪费评估

**动机**：预算匹配只关注 FLOPs/显存/墙钟，不关注能耗/碳排放。大规模消融与 baseline tuning 可能消耗大量算力，科学价值与环境成本缺乏权衡依据。

**现状缺口**：`training_budget` 只有 token 预算、墙钟、显存，无能耗估计。

**建议做法**：在 `design_plan.json` 的 `training_budget` 中增加预估能耗与碳足迹（基于设备 TDP × 墙钟时间 × 使用率），供研究者权衡科学价值与环境成本。可选，不影响启动门。

**优先级**：P2

### 1.9 Registered Report 风格的预先接受

**动机**：预注册只用于训练前固定协议，不关联发表/接受决策，无法防止「结果显著才投稿」的出版偏倚。

**现状缺口**：无与发表/接受决策挂钩的机制。

**建议做法**：文档层面建议采用 Registered Report 模式：预注册阶段即固定设计与分析计划，结果无关发布。代码层面可提供 `export_registered_report()` 导出模板（研究问题、假设、设计、分析计划、预注册文件 SHA-256），供期刊预注册使用。

**优先级**：P2

---

## 与现有机制的关系

| 现有机制 | 文档位置 | 本文档补充 |
|---|---|---|
| 预注册 schema | `schemas/preregistration.v1.json`、`exp/part_034_preregistration_schema.py` | 1.1 确证性/探索性标记、1.3 独立重复单元、1.4 多设备复现、1.7 数据卡 |
| 设计计划 | `docs/design_preparation.md`、`exp/part_045_design_plan.py` | 1.2 泄漏审计、1.3 有效独立单元、1.5 子组功效、1.6 变更日志、1.8 碳足迹 |
| 数据计划 | `exp/part_049_data_plan.py` | 1.2 泄漏防护规则、1.7 数据卡 |
| 就绪度检查 | `exp/part_062_design_readiness.py` | 1.4 多设备预检门 |
| 成本/预算 | `exp/part_000_config.py`（`mode_cost_profile`、`budget_match_report`） | 1.8 碳足迹 |

本文档仅作为方法学改进建议，不直接修改代码。实施时请按优先级分批 PR，每批含实现、测试、文档更新，并同步更新 `docs/cli_reference.md`、`docs/config_defaults.md`、预注册 schema 与 `preregistration.example.json`。
