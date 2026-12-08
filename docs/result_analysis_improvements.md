# Research methodology improvements for result analysis

Based on the current code and the audit results in `methodology_audit.md`, this file
proposes further enhancements to result analysis and reproducibility/engineering
practices from two dimensions: result analysis and engineering robustness. All
suggestions do not involve `.github` files or `README*.md` (neither Chinese nor
English versions may be deleted or moved).

## 相关文档

- [实验确证协议](experiment_protocol.md) —— 冻结→预注册→运行→统一解封流程
- [实验设计与准备](design_preparation.md) —— 先验功效、随机化区组、设计计划
- [对比实验与消融指南](comparative_ablation_guide.md) —— 受控变量、全因子消融、统计可靠性
- [论文复现口径](paper_reproduction.md) —— arXiv:2609.01343v1 复现边界与预设
- [方法学审计记录](methodology_audit.md) —— 外部审计 23 项问题及修正记录

## 已具备的强项（结果分析层面）

当前实现已在结果分析层面覆盖以下最佳实践：

- 多随机种子聚合（Mean±Std、t 95% CI）+ 配对/Welch 检验、Holm/BH 多重校正、Hedges g 效应量校正。
- 功效与等价性框架：MDE、80% 功效种子数、TOST 等价性检验、`equivalence_margin_needed` 与精度不足预警。
- 脆弱性分析：精确符号检验、leave-one-out / 删除 k 个种子显著性敏感性、fragility_summary 归档。
- 同时置信区间：Bonferroni 同时区间与逐检验区间分离报告，明确区分描述性区间与 Holm 判定。
- 种子×窗口两层不确定性：`_hierarchical_window_bootstrap_ci` 与方差分量分解 `τ²/ω²/σ²`，判定主导不确定来源。
- 失败/缺失处理：attrition_bounds 部分识别界、差分缺失警告、失败率报告。
- 路由干预不确定性：`routing_shuffle` / `expert_drop` 配对 bootstrap 区间，区间分离作为专门化证据。
- 坏案例流式统计：全量 token 归因、位置/频率分层、跨运行混淆对出现频率聚合。
- 受控变量协议与预注册核对，保证结果可归因。
- **分析计划覆盖审计**（2026-12-02 新增）：15 个方法学维度逐项给出 `status`/`severity`/`evidence`/`message`/`remedy`，并汇总为结论强度分级（`confirmatory` / `supportive` / `exploratory`）与可执行补救清单——见本文件末尾新增的第 7 节。
- **多重宇宙分析**（2026-12-08 新增，覆盖审计扩到 16 维）：`--multiverse-analysis` 枚举「同样可辩护、未被预注册锁定」的分析口径（判定指标轴 × 稳健估计量轴），报告效应/显著性在规范之间的分布，并核对预注册主口径是典型值还是规范分布里的有利离群值——见 `docs/methodology_audit.md` 第 52 节。

## 可进一步改进的方向

> 实施状态（2026-11-28）：下列 6 项已全部落地，回归测试见
> `tests/_core_ResultAnalysisTests.py`；本节保留原始建议文本以便
> 对照审计，实际行为以各条「已实现」小节为准。

### 1. 结果分析的可重复可视化与审计日志
- 目前 `--compare-csv` 与 `--compare-report` 为机器可读。建议增加 `--compare-report-md` 自动生成人类可读的 Markdown 摘要，包含：
  - 效应方向、显著性、效应量及 95% CI / 同时区间
  - 脆弱性判定、`min_seed_deletions_to_lose_significance`
  - 功效/MDE、TOST 结果与 `equivalence_blocker` 说明
  - 方差分量主导来源建议（加种子 vs 扩评估集）
- 摘要应包含数据指纹、环境 ID、计划指纹，确保结果可追溯。

**已实现**
- `exp.write_comparison_report_markdown(path, analysis)`（`exp/part_036_checks.py`）生成人类可读摘要：判定指标与方向、逐对比的 Δ/Holm p/显著性/等价性/功效/脆弱性/裁决/建议、裁决理由与标记、精度/效率权衡、外推风险、以及「解读边界」说明。
- `exp.write_comparison_report_file` 落盘 JSON 时会在同目录写出同名 `.md` 摘要（JSON 仍是完整证据结构，Markdown 只做转述，不重算统计量）。
- 追溯指纹由 `exp.part_025_statistics._result_fingerprints` 汇总（`data_sha256` / `split_sha256` / `effective_train_sha256` / `seq_len` / `source_tree_sha256` / `script_sha256` / `environment_id` / `git_commit`）；同一键出现多个取值时摘要给出 `[warn]`，避免把跨数据/跨环境的对比伪装成同一份实验。

### 2. 跨指标一致性与稳健性综合评分
- 当前多指标独立报告。建议在 `--compare` 中增加跨指标一致性检查：
  - 对同一对比，多个预注册指标方向是否一致；不一致时标注 `[metric-divergence]`。
  - 提供基于秩的综合效应量，如汇总 Cliff's δ 的中位数与 IQR，避免单指标挑选。
- 对路由诊断指标，当前已报告 Jaccard chance level。建议增加机会水平校准的重采样 p 值，而非仅 lift。

**已实现**
- `exp.part_025_statistics._cross_metric_effect_profile` / `_cross_metric_consistency_report`：在**所有可用的最终评估点指标**上重算效应，方向统一折算为「变体相对基线是改善还是变差」，并给出族级方向、族级秩效应量中位数与跨族综合 Cliff's δ（中位数 + IQR）。
- 指标族划分（`_CROSS_METRIC_FAMILIES`）：`val_loss`/`val_ppl`/`val_bits_per_byte` 等互为单调变换的指标归为同族，综合效应量按**族**汇总，不把同族指标当作多份独立证据；族划分随结果落盘。
- `exp.part_028_contrasts._cross_metric_consistency_analysis` 把剖面挂到对比记录上：`cross_metric`、`cross_metric_consistent`/`cross_metric_divergent`、`significant_metrics`、`metric_directions`、`cross_metric_summary`；分歧时摘要与终端输出 `[metric-divergence]`。

### 3. 后验敏感性与外部效度提示
- 增加对评估窗口选择的敏感性：固定窗口的换窗口 bootstrap 已有，但未报告窗口大小与重叠对区间的影响。建议在 `comparison_analysis.json` 中增加 `window_size_sensitivity`：在当前固定窗口上，对窗口长度进行 ±20% 扰动，观察效应估计稳定性。
- 对数据切分策略，增加外推风险提示：当 `label_coverage.unseen_label_token_share` > 1e-4 时，在对比报告中自动标注 `[extrapolation-risk]`，并提示该部分 NLL 不可约。

**已实现**
- `exp.part_025_statistics._window_size_sensitivity_analysis` 重写为**评估集规模敏感性**（窗口子集重采样，head/tail/middle 80%、head/tail 50%）：报告 `verdict`（stable/sensitive）、`max_abs_drift`、`window_level_se`、方向翻转与显著性翻转的子集。判定阈值：方向翻转或显著性翻转，或漂移同时超过窗口层噪声的 2 倍标准误与效应量的 20%。窗口长度固定在训练期，无法在分析期重算更短/更长窗口，故该字段**不等价于**窗口长度敏感性（后者需要按不同 `seq_len` 重新评估）。
- `exp.part_025_statistics._extrapolation_risk_report`：当 `label_coverage` 记录中的未见标签 token 占比超过 1e-4 时标记 `[extrapolation-risk]`，并列出缺少覆盖记录的运行（不臆造）。
- `exp.part_021_comparison` 已在对比行上带出 `label_coverage`。

### 4. 路由干预的多重比较校正
- `--routing-interventions` 当前逐专家报告区间分离，未对 E 个专家做多重校正。建议：
  - 对 `expert_drop` 的 Δloss 区间，使用 BH 控制 FDR，给出校正后的分离专家数量。
  - 在 `routing_interventions.json` 中增加 `specialization_fdr` 字段。

**已实现**
- `exp.part_028_contrasts._routing_specialization_fdr`：每次运行内的 E 个专家构成一个 BH 族（p 值由配对 bootstrap 95% 区间的正态近似换算，单侧），再在实验单元内按种子做一致性汇总（过半独立种子显著才判定为共识专门化）。输出 `routing_specialization_fdr`（含逐运行 BH 结果与逐专家共识计数）。
- 原 `_routing_fdr_correction` 已移除：它把 p 值跨对比汇总、读取不存在的字段，永远不生效。

### 5. 结果分析的自动化决策树
- 将当前分散的诊断标记整合为决策树：
  1. `significant` 且 `fragile=fragile` → `inconclusive_fragile`
  2. `not_significant` 且 `power_at_effect < 0.5` → `underpowered`
  3. `equivalent` 未通过且 `effect_exceeds_margin` → `reject_equivalence`
  4. `dominant_source=window` → 建议扩大评估集而非加种子
- 决策结果写入 `comparison_analysis.json` 的 `result_verdict`，便于流水线自动判定。

**已实现**
- `exp.part_025_statistics._result_verdict(contrast, alpha)`：把混杂、脆弱显著性、缺失界跨零、功效不足、等价性阻断、方差主导来源合成为机器可读裁决（`result_verdict.verdict` + `result_verdict.action` + 理由列表），逐对比写入 `result_verdict` 字段，汇总写入 `result_extensions.result_verdicts`。
- 动作建议取值：`add_seeds`（加种子）、`expand_eval_set`（扩大评估集，评估窗口方差主导时）、`complete_runs`（补齐缺失运行）、`fix_protocol`（混杂不可归因）。

### 6. 效率与精度的联合可视化
- 当前效率字段带 CI。建议在 CSV 导出时增加帕累托前沿判定：对每个对比，计算 `gain_per_cost` 与不确定区间，若区间跨 1 且成本 ≥1.5×，自动标记 `[cost-inefficient]`。

**已实现**
- `exp.part_025_statistics._cost_efficiency_assessment`：`gain_per_cost = 相对增益 / 额外成本倍率（cost_ratio − 1）`，>1 表示额外代价以 1:1 以上的比例被赚回；区间用最不利增益与最有利成本组合（保守口径），分母与点估计同为「额外成本」。
- 成本倍率 ≥1.5× 时：区间整体 ≤1 → `[cost-inefficient]`；区间跨 1 → `[cost-unproven]`；变体不比基线贵 → 不存在取舍。效应区间缺失时由 `delta`/`se`/`df` 还原（与显著性判定同一 t 临界值）。
- CSV 导出新增列：`cost_inefficient`、`cost_unproven`、`gain_per_cost`、`gain_per_cost_ci95_low/high`、`cost_ratio`（列名只增不改）。

## 实施原则
- 所有新增字段保持列名只增不改，兼容现有 `--compare-csv`。
- 保持只读入口，不在训练/对比阶段修改代码。
- 预注册文件应可声明是否启用上述增强分析，避免事后挑选。

以上改进在不改动 `.github` 与 README 的前提下，可通过扩展 `exp/part_028_contrasts.py`、`exp/part_021_comparison.py` 与 `exp/part_024_window_comparison.py` 实现，并随 `comparison_analysis.json` 归档。

## 7. 分析计划覆盖审计与结论强度分级（2026-12-02 新增）

前面的各项改进回答的是「某个统计量算得对不对」，这一层回答的是
「**这份报告的方法学保障齐备吗、够不够支撑确证性结论**」。

### 7.1 审计维度

`exp.analysis.analysis_plan_coverage(analysis, *, preregistration_coverage=None, enabled_extensions=None)`
对方法学维度逐项给出 `status`（`applied` / `partial` / `missing` /
`not_evaluable`）、`severity`（`blocking` / `major` / `minor` /
`info`）、`evidence`、`message` 与 `remedy`：

| 维度 | 核对的方法学保障 | 典型缺口 |
|------|------------------|----------|
| `preregistration` | 分析集合覆盖训练前预注册的确证单元 | 缺臂/缺种子不会被发现 |
| `hypothesis_alignment` | 方向与最小效应是事先声明的 | 方向对但幅度太小 vs 方向没验过不可区分 |
| `baseline_selection` | 对照基线是事先声明的 | baseline shopping |
| `equivalence_margin` | TOST 等价界是事先声明的 | 事后放宽等价界制造「等价」 |
| `controlled_variables` | 受控变量逐项一致 | 结论不可归因 |
| `provenance` | 代码/环境/数据同源 | 跨环境的差异被当成同一实验 |
| `multiplicity` | 层级化 FWER/FDR 控制 | 家族规模虚增 |
| `equivalence_testing` | 区分「无差异」与「证据不足」 | 把不显著读成等价 |
| `power` | 观测效应的功效达到目标 | 低功效下的不显著被读成无效应 |
| `blinding` | 分析期偏好被匿名化阻断 | 分析期偏好无法事后审计 |
| `negative_controls` | 分析管线本身有置换零分布校验 | 管线系统性偏移 |
| `sequential_correction` | 重复查看结果的 I 类错误膨胀被校正 | 「看到显著就停」 |
| `meta_analysis` | 跨套件异质性被量化 | 不同套件的效应被当成同一结论 |
| `null_results` | 零结果被显性登记 | 文件柜效应 |
| `run_integrity` | 运行完整、无失败/数值污染 | 失败运行的极端赋值改变结论方向 |

### 7.2 结论强度分级

- `confirmatory`：无 `blocking`/`major` 缺口，可作确证结论；
- `supportive`：无 `blocking` 缺口，但存在 `major` 缺口，结论有支撑但不足以独立成立；
- `exploratory`：存在 `blocking` 缺口（如分析集合偏离训练前预注册），结论只能作探索性证据。

分级**只反映方法学保障是否齐备**，不替代人工审阅：即使分级为
`confirmatory`，仍需核对报告中的解读边界说明。

### 7.3 CLI 与落盘

```bash
# 开启元分析 / 序贯校正 / 负对照，并写出带覆盖审计的报告
python experiment.py --compare runs/rq1/* \
    --meta-analysis --sequential-testing --negative-controls \
    --compare-report out/comparison_analysis.json \
    --compare-csv out/contrasts.csv
```

- 终端新增「分析计划覆盖：N/M 项方法学保障已生效，K 项存在缺口；结论强度=…」（2026-12-02 起为 15 维；2026-12-08 扩到 16 维，新增 `multiverse`）。
- `comparison_analysis.json` 新增 `analysis_plan_coverage` 字段（含 `dimensions` / `gaps` / `action_items` / `conclusion_strength`）。
- Markdown 摘要新增「分析计划覆盖」表与「待办」清单，以及「序贯检验」「负对照」「零结果显性登记」小节。
- `--compare-csv` 对比表新增列 `p_value_sequential`、`p_value_sequential_bonferroni`、`significant_sequential_boundary`、`sequential_verdict`（列名只增不改）。

### 7.4 实现位置与测试

- 实现：独立可导入包 `exp/analysis/`（`plan_coverage.py` / `extensions.py` / `blinding.py`）——放在拆分文件之外，因此 ruff 与 mypy 都会检查；`exp/mainflow/part_000.py` 负责 CLI 接线。
- 回归测试：`tests/_core_AnalysisPlanCoverageTests.py`（26 项：覆盖分级、序贯边界标定、负对照一致性、盲分析往返、报告/CSV 集成、CLI 参数校验）。

## 从可复现性与工程规范的角度：进一步改进建议

基于项目已有的严谨方法，以下从**配置一致性**、**环境确定性**、**数据生命周期**、**代码组织**和**文档完备性**五个维度提出补充性建议：

### 1. 配置一致性与版本化

**建议**：为 `config.json` 的每个必填字段添加默认值文档，明确其在不同运行场景下的行为。

**实现**：
- 新增 `exp/part_000_config_defaults.md` 文档，列出所有配置项的默认值、语义、修改后果；
- 在 `part_022_comparison_protocol.py` 中添加 `config_schema_version` 字段，便于后续 schema 变更的向后兼容；
- `--compare` 时核对 `config_schema_version`，不同版本的运行只能作为探索性分析，不能作为确证对比的主证据。

### 2. 环境确定性：完整硬件指纹

**建议**：`environment_id` 目前不覆盖 CPU 微码、BIOS、GPU 固件、集群负载。这些因素会影响浮点归约顺序，从而导致微小差异。

**实现**：
- 在 `exp/part_038_environment_snapshot.py` 中添加可选的 `cpu_microcode_audit` / `bios_version_audit` 字段；
- 这些信息仅在检测到差异时写入 `environment.json` 的 `cpu_microcode` / `bios_version` 区域，避免每次运行都依赖不可移植的硬件属性；
- `--check-environment` 时，如果检测到微码/BIOS 不一致，给出 `[hardware]` 警告，提示「同一代码 + 同一数据 + 同一软件包 ≠ 同一硬件环境」；
- 硬件关键差异的运行，建议在 `config.json` 的 `hardware_reproducibility_limitation` 字段声明，分析报告中自动贴标签 `[hw-limitation]`。

### 3. 数据生命周期：数据清单的可追溯性

**建议**：数据清单（partition boundaries, split SHA-256, group separator）目前散落在不同文件。正式实验前应统一准备。

**实现**：
- 新增 `data_manifest_schema.json`（schema `smelt-isr/data-manifest/v1`），定义数据清单的完整结构；
- 在 `part_005_data_manifest.py` 中实现 `write_data_manifest()`，自动生成包含：语料 SHA-256、split 边界、group 分隔符、实体清单 SHA-256、时间戳清单 SHA-256、清洗规则指纹；
- 冻结前用 `--write-data-manifest` 生成清单，放进只读目录；
- 正式运行时用 `--data-manifest FILE` 核对，确保数据处理流程可追溯；
- 归档时把 `data_manifest.json` 作为必需文件，`artifact_manifest.json` 中加入 `data_manifest_sha256`。

### 4. 代码组织：模块化与依赖清晰化

**建议**：项目采用 exec 组合的拆分文件，这在某些静态分析上会出问题。文档中应提供更明确的依赖图与维护指南。

**实现**：
- 新增 `docs/architecture.md`，提供：核心模块依赖图（ASCII 或 mermaid）、加载顺序、状态共享变量列表、维护规范；
- 在 `exp/_manifest.py` 中添加 `PART_DEPENDENCIES` 字段，记录每个 part 对其他 parts 的依赖；
- CI 阶段增加 `python -c "from exp import _manifest; print(_manifest.CORE_PARTS)"` 验证模块加载顺序；
- 新代码争取写到 `exp/part_XXX.py` 之外的模块中（如 `exp/utils/*.py`），或 `tests/` 目录，避免静默修改拆分文件的风险。

### 5. 文档完备性：API 文档与使用指南

**建议**：虽然有大量文档，但部分 CLI 参数、返回值、JSON schema 没有统一的 API 文档。

**实现**：
- 在 `docs/` 新增 `cli_reference.md`，按模块/功能分章节列出所有 CLI 参数、默认值、使用示例；
- 新增 `docs/json_schemas.md`，说明每个主要输出文件的 schema（`config.json`, `metrics.jsonl`, `comparison_analysis.json`, `routing.json`, `design_plan.json` 等）；
- 在 `pyproject.toml` 中配置 `mkdocs` 或 `sphinx`，提供在线文档；
- CI 阶段增加文档构建与链接检查。

### 6. 可复现性增强：双跑校验自动化

**建议**：虽然有 `--self-test`，但生产实验的可复现性可以更自动化。

**实现**：
- 新增 `--reproducibility-check` 参数：训练前先做一次「双跑」检查（同配置、同数据、同种子），要求两次 `best.pt` 的 SHA-256 完全一致；
- 结果写入 `config.json` 的 `reproducibility_check.paired_run_sha256_match`；
- `--resume` 时，如果检测到环境/配置变化，给出 `[reproducibility_warning]`；
- `--compare` 时核对 `reproducibility_check` 字段，若标记为 `false` 的运行，给出 `[warn]` 提示「该运行的可复现性未通过双跑校验，结论仅作探索性参考」。

### 7. 版本锁定：依赖的可重复构建

**建议**：虽然 `requirements-ci.txt` 锁定了 CI 依赖，但生产环境的依赖版本未被严格记录。

**实现**：
- 在仓库根目录新增 `requirements.txt`（生产依赖锁定）：
  ```
  numpy==1.26.4
  torch==2.2.2
  ```
  使用 `pip-tools` 或 `uv` 锁定版本，便于生产环境复现；
- 在 `Dockerfile` 中使用 `FROM python:3.10-slim` 之类的固定标签，避免 `latest` 模糊版本；
- `pyproject.toml` 的依赖写 `numpy==1.26.4`、`torch==2.2.2`（精确 pin），而不是 `>=`；
- CI 阶段检查 `requirements.txt` vs `requirements-ci.txt` 的一致性，自动生成版本锁定报告。

### 8. 可观测性：运行日志与错误追踪

**建议**：实验运行期间的标准输出是唯一日志，缺少结构化日志，调试时困难。

**实现**：
- 在 `part_038_environment_snapshot.py` 中集成 `logging`，将训练进度、警告、错误写入 `<out>/run.log`；
- 日志格式为 JSON Lines：`{"step": N, "event": "train_step", "loss": X, "lr": Y}`；
- 异常情况下，额外写出 `traceback.json`，包含异常类型、消息、触发时的关键状态（step、loss、grad_norm 等）；
- `--compare` 时，如果检测到 `traceback.json`，在报告中给出 `[error-trace]` 标记，指向相应文件。

### 9. 伪重复与数据洞察：防止意外重复

**建议**：虽然已折叠伪重复种子，但数据集的重复窗口也可能未被发现。

**实现**：
- 在 `part_008_data_audit.py` 中新增 `--data-hashing-mode {fast, thorough}` 参数；
- `thorough` 模式使用 rolling hash 检查数据集中任意滑动窗口的重复，写入 `data_audit.window_hash_collision`；
- `--compare` 时，如果检测到窗口哈希碰撞，在 `[data-audit]` 区域给出警告；
- 归档时把 `data_hashing` 报告作为可选文件，帮助后续复核数据集的独立性。

### 10. 文档-代码同步：脚注版说明

**建议**：README 中的「算力申请材料」与代码中的 `EXPERIMENT_FREEZE` 机制需要同步说明。

**实现**：
- 在文档中添加「脚注」章节：脚注 1、2、3 分别对应「算力申请材料」、「实验冻结」、「结果归档」的解释；
- 在 `part_000_config.py` 的 `paper_preset()` 函数 docstring 中添加脚注引用；
- 脚注内容写入 `docs/footnotes.md`，便于维护与版本化。
