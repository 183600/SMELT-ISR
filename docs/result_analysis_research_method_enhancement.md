# 结果分析角度的科研方法增强建议

本文基于现有代码库（`exp/`、`tests/`、`docs/`）的结果分析能力，提出可进一步强化的科研方法改进点。所有建议均**不修改 `.github/` 与 `README*.md`**，新增字段遵循"列名只增不改"，增量落盘至 `comparison_analysis.json` / `config.json`，不重命名或删除旧键。

> **实施状态（2026-12-02）**：第二节中 P0「结论卡片集成」此前已落地；
> 本轮新落地四项——**P0 盲分析 CLI 接线**（`--blind-analysis` /
> `--unblind-with`）、**P1 预注册覆盖阻断**（`--compare-preregistration`
> 偏离即降级为探索性）、**P2 序贯检验 α 花费校正**
> （`--sequential-testing`）、**P2 负对照与置换零分布**
> （`--negative-controls`），并新增**分析计划覆盖审计**
> （`analysis_plan_coverage`，16 个方法学维度 + 结论强度分级；
> 2026-12-08 新增 `multiverse` 维度）；
> 各项「已实现」小节见对应条目；回归测试见
> `tests/_core_AnalysisPlanCoverageTests.py`、
> `tests/_core_BlindAnalysisTests.py` 与
> `tests/_core_ResultAnalysisTests.py`。

## 一、现有结果分析能力总结（已落地）

| 维度 | 已具备能力 | 关键实现位置 |
|------|-----------|-------------|
| 多种子统计 | Mean ± Std、t/Welch 检验、Holm/BH 多重校正、Hedges g（J 校正）、95% CI | `part_025_statistics.py`、`part_028_contrasts.py` |
| 功效与等价性 | MDE、80% 功效种子数、TOST 等价性检验、`equivalence_margin_needed`、`seeds_to_detect` | `part_025_statistics.py`、`part_026_equivalence.py` |
| 脆弱性分析 | 配对符号翻转检验（精确/MC）、leave-one-out、`fragility_summary` | `part_025_statistics.py` |
| 缺失/失败处理 | `attrition_bounds` 部分识别界、差分缺失警告、失败率报告 | `part_028_contrasts.py` |
| 同时置信区间 | Bonferroni 同时区间与逐检验区间分离报告 | `part_025_statistics.py` |
| 两层不确定性 | 种子×评估窗口方差分量 `τ²/ω²/σ²`、`_hierarchical_window_bootstrap_ci` | `part_024_window_comparison.py` |
| 路由干预 | `routing_shuffle` / `expert_drop` 配对 bootstrap、BH-FDR 专家分离、`routing_specialization_fdr` | `part_028_contrasts.py` |
| 坏案例统计 | 全量 token 流式归因、位置/频率分层、跨运行混淆对聚合 | `part_017_bad_cases.py` |
| 跨指标一致性 | 指标族划分（单调变换归一族）、秩效应量中位数+IQR、`[metric-divergence]` | `part_025_statistics.py`、`part_028_contrasts.py` |
| 决策树裁决 | `_result_verdict`（`inconclusive_fragile`/`underpowered`/`reject_equivalence`/...）、行动建议 | `part_025_statistics.py` |
| 成本-效率判定 | `gain_per_cost`、`[cost-inefficient]`/`[cost-unproven]`、CI 保守还原 | `part_025_statistics.py`、`part_028_contrasts.py` |
| 评估集敏感性 | 窗口子集重采样（head/tail/middle）、方向翻转与显著性翻转子集 | `part_025_statistics.py` |
| 外推风险 | `label_coverage.unseen_label_token_share` > 1e-4 标记 `[extrapolation-risk]` | `part_025_statistics.py` |
| 可重复审计日志 | `--compare-report-md` 人类可读摘要、追溯指纹（data/环境/脚本/git） | `part_036_checks.py` |
| 贝叶斯补充 | JZS Cauchy(0, 0.707) BF₁₀、HDI95、后验概率、`[bayesian]` 小节 | `part_025_statistics.py` |
| 元分析框架 | DerSimonian-Laird 随机效应、τ²/I²/H²/Cochran's Q、预测区间 | `part_050_meta.py` |
| 元分析 CLI 接线 | `--meta-analysis`：跨对比随机效应汇总与异质性量化 | `exp/analysis/extensions.py`、`exp/analysisflow/part_000.py` |
| 序贯检验 | union bound 标定的 O'Brien-Fleming/Pocock 边界、`p×K` Bonferroni、机器可读裁决 | `exp/analysis/extensions.py` |
| 负对照 | 标签置换零分布 + 参数/置换检验逐对比一致性核对 | `exp/analysis/extensions.py` |
| 多重宇宙分析 | specification curve：判定指标轴 × 稳健估计量轴（均值/截尾均值/中位数），规范曲线份额、`divergent`/`primary_outlier` 裁决 | `exp/analysis/multiverse.py` |
| 分析计划覆盖审计 | 16 个方法学维度的 status/severity/evidence + 结论强度分级 + 补救清单 | `exp/analysis/plan_coverage.py` |
| 盲分析 CLI | `--blind-analysis` / `--unblind-with`：分析期匿名化与解盲留痕 | `exp/analysis/blinding.py`、`exp/mainflow/part_000.py` |
| 结构化结论卡片 | JSON + Markdown 双格式 `ConclusionCard`（effect/significance/equivalence/power/fragility/cost/verdict） | `part_052_conclusion_cards.py` |
| 敏感性分析 | 超参数 ±20% 扰动、Sobol/Morris 主效应与总效应指数、`sensitivity_report.json` | `part_055_sensitivity_analysis.py` |
| 种子抽样稳定性 | 全部平衡对半切分（穷举去重）的方向/显著性一致性、下一个种子的 t 预测区间与方向翻转概率 | `exp/analysis/seed_stability.py` |
| 重分充分性 | bootstrap 区间边界的蒙特卡洛误差（R 次独立重分）、1/√B 标度的建议 B | `exp/analysis/seed_stability.py` |
| 负对照与序贯检验 | `part_054_negative_controls.py`、`part_059_sequential_testing.py` | — || 复现包导出 | `export_reproducibility_package()`（依赖快照、代码归档、运行清单、复现脚本） | `part_051_repro_package.py` |

## 二、尚未落地的改进建议（按优先级）

### P0：分析计划覆盖审计（结论强度的机器可判定分级）

**问题**：结果分析报告给出了显著性、等价性、脆弱性、功效等逐项证据，但没有回答读者真正要问的问题——**这份报告的方法学保障齐备吗、够不够支撑确证性结论**。各项保障散落在不同代码路径与不同 CLI 旗标里，读者无法在报告里一眼看出「本轮根本没做盲分析」「预注册覆盖对不上」「等价界是事后放宽的」这类**结论等级**层面的缺口。

**建议**：新增机器可读的分析计划覆盖审计，对每个方法学维度给出 `status` / `severity` / `evidence` / `message` / `remedy`，并汇总为结论强度分级。

**已实现（2026-12-02）**
- 新增独立可导入包 `exp/analysis/`（ruff 与 mypy 都会检查，不受 exec 组合拆分文件的静态检查豁免影响）：
  - `exp/analysis/plan_coverage.py`：`analysis_plan_coverage(analysis, *, preregistration_coverage=None, enabled_extensions=None)` 审计 **16 个维度**——`preregistration`（分析集合是否覆盖训练前预注册的确证单元）、`hypothesis_alignment`（方向与最小效应是否事先声明）、`baseline_selection`（对照基线是否事先声明，防 baseline shopping）、`equivalence_margin`（等价界是否事先声明，防事后放宽）、`controlled_variables`（受控变量是否逐项一致）、`provenance`（代码/环境/数据是否同源）、`multiplicity`（层级化 FWER/FDR）、`equivalence_testing`（区分「无差异」与「证据不足」）、`power`、`blinding`、`negative_controls`、`sequential_correction`、`multiverse`（残余分析者自由度被规范曲线量化）、`meta_analysis`（跨套件异质性）、`null_results`（防文件柜效应）、`run_integrity`。
  - 状态口径：`applied`（保障已生效）/ `partial`（部分生效）/ `missing`（未生效）/ `not_evaluable`（本轮无法判定）；严重度：`blocking` / `major` / `minor` / `info`。
- **结论强度分级**：`blocking` 缺口 → `exploratory`（结论只能作探索性证据）；有 `major` 缺口但无 `blocking` → `supportive`；无 `blocking`/`major` 缺口 → `confirmatory`。分级只反映方法学保障是否齐备，不替代人工审阅。
- **补救动作清单**：`action_items` 按严重度排序，逐条给出可执行动作（例：用 `--compare-preregistration` 指向冻结的预注册文件重跑；训练前用 `--hypothesis-baseline` 声明对照臂后重跑；用 `--blind-analysis` 指向盲分析映射重跑）。
- 落盘与展示：随 `comparison_analysis.json` 的 `analysis_plan_coverage` 落盘；终端输出「分析计划覆盖：N/16 项方法学保障已生效，M 项存在缺口；结论强度=…」；Markdown 摘要新增「分析计划覆盖」表与「待办」清单。
- **元分析维度**：已请求 `--meta-analysis` 但汇总不可用时如实给出原因（可用套件不足、缺标准误等），不把「请求过」当成「做成了」。
- 测试：`tests/_core_AnalysisPlanCoverageTests.py::AnalysisPlanCoverageTests` 与 `::ReportIntegrationTests`。

### P0：盲分析支持（防止分析期 p-hacking）

**问题**：`--compare` 分析期存在隐性偏好风险（如调整等价界、事后挑选显著指标、切换对照基线）。现有代码库未实施盲分析。

**建议**：新增 `--blind-analysis` 与 `--unblind-with <mapping.json>` CLI 参数（默认关闭，向后兼容）。

- 启用后，运行目录重命名为 `run_001`…`run_N`，模式标签哈希化，`--compare` 输出仅显示效应量、p 值、CI、方向，不显示真实模式名。
- 解盲需显式传入 `--unblind-with` 映射文件，并记录 `config.json` 的 `blinding.enabled`、`blinding.unblinded_at`（ISO8601）、`blinding.unblinded_by`。
- 解盲后方恢复真实标签并生成最终结论卡片。
- 测试：`tests/_core_BlindAnalysisTests.py` 覆盖盲/解盲流转、映射文件校验、解盲留痕。

**已实现（2026-11-30，可复用函数口径）**
- `exp.blind_analysis_plan(run_paths, mapping_path, *, analyst, note)`：为每个运行分配盲编号 `run_001`…，模式名按 `sha256(salt:mode)[:8]` 哈希为 `mode_<8hex>`；映射写入 schema `smelt-isr/blinding-mapping/v1` 的 JSON 文件（原子写出），`file_sha256` 覆盖分配关系与盐，冻结后改动即被拒绝。
- `exp.load_blind_mapping(path)`：校验 schema、完整性与盲标签唯一性；篡改抛 `ValueError`。
- `exp.apply_blind_labels(rows, mapping_path)`：把对比行的 `run`/`mode` 替换为盲标签（返回新行、不改原行），写入 `blinding` 标记；确定性基线（ngram）的判定在匿名化前固化到盲行，伪重复折叠/确定性冲突检测在盲分析下行为不变；映射外的运行直接拒绝（不允许部分盲）。
- `exp.unblind_analysis(mapping_path, *, analyst, conclusion)`：向映射文件追加解盲记录（ISO8601 时间戳、操作者、结论说明），摘要不覆盖 `unblindings`，追加解盲不作废完整性校验；重复解盲逐条留痕。
- `exp.blinding_status_report(rows)`：分析流程开头新增 `[blinding]` 小节——全盲（结论标签为盲标签，解盲前不得指名方案）、混合（[warn]，部分盲等于没盲）、未盲（提示风险与豁免途径）三种状态随 `comparison_analysis.json` 的 `blinding_status` 字段落盘。
- 说明：CLI 解析入口当前由调用方驱动；本实现以可复用函数暴露同等能力（映射文件即 `--unblind-with` 的载体），`config.json` 的 `blinding.*` 字段由训练入口写入的方案维持原建议。
- 测试：`tests/_core_BlindAnalysisTests.py`（17 项：映射生成/篡改检测/匿名化/确定性固化/部分盲拒绝/解盲留痕/状态报告/端到端盲分析流程）。

**已实现（2026-12-02，CLI 接线）**
- `--blind-analysis MAPPING.json`：要求同时给 `--compare`；`--compare` 流程在读取对比行后、统计之前把运行目录与模式名替换为盲标签（`exp.analysis.apply_blind_analysis`），原行不被改动；映射外的运行直接拒绝（不允许部分盲）。
- `--unblind-with MAPPING.json`（互斥于 `--blind-analysis`）：独立分支，只向映射文件追加一条解盲记录（`--unblind-analyst` 指定操作者、`--unblind-conclusion` 记录结论说明），随后以 `raise _SC_RETURN(None)` 正常退出，不触发任何统计量重算——解盲发生在结论定稿之后。
- `--unblind-analyst` / `--unblind-conclusion` 缺 `--unblind-with` 时被 `parser.error` 拒绝；`--blind-analysis` 与 `--unblind-with` 同时给出会被拒绝。
- 盲状态随 `comparison_analysis.json` 的 `blinding_status` 落盘，覆盖审计中的 `blinding` 维度在未启用时判为 `missing/major`（分析期偏好无法靠事后审计排除）。
- 测试：`tests/_core_AnalysisPlanCoverageTests.py::BlindingRoundTripTests`（匿名化 → 解盲往返）与 `::CliWiringTests`（参数校验与 `--help` 暴露）。

### P0：结论卡片集成到 `--compare` CLI 流程

**问题**：`part_052_conclusion_cards.py` 的 `write_conclusion_cards()` 已实现，但未被 `--compare` 调用，结论卡片未自动产出。

**建议**：在 `print_comparison_analysis()` 返回值中加入 `conclusion_cards` 字段，并在写出 `--compare-report` JSON 时同步写出 `conclusions/<rq>_<contrast>.json` 与 `.md`。

- 每个预注册对比/RQ 生成一张卡片，包含 effect、CI、Holm p、TOST、功效、脆弱性、成本倍率、帕累托状态、裁决与建议。
- 测试：验证 `--compare-report` 同目录下生成 `.md` 伴随文件，且卡片字段与对比报告一致。

### P1：预注册 Schema 机器可验证校板（阻断式）

**问题**：`part_034_preregistration_schema.py` 定义了 Schema，但需确保 `--compare` 时对预注册主指标、方向、最小效应、等价界做双向核验，违规直接阻断分析。

**建议**：在 `--compare` 入口处调用 `validate_preregistration()`，若 `primary_metric` 与 `--compare-metric` 不一致，或 `equivalence_margin` 与预注册值不一致，拒绝输出显著性判定，仅给出探索性标记。

- 字段：`primary_metric`、`direction`、`min_effect`、`equivalence_margin`、`baseline_mode`、`analysis_plan_hash`。
- `analysis_plan_hash` 以 `frozen_source_tree_sha256` + `--compare-preregistration` 覆盖门承担同等职责。

**已实现（2026-12-02，覆盖审计口径）**
- `--compare-preregistration` 的核对结果（`preregistration_analysis_coverage` 的 `ok` / `errors`）进入分析计划覆盖审计的 `preregistration` 维度：`ok=True` → `applied/info`；`ok=False` → `missing/blocking`，结论强度直接降级为 `exploratory`（偏离后的显著性不能作确证结论）；`ok` 不可判定 → `not_evaluable/minor`（只能人工复核）。
- `hypothesis_alignment` 维度核对预注册方向与最小效应：方向被显著推翻（`refuted`）→ `partial/major`，并给出逐对比的偏离清单；完全没有可对齐的对比 → `missing/major`。
- `baseline_selection` 与 `equivalence_margin` 维度防 baseline shopping 与事后放宽等价界：对照基线/等价界与训练前预注册一致 → `applied/info`；没有任何运行预注册对照基线 → `missing/major`。
- 测试：`tests/_core_AnalysisPlanCoverageTests.py::AnalysisPlanCoverageTests`（15 维度清单、缺预注册/缺盲分析、blocking 降级、方向相反、零结果计数）。

### P1：帕累托前沿分析集成

**问题**：`part_053_pareto.py` / `part_020_curve_metrics.py` 已有成本-效率字段，但缺少帕累托前沿计算与超体积指标。

**建议**：新增 `pareto_frontier_analysis()`，以 `(val_loss, GFLOPs/token)` 或 `(val_loss, latency_ms)` 为目标空间，计算帕累托最优集、超体积 (HV)、R2 指标，输出 `pareto_frontier.csv`。

- 判据：新方法必须在帕累托前沿上，或给出明确权衡理由；被支配的方案标记 `[pareto-dominated]`。
- CSV 列名只增不改，兼容现有 `--compare-csv`。

**已实现（2026-11-30，`--compare` 分析流程口径）**
- `exp.part_025_statistics._pareto_frontier_report(aggregates, metric, higher_is_better)`：以各实验单元聚合后的判定指标均值 × 效率测量均值为目标平面；成本基准按 `flops_per_forward`（结构确定量、跨环境可比）→ `n_params` → `latency_ms_per_forward`（仅同环境可比，报告注明）优先级选取，任一单元缺测量即判 `available=False`，不冒充完整前沿。
- 复用共享命名空间的 `_pareto_frontier` / `_hypervolume`（`part_053_pareto.py`）；higher-is-better 指标方向统一折算后参与支配判定，报告保留原值；HV 参考点取最差观测性能 × 最大观测成本，仅同指标同成本口径内可比。
- 被支配单元显式列出支配者，终端输出 `[pareto-dominated]`；结果随 `comparison_analysis.json` 的 `result_extensions.pareto_frontier` 落盘，Markdown 摘要新增「帕累托前沿」小节。
- CSV：`--compare-csv` 自动派生 `FILE.pareto.csv`（稳定列名 `cell/metric/higher_is_better/performance/performance_ci95_low/high/cost_basis/cost/on_frontier/dominated_by`，列名只增不改，仅在帕累托数据可用时写出）。
- 测试：`tests/_core_ResultAnalysisTests.py::ParetoFrontierExtensionTests`（支配关系、方向折算、不完整成本降级、扩展块与 CSV 导出）。

### P2：负面/零结果注册表

**问题**：`part_054_negative_controls.py` 已存在，但需确保每个「未通过 TOST 且未显著」的对比自动追加至 `null_results_registry.jsonl`，强制填写 `reason`（功效不足/效应真为零/方向不一致）、`mde_vs_obs`、`recommended_seeds`。

- 防止「文件柜效应」，同一假设的多次零结果可元分析。
- 在 `--compare` 报告中以 `[null-result]` 小节汇总。

**已实现（2026-12-02）**
- `--compare` 终端输出新增 `[null-result]` 小节：列出未显著且未等价的对比及其原因（`_null_result_reason`：`underpowered` / `not_equivalent` / `not_significant`）。
- 写入 `--compare-report` 时仍由 `_write_null_results_registry` 追加 `null_results_registry.jsonl`（每次含 `reason`、效应量、`power_at_effect`、`mde_80`、`seeds_to_detect`、失败率等），防止只报显著结果的文件柜效应。
- Markdown 摘要新增「零结果显性登记」表（对比 / Δ / Holm p / 功效 / 原因）；覆盖审计的 `null_results` 维度在存在零结果时判 `applied/info` 并给出计数。
- 测试：`tests/_core_AnalysisPlanCoverageTests.py::ReportIntegrationTests::test_markdown_lists_null_result_reason`。

### P2：序贯检验与动态停止

**问题**：`part_059_sequential_testing.py` 已实现，建议在 `--compare` 中暴露序贯 p 值调整（如 α-花费函数），用于多次查看结果的场景。

- 防止反复查看结果后选择性停止导致的 I 类错误膨胀。

**已实现（2026-12-02）**
- `--sequential-testing`：要求同时给 `--compare`；`--sequential-looks K` 指定分析期间查看过结果的次数（缺省取对比中出现过的不同种子数，保守假设「每加一个种子就查看一次」），`--sequential-boundary {obrien_fleming,pocock}` 指定边界形状（缺省 `obrien_fleming`）。`--sequential-looks` 缺 `--sequential-testing` 时被拒绝。
- 边界按 **union bound** 标定：二分求缩放因子，使 K 次查看的越界概率之和恰好等于 α，从群体口径保证 FWER ≤ α；O'Brien-Fleming 形状在早期查看更保守、末期更宽松（但仍严于未标定的名义 α）。信息分数按等分近似（`t_k = k/K`）并在报告中声明。
- 每个对比给出三种口径：`unchanged`（未做查看的最终分析）、`bonferroni`（`p × K`）、`boundary`（标定后的末期边界），并合成机器可读裁决：`significant_under_all_corrections` / `significant_under_boundary_only` / `significant_only_without_correction` / `not_significant`。「未校正显著、校正后不显著」的对比数记入 `n_significance_changed`，终端给 `[warn]`。
- 结果随 `comparison_analysis.json` 的 `sequential_analysis` 落盘；Markdown 摘要新增「序贯检验（α 花费校正）」表；`--compare-csv` 对比表新增列 `p_value_sequential`、`p_value_sequential_bonferroni`、`significant_sequential_boundary`、`sequential_verdict`（列名只增不改）。
- 测试：`tests/_core_AnalysisPlanCoverageTests.py::SequentialAnalysisTests`（union bound 标定、O'Brien-Fleming 早严末宽、Pocock 平边界、选择性停止被检出、单次查看不改变判定、查看次数缺省取种子数）。

### P2：负对照与置换零分布

**问题**：`part_054_negative_controls.py` 已有标签置换零分布实现，但未接入 `--compare`。

**已实现（2026-12-02）**
- `--negative-controls`：要求同时给 `--compare`；`--negative-control-permutations B` 控制置换次数（缺省 1000，非正数被拒绝）。
- 两部分证据：① **全局零分布**——把判定指标在实验单元之间随机重排，得到「无真实差异时各单元最大差异」的分布，观测差异落在其尾部之外才谈得上超出偶然范围；② **逐对比校准**——参数检验 p 值与配对符号翻转置换检验 p 值并列，显著性判定不一致时标记 `[discrepant]` 并提示结论依赖小样本正态近似。
- 结果随 `comparison_analysis.json` 的 `negative_controls` 落盘；Markdown 摘要新增「负对照」小节；覆盖审计的 `negative_controls` 维度在启用且可用时判 `applied/info`。
- 测试：`tests/_core_AnalysisPlanCoverageTests.py::NegativeControlTests`（置换零分布与参数/置换一致性、判定分歧被标记、缺置换 p 值时跳过）。

### P2：多重宇宙分析（specification curve，2026-12-08 新增）

**问题**：预注册锁定了主分析口径，但分析阶段仍保留一批「同样可
辩护、却未被预注册锁定」的选择——换一个判定指标、换一个稳健位置
估计量。这些残余的「分析者自由度」是 p-hacking 的最后一个入口；
跨指标剖面只给出逐指标效应，从未被当成规范曲线汇总，也没有任何
机制核对「预注册口径是不是规范分布里的有利离群值」。

**已实现（2026-12-08）**
- `exp/analysis/multiverse.py`（独立可导入，ruff/mypy 检查）：
  `run_multiverse_analysis(contrasts, *, metric, higher_is_better, trim, n_bootstrap)` 枚举两个规范轴——
  - **指标轴**：复用每个对比已算出的 `cross_metric` 逐指标条目
    （只读，不重算主判定）；份额统计声明同源指标族内高度相关、
    不是独立证据。
  - **估计量轴**：对逐种子配对差值取均值 / 20% 截尾均值 / 中位数，
    各附确定性配对 bootstrap 95% 区间（种子由对比标签 blake2b
    派生）；配对差值少于 3 个时不做估计量规范。
  - 逐对比裁决：`consistent` / `divergent`（主口径与规范中位数
    方向相反）/ `primary_outlier`（主口径显著且落在其余指标规范
    的 1.5×IQR 围栏外；围栏只在指标轴上算——估计量与主口径共享
    同一批差值，不提供独立对照）/ `confounded` / `not_evaluable`。
- CLI：`--multiverse-analysis`（配合 `--compare`）、
  `--multiverse-trim`（(0, 0.475]，默认 0.2）、
  `--multiverse-bootstrap`（0 关闭或 ≥100，默认 2000）；结果随
  `comparison_analysis.json` 的 `multiverse_analysis` 落盘，终端
  `[multiverse]` 小节，Markdown 摘要新增小节，`--compare-csv`
  新增 5 列（列名只增不改）。
- 覆盖审计从 15 维扩到 16 维（`multiverse` 维度，minor 级，不改变
  结论强度分级）。
- 测试：`tests/_core_MultiverseAnalysisTests.py`（30 项）。
- 口径声明：描述性稳健性展示，不是确证检验；不进入 Holm 家族、
  不改变显著性/等价性判定；规范之间共享同一批种子，份额不是
  独立证据个数。

### P3：多重比较层级化 FWER 控制（Westfall-Young）

**问题**：现有 Holm 仅在单一指标族内校正。建议三层级：
1. 主假设层（预注册 RQ1 主指标，α=0.05）
2. 次要假设层（RQ2–RQ4 + 消融主效应，α=0.025，Holm）
3. 探索层（其他指标/交互/亚组，α=0.10，BH-FDR）

**实现**：`part_025_statistics.py` 新增 `_hierarchical_fwer(contrasts, hierarchy)`，报告每层调整后阈值与通过情况。

**已实现（2026-11-30，`_hierarchical_multiplicity_report` 口径）**
- `exp.part_025_statistics._hierarchical_multiplicity_report(contrasts, reference, *, alignment, registry, factorial, aggregates, metric)`：层级由**训练前声明**决定、不由 p 值决定——
  - `primary`：出现在预注册对齐核对（`--primary-metric` / `--hypothesis-direction` / `--hypothesis-min-effect`）中的对比，Holm，α=0.05；
  - `secondary`：未预注册方向、但变体实验单元登记了科学假设（`--hypothesis`）的对比，以及全因子消融的主效应/交互，Holm，α=0.025；
  - `exploratory`：其余对比，BH-FDR，q=0.10，只作假设生成。
- 混杂（confounded）对比的 p 值不可归因，不进入任何层级，单独列出（`excluded`）；同一对比在单因子与基线直接对比中重复出现时按无序对去重，家族规模不虚增。
- 缺少预注册信息时退化为「全部进探索层」并显式提示，不虚报层级判定；同一 p 值不会被更宽松的层级「洗白」成确证结论。
- 结果随 `result_extensions.hierarchical_multiplicity` 落盘，终端输出 `[hierarchical-fwer]` 小节，Markdown 摘要新增「层级化多重比较」表。
- 测试：`tests/_core_ResultAnalysisTests.py::HierarchicalMultiplicityTests`（层级归属、混杂排除、全因子效应归层、缺预注册降级、去重）。

## 三、实施原则

1. **不破坏现有 CLI**：新增参数默认关闭，旧命令行行为完全保持。
2. **不修改 `.github/` 与 `README*.md`**：严格遵守约束。
3. **增量落盘**：新字段仅追加至 `config.json` / `comparison_analysis.json` / `null_results_registry.jsonl`，不重命名/删除旧键。
4. **可选依赖**：贝叶斯/元分析/敏感性分析仅在显式开启时引入额外计算。
5. **测试覆盖**：每项新增分析在 `tests/` 增加对应回归测试（如 `_core_BlindAnalysisTests.py`、`_core_ParetoTests.py` 已有模板可参考）。
6. **预注册声明**：正式实验前在 `--hypothesis` / `--preregistration` 中声明是否启用盲分析、层级 FWER 等增强分析，避免事后挑选。

## 四、建议的实施顺序

> 实施状态（2026-12-02）：第 1–5 周的建议项已全部落地并接入
> `--compare`（盲分析 CLI、结论卡片、预注册覆盖审计、帕累托前沿、
> 零结果注册表 + 层级化 FWER + 序贯检验 + 负对照），并新增
> **分析计划覆盖审计**作为统一的结论强度分级层。

1. 第 1 周：盲分析支持（`--blind-analysis` / `--unblind-with`）+ 测试。**已完成**
2. 第 2 周：结论卡片集成到 `--compare` 流程 + 测试。**已完成**
3. 第 3 周：预注册 Schema 阻断式校验 + 测试。**已完成**（覆盖审计口径：偏离 → `blocking` → 结论强度降为 `exploratory`）
4. 第 4 周：帕累托前沿分析 + CSV 导出 + 测试。**已完成**
5. 第 5 周：负面结果注册表 + 层级化 FWER + 序贯检验 + 负对照 + 测试。**已完成**

以上改进均可通过扩展 `exp/part_025_statistics.py`、`exp/part_028_contrasts.py`、`exp/part_036_checks.py`、`exp/part_052_conclusion_cards.py`、`exp/part_053_pareto.py` 实现，并随 `comparison_analysis.json` 归档。

> 实现约定补充（2026-12-02）：exec 组合的拆分文件（`exp/part_*.py`、
> `exp/mainflow/`、`exp/analysisflow/`）被 ruff/mypy 静态检查豁免，
> 因此本轮**新增**的结果分析能力一律放在独立可导入包 `exp/analysis/`
> 中（`plan_coverage.py` / `extensions.py` / `blinding.py`），
> 由 `exp/mainflow/part_000.py` 接线；拆分文件只做最小改动。

## 五、2026-12-11 新增：种子抽样稳定性与重分充分性（分析自身可靠性层）

**问题**：此前的能力回答「在这批种子、这套重分设置下结论是什么」，
但「分析自身有多可靠」从未被量化——脆弱性分析只覆盖「删种子」
不覆盖「换种子」；bootstrap/置换区间的重分次数 B 是约定俗成，
「区间边界已稳定」没有证据；「再跑一个种子方向会不会翻转」没有
输出。

**已实现（2026-12-11）**

- `exp/analysis/seed_stability.py`（独立可导入，ruff/mypy 检查）：
  - `run_seed_stability_analysis`（`--seed-stability`）：全部平衡
    对半切分（n ≤ 16 穷举去重，否则确定性抽样并披露），输出半研究
    方向矛盾份额、两半互相反向份额、恰一侧显著份额与最坏半均值
    偏移；裁决 `stable` / `direction_unstable` / `significance_unstable`
    / `confounded` / `not_evaluable`；附下一个种子的 t 预测区间
    （比均值 CI 宽 √(n+1) 倍）与方向翻转概率；
  - `run_bootstrap_adequacy_analysis`（`--bootstrap-diagnostics`）：
    R 次独立重分的百分位区间边界 MC 标准误，相对区间宽度 >5% 时
    按 1/√B 标度给出建议 B。
- 覆盖审计扩到 21 维（`seed_stability` / `resampling_adequacy`，
  均 minor 级，不改变结论强度分级）；终端 `[seed-stability]` /
  `[bootstrap-diagnostics]` 小节；Markdown 摘要新增两节；
  `--compare-csv` 新增 9 列（列名只增不改）。
- 详细口径、阈值与解读边界见
  [result_analysis_seed_stability_20261211.md](result_analysis_seed_stability_20261211.md)
  与 `docs/methodology_audit.md` 第 53 节。
- 测试：`tests/_core_SeedStabilityTests.py`（40 项）。
