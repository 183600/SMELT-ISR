# 结果分析角度的科研方法增强建议

本文基于现有代码库（`exp/`、`tests/`、`docs/`）的结果分析能力，提出可进一步强化的科研方法改进点。所有建议均**不修改 `.github/` 与 `README*.md`**，新增字段遵循"列名只增不改"，增量落盘至 `comparison_analysis.json` / `config.json`，不重命名或删除旧键。

> **实施状态（2026-11-30）**：第二节中 P0「结论卡片集成」此前已落地；
> 本轮新落地三项——**P0 盲分析支持**、**P1 帕累托前沿集成到
> `--compare`**、**P3 层级化多重比较控制**，各项「已实现」小节见
> 对应条目；回归测试见 `tests/_core_BlindAnalysisTests.py` 与
> `tests/_core_ResultAnalysisTests.py`。其余条目（预注册阻断式
> 校验、序贯检验的 α-花费暴露）保持原建议文本。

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
| 结构化结论卡片 | JSON + Markdown 双格式 `ConclusionCard`（effect/significance/equivalence/power/fragility/cost/verdict） | `part_052_conclusion_cards.py` |
| 敏感性分析 | 超参数 ±20% 扰动、Sobol/Morris 主效应与总效应指数、`sensitivity_report.json` | `part_055_sensitivity_analysis.py` |
| 负对照与序贯检验 | `part_054_negative_controls.py`、`part_059_sequential_testing.py` | — |
| 复现包导出 | `export_reproducibility_package()`（依赖快照、代码归档、运行清单、复现脚本） | `part_051_repro_package.py` |

## 二、尚未落地的改进建议（按优先级）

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

### P2：序贯检验与动态停止

**问题**：`part_059_sequential_testing.py` 已实现，建议在 `--compare` 中暴露序贯 p 值调整（如 α-花费函数），用于多次查看结果的场景。

- 防止反复查看结果后选择性停止导致的 I 类错误膨胀。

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

1. 第 1 周：盲分析支持（`--blind-analysis` / `--unblind-with`）+ 测试。
2. 第 2 周：结论卡片集成到 `--compare` 流程 + 测试。
3. 第 3 周：预注册 Schema 阻断式校验 + 测试。
4. 第 4 周：帕累托前沿分析 + CSV 导出 + 测试。
5. 第 5 周：负面结果注册表 + 层级化 FWER + 测试。

以上改进均可通过扩展 `exp/part_025_statistics.py`、`exp/part_028_contrasts.py`、`exp/part_036_checks.py`、`exp/part_052_conclusion_cards.py`、`exp/part_053_pareto.py` 实现，并随 `comparison_analysis.json` 归档。
