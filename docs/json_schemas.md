# SMELT-ISR JSON 输出字段 Schema 参考

本文档说明每个主要输出文件的字段语义与 schema 命名空间（`smelt-isr/<name>/v1`）。字段**只增不改**，旧字段不重命名/删除，以保证跨运行与归档审计的向后兼容。

所有字段均由代码自动落盘，研究者不应手工编辑。字段缺失表示该运行未启用对应功能。

## 1. config.json — 运行完整配置与元数据

每次实验运行生成。顶层字段以 `write_config` 写入与运行期 `update_run_config`
追加的键为准（字段缺失或为 `null` 表示该运行未启用/未产出对应功能）：

| 字段 | 类型 | 说明 |
|------|------|------|
| `config_schema` | 字符串 | 配置记录 schema 版本（`smelt-isr/run-config/v1`） |
| `config` | 对象 | `Config` 数据类全量字段（字段与默认值见 `docs/config_defaults.md`） |
| `args` | 对象 | 本次运行完整 CLI 参数命名空间（`vars(args)`，含 `study_id`/`note`/`seed` 等） |
| `comparison_protocol` | 对象 | 受控变量协议：优化器、学习率与调度、warmup、训练步数、weight decay、梯度裁剪、batch size、数据增强、数据指纹、逐 split 内容指纹 `split_sha256`、文档级加权采样指纹 `doc_weighting_sha256`、模型结构、评估协议、选型口径、有效训练长度与数值设置（早停/AMP/设备/梯度检查点/torch.compile） |
| `comparison_protocol_sha256` | 字符串 | 协议内容指纹，写入 artifact_manifest |
| `n_params` | int | 模型参数总量 |
| `run_metadata` | 对象 | 运行身份与环境快照：`git_commit`、`git_dirty`、`script_sha256`、`source_tree_sha256`、`environment_id`、`hostname`、`device`/`device_name`/`device_uuid`、`python_version`、`torch_version`、`command`、`cwd`、`environment` 等 |
| `environment` | 对象 | 环境快照摘要：`{schema, environment_id, file, file_sha256}`；续跑期间环境变化时追加 `resume_environment_id`、`environment_changed_since_start` |
| `environment_end` | 对象 | 运行结束时环境快照与起止对比（`changed_since_start`、`start`、`original` 等）；正常收尾时产出 |
| `preregistration` | 对象/空 | 预注册核对结果：文件 SHA-256、`study_id`、`frozen_commit`、`seeds`、补齐字段、实际数据指纹、`power`、`meta_analyze_eligible` 等；未传 `--preregistration` 时为 `null`；resume 时保留 |
| `data` | 对象 | 数据配置：`sha256`、`split_policy`、`val_fraction`、`test_fraction`、`group_separator`、cleaning 开关与近重复阈值、`split_bounds`/`split_fractions`/`split_sha256`、`train_cleaning`、`effective_train_bytes`/`effective_train_sha256`、`time_order_evidence` 等（`label_coverage`、逐 split 的 `effective_bytes`/`effective_windows` 在 `data_audit` 中，不在此块） |
| `data_audit` | 对象 | 数据审计结果：token 值域、UTF-8/NUL 完整性、重复窗口、train↔val 分布偏移、逐 split 的 `effective_bytes`/`effective_windows`、训练集标签覆盖 `label_coverage`、泄露扫描覆盖率 `leakage_scan_coverage`、清洗偏差 `train_cleaning.deletion_bias`、`degenerate_runs` |
| `data_processing` | 对象/空 | 数据清洗记录（协议、原始/有效训练字节、`cleaning_kinds`、删除偏差等）；无数据集时为 `null` |
| `data_protocol_check` | 对象 | 数据切分与有效训练集协议核对结果（`ok`、`failures`、split 边界/指纹核对等） |
| `data_card` | 对象/空 | 数据卡（`--data-card`，`smelt-isr/data-card/v1`）；未启用时为 `null` |
| `model_selection` | 对象 | 选型口径：`best.pt` 选定依据、`final` 回退说明 |
| `sanity_check` | 对象/空 | 过拟合检查与梯度探针结果：`grad_probe`、`loss_threshold`、`acc_threshold`；`--skip-sanity-check` 时为 `null` |
| `cost_profile` | 对象 | 每 token Attention 执行次数、MoE pass、Router 调用、专家 assignment、解析 FLOPs、KV cache 估计 |
| `budget_match` | 对象/空 | 完整计算图预算核对：解析与实测 FLOPs、比例、k1/k2 网格搜索建议；统计基线等路径可为 `null` |
| `routing_analysis` | 对象 | RQ3/RQ4：第二轮 Jaccard（含 `jaccard_chance_uniform`/`jaccard_chance_marginal`/`jaccard_lift_over_*`/`jaccard_adjusted_*`）、slot 复用、分支自复用、负载熵与路由熵、死专家数、分支余弦、`branch_semantics` |
| `routing_interventions` | 对象 | `--routing-interventions` 结果：`routing_shuffle`/`expert_drop` Δloss、配对 bootstrap 区间、`specialization_fdr`、`importance_cv` |
| `scale_guard` | 对象 | `tokens_seen`、`tokens/param`、`epochs`、`seq_len`、`scale_tier`，原型级警告 |
| `paper_fidelity` | 对象 | `--paper-cell/--paper-protocol` 复现保真度：`architecture_faithful`、`protocol_faithful`、`is_full_reproduction`、`numerical_reproduction`、`budget_audit`、`undisclosed` |
| `evaluation_design_audit` | 对象 | 评估设计实测审计（`smelt-isr/evaluation-design-audit/v1`，预注册声明 `data.evaluation_design` 时产出）：实测 ρ̂1/有效窗口数/膨胀因子、AR(1) 调整后相对 CI 半宽、`status`（`consistent`/`autocorrelation_exceeds_design`/`windows_below_design`/`width_exceeds_design`/`insufficient_windows`）与 `warnings`；只披露不参与硬门 |
| `hypothesis` | 字符串 | 本轮实验假设（`--hypothesis`） |
| `research_question` | 字符串 | 研究问题标签（`--rq`） |
| `hypothesis_metric_mentions` | 列表 | 假设文本中提及的判定指标（规范化名称） |
| `hypothesis_check_skipped` | 布尔 | 假设检查是否被显式豁免 |
| `hypothesis_preregistration` | 对象 | 训练前固定的判定口径：`primary_metric`、`direction`、`min_effect`、`baseline`、`equivalence_margin`。`equivalence_margin` 只在命令行显式给出 `--equivalence-margin` 或由预注册文件声明/补齐时写入（否则为 `null`）；`equivalence_margin_explicit`（布尔）与 `equivalence_margin_source`（`explicit`/`preregistration`/`default`）标明来源——argparse 默认值 0.01 不是训练前声明，不得当作预注册值核对 |
| `design_assignment` | 对象/空 | 套件子进程的设计计划分配（计划指纹、执行序号、区组与区组内位置）；非套件运行或未启用时为 `null` |
| `reference_baselines` | 对象 | 评估 split 上 uniform/unigram 参考损失、字节数与分类参考指标 |
| `baseline_tuning` | 对象/空 | `--baseline-tuning-from` 载入的基线调参来源记录；未启用时为 `null` |
| `initialization` | 对象 | 初始化方案与共享/MoE/FFN 参数指纹 |
| `training_trace` | 对象 | 训练批顺序指纹：`seed`、`batch_size`、`batches`、`sha256` |
| `curve_analysis` | 对象 | 训练曲线诊断：参考基线损失、非有限事件、梯度尖峰、峰值/末端学习率等 |
| `efficiency` | 对象 | 参数量、FLOPs、推理延迟、训练步耗时与显存实测（`--skip-efficiency` 时缺失） |
| `final` | 对象 | 收尾指标与身份：最终 `val_loss`/`val_ppl`/`val_bits_per_byte` 等指标、`git_commit`、`script_sha256`、`source_tree_sha256`、`environment_id`、`run_completed_utc` 等；正常收尾时写入 |
| `original_run_metadata` | 对象 | 仅续跑时出现：首次运行的 `run_metadata`（resume 不改写最初身份） |
| `resume_count` | int | 仅续跑时出现：续跑次数 |
| `resumed_at_utc` | 字符串 | 仅续跑时出现：最近一次续跑开始时间 |

### 1.1 运行身份字段与研究字段的实际位置

以下字段**不在** `config.json` 顶层（早期文档曾把它们列在顶层）：

- `study_id`：`args.study_id`，以及传 `--preregistration` 时的 `preregistration.study_id`；
- `git_commit`、`script_sha256`、`source_tree_sha256`：`run_metadata.*`（resume 时最初身份保留在 `original_run_metadata.*`；`final.*` 也记录收尾核对值）；
- `environment_id`：`environment.environment_id`（完整快照在 `run_metadata.environment`，`final.environment_id` 为收尾值）；
- `meta_analyze_eligible`：`preregistration.meta_analyze_eligible`（`preregistration` 为 `null` 时不存在）；
- `underpowered_acknowledged`、`justification`：预注册 `power` 块字段，随 `preregistration.power` 落盘；
- `failure_rate_report`、`attrition_bounds`、`balance_strength_report`、`null_results_registry`：分析期报告/登记产物（见 §3 与对应分析文档），不是 `config.json` 字段；`design_plan` 是独立文件 `design_plan.json`；`reproducibility_check` 当前实现中不存在。

## 2. metrics.jsonl — 逐行指标日志

JSON Lines 格式，每行一条记录。常见字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `step` | int/字符串 | 训练步数；特殊值 `"sanity"`、`"curve_monitor"`、`"test"`、`"final"` |
| `loss` | float | 训练/验证损失 |
| `val_loss` | float | 验证损失 |
| `val_ppl` | float | 验证困惑度 |
| `val_bits_per_byte` | float | 验证 bits-per-byte |
| `lr` | float | 当前学习率 |
| `grad_norm` | float | 梯度范数 |
| `val_loss_at_common_step` | float | 共同步数派生指标（选型无关） |
| `val_loss_curve_mean_to_common_step` | float | 共同窗口内时均验证损失（越低越好） |
| `routing_jaccard_branch` | float | 路由 Jaccard 相似度 |
| `routing_r2_load_entropy` | float | 路由负载熵 |
| `window_lag1_autocorrelation` | float | 窗口 loss 率 lag-1 自相关 |
| `window_effective_windows` | int | 有效窗口数 |
| `window_ci_inflation` | float | AR(1) 方差膨胀因子 |
| `loss_delta_ci95_low/high` | float | 路由干预 Δloss bootstrap 95% CI |
| `p_value` / `holm_p` | float | 统计检验 p 值 / Holm 校正后 p 值 |
| `cohens_d` / `hedges_g` | float | 效应量 |
| `ci95_low` / `ci95_high` | float | 效应量 95% 置信区间 |
| `mde_80` | float | 80% 功效最小可检出效应 |
| `power_at_effect` | float | 观测效应自身的功效 |
| `tost_p` | float | TOST 等价性检验 p 值 |
| `equivalent` | 布尔 | TOST 校正后是否通过 |
| `fragile` / `stable` | 字符串 | 脆弱性判定 |
| `min_seed_deletions_to_lose_significance` | int | 导致失去显著性的最小种子删除数 |
| `cost_ratio` | float | 成本倍率 |
| `gain_per_cost` | float | 精度增益/额外成本倍率 |
| `cost_inefficient` / `cost_unproven` | 字符串 | 成本效率判定标记 |
| `n(seed)` | 字符串 | 独立种子数/运行数，如 `4(3)` 暴露伪重复 |

测试集评估时追加 `{"step": "test", ...}` 唯一一次结果；重复传参被拒绝。

## 3. comparison_analysis.json — 对比分析完整报告

`--compare-report` 导出。顶层结构：

| 字段 | 类型 | 说明 |
|------|------|------|
| `contrasts` | 列表 | 每对比记录：`contrast`、`metric`、`effect`、`ci95`、`ci_family_adjusted_*`、`significance`、`equivalence`、`power`、`fragility`、`cost`、`verdict`、`cross_metric`、`run_order`、`window_paired`、`analysis_plan_coverage` |
| `aggregates` | 对象 | 各实验单元聚合表（自动写出 `FILE.aggregates.csv`） |
| `fragility_summary` | 对象 | 判定分布、`fragile` 列表、`direction_mixed` 列表、`direction_mixed_fragile` 列表（差值方向混合、但删除少量种子即失去显著性的对比：同样按脆弱报告，裁决为 `inconclusive_fragile` / `add_seeds`）、`advisory` |
| `result_extensions` | 对象 | 结果分析扩展包：`schema`、`metric`、`fingerprints`、`cross_metric`、`result_verdicts`、`cost_efficiency`、`routing_specialization_fdr`、`extrapolation_risk`、`pareto_frontier`、`hierarchical_multiplicity`。其中 `result_extensions.result_verdicts` 是逐对比机器可读裁决：`verdict`（`add_seeds`/`expand_eval_set`/`complete_runs`/`fix_protocol`）+`action`+理由列表（**不是顶层 `result_verdicts`**） |
| `analysis_plan_coverage` | 对象 | 逐维度方法学覆盖审计（当前 26 个维度，含 `trajectory_analysis`）：`dimensions`/`gaps`/`action_items`/`enabled_extensions`/`unaudited_extensions`/`conclusion_strength`（`confirmatory`/`supportive`/`exploratory`） |
| `multiverse_analysis` | 对象 | 多重宇宙分析（`--multiverse-analysis`）：逐对比的 `spec_curve`/`share_improving`/`spec_median_improvement`/`verdict`（`consistent`/`divergent`/`primary_outlier`/`confounded`/`not_evaluable`）与顶层 `verdict_counts`/`advisories` |
| `run_order` | 对象 | 执行顺序/时间漂移诊断：`available`、`verdict`、`plan_ids`、`order_schemes`、`detrended_spearman`、`detrended_p_value`、`by_mode`、`warnings` 等 |
| `failure_rates` | 对象 | 各臂失败率与差异失败诊断：`arms`、`differential_failure`、`stale_failure_markers`、`stale_failure_advisory`、`retry_policy`、`note` |
| `metric_multiplicity` | 字符串 | Holm/BH 校正家族范围声明 |
| `sequential_analysis` | 对象 | 序贯检验分析（如启用 `--sequential-testing`）：`available`、`n_looks`、`alpha`、`boundary`、`boundaries`（逐次查看含 `critical_z`/`critical_p`/`calibration`（精确群体序贯标定）/`cumulative_alpha`/`incremental_alpha`）、`critical_z_final`、`critical_p_final`、`n_contrasts`、`n_significance_changed`；`sequential_verdict` 只是 CSV 导出列，不是报告顶层字段 |
| `meta_analysis` | 对象 | 跨对比随机效应汇总（如启用 `--meta-analysis`）：DL headline 字段 + `result.reml_sensitivity`（REML 敏感性并列块：`tau_squared`/`estimate`/`ci95_*`/`tau_squared_dl`） |
| `negative_controls` | 对象 | 置换零分布 p 与一致性（如启用 `--negative-controls`）：含 `paired_permutation`（种子区组受限置换：逐对比精确/蒙特卡洛符号翻转 p 值、`unresolved` 降级原因） |
| `contrast_deduplication` | 对象 | 单因子对比与 `--compare-baseline` 基线直接对比的去重披露：`dedupe_key`、`n_contrasts_input`、`n_contrasts_unique`、`n_duplicates_skipped`、`duplicates_skipped`；扩展分析（meta/sequential/negative-controls 等）只使用去重后的唯一对比 |
| `family_overlap` | 对象 | 单因子家族与基线直接家族的重叠诊断（`smelt-isr/family-overlap/v1`）：`has_overlap`、`overlaps`、`n_duplicate_contrasts_skipped`、`duplicates_skipped`、`reconciled`、`union_family_size` 等；重复的基线直接对比复用单因子家族校正判定 |
| `equivalence_margin_preregistration` | 对象 | 分析期核对等价界是否在训练前声明：`current_margin`、`declared_margins`/`declared_values`、`missing_runs`/`invalid_runs`、`status`（`consistent`/`unverifiable`/`widened_post_hoc` 等）、`ok`、`widened_post_hoc`、`advisories`；只有显式或预注册声明过才可判 `consistent` |

注：零结果不写入本报告顶层；`--compare-report` 会把零结果追加到同目录 `null_results_registry.jsonl`（见 §11），并在 `analysis_plan_coverage` 的 `null_results` 维度披露。`design` 不是本报告顶层字段：设计计划是独立文件 `design_plan.json`（§6），执行顺序与失败率分别见顶层 `run_order`、`failure_rates`。

单对比记录核心字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `contrast` | 字符串 | 对比标识（如 `smelt → B`） |
| `metric` | 字符串 | 判定指标 |
| `delta` | float | 点估计（变体 − 基线） |
| `g` / `hedges_g` | float | Hedges g 效应量（小样本偏倚校正） |
| `ci95_low` / `ci95_high` | float | 逐检验 95% CI（描述效应量范围） |
| `ci_family_adjusted_low/high` | float | Bonferroni 同时区间（置信水平 1−α/m） |
| `ci_family_adjusted_alpha` | float | 同时区间 α |
| `ci_family_adjusted_family_size` | int | 同时区间家族规模 |
| `ci_family_adjusted_method` | 字符串 | `bonferroni` |
| `ci_family_adjusted_excludes_zero` | 布尔 | 同时区间是否不含 0 |
| `ci_family_adjusted_decision_consistent` | 布尔 | 与 Holm 判定是否一致 |
| `significance_family_size` | int | 该对比所属检验家族规模 m |
| `alpha_bonferroni` | float | Holm 首步阈值 α/m（落在对比条目内，不是报告顶层字段） |
| `mde_80_bonferroni` | float | 保守 MDE（按 α/m 计算；落在对比条目内） |
| `seeds_to_detect_bonferroni` | int | 保守所需种子数（按 α/m 计算；落在对比条目内） |
| `holm_p` | float | Holm 校正后 p 值 |
| `significant` | 布尔 | Holm 校正后是否显著 |
| `significant_robust` | 布尔 | 配对 t 与符号翻转同时显著（n≥6 时才可能成立） |
| `equivalent` | 布尔 | TOST 校正后是否等价 |
| `tost_p` | float | TOST p 值（Holm 家族校正后） |
| `equivalence_margin` | float | 声明等价界 |
| `equivalence_margin_needed` | float | 当前精度下主张等价所需的最小对称界 \|Δ̂\| + t·se |
| `effect_exceeds_margin` | 布尔 | 点估计是否超出声明界 |
| `insufficient_precision` | 布尔 | 点估计在界内但 CI 被噪声推出界外 |
| `mde_80` | float | 80% 功效 MDE（含相对基线比例） |
| `power_at_effect` | float | 观测效应功效 |
| `seeds_needed_80` | int | 检出该效应所需种子数 |
| `min_effect_p_value` | float | 方向调整后的门槛检验 p 值（H0: 改善量 ≤ min_effect_abs） |
| `directional_ci95_low` | float | 方向调整后的 95% 置信下界 |
| `min_effect_verified` | 布尔 | 最小有意义效应是否通过验证 |
| `fragile` / `stable` / `direction_mixed` / `not_significant` / `not_evaluable` | 字符串 | 脆弱性 verdict |
| `max_leave_one_out_p_value` | float | 逐一删除种子后的最大 p 值 |
| `significance_survives_leave_one_out` | 布尔 | 删除一个种子后显著性是否存活 |
| `min_seed_deletions_to_lose_significance` | int | 失去显著性的最小删除数 |
| `fragile_by_deletion` | 布尔 | 在测试的删除范围内删除少量种子即失去显著性，与差值方向是否一致无关（`verdict` 为 `direction_mixed` 的对比也可能为真） |
| `paired_differences` | 列表 | 逐种子差值（供复核哪些种子驱动显著性） |
| `paired_seeds` | 列表 | 对应种子编号 |
| `attrition_bounds` | 对象 | `effect_min`/`effect_max`/`crosses_zero`/`unbounded` |
| `n_missing_baseline` / `n_missing_variant` | int | 两臂缺失运行数（单因子对比与 `--compare-baseline` 的直接对比都写） |
| `differential_missingness` | 布尔 | 两臂缺失数是否不同 |
| `variance_diagnostics` | 对象 | 两臂方差比与 F 检验 |
| `paired_diagnostics` | 对象 | 配对差值偏度/超额峰度标记 |
| `wilcoxon_rank_biserial` | float | Wilcoxon 符号秩秩效应量 |
| `cliffs_delta` / `cliffs_delta_ci95` | float | Cliff's δ 及 95% CI（非配对/Welch） |
| `cross_metric_consistent` / `cross_metric_divergent` | 布尔 | 跨指标方向是否一致 |
| `significant_metrics` | 列表 | 显著的指标列表 |
| `metric_directions` | 对象 | 各指标改善/变差方向 |
| `window_paired.hierarchical_bootstrap_ci95` | 对象 | 种子×窗口两层 bootstrap 95% CI |
| `window_paired.variance_components` | 对象 | 方差分解：`τ²`（种子主效应）、`ω²`（窗口主效应）、`σ²`（交互）、`variance_share_seed/window/interaction`、`seed_mean_reliability`、`dominant_source`、`new_seed_mean_prediction_interval_95` |
| `run_order` | 对象 | 计划指纹一致性、`grouped` 顺序警告、Spearman 相关与近似 p 值、`order_balance` |
| `result_verdict` | 对象 | `verdict` + `action` + 理由列表 |

## 4. routing.json — 路由诊断（RQ3/RQ4）

| 字段 | 类型 | 说明 |
|------|------|------|
| `routing_jaccard_branch` | float | 第一二轮路由 Jaccard 相似度 |
| `jaccard_chance_uniform` | float | 均匀随机集合期望重合 `E\|A∩B\| = k1·k2/E` |
| `jaccard_chance_marginal` | float | 保持第二轮专家边际负载、随机化组合的期望重合 |
| `jaccard_lift_over_uniform` / `jaccard_lift_over_marginal` | float | 观测值与机会水平的 lift |
| `jaccard_adjusted_uniform` / `jaccard_adjusted_marginal` | float | 调整后的重合度 |
| `branch_semantics` | 对象 | 区分前向状态隔离、参数共享、梯度耦合与统计独立 |
| `branch_self_reuse_share` | float | 同一 slot 第二轮复用第一轮专家的比例（描述性，不解释成专家轨迹） |
| `slot_reuse` | 对象 | slot 复用统计 |
| `load_entropy` | float | 专家负载路由熵 |
| `dead_experts` | int | 死专家数 |
| `branch_cosine` | float | 分支余弦相似度 |
| `expert_load_distribution` | 列表 | 各专家负载分布 |

## 5. routing_interventions.json — 路由干预结果

| 字段 | 类型 | 说明 |
|------|------|------|
| `routing_shuffle` | 对象 | 专家身份随机化后的 Δloss、配对 bootstrap 区间 `loss_delta_ci95` |
| `expert_drop` | 对象 | 逐专家置零后的 Δloss、`importance_cv`、最大/最小专家与比值 |
| `specialization_fdr` | 对象 | BH FDR 校正后的分离专家数量与逐专家共识计数 |
| `window_paired` | 对象 | 固定评估批上的配对 bootstrap 区间 |

## 6. design_plan.json — 设计计划

`--plan-design` 生成，随 `plan_id` 冻结：

| 字段 | 类型 | 说明 |
|------|------|------|
| `plan_id` | 字符串 | 去掉时间戳后的规范化指纹，覆盖 `order_balance`、`power`、`pilot_evidence` |
| `runs` | 列表 | 每个运行单元：`label`、`mode`、`seed`、`balance_coef`、`k1`、`k2`、`top_k` |
| `run_order` | 对象 | `scheme`、`seed`、区组内臂顺序 |
| `order_balance` | 对象 | 每个处理在各位置上的计数、`max_position_imbalance`、`complete_blocks`、`balanced`、`carryover`（`pairs_observed`/`pairs_possible`/`max_pair_imbalance`/`balanced`） |
| `power` | 对象 | 先验功效：`required_seeds`、`required_seeds_with_attrition`、`planned_usable_seeds`、`achieved_power_at_min_effect`、`minimum_detectable_effect_relative`、`power_sensitivity`、`contrast_power`、`binding_contrast`、`adequate` |
| `planned_contrasts` | 列表 | 计划主张的对比类型（`pairwise`/`simple`/`main`/`interaction`） |
| `contrasts_adjusted_for_plan` | 列表 | 实际计划推断的对比类型并集 |
| `pilot_evidence` | 对象 | `--design-pilot-runs` 校准结果：`metric`、`cells`、`pairs`、`sd_check`、`attrition_check`、`arm_coverage`、`warnings` |
| `design_simulation` | 对象 | `--design-simulate` 结果：`null_fwer_empirical`、`power_single_effect_empirical`、`power_all_effects_empirical`、`power_delta_vs_analytic`、`empirical_mde_relative`、`consistent` |
| `budget_design` | 对象 | 预算约束下的设计协商（`smelt-isr/budget-design/v1`；预注册声明 `power` 与 `compute_budget` 时写入，随 `plan_id` 冻结）：`declared_max_total_training_hours`、`planning_overhead_factor`、`effective_budget_hours`、`hours_per_seed_block`、`affordable_seed_blocks`、`affordable_usable_seeds`、`required_seed_blocks`、`required_binding_contrast`、`equivalence_required_seed_blocks`、`feasible_within_budget`、`mde_at_affordable_seeds_relative`、`binding_mde_at_affordable_seeds_relative`、`min_effect_relative`、`supports_preregistered_min_effect`、`equivalence_margin_at_affordable_seeds_relative`、`supports_preregistered_equivalence_margin`、`required_budget_hours_for_declared_design`、`actions`；输入不足时 `available=false` + `unavailable_reason`（`no_power_block`/`no_declared_budget`/`no_wall_clock_estimate`）与补齐路径 |
| `stopping_rules` | 对象 | `max_total_runs`、`interim_look_steps`、`boundary_shape`（声明时回显）、`extension_requires_new_preregistration` |
| `exclusion_criteria` | 对象 | `attrition_definition`、`exclusion_rules` |
| `min_effect_justification` | 字符串 | 最小效应依据 |
| `token_budget` | 对象 | 解析 token 预算（`steps × batch_size × seq_len × 运行数`） |
| `failure_policy` | 字符串 | `continue`/`stop` |
| `within_max_total_runs` | 布尔 | 计划运行数是否在上限内 |

## 7. preregistration.json — 预注册文件

训练前提交，结构校验：

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `study_id` | 字符串 | 是 | 研究 ID |
| `frozen_commit` | 字符串 | 是 | 7~64 位十六进制 git commit |
| `frozen_script_sha256` | 字符串 | 否 | 入口脚本 SHA-256（无 git 时必填） |
| `frozen_source_tree_sha256` | 字符串 | 否 | 完整源码树指纹（建议同时提供） |
| `primary_metric` | 字符串 | 是 | 必须是评估管线真正计算的指标 |
| `common_step` | int | 是 | 正整数且不超过 `steps` |
| `steps` | int | 否 | 总训练步数；未声明时取 `common_step`（须 ≥ `common_step`） |
| `min_effect` | float (0,1] | 是 | 相对 `baseline_mode` 均值的比例 |
| `direction` | `decrease\|increase` | 是 | 改善方向 |
| `baseline_mode` | 字符串 | 是 | 对照基线模式，必须出现在至少一个对比中 |
| `comparisons` | 列表 | 是 | 声明的对照臂，覆盖实际展开的全部模式，无重复/自比较 |
| `seeds` | int 列表 | 是 | ≥3 个不重复种子；3~5 个只能做 t 检验，稳健主张至少 6 个 |
| `budget_match` | 字符串\|null | 是（值可为 null） | 模式名或 null；`comparisons` 同时含 `smelt` 与 `A`/`B`/`local_base` 对照时必须为非 null（完整计算图硬门，JSON Schema 与 Python 同口径） |
| `equivalence_margin` | float | 否 | `power.plan_equivalence=true` 时必填（也可改在 `power` 块内声明，两处都有时顶层优先），且 ≤ `min_effect` |
| `power` | 对象 | 否 | 先验功效块（见 design_plan `power` 字段）；一旦声明，`expected_seed_sd_relative`/`target_power`/`alpha` 三项**必填** |
| `power.plan_equivalence` | 布尔 | 否 | 是否主张等价性，为 true 时 TOST 功效也须达标（该字段在 `power` 块内，不是顶层字段） |
| `power.planned_contrasts` | 列表 | 否 | 对比类型数组，默认 `["pairwise"]`；消融应含 `interaction` |
| `power.expected_attrition_rate` | float [0,1) | 否 | 预期脱落率 |
| `power.underpowered_acknowledged` | 布尔 | 否 | 功效不足是否承认 |
| `power.justification` | 字符串 | 条件 | 承认功效不足时必填（非空） |
| `run_order` | 对象 | 否 | `{scheme, seed}`，命令行冲突拒绝启动 |
| `data` | 对象 | 是 | `sha256`、`split_policy`、`val_fraction`、`test_fraction`、可选 `group_separator`/`cleaning`（含 `near_duplicate_threshold`、`near_duplicate_shingle_bytes`）/`processing`/`methodology_extensions`/`evaluation_design`/`entity_manifest_sha256`/`time_order_manifest_sha256` |
| `data.cleaning.near_duplicate_threshold` | float (0,1] | 否 | 近重复清洗阈值，未声明时按默认 0.8 核对 |
| `data.cleaning.near_duplicate_shingle_bytes` | int (1~64) | 否 | 近重复清洗 shingle 字节数，未声明时按默认 8 核对 |
| `data.cleaning.allow_eval_content_for_cleaning` | 布尔 | 否 | test 内容是否参与清洗，默认 false |
| `data.processing` | 对象 | 否 | 数据处理指纹块（`smelt-isr/data-processing/v1`）：必填 `schema`/`statistical_fit_scope`（固定 `train_only`）/`sample_selection_dependencies`/`raw_train_bytes`/`effective_train_bytes`/`effective_train_sha256`/`split_sha256`（train/val/test 三份）/`cleaning_kinds`；声明后训练入口逐项核对实际处理结果 |
| `data.evaluation_design` | 对象 | 否 | 评估窗口功效设计（`smelt-isr/evaluation-design/v1`，`--plan-evaluation-windows` 生成）：必填 `target_ci_width`/`pilot_window_sd_relative`/`pilot_lag1_autocorrelation`，可选 `confidence`/`min_effective_windows`/`planned_eval_batches`/`pilot_source`/`note`；训练入口按实际 val 切分重算规划，窗口不足或 `planned_eval_batches` 与 `--eval-batches` 不一致时拒绝启动 |
| `stopping_rules` | 对象 | 否 | `max_total_runs`（必填）、`interim_look_steps`、`boundary_shape`（`obrien_fleming`/`pocock`，冻结 `--sequential-boundary`）、`extension_requires_new_preregistration` |
| `exclusion_criteria` | 对象 | 否 | `attrition_definition`（必填非空）、`exclusion_rules`（逐条预声明规则） |
| `min_effect_justification` | 字符串 | 否 | 最小效应依据（空白占位被 schema 拒绝） |
| `notes` | 字符串 | 否 | 自由文本备注（schema/Python 都只接受字符串） |
| `metadata` | 对象 | 否 | 结构化元数据（键值对），禁止将未知字段拼写错误当备注 |

顶层与 `data` 都拒绝未知字段。可选块（`group_separator`、`cleaning`、
`methodology_extensions`、`evaluation_design`、两个清单指纹）允许显式写
`null`，语义与「未声明」相同。

**两把尺子必须一致**：JSON Schema（`schemas/preregistration.v1.json`）与
Python 校验器（`exp.preregistration_schema_error`，训练入口实际执行的那把）
对同一份文件的判定必须相同。`make preregistration-consistency`
（`scripts/check_preregistration_consistency.py`）逐项核对字段集合、显式
null 口径与条件约束（`plan_equivalence` → 顶层或 `power` 块的 `equivalence_margin`；
`underpowered_acknowledged` → 非空 `justification`；`budget_match` 为 null 时
`comparisons` 不得含 `smelt` 与 `A`/`B`/`local_base` 的对照），任一漂移都失败；
`tests/_core_SchemaTests.py` 把同一检查固化为回归测试。

## 8. environment.json — 环境快照（`smelt-isr/environment/v1`）

| 字段 | 类型 | 说明 |
|------|------|------|
| `python` | 对象 | 解释器实现/版本/构建 |
| `platform` | 对象 | libc 等平台信息 |
| `cpu` | 对象 | CPU 型号与指令集指纹 |
| `torch` | 对象 | PyTorch 版本/编译配置/并行信息 |
| `device` | 对象 | GPU 型号/算力/显存 |
| `driver` | 对象 | NVIDIA 驱动版本（`nvidia-smi` 读取，不可用时 null） |
| `determinism` | 对象 | TF32/确定性/线程开关 |
| `packages.all` | 对象 | 全部已安装发行包的规范名与精确版本 |
| `packages.critical` | 对象 | 决定数值内核的子集（torch/numpy/triton/nvidia-*/cuda-*/cudnn/nccl/mkl/intel-*/openmp） |
| `environment_id` | 字符串 | 关键字段的规范化 SHA-256（不含可执行文件路径、主机名、采集时间、设备 UUID、PYTHONHASHSEED） |

## 9. artifact_manifest.json — 归档清单

| 字段 | 类型 | 说明 |
|------|------|------|
| 文件条目 | 映射 | 规范化相对路径 → `{size, sha256, symlink_target?}` |
| `script_sha256` | 字符串 | 入口脚本指纹 |
| `source_tree_sha256` | 字符串 | 源码树指纹 |
| `environment_id` | 字符串 | 环境快照 ID |
| `environment_file_sha256` | 字符串 | environment.json 文件 SHA-256 |
| `git_commit` | 字符串 | 代码提交 SHA |
| `data_sha256` / `split_sha256` | 字符串 | 数据/切分指纹 |
| `preregistration_file_sha256` | 字符串 | 预注册文件指纹 |
| `comparison_protocol_sha256` | 字符串 | 协议指纹 |
| `provenance` | 对象 | 生成时的完整源码树指纹 |
| `manifest_sha256` | 字符串 | 清单自身的 SHA-256（外部锚点） |

清单不包含自身，拒绝绝对路径、`..`、非规范相对路径与解析后逃逸运行目录的条目。

## 10. baseline_tuning.json — 基线调参报告

| 字段 | 类型 | 说明 |
|------|------|------|
| `winner_selection` | 字符串 | 选择方式（如 "最优均值候选，并列取更小 lr"） |
| `tied_lrs` | 列表 | 与最优均值差距小于种子波动的并列候选 |
| `winner_lr` | float | 选出的学习率 |
| `winner_on_grid_boundary` | 布尔 | winner 是否落在网格边界（提示最优可能位于网格之外） |
| `paired_tie_test` | 对象 | 同种子配对差值 t 检验结果 |
| `selection_rule` | 字符串 | 选择规则说明 |
| `baseline_tuning` | 对象 | 来源记录，写入后续基线训练的 `config.json` |

## 11. null_results_registry.jsonl — 零结果登记

JSON Lines，每行：`{contrast, metric, reason, delta, holm_p, power}`。防止只报显著结果的文件柜效应。`reason` 取 `underpowered`（观测效应的功效低于 80%）、`not_equivalent`（TOST 未通过）、`not_significant`（未发现显著差异）或 `confounded`（同时改了多个因子的混杂配对：没有做过单因子检验，不是零结果，不应进入零效应的元分析）；混杂配对的两臂是实验单元标签（`mode=A, balance_coef=0` 这类 `cells` 标签），`delta` / `p_value_holm` / `power_at_effect` 为空。

## 12. test_access_ledger.jsonl — 测试集访问账本

JSON Lines，每行：`{data_sha256, test_split_sha256, test_fraction, candidate_dir, code_fingerprint, config_fingerprint, study_id, timestamp}`。默认拒绝同一测试集重复解封。

## 13. sweep_failure.json — 失败运行记录

| 字段 | 类型 | 说明 |
|------|------|------|
| `mode` / `seed` / `balance_coef` | 各类型 | 计划身份，供 `--compare` 归入正确臂并计入失败率 |
| `returncode` | int | 子进程退出码 |
| `failure_reason` | 字符串 | 失败原因（`child_exit_nonzero` / `child_exit_before_config`） |
| `finished_utc` | 字符串 | 子进程退出、标记写出的 UTC 时刻；`--compare` 用它判断该标记是否早于目录里更晚的 `final` 完成记录（见 `design_preparation.md` 3.2 节） |
| `status` | 字符串 | `planned`/`running`/`completed`/`failed` |

## 14. run_order.json — 运行顺序记录

| 字段 | 类型 | 说明 |
|------|------|------|
| `failure_policy` | 字符串 | `continue`/`stop` |
| 条目 | 列表 | 每个条目：`status`、`开始/结束时间`、`退出码`、`失败原因` |

## 字段命名原则

- 新增字段仅追加到 `config.json`/`comparison_analysis.json`，不重命名/删除旧键
- CSV 导出列名只增不改，混杂对比只写身份列、统计列留空
- 所有 JSON 字段由代码生成，研究者不应手工编辑，以保证归档审计的可追溯性
