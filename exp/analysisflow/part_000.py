from __future__ import annotations

from exp._helpers import _format_finite


# 跨 _PA_part_000 / _PA_part_001 / _PA_part_002 共享的本轮家族重叠与
# 去重状态。这些名字不在 exp/_manifest.py 的 PA_OWNED 清单里（该文件
# 是生成的结构清单），因此用模块级可变容器在隔离命名空间内传递，
# 避免把临时分析状态写进 exp 模块全局；每次 run_isolated 都会得到
# 一份新的容器，不会跨分析泄漏。
_PA_FAMILY_OVERLAP_STATE: dict = {}


def _PA_part_000():
    global \
        _cost_text, \
        _n_text, \
        _stat, \
        adequacy, \
        aggregate, \
        aggregates, \
        alignment, \
        arm, \
        attrition_summary, \
        autocorrelated_splits, \
        balance_scale, \
        baseline_mode, \
        baseline_preregistration, \
        blinding_status, \
        cell, \
        check, \
        common_step, \
        common_step_sensitivity, \
        component_verdicts, \
        compute_matched, \
        compute_parity_failed, \
        contrasts, \
        controlled, \
        cost_header, \
        cost_rows, \
        coverage, \
        cross_violations, \
        current_derived, \
        curve_mean, \
        delta, \
        delta_text, \
        design_violations, \
        details, \
        deterministic_cells, \
        deterministic_conflict_cells, \
        direction, \
        direction_text, \
        distinct, \
        duplicate_seed_cells, \
        effects, \
        entry, \
        factorial, \
        factorial_balance_scale, \
        factorial_compute_matched, \
        factorial_coverage, \
        factorial_fragility, \
        factors, \
        failure_rates, \
        fragility_summary, \
        group_keys, \
        guard, \
        header, \
        high, \
        higher_is_better, \
        hypotheses, \
        imbalance, \
        item, \
        key, \
        line, \
        low, \
        margin_preregistration, \
        matched_coverage, \
        mean, \
        mechanism, \
        metric_multiplicity, \
        message, \
        metric_columns, \
        metric_report, \
        mismatch, \
        missing_efficiency_cells, \
        numeric, \
        numerical_failures, \
        order_audit, \
        p_holm, \
        p_text, \
        parts, \
        present_routing_fields, \
        provenance, \
        randomness, \
        rate, \
        rate_text, \
        ratio, \
        ratio_text, \
        reference, \
        resolved_baseline, \
        routing_header, \
        routing_summary_fields, \
        row, \
        rq_text, \
        scale_guard_report, \
        scale_tiers, \
        selection_bias, \
        selection_metric_mismatch, \
        short, \
        single_factor_design, \
        tier, \
        timing_ci_lines, \
        tuning_seed_overlap, \
        underpowered, \
        value, \
        values_text, \
        violation
    "\n    打印完整的对比分析：受控变量检查、按种子聚合的\n    Mean ± Std、单因子显著性检验（含多重比较校正与效应量\n    95% 置信区间）、80% 功效的最小可检出效应（MDE）与\n    TOST 等价性检验，以及消融覆盖检查。\n\n    ``ablation_modes`` 声明本轮消融必须覆盖的延迟合并方案\n    （--suite-ablation --ablation-modes）；为 None 且运行集\n    涉及延迟合并时默认核对项目声明的全部方案（A、B）。\n    ``allow_partial_ablation`` 显式允许阶段性部分消融，但报告\n    仍记录 ``partial`` 与未覆盖方案，不会把部分覆盖说成完整。\n\n    ``equivalence_margin`` 是相对基线均值的等价界比例\n    （--equivalence-margin，默认 1%）：报告用 TOST 区分\n    「证据支持无实质差异」与「未发现显著差异（不确定）」，\n    并把 MDE 与观测效应所需的种子数列出；为 None 时只做\n    显著性检验（不推荐，不显著会被误读为等价）。\n\n    返回结构化结果，供写入汇总报告。\n    "
    if factors is None:
        factors = list(DEFAULT_COMPARISON_FACTORS)
    if metric not in COMPARISON_METRIC_KEYS:
        raise ValueError(
            f"未知的对比指标: {metric}（可用: " + ", ".join(COMPARISON_METRIC_KEYS) + "）"
        )
    baseline_preregistration = resolve_preregistered_baseline(rows, baseline_mode)
    resolved_baseline = baseline_preregistration.get("baseline_mode")
    baseline_mode = str(resolved_baseline) if resolved_baseline is not None else None
    margin_preregistration = equivalence_margin_preregistration(rows, equivalence_margin)
    compute_matched = annotate_compute_matched_metrics(rows)
    common_step = annotate_common_step_metrics(rows, target_step=common_step)
    curve_mean = annotate_curve_metrics(
        rows,
        target_step=common_step.get("target_step")
        if not common_step.get("target_step_data_dependent")
        else None,
    )
    selection_bias = selection_bias_report(rows, metric, common_step)
    controlled = check_controlled_variables(rows, factors)
    controlled_violation_keys = [violation["key"] for violation in controlled["violations"]]
    single_factor_design = {
        "design_keys": list(SINGLE_FACTOR_DESIGN_KEYS),
        "design_violations": [
            key for key in controlled_violation_keys if key in SINGLE_FACTOR_DESIGN_KEYS
        ],
        "violations": controlled_violation_keys,
        "design_unchecked_keys": [
            key for key in SINGLE_FACTOR_DESIGN_KEYS if key in controlled.get("unchecked_keys", [])
        ],
        "unchecked_keys": list(controlled.get("unchecked_keys", [])),
        "ok": bool(controlled.get("ok")),
    }
    single_factor_design["advisory"] = (
        "模型结构/数据口径/训练协议在运行间不一致：这些运行不是同一个实验单元，不能作为单因子对比；请统一设置重跑，或把该键显式声明为实验因子后按多水平单因子分析"
        if not single_factor_design["ok"]
        else "单因子设计所需的受控协议键均已核对一致"
        if not single_factor_design["design_unchecked_keys"]
        else "部分单因子设计键在所有运行中未记录，无法核对一致"
    )
    group_keys = []
    for key in factors:
        if key == "seed":
            continue
        distinct = {repr(_stable_factor_key(_row_factor_value(row, key))) for row in rows}
        if len(distinct) > 1:
            group_keys.append(key)
    aggregates = aggregate_runs(rows, group_keys)
    contrasts = factor_contrasts(
        aggregates,
        group_keys,
        metric,
        equivalence_margin=equivalence_margin,
        controlled_variables=controlled,
    )
    reference = compare_cells_to_baseline(
        aggregates,
        baseline_mode,
        metric,
        equivalence_margin=equivalence_margin,
        controlled_variables=controlled,
    )
    # T4-F1 / T6-1：默认 --compare-factors 含 mode 时，factor_contrasts 已经
    # 计算了全部单因子两两对比；自动采用的预注册基线又驱动
    # compare_cells_to_baseline 再算一遍基线与各臂的直接对比。两个家族
    # 各自做 Holm 校正会让同一假设在报告里既「显著」又「不显著」，扩展
    # 分析（元分析/脆弱性/假设诊断/裁决）也会把它当两个独立研究重复计数。
    # 先检测重叠并用并集家族统一重算：
    #   - 去重按无序 (baseline, variant) + factor/design/effect_name，
    #     保留先出现者（单因子家族优先）；
    #   - 重复的基线直接对比复用单因子家族的家族校正判定；
    #   - family_overlap 诊断块写入报告，并在终端打印 [family-overlap]。
    family_reconciliation = reconcile_overlapping_families(
        contrasts, reference, metric=metric
    )
    family_overlap = family_reconciliation["family_overlap"]
    unique_contrasts = family_reconciliation["unique"]
    duplicate_pairs = family_reconciliation["duplicate_pairs"]
    duplicate_ids = {id(duplicate) for _family, _kept, duplicate in duplicate_pairs}
    # 传给扩展分析（result_verdicts/cost_efficiency/层级化多重比较）的
    # 基线对比去掉重复成员：同一假设在扩展块里只出现/计数一次。
    reference_for_extensions = [
        contrast for contrast in reference if id(contrast) not in duplicate_ids
    ]
    _PA_FAMILY_OVERLAP_STATE.clear()
    _PA_FAMILY_OVERLAP_STATE.update(
        {
            "family_overlap": family_overlap,
            "unique_contrasts": unique_contrasts,
            "duplicate_pairs": duplicate_pairs,
            "reference_for_extensions": reference_for_extensions,
        }
    )
    coverage = ablation_coverage(
        rows, factors, ablation_modes, allow_partial=allow_partial_ablation
    )
    mechanism = mechanism_control_report(
        aggregates,
        group_keys,
        metric,
        equivalence_margin=equivalence_margin,
        controlled_variables=controlled,
        expected_modes=coverage.get("expected_delayed_modes"),
        rows=rows,
    )
    balance_scale = balance_strength_report(rows)
    factorial_balance_scale = factorial_balance_strength(rows)
    coverage["balance_confounds"] = (
        list(factorial_balance_scale.get("advisories") or [])
        if factorial_balance_scale.get("confounded")
        else []
    )
    randomness = same_seed_randomness_check(rows)
    coverage["randomness_confounds"] = randomness["confounds"]
    coverage["randomness_unverified"] = randomness["unverified"]
    order_audit = run_order_drift_report(rows, metric)
    factorial = factorial_effects(
        aggregates, group_keys, metric, equivalence_margin=equivalence_margin
    )
    factorial_coverage = coverage
    if metric == _COMPUTE_MATCHED_METRIC:
        factorial_coverage = dict(coverage)
        factorial_coverage["compute_parity"] = []
        factorial_coverage["width_confounds"] = []
    annotate_factorial_confounds(factorial, controlled, factorial_coverage)
    factorial_compute_matched = None
    compute_parity_failed = any(
        (not entry.get("matched") for entry in coverage.get("compute_parity", []))
    )
    if (
        metric != _COMPUTE_MATCHED_METRIC
        and compute_parity_failed
        and (compute_matched.get("target_flops") is not None)
    ):
        factorial_compute_matched = factorial_effects(
            aggregates, group_keys, _COMPUTE_MATCHED_METRIC, equivalence_margin=equivalence_margin
        )
        matched_coverage = dict(coverage)
        matched_coverage["compute_parity"] = []
        matched_coverage["width_confounds"] = []
        annotate_factorial_confounds(factorial_compute_matched, controlled, matched_coverage)
    common_step_sensitivity = factorial_common_step_sensitivity(
        aggregates,
        group_keys,
        metric,
        factorial,
        coverage,
        controlled=controlled,
        equivalence_margin=equivalence_margin,
    )
    coverage["common_step_sensitivity"] = common_step_sensitivity
    hypotheses = hypothesis_registry(rows, metric)
    component_verdicts = ablation_component_verdicts(
        factorial, coverage, metric_preregistration=hypotheses, mechanism=mechanism
    )
    duplicate_seed_cells = [
        {
            "cell": aggregate["label"],
            "n_runs": aggregate["n_runs"],
            "duplicate_seeds": aggregate["duplicate_seeds"],
        }
        for aggregate in aggregates
        if aggregate.get("duplicate_seeds")
    ]
    deterministic_conflict_cells = [
        {"cell": aggregate["label"], "metrics": aggregate["deterministic_repeat_conflicts"]}
        for aggregate in aggregates
        if aggregate.get("deterministic_repeat_conflicts")
    ]
    alignment = hypothesis_alignment(rows, aggregates, contrasts, metric)
    adequacy = baseline_adequacy(rows, baseline_mode, metric)
    tuning_seed_overlap = tuning_seed_overlap_report(rows)
    imbalance = imbalance_metric_advisory(rows, metric)
    selection_metric_mismatch = (
        [
            {
                "run": str(row.get("run")),
                "mode": row.get("mode"),
                "selection_metric": row.get("selection_metric"),
            }
            for row in rows
            if metric in _SELECTION_METRIC_KEYS
            and str(row.get("mode")) != "ngram"
            and (row.get("selection_metric") is not None)
            and (str(row.get("selection_metric")) != metric)
        ]
        if metric in _SELECTION_METRIC_KEYS
        else []
    )
    metric_multiplicity = _metric_multiplicity_report(rows, metric)
    higher_is_better = metric_higher_is_better(metric)
    factorial_fragility = []
    if isinstance(factorial, dict):
        effects = factorial.get("effects")
        if isinstance(effects, list):
            factorial_fragility = [effect for effect in effects if isinstance(effect, dict)]
    fragility_summary = _fragility_summary(
        list(unique_contrasts) + factorial_fragility, label="combined"
    )
    attrition_summary = _attrition_bounds_summary(
        list(unique_contrasts) + factorial_fragility, label="combined"
    )
    blinding_status = blinding_status_report(rows)
    print()
    print(
        "[blinding] 盲分析状态：分析期偏好（事后换指标 / 放宽等价界 / 挑基线）无法靠事后审计排除，只能在分析前用匿名标签阻断"
    )
    for message in blinding_status.get("advisories", []):
        print(f"  {message}")
    print()
    print(
        "[controlled] 受控变量检查：除声明因子外，优化器 / 学习率 / 训练轮数 / 数据增强等协议项必须逐项一致"
    )
    print("  声明因子: " + ", ".join(factors))
    if controlled["statistical_runs"]:
        print(
            "  统计基线（ngram，无优化器与训练轮数）不参与优化器类受控变量检查，但数据/评估口径仍需一致: "
            + ", ".join(controlled["statistical_runs"])
        )
    if not rows:
        print("  无运行目录可分析")
    elif not controlled["violations"]:
        if controlled.get("unchecked_keys"):
            print(
                f"""  已核对 {len(controlled["checked_keys"])} 项协议；另有 {len(controlled["unchecked_keys"])} 项在所有运行中都未记录，不能算作已控制"""
            )
        else:
            print(f"""  OK：{len(controlled["checked_keys"])} 项协议在声明因子之外完全一致""")
    else:
        for violation in controlled["violations"]:
            values_text = ", ".join(
                (
                    f"{run}={_format_factor_value(value)}"
                    for run, value in violation["values"].items()
                )
            )
            print(f"""  [violation] {violation["key"]}: {values_text}""")
        print(
            "  以上差异会使对比结论无法归因到待验证模块；请统一这些设置后重跑，或在 --compare-factors 中显式声明为因子"
        )
        design_violations = single_factor_design["violations"]
        if design_violations:
            print(
                "  [single-factor] 差异涉及模型结构/数据口径/训练协议（"
                + ", ".join(design_violations)
                + "）：这些运行不是同一个实验单元，不能把它们当作「只改一个因子」的对比；请分别重跑以保持其余设置一致，或显式声明该键为实验因子后按多水平单因子分析"
            )
    if controlled.get("unchecked_keys"):
        print(
            "  [warn] 以下协议项所有运行都未记录，无法核对一致性: "
            + ", ".join(controlled["unchecked_keys"])
        )
    cross_violations = controlled.get("cross_family_violations") or []
    if cross_violations:
        for violation in cross_violations:
            values_text = ", ".join(
                (
                    f"{run}={_format_factor_value(value)}"
                    for run, value in violation["values"].items()
                )
            )
            print(f"""  [violation] 跨 family {violation["key"]}: {values_text}""")
        print(
            "  神经运行与 ngram 统计基线的数据/评估口径不一致：跨 family 的基线强弱判断无效，请先统一口径重跑"
        )
    elif controlled.get("cross_family_checked_keys"):
        print(
            f"""  OK：跨 family 的 {len(controlled["cross_family_checked_keys"])} 项数据/评估口径一致"""
        )
    if controlled.get("cross_family_unchecked_keys"):
        print(
            "  [warn] 以下跨 family 口径项缺少记录，无法核对: "
            + ", ".join(controlled["cross_family_unchecked_keys"])
        )
    provenance = check_run_provenance(rows)
    numerical_failures = numerical_failure_report(rows)
    failure_rates = failure_rate_report(rows)
    scale_tiers = {}
    for row in rows:
        guard = row.get("scale_guard")
        if not isinstance(guard, dict):
            continue
        tier = str(guard.get("scale_tier"))
        scale_tiers.setdefault(tier, []).append(str(row.get("run")))
    scale_guard_report = {
        "tiers": {tier: len(names) for tier, names in scale_tiers.items()},
        "prototype_runs": scale_tiers.get("prototype", []),
        "note": "prototype 级（<20 token/param、<1 epoch、seq_len<512 或专家数≤8）只支持原型可行性；不能据此声称大规模 MoE/长上下文/推理任务的普遍结论",
    }
    print()
    print(
        "[provenance] 代码版本与数值环境核对：对比结论要求同一份实验代码、同一 Python/torch/CUDA/cuDNN 与设备（跨实现/环境比较无法归因到方法本身）"
    )
    if not rows:
        print("  无运行目录可分析")
    elif provenance["mismatches"]:
        for mismatch in provenance["mismatches"]:
            values_text = ", ".join(
                (
                    f"{run}={_format_factor_value(value)}"
                    for run, value in mismatch["values"].items()
                )
            )
            print(f"""  [violation] {mismatch["key"]}: {values_text}""")
        print(
            "  以上差异来自代码版本或运行环境，不是待验证的实验因子；请在同一份代码与同一环境下重跑后再比较"
        )
    elif provenance["checked_keys"]:
        print(f"""  OK：{len(provenance["checked_keys"])} 项代码/环境记录完全一致""")
    if provenance["unchecked_keys"]:
        print(
            "  [warn] 以下代码/环境项所有运行都未记录，无法核对: "
            + ", ".join(provenance["unchecked_keys"])
        )
    if provenance["hashseed_unset_runs"]:
        print(
            "  [warn] 以下运行启动时未固定 PYTHONHASHSEED（set_seed 的 setdefault 无法追溯地固定当前解释器；严格逐位复现请在命令行显式设置）: "
            + ", ".join(provenance["hashseed_unset_runs"])
        )
    if provenance["hashseed_unrecorded_runs"]:
        print(
            "  [warn] 以下运行未记录启动时 PYTHONHASHSEED 状态，无法核对是否固定（旧版本运行需在命令行显式设置后重跑）: "
            + ", ".join(provenance["hashseed_unrecorded_runs"])
        )
    if provenance["commits_differ"]:
        print(
            "  [note] 各运行的 git commit 不同但实验脚本指纹一致（差异来自与本实验无关的文件）；如需严格的同代码版本对比，请在同一 commit 上重跑。"
        )
    print()
    print(
        "[numerical] 数值完整性：NaN/Inf、数值停止、污染检查点续跑或 diverged 运行不进入聚合与显著性检验"
    )
    if numerical_failures["failed"]:
        for item in numerical_failures["failed"]:
            print(
                f"""  [excluded] {item["run"]}（mode={item["mode"]}, seed={item["seed"]}） curve={item["curve_status"]} nonfinite={item["nonfinite_events"]} stop={item["numerical_stop"]} polluted={item["numerical_polluted"]} prior_stop={item["prior_numerical_stop"]}"""
            )
        if numerical_failures.get("by_mode"):
            print(
                "  各 mode 失败率: "
                + "; ".join(
                    (
                        f"""{entry["mode"]}={entry["failed_runs"]}/{entry["attempted_runs"]}"""
                        for entry in numerical_failures["by_mode"]
                    )
                )
            )
        print("  [warn] " + str(numerical_failures["advisory"]))
    elif numerical_failures["unknown"]:
        print(
            "  [note] 以下运行缺少数值完整性记录（旧运行），无法确认是否发生过 NaN/Inf: "
            + ", ".join(numerical_failures["unknown"])
        )
    elif numerical_failures.get("not_applicable"):
        print(
            "  OK：训练运行都记录了数值完整性且未发现失败"
            "（确定性基线的数值检查不适用，见下）"
        )
    else:
        print("  OK：所有运行都记录了数值完整性且未发现失败")
    if numerical_failures.get("not_applicable"):
        # 确定性统计基线（ngram）没有优化器与训练循环，final 记录
        # 从不带完整性字段：按 ok 计入而不是列进「缺记录的旧运行」，
        # 但依据必须写明，不能读成「它也做过 NaN/Inf 检查」。
        print(
            "  [note] 以下运行是确定性统计基线（无优化器与训练循环），"
            "训练期数值完整性检查不适用，按 ok 计入失败率与聚合: "
            + ", ".join(numerical_failures["not_applicable"])
        )
    print()
    print(
        "[failure] 失败率与成功条件性能：只比较成功运行会掩盖稳定性成本，失败率必须与成功条件指标一起报告"
    )
    for arm in failure_rates["arms"]:
        rate = arm.get("failure_rate")
        rate_text = "n/a" if rate is None else _format_finite(rate, ".1%")
        print(
            f"""  {arm["mode"]}: planned={arm["planned_runs"]} failed={arm["failed_runs"]} unknown={arm["unknown_runs"]} success={arm["success_runs"]} failure_rate={rate_text}"""
        )
    if failure_rates["differential_failure"]:
        print("  [warn] " + str(failure_rates["differential_failure"]["note"]))
    if failure_rates.get("stale_failure_markers"):
        # 失败标记早于更晚的完成记录：按完成运行计入上面的
        # success，但必须点名，否则目录里的 sweep_failure.json 与
        # run_order.json 仍写着失败，两份口径长期不一致而无人察觉。
        print("  [stale-failure-marker] [warn] " + str(failure_rates["stale_failure_advisory"]))
    print("  [note] " + str(failure_rates["retry_policy"]))
    if scale_guard_report["prototype_runs"]:
        print(
            "  [scale] [warn] 以下运行是原型级规模，结论不能外推到大规模/长上下文："
            + ", ".join(scale_guard_report["prototype_runs"][:10])
        )
    print()
    print(
        "[hypothesis] 科学假设登记（每个改动前写明预期效果与判定指标；缺假设的对比与排列组合超参数无法区分）"
    )
    if not hypotheses["cells"]:
        print("  无运行可检查")
    for cell in hypotheses["cells"]:
        rq_text = " / ".join(cell["research_questions"]) if cell["research_questions"] else "-"
        if cell["hypotheses"]:
            print(
                f"""  {cell["mode"]}（{cell["n_runs"]} 个运行, RQ: {rq_text}）: """
                + " | ".join(cell["hypotheses"])
            )
        else:
            print(f"""  {cell["mode"]}（{cell["n_runs"]} 个运行）: 未登记假设""")
    for message in hypotheses["advisories"]:
        print(f"  [warn] {message}")
    print()
    print(
        "[hypothesis-alignment] 预注册方向/最小效应核对（--primary-metric / --hypothesis-direction / --hypothesis-min-effect；观测 Δ = 变体 - 对照）"
    )
    if not alignment["checks"]:
        print("  无预注册对比可核对")
    else:
        for check in alignment["checks"]:
            delta = check.get("delta")
            delta_text = (
                f"""Δ={_format_finite(delta, "+.4f")}"""
                if isinstance(delta, (int, float))
                else "Δ=NA"
            )
            direction = check.get("expected_direction")
            direction_text = "/".join(direction) if isinstance(direction, list) else str(direction)
            p_holm = check.get("p_value_holm")
            p_text = (
                f"Holm p={_format_finite(p_holm)}"
                if isinstance(p_holm, (int, float))
                else "Holm p=NA"
            )
            print(
                f"""  [{check["status"]}] {check["baseline"]}→{check["variant"]}  {delta_text}  预期 {direction_text}  {p_text}"""
            )
    for message in alignment["advisories"]:
        print(f"  [warn] {message}")
    print()
    print(
        "[aggregate] 按实验单元聚合（Mean ± Std，样本标准差；std 反映不同随机种子的方差；CI 为均值的 t 分布 95% 置信区间，n<2 或确定性折叠后不给出；n(seed) 中括号为独立种子数，与运行数不同时说明存在伪重复或确定性折叠）"
    )
    if selection_metric_mismatch:
        print(
            f"  [selection] [warn] 以下运行的 checkpoint 选型指标不是当前判定指标 {metric}：最终模型不是按假设的判定口径选出的，指标差异可能混入选型规则；请在训练时用 --selection-metric 对齐判定指标后重跑: "
            + ", ".join(
                (
                    f"""{item["run"]}（{item["selection_metric"]}）"""
                    for item in selection_metric_mismatch
                )
            )
        )
    if selection_bias.get("advisory"):
        print(
            "  [selection-bias] [warn] "
            + str(selection_bias["advisory"])
            + "；挑选最优 checkpoint 的极值噪声会被误当成方法收益，不能把纯 val 选型结果当作无偏证据"
        )
    elif selection_bias.get("applicable") and selection_bias.get("unknown_selection_runs"):
        print(
            "  [selection-bias] [note] 以下运行缺少选型记录，无法确认 final 指标是否经过验证集选型: "
            + ", ".join(selection_bias["unknown_selection_runs"])
        )
    if selection_bias.get("opportunity_imbalance"):
        print("  [selection-opportunities] [warn] " + str(selection_bias["opportunity_advisory"]))
    elif selection_bias.get("opportunity_advisory"):
        print("  [selection-opportunities] [note] " + str(selection_bias["opportunity_advisory"]))
    if aggregates:
        metric_columns = ["val_loss"]
        if metric != "val_loss":
            metric_columns.append(metric)
        header = f"""{"cell":<40} {"n(seed)":>8} """ + " ".join(
            (f"{column:>39}" for column in metric_columns)
        )
        print(
            f"  判定指标（--compare-metric）: {metric}"
            + ("" if metric == "val_loss" else "（表中同时给出 val_loss 以便对照）")
        )
        print(header)
        print("-" * len(header))

        def _stat(aggregate, base_metric: str) -> str:
            mean = aggregate.get(f"{base_metric}_mean")
            if mean is None:
                return "-"
            std = aggregate.get(f"{base_metric}_std")
            text = (
                f"{_format_finite(mean)}"
                if std is None
                else f"{_format_finite(mean)}±{_format_finite(std)}"
            )
            ci = (aggregate.get("ci95") or {}).get(base_metric)
            if ci:
                text += f""" CI[{_format_finite(ci.get("low"))},{_format_finite(ci.get("high"))}]"""
            return text

        def _n_text(aggregate) -> str:
            runs = int(aggregate["n_runs"])
            seeds = int(aggregate.get("effective_seed_count", runs) or runs)
            return str(runs) if seeds == runs else f"{runs}({seeds})"

        for aggregate in aggregates:
            print(
                f"""{str(aggregate["label"])[:39]:<40} {_n_text(aggregate):>8} """
                + " ".join((f"{_stat(aggregate, column):>39}" for column in metric_columns))
            )
        underpowered = [
            aggregate["label"]
            for aggregate in aggregates
            if not aggregate.get("deterministic")
            and int(aggregate.get("effective_seed_count", 0)) < _RECOMMENDED_SEEDS
        ]
        if underpowered:
            print(
                f"  统计可靠性不足：以下实验单元种子数 < {_RECOMMENDED_SEEDS}（建议 3~5 个不同随机种子并汇报 Mean ± Std）: "
                + "; ".join(underpowered)
            )
        deterministic_cells = [
            aggregate["label"] for aggregate in aggregates if aggregate.get("deterministic")
        ]
        if deterministic_cells:
            print(
                "  [note] 确定性基线（ngram）不做种子重复：换 seed 重跑是同一估计的复制，已折叠为 1 个观测；其评估不确定性应来自评估窗口/时间切分的 bootstrap 或多次切分，而不是种子数: "
                + "; ".join(deterministic_cells)
            )
        if deterministic_conflict_cells:
            print(
                "  [warn] 以下确定性基线单元的不同 seed 运行给出了不同指标值：确定性管线本应逐位一致，可能存在数据/评估差异；已折叠为 1 个观测，但不能按多种子重复解读: "
                + "; ".join(
                    (
                        f"""{item["cell"]}（""" + ", ".join(item["metrics"]) + "）"
                        for item in deterministic_conflict_cells
                    )
                )
            )
        if duplicate_seed_cells:
            details = "; ".join(
                (
                    f"""{cell["cell"]}（种子 """
                    + ", ".join((str(seed) for seed in cell["duplicate_seeds"]))
                    + f""" 各出现多次，共 {cell["n_runs"]} 个运行）"""
                    for cell in duplicate_seed_cells
                )
            )
            print(
                "  [warn] 伪重复：以下实验单元含重复随机种子（复制的同一运行不是独立重复实验；已按独立种子折叠为一个观测，复制运行不增加 n）: "
                + details
            )
        routing_summary_fields = [
            "routing_jaccard_branch",
            "routing_slot_reuse_branch",
            "routing_r2_load_entropy",
            "routing_r2_dead_experts",
            "routing_branch_cosine",
        ]
        present_routing_fields = [
            field
            for field in routing_summary_fields
            if metric != field
            and any((aggregate.get(f"{field}_mean") is not None for aggregate in aggregates))
        ]
        if present_routing_fields:
            print()
            print(
                "[routing] RQ3/RQ4 路由指标按实验单元聚合（Mean ± Std；可用 --compare-metric 直接选为判定指标做显著性检验）"
            )
            routing_header = f"""{"cell":<40} """ + " ".join(
                (f"""{field.replace("routing_", ""):>16}""" for field in present_routing_fields)
            )
            print(routing_header)
            print("-" * len(routing_header))
            for aggregate in aggregates:
                print(
                    f"""{str(aggregate["label"])[:39]:<40} """
                    + " ".join(
                        (f"{_stat(aggregate, field):>16}" for field in present_routing_fields)
                    )
                )
    else:
        print("  无有效指标可聚合")
    print()
    print("[metrics] 类别不平衡与指标口径提示")
    if not imbalance["advisories"]:
        print("  OK：未发现多数类占比过半的运行，accuracy/micro 与 macro/PR-AUC 口径可对照解读")
    for message in imbalance["advisories"]:
        print(f"  [note] {message}")
    autocorrelated_splits = {}
    for row in rows:
        for key, value in row.items():
            if not isinstance(key, str) or not key.endswith("_window_lag1_autocorrelation"):
                continue
            numeric = _finite_float(value)
            if numeric is not None and numeric >= _EVAL_WINDOW_AUTOCORRELATION:
                autocorrelated_splits[key] = numeric
    if autocorrelated_splits:
        print(
            f"  [warn] 以下评估 split 的窗口 lag-1 自相关 ρ̂ ≥ {_EVAL_WINDOW_AUTOCORRELATION}（bootstrap 区间已按 AR(1) 方差膨胀放宽；窗口不独立时未调整的区间会偏窄，跨实验比较请保持同一窗口口径）: "
            + "; ".join(
                (f"{key}={autocorrelated_splits[key]:.2f}" for key in sorted(autocorrelated_splits))
            )
        )
    cost_rows = [aggregate for aggregate in aggregates if aggregate.get("costs")]
    if cost_rows:
        print()
        print(
            "[efficiency] 各实验单元效率（运行结束时测量；参数量/FLOPs 可跨环境比较，其余字段受硬件影响，仅在同一环境内可比）"
        )
        cost_header = f"""{"cell":<40} {"params":>10} {"GFLOPs":>9} {"lat(ms)":>9} {"train(ms)":>10} {"mem(MB)":>9}"""
        print(cost_header)
        print("-" * len(cost_header))

        def _cost_text(aggregate, key, scale=1.0, spec=".3f") -> str:
            entry = aggregate["costs"].get(key)
            if not entry or entry.get("mean") is None:
                return "-"
            return _format_finite(entry.get("mean"), spec, scale)

        for aggregate in cost_rows:
            print(
                f"""{str(aggregate["label"])[:39]:<40} {_cost_text(aggregate, "n_params", 1.0, ".0f"):>10} {_cost_text(aggregate, "flops_per_forward", 1e-09):>9} {_cost_text(aggregate, "latency_ms_per_forward"):>9} {_cost_text(aggregate, "training_ms_per_step", 1.0, ".1f"):>10} {_cost_text(aggregate, "peak_memory_mb", 1.0, ".1f"):>9}"""
            )
        timing_ci_lines = []
        for aggregate in cost_rows:
            parts = []
            for key, short in (
                ("latency_ms_per_forward", "lat"),
                ("training_ms_per_step", "train"),
            ):
                entry = aggregate["costs"].get(key)
                if not isinstance(entry, dict):
                    continue
                low = entry.get("ci95_low")
                high = entry.get("ci95_high")
                mean = entry.get("mean")
                if not (
                    isinstance(low, (int, float))
                    and isinstance(high, (int, float))
                    and isinstance(mean, (int, float))
                ):
                    continue
                parts.append(
                    f"""{short} {_format_finite(mean, ".3f")} [{_format_finite(low, ".3f")},{_format_finite(high, ".3f")}]"""
                )
            if parts:
                timing_ci_lines.append(f"""{aggregate["label"]}: """ + "  ".join(parts))
        if timing_ci_lines:
            print(
                "  [efficiency-ci] 计时均值的 95% CI（t 分布；区间宽度与均值同量级时，效率差异可能只是测量噪声）:"
            )
            for line in timing_ci_lines:
                print(f"    {line}")
    missing_efficiency_cells = _missing_efficiency_cell_labels(aggregates)
    if missing_efficiency_cells:
        print(
            "  [efficiency] 以下实验单元缺效率测量数据（旧运行或 --skip-efficiency），涉及它们的对比无法评估精度/效率权衡: "
            + "; ".join(missing_efficiency_cells)
        )
    print()
    print(
        "[compute-matched] 等训练计算量的验证 loss（训练 FLOPs≈3×前向；共同计算量取各运行最后一个周期验证点的最小值，不做外推）"
    )
    if not compute_matched["runs"]:
        print("  无可用的等计算量对比")
    else:
        print(
            f"""  共同计算量 FLOPs={_format_finite(compute_matched.get("target_flops"), ".3e")}"""
        )
        for item in compute_matched["runs"]:
            ratio = item.get("compute_ratio")
            ratio_text = (
                f"""（用自身计算量的 {_format_finite(ratio, ".1%")}）"""
                if isinstance(ratio, (int, float))
                else ""
            )
            print(
                f"""  {str(item.get("run"))[:36]:<37} mode={str(item.get("mode")):<10} loss={_format_finite(item.get("value"))}{ratio_text} [{item["interpolation"]}]"""
            )
        print(
            "  可用 --compare-metric val_loss_at_matched_flops 把它作为判定指标做聚合与显著性检验；该点只代表共同计算量处，不等于完整训练结束时的排序"
        )
    for message in compute_matched["advisories"]:
        print(f"  [note] {message}")
    print()
    print(
        "[common-step] 共同训练步数处的即时验证指标（不经过验证集 checkpoint 选择，用于选型无关复核）"
    )
    if not common_step["runs"]:
        print("  无可用的共同步数对比")
    else:
        print(f"""  共同训练步数={_format_finite(common_step.get("target_step"), ".0f")}""")
        for item in common_step["runs"]:
            ratio = item.get("step_ratio")
            ratio_text = (
                f"""（占自身验证范围 {_format_finite(ratio, ".1%")}）"""
                if isinstance(ratio, (int, float))
                else ""
            )
            print(
                f"""  {str(item.get("run"))[:36]:<37} mode={str(item.get("mode")):<10} loss={_format_finite(item.get("value"))}{ratio_text} [{item["interpolation"]}]"""
            )
        current_derived = (
            metric if metric in _COMMON_STEP_METRICS else _common_step_metric_name(metric)
        )
        if current_derived is not None and current_derived != _COMMON_STEP_METRIC:
            metric_report = _as_dict(
                _as_dict(common_step.get("metric_reports")).get(current_derived)
            )
            print(f"  判定指标 {current_derived} 的共同步数取值：")
            for item in metric_report.get("runs", []):
                print(
                    f"""  {str(item.get("run"))[:36]:<37} mode={str(item.get("mode")):<10} value={_format_finite(item.get("value"))} [{item["interpolation"]}]"""
                )
        print(
            "  可用 --compare-metric <metric>_at_common_step 把对应指标作为判定口径做聚合与显著性检验；该点只代表共同步数处，不等于完整训练结束时的排序"
        )
    for message in common_step["advisories"]:
        print(f"  [note] {message}")
    print()
    print(
        "[convergence] 共同训练窗口内的时均验证损失（周期曲线梯形积分/窗口长度；越低表示窗口内整体损失更低，常与更早收敛一致，但不能单独分离速度与最终水平）"
    )


def _PA_part_001():
    global \
        advisory, \
        aligned_text, \
        alpha_value, \
        assumption_entry, \
        assumption_flagged, \
        assumption_label, \
        assumption_reasons, \
        attempted, \
        attrition_entries, \
        baseline_mean, \
        blocker, \
        bounds_text, \
        capacity_entries, \
        capacity_parity_checked, \
        capacity_parity_ok, \
        compute_aligned, \
        compute_parity_checked, \
        compute_parity_ok, \
        confound, \
        contrast, \
        cost_flagged, \
        counts, \
        coverage_text, \
        current_seeds, \
        curve_coverage, \
        deleted, \
        deleted_p, \
        delta, \
        delta_text, \
        detail, \
        details, \
        direction, \
        entry, \
        equivalence_entries, \
        equivalent_entries, \
        expected_cells, \
        family, \
        family_contrasts, \
        family_sizes, \
        fragile_count, \
        fragility_entries, \
        fragility_flagged, \
        full_factorial, \
        global_alignment, \
        global_alignment_info, \
        global_seed_ok, \
        high, \
        holm, \
        holm_text, \
        inconclusive_entries, \
        item, \
        largest_family, \
        level, \
        low, \
        margin_abs, \
        margin_status, \
        margin_text, \
        mde, \
        mde_relative, \
        mde_text, \
        message, \
        metric_multiplicity, \
        mismatch_messages, \
        missing, \
        missingness_flagged, \
        mixed_count, \
        needed_text, \
        not_evaluable_count, \
        not_robust, \
        parity, \
        parity_entries, \
        parity_mismatches, \
        precision_limited, \
        present, \
        reason, \
        seeds_needed, \
        seeds_text, \
        seeds_to_achieve, \
        shape_text, \
        significant_note, \
        stable_count, \
        summaries, \
        tuned_runs, \
        values, \
        width_parity_ok, \
        window_line, \
        with_missing
    # 家族重叠/去重状态由 _PA_part_000 计算并写入模块级容器。
    _overlap_state = _PA_FAMILY_OVERLAP_STATE
    family_overlap = _overlap_state.get("family_overlap") or {"has_overlap": False}
    unique_contrasts = _overlap_state.get("unique_contrasts") or []
    if not curve_mean["runs"]:
        print("  无可用的曲线时均对比")
    else:
        print(
            f"""  窗口 = [{_format_finite(curve_mean.get("start_step"), ".0f")}, {_format_finite(curve_mean.get("end_step"), ".0f")}]，起点取各运行第一个验证步的最大值，"""
            + (
                "终点为训练前固定步"
                if curve_mean.get("end_rule") == "preregistered_fixed_step"
                else "终点取各运行最后验证步的最小值（数据依赖）"
            )
        )
        for item in curve_mean["runs"]:
            curve_coverage = item.get("curve_coverage")
            coverage_text = (
                f"""（覆盖自身验证曲线 {_format_finite(curve_coverage, ".1%")}）"""
                if isinstance(curve_coverage, (int, float))
                else ""
            )
            print(
                f"""  {str(item.get("run"))[:36]:<37} mode={str(item.get("mode")):<10} mean_loss={_format_finite(item.get("value"))}{coverage_text} [start={item["start_interpolation"]}, end={item["end_interpolation"]}]"""
            )
        print(
            f"  可用 --compare-metric {_CURVE_MEAN_METRIC} 把它作为判定口径做聚合、显著性检验与 TOST；该指标同时受早期下降和最终水平影响，不能替代共同步数单点与 final 对照"
        )
    for message in curve_mean["advisories"]:
        print(f"  [note] {message}")
    print()
    direction = "越低越好" if not higher_is_better else "越高越好"
    print(
        f"[stats] 指标 {metric}（{direction}）；单因子对比（每个对比只改变一个因子；p 为原始值，显著性判定用家族内 Holm 校正后的 p）"
    )
    for message in metric_multiplicity.get("advisories", []):
        print(f"  [multiplicity] {message}")
    family_sizes = sorted(
        {
            int(size)
            for size in (contrast.get("significance_family_size") for contrast in contrasts)
            if isinstance(size, int) and (not isinstance(size, bool))
        }
    )
    if any((size > 1 for size in family_sizes)):
        largest_family = max(family_sizes)
        print(
            f"  [power] 本分析家族最多 m={largest_family} 个检验；MDE/功效/所需种子与所需等价界默认按未校正 alpha={_SIGNIFICANCE_LEVEL:g} 计算，Holm 首步阈值为 alpha/m={_SIGNIFICANCE_LEVEL / largest_family:.4f}（同口径保守值见 mde_80_bonferroni / seeds_to_detect_bonferroni / equivalence_margin_needed_bonferroni；规划种子数与等价界时按后者）"
        )
    if any(
        (
            contrast.get("seeds_to_detect") is not None
            or contrast.get("equivalence_seeds_to_achieve") is not None
            for contrast in contrasts
        )
    ):
        print(
            '  [note] 所需种子数（seeds_to_detect / equivalence_seeds_to_achieve）按当前种子间标准差的点估计外推（seeds_to_detect_basis="sd_point_estimate"）；sd 自身估计不稳，其相对标准误 ≈ 1/√(2(n-1))（n=3 时约 50%）且被平方进所需种子数，实际所需可能明显更多，规划时留余量'
        )
    if not contrasts:
        print("  无单因子对比（至少需要两个不同的实验单元）")
    else:
        for contrast in contrasts:
            if contrast.get("confounded"):
                print(
                    f"""  [confounded] {contrast["cells"][0]} vs {contrast["cells"][1]}: 同时改变了 """
                    + ", ".join(contrast["differing_factors"])
                    + "，结论无法归因"
                )
                continue
            print("  " + _contrast_display(contrast, metric))
            window_line = _format_window_paired(contrast)
            if window_line:
                print(window_line)
        cost_flagged = [
            contrast
            for contrast in contrasts
            if contrast.get("cost_verdict") in ("gain_with_cost", "dominated_regression")
        ]
        if cost_flagged:
            summaries = []
            for contrast in cost_flagged:
                reason = (
                    "涨点但效率更低"
                    if contrast["cost_verdict"] == "gain_with_cost"
                    else "变差且效率更低"
                )
                summaries.append(f"""{contrast["baseline"]}→{contrast["variant"]}（{reason}）""")
            print("  [cost] 需按效率权衡的对比: " + "; ".join(summaries))
        missingness_flagged = [
            contrast for contrast in contrasts if contrast.get("differential_missingness")
        ]
        if missingness_flagged:
            print(
                "  [warn] 以下对比两臂缺少该指标的运行数不同（完整案例分析建立在不同运行子集上，结论可能来自缺测而非方法差异；请核对被排除运行的原因）: "
                + "; ".join(
                    (
                        f"""{contrast["baseline"]}→{contrast["variant"]}（缺 {contrast.get("n_missing_baseline", 0)} vs {contrast.get("n_missing_variant", 0)}，有效 {contrast.get("n_baseline", 0)} vs {contrast.get("n_variant", 0)}）"""
                        for contrast in missingness_flagged
                    )
                )
            )
    print()
    print(
        "[assumptions] 检验假设诊断（描述性，不改变显著性判定；小样本下无法证明正态/对称性，未标记不等于假设成立）"
    )
    assumption_flagged = []
    for assumption_entry in list(unique_contrasts) + list(factorial_fragility):
        if not isinstance(assumption_entry, dict) or assumption_entry.get("confounded"):
            continue
        assumption_reasons = []
        assumption_diag = _as_dict(assumption_entry.get("paired_diagnostics"))
        if assumption_diag.get("available") and assumption_diag.get("status") == "questionable":
            diag_parts = []
            if assumption_diag.get("skewness_flag"):
                diag_parts.append(
                    f"偏度 g1={_format_finite(assumption_diag.get('skewness'), '.2f')}（SE={_format_finite(assumption_diag.get('skewness_se'), '.2f')}）"
                )
            if assumption_diag.get("kurtosis_flag"):
                diag_parts.append(
                    f"超额峰度 g2={_format_finite(assumption_diag.get('excess_kurtosis'), '.2f')}（SE={_format_finite(assumption_diag.get('kurtosis_se'), '.2f')}）"
                )
            if diag_parts:
                assumption_reasons.append(
                    "配对差值分布偏离正态（|统计量|>2·SE）: "
                    + "；".join(diag_parts)
                    + "；t 检验 p 值应与符号翻转/Wilcoxon 结论对照"
                )
        assumption_variance = _as_dict(assumption_entry.get("variance_diagnostics"))
        if (
            assumption_variance.get("available")
            and assumption_variance.get("status") == "heteroscedastic"
        ):
            assumption_reasons.append(
                f"两臂方差比={_format_finite(assumption_variance.get('variance_ratio'), '.1f')}（F 检验 p={_format_finite(assumption_variance.get('p_value'), '.3f')}）；合并标准差口径的 hedges_g 解读受影响（Welch 检验本身不受影响）"
            )
        assumption_t_p = _finite_float(assumption_entry.get("p_value"))
        assumption_w_p = _finite_float(assumption_entry.get("wilcoxon_p_value"))
        if (
            assumption_t_p is not None
            and assumption_w_p is not None
            and (assumption_t_p <= _SIGNIFICANCE_LEVEL) != (assumption_w_p <= _SIGNIFICANCE_LEVEL)
        ):
            assumption_reasons.append(
                f"配对 t（p={_format_finite(assumption_t_p)}）与 Wilcoxon 符号秩（p={_format_finite(assumption_w_p)}）在 0.05 水平上结论不一致；请检查逐种子差值（paired_differences）是否有单点驱动"
            )
        if assumption_reasons:
            assumption_label = (
                f"{assumption_entry.get('baseline')}→{assumption_entry.get('variant')}"
                if assumption_entry.get("baseline") is not None
                else str(
                    assumption_entry.get("effect_name")
                    or assumption_entry.get("cells")
                    or assumption_entry.get("variant")
                )
            )
            assumption_flagged.append((assumption_label, assumption_reasons))
    if not assumption_flagged:
        print(
            "  OK：无偏斜/重尾/方差悬殊/检验结论冲突的标记（只说明未发现偏离证据，不证明假设成立）"
        )
    else:
        for assumption_label, assumption_reasons in assumption_flagged:
            print(f"  [flag] {assumption_label}: " + "；".join(assumption_reasons))
        print(
            "  注：诊断来自同一批运行，不是独立验证；显著结论应同时对照 [fragility] 与逐种子差值，必要时增加种子或调查异常运行"
        )
    print()
    print(
        "[fragility] 结果脆弱性检查（逐一/成组删除随机种子后重做配对 t 检验；alpha 为家族校正后阈值）"
    )
    fragility_entries = fragility_summary.get("entries", [])
    if not fragility_entries:
        print("  无可用配对结果（旧运行缺少逐种子配对信息，或检验不是配对 t）")
    else:
        counts = fragility_summary.get("verdict_counts", {})
        print(
            "  判定分布: " + ", ".join((f"{key}={value}" for key, value in sorted(counts.items())))
        )
        stable_count = int(counts.get("stable", 0))
        fragile_count = int(counts.get("fragile", 0))
        mixed_count = int(counts.get("direction_mixed", 0))
        not_evaluable_count = int(counts.get("not_evaluable", 0))
        mixed_fragile = fragility_summary.get("direction_mixed_fragile") or []
        print(
            f"  稳健={stable_count}，脆弱={fragile_count}，方向混合={mixed_count}（其中删除少量种子即失去显著性={len(mixed_fragile)}），不可判定={not_evaluable_count}"
        )
        for message in fragility_summary.get("advisories", []):
            print(f"  [warn] {message}")
        # verdict 的 direction_mixed 优先于 fragile：其中删除少量
        # 种子即失去显著性的对比同样是脆弱的，逐条点名，不能让
        # 「方向混合」把脆弱性遮住。
        fragility_flagged = [
            entry
            for entry in fragility_entries
            if (entry.get("verdict") == "fragile" or entry.get("fragile_by_deletion"))
            and entry.get("significant")
        ]
        for entry in fragility_flagged:
            deleted = entry.get("fragility_index")
            deleted_p = entry.get("fragility_index_p_value")
            alpha_value = entry.get("alpha")
            if isinstance(deleted, int) and isinstance(deleted_p, (int, float)):
                detail = f"删除 {deleted} 个种子后 p={_format_finite(deleted_p)}" + (
                    f" > alpha={_format_finite(alpha_value)}"
                    if isinstance(alpha_value, (int, float))
                    else ""
                )
            elif isinstance(deleted, int):
                detail = f"删除 {deleted} 个种子后显著性消失"
            else:
                detail = "删除单个种子后效应方向翻转"
            mixed_note = (
                "差值方向混合且"
                if entry.get("verdict") == "direction_mixed"
                else ""
            )
            print(
                f"""  [fragile] {entry["baseline"]}→{entry["variant"]}: {mixed_note}{detail}；符号方向 正/负={entry.get("n_positive")}/{entry.get("n_negative")}，不能作为稳健结论"""
            )
        print(
            "  注：fragility 是描述性敏感性分析，不替代显著性检验；但「显著」若依赖少数种子，应增加独立种子或调查异常运行后再下结论"
        )
    print()
    print(
        "[attrition-bounds] 缺失/失败运行下的部分识别界（假设缺失结果落在两臂已观测结果的联合范围内；不是置信区间）"
    )
    attrition_entries = attrition_summary.get("entries", [])
    if not attrition_entries:
        print("  无可用条目（确定性基线或没有任何已观测结果，无法计算缺失敏感性界）")
    else:
        counts = attrition_summary.get("verdict_counts", {})
        print(
            "  判定分布: " + ", ".join((f"{key}={value}" for key, value in sorted(counts.items())))
        )
        with_missing = attrition_summary.get("with_missing", [])
        not_robust = attrition_summary.get("not_robust", [])
        print(f"  有缺测/失败={len(with_missing)}，界跨零或无界={len(not_robust)}")
        for entry in not_robust:
            missing = entry.get("missing_runs")
            attempted = entry.get("attempted_runs")
            low = _finite_float(entry.get("effect_min"))
            high = _finite_float(entry.get("effect_max"))
            bounds_text = (
                f"[{low:.4g}, {high:.4g}]" if low is not None and high is not None else "无有限界"
            )
            print(
                f"""  [warn] {entry["baseline"]}→{entry["variant"]}: 缺失 {missing}/{attempted}，{bounds_text}；完整案例的显著结论可能由「哪些运行留下了」驱动"""
            )
        if not not_robust and with_missing:
            print(
                "  有缺测/失败运行的对比在观测支持范围内仍保持效应方向；这以缺失结果不超出观测范围为前提，不能替代补齐运行"
            )
        for message in attrition_summary.get("advisories", []):
            if not not_robust:
                print(f"  [note] {message}")
        print(
            "  注：这是有界结果假设下的部分识别，不替代显著性检验；缺失值可能超出观测范围时真实界为无穷宽，不能把「界内同向」写成「缺失无偏」"
        )
    if family_overlap.get("has_overlap"):
        print()
        print(
            "[family-overlap] 单因子对比与基线直接对比包含同一对比（按无序 cells 对检测）：同一假设若在两个家族里分别做 Holm 校正，会低估多重比较负担并产生互相矛盾的显著性判定"
        )
        for overlap_entry in family_overlap.get("overlaps") or []:
            overlap_cells = " ↔ ".join(
                str(cell) for cell in (overlap_entry.get("cells") or [])
            )
            overlap_families = ", ".join(
                str(name) for name in (overlap_entry.get("families") or [])
            )
            print(
                f"  [warn] 重复实验单元对: {overlap_cells}（同时出现在家族: {overlap_families}）"
            )
        skipped_count = family_overlap.get("n_duplicate_contrasts_skipped") or 0
        if family_overlap.get("reconciled"):
            effective_size = family_overlap.get("union_eligible_family_size")
            if not isinstance(effective_size, int):
                effective_size = family_overlap.get("union_family_size")
            print(
                f"  已用并集家族 m={effective_size} 统一重算：{skipped_count} 个基线直接对比与单因子对比重复，复用单因子家族的 Holm/BH、TOST 等价性与功效口径（参考对比标记 family_overlap_shared=True），不再按更小的基线家族单独校正"
            )
        else:
            print(
                "  [warn] 检测到重叠但未能统一重算：请核对两个家族的显著性口径，必要时把重复对比并入一个家族"
            )
    if baseline_mode:
        print(f"  指定基线 mode={baseline_mode} 的直接对比:")
        if not reference:
            print(f"    未找到 mode={baseline_mode} 的运行")
        for contrast in reference:
            if contrast.get("confounded"):
                print(
                    f"""    [confounded] {contrast["baseline"]} vs {contrast["variant"]}: 同时改变了 """
                    + ", ".join(contrast["differing_factors"])
                    + "，结论无法归因"
                )
                continue
            print("    " + _contrast_display(contrast, metric))
            window_line = _format_window_paired(contrast)
            if window_line:
                print("    " + window_line.strip())
        # 缺测提示与单因子对比同一口径：基线直接对比（第二行缩进）。
        # compare_cells_to_baseline 现在也写 n_missing_* /
        # differential_missingness，此前只有单因子对比会提示
        # 「完整案例分析建立在不同运行子集上」。
        reference_missingness = [
            contrast for contrast in reference if contrast.get("differential_missingness")
        ]
        if reference_missingness:
            print(
                "    [warn] 基线直接对比两臂缺少该指标的运行数不同（完整案例分析建立在不同运行子集上，结论可能来自缺测而非方法差异；请核对被排除运行的原因）: "
                + "; ".join(
                    (
                        f"""{contrast["baseline"]}→{contrast["variant"]}（缺 {contrast.get("n_missing_baseline", 0)} vs {contrast.get("n_missing_variant", 0)}，有效 {contrast.get("n_baseline", 0)} vs {contrast.get("n_variant", 0)}）"""
                        for contrast in reference_missingness
                    )
                )
            )
    print(
        f"  注：同一检验家族内已做多重比较校正——显著性判定以 Holm-Bonferroni（FWER）校正后为准，BH（FDR）校正值与 95% 置信区间写在对比报告里；结论以预设的关键对比为准，且种子数应 ≥{_RECOMMENDED_SEEDS}"
    )
    # 等价性/功效条目同样只列去重后的对比：同一假设在单因子与基线
    # 家族重复出现时，报告只保留一次（保留单因子家族的 family 标签）。
    equivalence_family_by_id = {id(contrast): "single_factor" for contrast in contrasts}
    for contrast in reference:
        equivalence_family_by_id.setdefault(id(contrast), "baseline")
    equivalence_entries = []
    for contrast in unique_contrasts:
        if contrast.get("confounded"):
            continue
        if contrast.get("test") not in ("paired_t", "welch_t"):
            continue
        equivalence_entries.append(
            {
                "family": equivalence_family_by_id.get(id(contrast), "single_factor"),
                "baseline": contrast.get("baseline"),
                "variant": contrast.get("variant"),
                "delta": contrast.get("delta"),
                "significant": bool(contrast.get("significant")),
                "mde_80": contrast.get("mde_80"),
                "mde_80_relative": contrast.get("mde_80_relative"),
                "power_at_effect": contrast.get("power_at_effect"),
                "seeds_to_detect": contrast.get("seeds_to_detect"),
                "n_pairs": contrast.get("n_pairs"),
                # T4-F6：Welch 对比没有配对（n_pairs=0），展示「当前种子数」
                # 还需要每臂独立种子数；此前投影只带 n_pairs，
                # _current_seed_count 对 Welch 恒返回 None，[inconclusive] 行
                # 会漏掉可执行的「当前 N 个种子」信息。
                "n_baseline": contrast.get("n_baseline"),
                "n_variant": contrast.get("n_variant"),
                "test": contrast.get("test"),
                "equivalence_margin_abs": contrast.get("equivalence_margin_abs"),
                "tost_p_value": contrast.get("tost_p_value"),
                "tost_p_value_holm": contrast.get("tost_p_value_holm"),
                "equivalent_raw": contrast.get("equivalent_raw"),
                "equivalent": contrast.get("equivalent"),
                "equivalence_margin_needed": contrast.get("equivalence_margin_needed"),
                "equivalence_margin_needed_relative": contrast.get(
                    "equivalence_margin_needed_relative"
                ),
                "equivalence_blocker": contrast.get("equivalence_blocker"),
                "equivalence_seeds_to_achieve": contrast.get("equivalence_seeds_to_achieve"),
            }
        )
    print()
    if equivalence_margin is None:
        print(
            "[equivalence] 未设定等价界（equivalence_margin=None）：只报告显著性；不显著 ≠ 等价，不能据此主张无差异"
        )
    else:
        print(
            f"""[equivalence] 等价性与统计功效（等价界 = 基线均值的 ±{_format_finite(equivalence_margin, ".1f", 100.0)}%；不显著 ≠ 等价）"""
        )
        margin_status = margin_preregistration.get("status")
        if margin_status == "consistent" and margin_preregistration.get("ok") is True:
            print("  等价界预注册: OK（当前界与训练前写入 hypothesis_preregistration 的取值一致）")
        else:
            for advisory in margin_preregistration.get("advisories", []):
                print("  [equivalence-preregistration] [warn] " + str(advisory))
        if not equivalence_entries:
            print(f"  无可用检验（至少需要两个实验单元且每侧 ≥{_MIN_SEEDS_FOR_STATS} 个种子）")
        else:
            equivalent_entries = [entry for entry in equivalence_entries if entry["equivalent"]]
            inconclusive_entries = [
                entry
                for entry in equivalence_entries
                if not entry["significant"] and (not entry["equivalent"])
            ]
            for entry in equivalent_entries:
                holm = entry.get("tost_p_value_holm")
                holm_text = (
                    f"""Holm p={_format_finite(holm, ".3f")}"""
                    if isinstance(holm, (int, float))
                    else "p=NA"
                )
                margin_abs = entry.get("equivalence_margin_abs")
                margin_text = (
                    f"（等价界 ±{_format_finite(margin_abs)}）"
                    if isinstance(margin_abs, (int, float))
                    else ""
                )
                significant_note = (
                    "；差异统计显著但落在等价界内（统计显著 ≠ 实际重要）"
                    if entry["significant"]
                    else ""
                )
                delta = entry.get("delta")
                delta_text = (
                    f"""Δ={_format_finite(delta, "+.4f")}"""
                    if isinstance(delta, (int, float))
                    else "Δ=NA"
                )
                print(
                    f"""  [equivalent] {entry["baseline"]}→{entry["variant"]}  {delta_text}  TOST {holm_text}{margin_text}：支持无实质差异{significant_note}"""
                )
            for entry in inconclusive_entries:
                mde = entry.get("mde_80")
                mde_text = (
                    f"80% 功效 MDE={_format_finite(mde)}"
                    if isinstance(mde, (int, float))
                    else "MDE=NA"
                )
                mde_relative = entry.get("mde_80_relative")
                if isinstance(mde_relative, (int, float)):
                    mde_text += f"""（相对 {_format_finite(mde_relative, ".2f", 100.0)}%）"""
                seeds_needed = entry.get("seeds_to_detect")
                seeds_text = ""
                current_seeds = _current_seed_count(entry)
                if isinstance(seeds_needed, int) and current_seeds is not None:
                    seeds_text = f"；检出该效应约需 {seeds_needed} 个种子（当前 {_format_seed_count(current_seeds)} 个）"
                blocker = entry.get("equivalence_blocker")
                if blocker == "effect_exceeds_margin":
                    needed_text = (
                        "（点估计本身已超出等价界：这不是种子不够，增加种子只会让「不等价」更确定）"
                    )
                elif blocker == "insufficient_precision":
                    needed_text = f"""（点估计在界内但噪声半宽越界：把界至少放宽到 ±{_format_finite(entry.get("equivalence_margin_needed"))} 才可能主张等价"""
                    seeds_to_achieve = entry.get("equivalence_seeds_to_achieve")
                    if isinstance(seeds_to_achieve, int):
                        needed_text += f"，或在当前种子波动下约需 {seeds_to_achieve} 个种子"
                    needed_text += "）"
                else:
                    needed_text = ""
                delta = entry.get("delta")
                delta_text = (
                    f"""Δ={_format_finite(delta, "+.4f")}"""
                    if isinstance(delta, (int, float))
                    else "Δ=NA"
                )
                print(
                    f"""  [inconclusive] {entry["baseline"]}→{entry["variant"]}  {delta_text}  {mde_text}{seeds_text}{needed_text}：不显著也说明不了等价"""
                )
            precision_limited = [
                entry
                for entry in equivalence_entries
                if entry.get("equivalence_blocker") == "insufficient_precision"
                and (not entry.get("equivalent"))
            ]
            if precision_limited:
                print(
                    "  [warn] 以下对比的等价判定卡在精度而不是效应：点估计落在等价界内，但种子噪声把置信区间推出了界外——TOST 未通过不能读成「两者不同」，应增加种子（而不是放宽等价界）: "
                    + "; ".join(
                        (
                            f"""{entry["baseline"]}→{entry["variant"]}"""
                            + (
                                f"""（约需 {entry["equivalence_seeds_to_achieve"]} 个种子）"""
                                if isinstance(entry.get("equivalence_seeds_to_achieve"), int)
                                else ""
                            )
                            for entry in precision_limited
                        )
                    )
                )
            if not equivalent_entries and (not inconclusive_entries):
                print("  所有对比均显著：本家族没有需要等价性解读的对比")
            print(
                "  注：等价界必须事先声明（--equivalence-margin）；看到数据后再放宽等价界可以「制造」等价结论"
            )
    print()
    print(
        "[baseline-preregistration] 对照基线预注册核对（--hypothesis-baseline；事后更换对照基线属于 baseline shopping）"
    )
    if not baseline_preregistration.get("declared_modes"):
        print(
            "  [note] 没有任何运行预注册对照基线（--hypothesis-baseline）：无法排除事后挑选更弱的臂作为基线，建议训练前声明"
        )
    else:
        print(
            "  预注册对照基线: "
            + ", ".join((str(mode) for mode in baseline_preregistration["declared_modes"]))
        )
        if baseline_preregistration.get("ok") is True:
            print(
                f"""  OK：分析使用的对照基线 {baseline_preregistration.get("baseline_mode")} 与训练前预注册一致"""
            )
    for message in baseline_preregistration.get("advisories", []):
        level = "warn" if baseline_preregistration.get("ok") is False else "note"
        print(f"  [{level}] {message}")
    print()
    print("[baseline] 基线合理性检查（复杂模型必须战胜精心调优过的基线；战胜稻草人说明不了问题）")
    if adequacy["baseline_mode"] is None:
        for message in adequacy["advisories"]:
            print(f"  [note] {message}")
    else:
        baseline_mean = adequacy.get("baseline_mean")
        print(
            f"""  基线 mode={adequacy["baseline_mode"]}（{adequacy["n_baseline_runs"]} 个运行）"""
            + (
                f"，{metric} 均值 {_format_finite(baseline_mean)}"
                if baseline_mean is not None
                else ""
            )
        )
        if adequacy["ok"] is True:
            print(
                "  OK：基线在主指标上强于无上下文 unigram 参考（核对依据：各运行 config.json 的 reference_baselines）"
            )
        if adequacy.get("baseline_mode") == "ngram":
            # 统计基线的「已充分调参」只对 (order, alpha) 实际选优
            # 所用的指标成立：调参口径与当前判定指标不一致时，
            # 无条件 OK 会把一个未在当前口径上调强的简单基线
            # 说成已调好。可用基线行为空/缺指标时 adequacy 提前
            # 返回（tuned 不是 True），结论由下面的 [straw-man] 给出。
            ngram_mismatches = adequacy.get("ngram_tuning_metric_mismatch") or []
            if ngram_mismatches:
                print(
                    f"  [warn] 统计基线在 val 上做过 阶数 × 平滑系数 网格调优，"
                    f"但 (order, alpha) 不是在当前对比指标 {metric} 上选出的"
                    f"（{len(ngram_mismatches)} 个运行的调参口径与当前指标不一致）"
                    "：不能证明基线在当前指标上被调强；"
                    f"请用 --ngram-tuning-metric {metric} --statistical-baseline 重跑，"
                    "或改用与调参口径一致的对比指标"
                )
            elif adequacy.get("tuned") is True:
                print("  OK：统计基线在 val 上做过 阶数 × 平滑系数 网格调优（简单基线已充分调参）")
        elif adequacy.get("tuned") and (not adequacy.get("tuning_metric_mismatch")):
            tuned_runs = adequacy.get("tuned_runs") or []
            details = "; ".join(
                (
                    f"""{item["run"]}（调参口径={item.get("tuning_metric")}, winner lr={item.get("winner_lr")}）"""
                    for item in tuned_runs
                )
            )
            print(
                "  OK：基线记录了调参来源（--baseline-tuning-from）"
                + (f": {details}" if details else "")
            )
        elif adequacy.get("tuned"):
            print(
                "  [warn] 基线记录了调参来源，但调参口径与当前对比指标不一致：不能证明基线在当前指标上被调强；请在该指标上重新调参，或改用与调参口径一致的对比指标"
            )
        elif adequacy["baseline_mode"] is not None:
            print(
                "  [untuned] 基线没有调参来源记录，也没有强于调优好的 n-gram：没调过参的弱基线只能证明复杂模型比稻草人强，先用 --suite-baseline-tuning 把基线调强"
            )
        for message in adequacy["straw_man"]:
            print(f"  [straw-man] {message}")
        mismatch_messages = set(adequacy.get("tuning_metric_mismatch") or [])
        for message in adequacy["advisories"]:
            if message in mismatch_messages:
                continue
            print(f"  [note] {message}")
        parity = adequacy.get("tuning_parity") or {}
        parity_mismatches = parity.get("challengers_without_tuning_parity") or []
        if parity.get("baseline_winner_lrs"):
            print(
                "  [tuning-parity] 基线调参 winner lr="
                + ", ".join((_format_finite(lr, "g") for lr in parity["baseline_winner_lrs"]))
                + f"""；复用同一 lr 的挑战臂 {len(parity.get("challengers_using_baseline_lr") or [])} 个，有独立调参来源的挑战臂 {len(parity.get("challengers_with_own_tuning") or [])} 个"""
            )
        if parity_mismatches:
            print(
                "  [tuning-parity] [warn] 以下挑战臂的学习率与调参基线不一致且没有独立调参来源：调参不对称，落败不能排除调参不足、胜出是保守下界"
            )
            for item in parity_mismatches:
                print(
                    f"""    {item["run"]}（{item["mode"]}, lr={_format_finite(item.get("lr"), "g")} vs 基线 winner lr={_format_finite(item.get("baseline_tuned_lr"), "g")}）"""
                )
    print()
    print(
        "[tuning-seeds] 调参种子与最终评估种子独立性核对（同一批种子既选 winner 又评估会把 winner's curse 带进对比）"
    )
    if tuning_seed_overlap["ok"] is True:
        print("  OK：所有带调参来源的运行，其调参种子与最终评估种子均不相交")
    elif tuning_seed_overlap["n_runs_with_tuning"] == 0:
        print("  [note] 没有可核对的调参种子记录（无调参来源）：无法排除种子复用")
    else:
        for message in tuning_seed_overlap["advisories"]:
            print(f"  [warn] {message}")
    expected_cells = coverage.get("expected_cells") or []
    shape_text = f"{len(expected_cells) // 2}×2" if expected_cells else "延迟合并 × 均衡损失"
    print()
    print(f"""[ablation] 消融覆盖检查（{shape_text}：{coverage["legend"]}）""")
    if coverage.get("partial"):
        print(
            "  [partial] 本轮是显式允许的部分消融：未覆盖项目方案 "
            + ", ".join(coverage.get("undeclared_project_modes", []))
            + "，结论不能支撑全部创新点各自有用"
        )
    if coverage["missing_cells"]:
        for message in coverage["missing_cells"]:
            print(f"  [missing] {message}")
    if coverage["present_cells"]:
        present = ", ".join(
            (f"""{cell["cell"]}(n={cell["n_runs"]})""" for cell in coverage["present_cells"])
        )
        print(f"  已覆盖组合: {present}")
    for message in coverage.get("structural_confounds", []):
        print(f"  [confounded] {message}")
    for entry in coverage.get("numerical_attrition", []):
        if int(entry.get("failed_runs", 0) or 0) <= 0:
            continue
        print(
            f"""  [attrition] {entry["cell"]}：失败 {entry["failed_runs"]}/{entry["attempted_runs"]}（可用 {entry["usable_runs"]}）"""
            + (
                "，失败运行: " + ", ".join(entry.get("failed_run_names") or [])
                if entry.get("failed_run_names")
                else ""
            )
        )
    for confound in coverage.get("attrition_confounds", []):
        print(
            "  [confounded] 数值失败/脱落不平衡: "
            + str(confound.get("details"))
            + "；幸存运行的均值不能归因到组件"
        )
    for entry in coverage.get("seed_alignment", []):
        seeds_text = ", ".join((str(seed) for seed in entry["common_seeds"]))
        if entry["aligned"]:
            print(
                f"""  种子对齐: {entry["delayed_mode"]} 的 2×2 各格共享 {entry["n_common_seeds"]} 个种子"""
                + (f"（{seeds_text}）" if seeds_text else "")
            )
        else:
            print(
                f"""  [warn] 种子未对齐: {entry["delayed_mode"]} 的 2×2 各格种子集合不同，仅在 {entry["n_common_seeds"]} 个共同种子上可配对"""
            )
    global_alignment = coverage.get("global_seed_alignment")
    if isinstance(global_alignment, dict) and global_alignment.get("applicable"):
        seeds_text = ", ".join((str(seed) for seed in global_alignment.get("common_seeds", [])))
        if global_alignment.get("aligned"):
            print(
                f"""  全因子种子对齐: 所有消融格共享 {global_alignment.get("n_common_seeds", 0)} 个种子"""
                + (f"（{seeds_text}）" if seeds_text else "")
            )
        elif global_alignment.get("all_expected_present"):
            print(
                f"""  [warn] 全因子种子未对齐: 各格种子集合不同，共同种子只有 {global_alignment.get("n_common_seeds", 0)} 个；不同方案可能在不同种子子集上比较，不能拼成「各创新点各自有用」"""
            )
    for entry in coverage.get("compute_parity", []):
        if entry["matched"]:
            continue
        if metric == _COMPUTE_MATCHED_METRIC and entry.get("field") == "flops_per_forward":
            # 当前就是等训练计算量指标：未匹配的 FLOPs 倍率已被
            # 该口径对齐（与 [ablation-verdict] 的阻塞判定同一
            # 口径，见 ablation_component_verdicts），只提示、不再
            # 要求「用 val_loss_at_matched_flops 复核」。缺 FLOPs
            # 记录时按 n_params 回退的条目属于容量对齐，仍然阻塞。
            print(
                f"""  [note] 计算量不匹配（已由等计算量指标对齐）: {entry["delayed_mode"]} 的 {entry["field"]} 是 local_base 的 {_format_finite(entry.get("ratio"), ".2f")} 倍；当前指标在共同计算量处取值，不构成阻塞"""
            )
            continue
        print(
            f"""  [confounded] 计算量不匹配: {entry["delayed_mode"]} 的 {entry["field"]} 是 local_base 的 {_format_finite(entry.get("ratio"), ".2f")} 倍，该方案的主效应混入计算量；请用 --compare-metric val_loss_at_matched_flops 在等训练计算量点复核"""
        )
    for entry in coverage.get("capacity_parity", []):
        if entry["matched"]:
            continue
        print(
            f"""  [confounded] 参数量不匹配: {entry["delayed_mode"]} 的 n_params 是 local_base 的 {_format_finite(entry.get("ratio"), ".2f")} 倍，即使 FLOPs 对齐，多出的容量也可能带来收益，主效应不能归因到延迟合并"""
        )
    if coverage["low_replicate_cells"]:
        for message in coverage["low_replicate_cells"]:
            print(f"  [warn] {message}")
    for advisory in coverage["advisories"]:
        print(f"  [note] {advisory}")
    print()
    print("[randomness] 同种子随机性核对（初始化指纹 / 首批训练数据指纹）")
    if randomness["groups_checked"] == 0:
        print("  [note] 没有同种子的非确定性运行可核对（至少需要同一 seed 的 2 次运行）")
    elif randomness["confounds"]:
        for confound in randomness["confounds"]:
            if confound["type"] == "training_batch":
                detail = "首批训练数据顺序不同"
            elif confound["type"] == "initialization_scheme":
                detail = "初始化方案不同"
            else:
                detail = str(confound.get("label")) + "初始化不同"
            values = ", ".join(
                (
                    f"{run}={_format_factor_value(value)}"
                    for run, value in confound["values"].items()
                )
            )
            print(
                f"""  [confounded] 种子 {confound["seed"]}：{detail}（{", ".join(confound["modes"])}）"""
            )
            print(f"    指纹: {values[:240]}")
        print("  同种子配对假设不成立：以上差异不是声明因子的效应，相关主效应/交互不能归因")
    else:
        print(f"""  OK：{randomness["groups_checked"]} 个种子分组的初始化与首批训练数据指纹一致""")
    for message in randomness["unverified"]:
        print(f"  [warn] {message}：无法确认同种子随机性对齐")
    full_factorial = (
        "mode" in factors
        and "balance_coef" in factors
        and bool(expected_cells)
        and (not coverage.get("partial"))
        and (len(coverage["present_cells"]) == len(expected_cells))
    )
    parity_entries = coverage.get("compute_parity", [])
    compute_parity_checked = bool(parity_entries)
    compute_parity_ok = compute_parity_checked and all(
        (entry.get("matched") for entry in parity_entries)
    )
    width_parity_ok = not coverage.get("width_confounds")
    capacity_entries = coverage.get("capacity_parity") or []
    capacity_parity_ok = all((entry.get("matched") for entry in capacity_entries))
    capacity_parity_checked = bool(capacity_entries)
    compute_aligned = metric == _COMPUTE_MATCHED_METRIC or (
        compute_parity_ok
        and width_parity_ok
        and (capacity_parity_ok or not capacity_parity_checked)
    )
    global_alignment_info = coverage.get("global_seed_alignment")
    global_seed_ok = bool(
        isinstance(global_alignment_info, dict)
        and global_alignment_info.get("applicable")
        and global_alignment_info.get("aligned")
    )
    if (
        full_factorial
        and (not coverage["missing_cells"])
        and (not coverage["low_replicate_cells"])
        and (not coverage.get("structural_confounds"))
        and (not randomness["confounds"])
        and global_seed_ok
        and compute_aligned
    ):
        aligned_text = (
            "当前指标已按共同训练计算量对齐" if metric == _COMPUTE_MATCHED_METRIC else "计算量对齐"
        )
        print(f"  OK：{len(expected_cells) // 2}×2 全因子组合齐全、种子数达标且{aligned_text}")
    elif full_factorial and (not global_seed_ok):
        print(
            f"  [warn] {len(expected_cells) // 2}×2 组合齐全，但全因子各格的随机种子集合不一致：不同方案的组件效应可能来自不同的种子子集，不能拼成「各创新点各自有用」"
        )
    elif full_factorial and randomness["confounds"]:
        print(
            f"  [warn] {len(expected_cells) // 2}×2 组合齐全，但同种子初始化/训练数据指纹不一致：主效应不能按同种子配对归因"
        )
    elif (
        full_factorial
        and (not coverage["missing_cells"])
        and (not coverage["low_replicate_cells"])
        and (not coverage.get("structural_confounds"))
        and (not compute_aligned)
        and (compute_parity_checked or not width_parity_ok)
    ):
        print(
            f"  [warn] {len(expected_cells) // 2}×2 组合齐全且种子数达标，但计算量/专家宽度不匹配：主效应须在等训练计算量指标上复核后才能归因"
        )
    elif (
        full_factorial
        and (not coverage["missing_cells"])
        and (not coverage["low_replicate_cells"])
        and (not coverage.get("structural_confounds"))
        and (metric != _COMPUTE_MATCHED_METRIC)
        and (not compute_parity_checked)
    ):
        print(
            f"  [note] {len(expected_cells) // 2}×2 组合齐全且种子数达标；但所有运行都缺 FLOPs/参数量记录，计算量对齐无法核对，主效应须以等训练计算量指标复核后才能归因"
        )
    print()
    print("[balance-scale] 均衡损失强度核对（balance_coef × 平均路由宽度）")
    if not balance_scale["profiles"]:
        print("  无可用运行（缺 mode/k1/k2/top_k/balance_coef 记录）")
    elif not balance_scale.get("compared"):
        if len(balance_scale["profiles"]) < 2:
            print("  [note] 可比较的运行不足 2 个，无法核对均衡强度")
        else:
            print(
                "  [note] 施加均衡压力（balance_coef>0）的有效臂不足 2 个（coef=0 对照臂不计入），无法核对均衡强度"
            )
    elif balance_scale["confounded"]:
        for advisory in balance_scale["advisories"]:
            print(f"  [warn] {advisory}")
    elif balance_scale["width_varied"]:
        print("  OK：路由宽度不同，但 balance_coef 已按宽度折算，均衡强度一致")
    elif balance_scale["strength_varied"]:
        print("  OK：路由宽度一致；balance_coef 差异是显式实验因子，不构成宽度混杂")
    else:
        print("  OK：各运行的有效路由宽度与均衡强度一致")


def _PA_part_002():
    global \
        _bad_value, \
        _curve_value, \
        _delta_text, \
        advisory, \
        aggregate, \
        bad_case_comparison, \
        bad_header, \
        bad_run_width, \
        bayesian_entries, \
        bayesian_summary, \
        blocker, \
        category_names, \
        component, \
        cost_efficiency_entries, \
        curve_diagnostics, \
        curve_header, \
        curve_run_width, \
        design, \
        divergent_entries, \
        effect, \
        entry, \
        extrapolation_report, \
        flag, \
        hierarchy_report, \
        item, \
        mechanism, \
        meta_analysis, \
        metric_multiplicity, \
        min_runs, \
        pareto_report, \
        p_text, \
        p_value, \
        pairs_text, \
        payloads, \
        persistent, \
        ranges, \
        reason, \
        result_extensions, \
        rho, \
        rho_text, \
        routing_fdr_report, \
        routing_intervention_comparison, \
        shares, \
        short_names, \
        verdict_entries, \
        warning
    # 家族重叠/去重状态由 _PA_part_000 计算并写入模块级容器。
    _overlap_state = _PA_FAMILY_OVERLAP_STATE
    family_overlap = _overlap_state.get("family_overlap") or {}
    unique_contrasts = _overlap_state.get("unique_contrasts") or []
    duplicate_pairs = _overlap_state.get("duplicate_pairs") or []
    reference_for_extensions = _overlap_state.get("reference_for_extensions") or []
    if factorial["designs"] or factorial["incomplete_designs"]:
        print()
        print("[factorial] 全因子效应（按共同种子配对；主效应/交互同属一个检验家族，做 Holm 校正）")
        for design in factorial["designs"]:
            print(
                "  设计: "
                + f"""{design["delayed_mode"]} vs local_base"""
                + (
                    "（"
                    + ", ".join(
                        (
                            f"{key}={_format_factor_value(value)}"
                            for key, value in design["context"].items()
                        )
                    )
                    + "）"
                    if design["context"]
                    else ""
                )
            )
        for design in factorial["incomplete_designs"]:
            print(
                "  [missing] "
                + f"""{design["delayed_mode"]} vs local_base"""
                + " 缺格: "
                + ", ".join(design["missing_cells"])
            )
        for effect in factorial["effects"]:
            print(_format_factorial_effect(effect))
        for advisory in factorial["advisories"]:
            print(f"  [warn] {advisory}")
        print(
            "  注：交互显著只说明一个因子的效应随另一个因子变化，不能单独解释为有益或有害；主效应结论以 Holm 校正后为准"
        )
        if any((effect.get("tost_p_value_holm") is not None for effect in factorial["effects"])):
            print(
                "  等价性：TOST p 值同族做 Holm/BH 校正；只有校正后仍 <= alpha 才可主张「无实质差异」，「不显著」本身不构成等价证据"
            )
    if common_step_sensitivity["applicable"]:
        print()
        print(
            f"""[factorial common-step] 在 {common_step_sensitivity["common_step_metric"]} 上复核选型偏差（无 checkpoint 选择的即时口径）"""
        )
        if common_step_sensitivity["effects"]:

            def _delta_text(value: object) -> str:
                if value is None:
                    return "-"
                return _format_finite(value, "+.4f")

            for item in common_step_sensitivity["effects"]:
                flag = ""
                if item["support_flip"]:
                    flag = " [FLIP]"
                elif item["sign_flip"]:
                    flag = " [SIGN-FLIP]"
                elif item["claim_flip"]:
                    flag = " [claim-changed]"
                print(
                    f"""  {item.get("delayed_mode")}/{item.get("effect_name")}: final={item["primary_claim"]} (Δ={_delta_text(item.get("primary_mean_effect"))}), common-step={item["common_step_claim"]} (Δ={_delta_text(item.get("common_step_mean_effect"))})"""
                    + flag
                )
        else:
            print("  无共同步数效应可比较")
        if common_step_sensitivity["support_flips"]:
            print("  [warn] " + str(common_step_sensitivity["advisory"]))
        else:
            print("  " + str(common_step_sensitivity["advisory"]))
    if mechanism.get("applicable"):
        print()
        print(
            "[mechanism] 单因素机制对照（延迟合并的归因必须由只改合并时机/位置的单因素对比支撑；2×2 主效应是多因素对比，不能单独支撑机制归因）"
        )
        for mode in sorted((mechanism.get("schemes") or {}).keys()):
            entry = (mechanism.get("schemes") or {}).get(mode) or {}
            status = str(entry.get("status"))
            control = str(entry.get("control_mode"))
            print(f"""  [{status}] {mode} 的机制对照: {control}""")
            check = entry.get("single_factor_check") or {}
            if check.get("performed"):
                print(
                    f"""    单因素核对：逐项一致 {len(check.get("checked_keys") or [])} 项、未记录 {len(check.get("unchecked_keys") or [])} 项、差异 {len(check.get("differences") or [])} 项、无法核对 {len(check.get("unverifiable") or [])} 项"""
                )
            for pair in entry.get("confounded_pairs") or []:
                print(
                    f"""    [confounded] {pair.get("delayed_cell")} vs {pair.get("control_cell")}：{pair.get("note") or pair.get("reason")}"""
                )
            for pair in entry.get("unverifiable_pairs") or []:
                print(
                    f"""    [unverifiable] {pair.get("delayed_cell")} vs {pair.get("control_cell")}：{pair.get("note") or pair.get("reason")}"""
                )
            for contrast in entry.get("contrasts") or []:
                if contrast.get("confounded"):
                    print(
                        f"""    [confounded] {contrast.get("baseline")} vs {contrast.get("variant")}：同时改变了其它因子，不是单因素证据"""
                    )
                    continue
                delta_text = _format_finite(contrast.get("delta_delayed_minus_control"), "+.4f")
                p_text = _format_finite(contrast.get("p_value_holm"), ".3g")
                direction = (
                    "改善"
                    if contrast.get("delayed_better")
                    else ("变差" if contrast.get("delayed_better") is False else "方向不明")
                )
                print(
                    f"""    {contrast.get("baseline")} vs {contrast.get("variant")}：Δ(延迟合并-对照)={delta_text}，Holm p={p_text}，{direction}，n={contrast.get("n_pairs")}"""
                )
            counts = (entry.get("evidence") or {}).get("counts") or {}
            if counts:
                print(
                    f"""    档位一致性：可检验 {counts.get("n_testable")} 档（支持 {counts.get("n_supports")}、变差 {counts.get("n_harms")}、等价 {counts.get("n_equivalent")}、不显著 {counts.get("n_null")}）、种子不足 {counts.get("n_insufficient_seeds")} 档；supported 要求所有可检验档位都支持"""
                )
            mechanism_factorial = entry.get("factorial") or {}
            for design in mechanism_factorial.get("designs") or []:
                design_report = design.get("report") or {}
                context = design.get("context") or {}
                context_text = "、".join(f"{key}={value}" for key, value in dict(context).items())
                header = f"    机制因子效应（M/C × 均衡档）" + (
                    f"［{context_text}］" if context_text else ""
                )
                print(header)
                for effect in design_report.get("effects") or []:
                    effect_delta = _format_finite(effect.get("mean_effect"), "+.4f")
                    effect_p = _format_finite(effect.get("p_value_holm"), ".3g")
                    print(
                        f"""      {effect.get("description")}：Δ={effect_delta}，Holm p={effect_p}，方向={effect.get("direction")}，n={effect.get("n_pairs")}，claim={effect.get("claim")}"""
                    )
            reason = str(entry.get("reason") or "")
            if reason:
                print(f"    {reason}")
        for advisory in mechanism.get("advisories", []):
            print(f"  [warn] {advisory}")
    if component_verdicts["applicable"]:
        print()
        print(
            "[ablation-verdict] 组件级联合判定（每个创新点必须有独立支持证据，不能把部分显著拼成「各自有用」）"
        )
        for component in component_verdicts["components"]:
            print(
                f"""  [{component["status"]}] {component["label"]}"""
                + "："
                + "；".join((str(reason) for reason in component["reasons"] if reason))
            )
        if component_verdicts["all_components_supported"]:
            print("  OK：全部组件均获得无混杂的支持证据")
        else:
            print("  [not-supported] " + str(component_verdicts["advisory"]))
        for blocker in component_verdicts["blockers"]:
            print(f"  [blocked] {blocker}")
    if factorial_compute_matched is not None:
        print()
        print(
            f"[factorial compute-matched] 在 {_COMPUTE_MATCHED_METRIC} 上重估全因子效应（已对齐共同训练计算量；单独成族，不替代完整训练曲线的排序）"
        )
        if factorial_compute_matched["effects"]:
            for effect in factorial_compute_matched["effects"]:
                print(_format_factorial_effect(effect))
        else:
            print("  无可用效应（等计算量指标缺少数值或共同种子）")
        for advisory in factorial_compute_matched["advisories"]:
            print(f"  [warn] {advisory}")
    curve_diagnostics = curve_diagnostics_report(rows)
    if curve_diagnostics["runs"]:
        print()
        print(
            "[curve] 跨运行训练曲线诊断（读取各运行 metrics.jsonl 的 curve_analysis；不是最终单点）"
        )
        curve_run_width = max(
            20, max((len(str(entry.get("run"))) for entry in curve_diagnostics["runs"]), default=3)
        )
        curve_header = f"""{"run":<{curve_run_width}} {"status":<14} {"best@":>7} {"regr%":>7} {"gap%":>7} {"recentVal%":>10} {"gradSpike":>9} {"lr/peak":>8}"""
        print(curve_header)
        print("-" * len(curve_header))

        def _curve_value(value, spec=".2f", scale=100.0):
            # 前三列（regr% / gap% / recentVal%）是比例，乘 100 显示为
            # 百分数；gradSpike（近期最大梯度范数 / 之前中位数）与
            # lr/peak（末态学习率 / 峰值）是比值，表头没有 %，必须按
            # 原值显示——此前六列统一乘 100，这两列被放大了 100 倍。
            return _format_finite(value, spec, scale)

        for entry in curve_diagnostics["runs"]:
            print(
                f"""{str(entry["run"]):<{curve_run_width}} {str(entry.get("status"))[:13]:<14} {str(entry.get("best_val_step") or "-"):>7} {_curve_value(entry.get("val_regression_from_best")):>7} {_curve_value(entry.get("generalization_gap_ratio_last")):>7} {_curve_value(entry.get("recent_val_drop")):>10} {_curve_value(entry.get("grad_norm_spike_ratio"), scale=1.0):>9} {_curve_value(entry.get("last_lr_over_peak"), scale=1.0):>8}"""
            )
        if curve_diagnostics["overfitting_runs"]:
            print(
                "  [warn] 以下运行判定为过拟合：最终 val 指标不是其最优泛化点，比较时应同时看 best@/regr%："
                + "; ".join(curve_diagnostics["overfitting_runs"])
            )
        print("  " + str(curve_diagnostics["note"]))
    bad_case_comparison = bad_case_comparison_report(rows)
    if bad_case_comparison["runs"]:
        print()
        print(
            "[bad-case] 跨运行错误模式（val 固定窗口；类别按全部错误 token 加权，不是只看 top-N）"
        )
        category_names = list(_BAD_CASE_CATEGORIES)
        short_names = {
            "ambiguous": "ambig",
            "systematic_confusion": "sysConf",
            "label_noise_suspect": "labelNoise",
            "uncertain": "uncert",
        }
        bad_run_width = max(
            20,
            max((len(str(entry.get("run"))) for entry in bad_case_comparison["runs"]), default=3),
        )
        bad_header = f"""{"run":<{bad_run_width}} {"acc":>7} {"wrong":>8} """ + " ".join(
            (f"{short_names.get(name, name[:9]):>10}" for name in category_names)
        )
        print(bad_header)
        print("-" * len(bad_header))

        def _bad_value(value, spec=".4f"):
            return _format_finite(value, spec)

        for entry in bad_case_comparison["runs"]:
            shares = entry["error_category_shares"]
            print(
                f"""{str(entry["run"]):<{bad_run_width}} {_bad_value(entry.get("token_accuracy")):>7} {str(entry.get("wrong_tokens")):>8} """
                + " ".join((f"{_bad_value(shares.get(name)):>10}" for name in category_names))
            )
        persistent = bad_case_comparison["persistent_confusions"]
        if persistent:
            min_runs = bad_case_comparison["persistent_confusion_min_runs"]
            pairs_text = " ".join(
                (
                    f"'{_render_byte(pair['target'])}'→'{_render_byte(pair['predicted'])}'(runs={pair['runs_present']},topSum={pair['top_count_sum']})"
                    for pair in persistent[:8]
                )
            )
            print(
                f"  [bad-case] 稳定混淆对（至少 {min_runs} 个运行的 top-10 中出现）: {pairs_text}"
            )
        if bad_case_comparison["unstable_categories"]:
            ranges = bad_case_comparison["category_share_ranges"]
            print(
                "  [bad-case] [warn] 错误类别占比跨运行极差 ≥20pp: "
                + ", ".join(
                    (
                        f"""{name}={_format_finite(ranges.get(name, 0.0), ".1f", 100.0)}pp"""
                        for name in bad_case_comparison["unstable_categories"]
                    )
                )
                + "；失败模式可能由种子/运行差异驱动"
            )
        print("  " + str(bad_case_comparison["coverage_note"]))
        print("  " + str(bad_case_comparison["note"]))
    routing_intervention_comparison = routing_intervention_comparison_report(rows)
    print_routing_intervention_comparison(routing_intervention_comparison)
    for aggregate in aggregates:
        payloads = aggregate.pop("window_payloads", None)
        if not payloads:
            continue
        aggregate["eval_window_runs"] = [
            {
                "seed": entry.get("seed"),
                "run": entry.get("run"),
                "n_windows": entry.get("payload", {}).get("n_windows")
                if isinstance(entry.get("payload"), dict)
                else None,
                "split": entry.get("payload", {}).get("split")
                if isinstance(entry.get("payload"), dict)
                else None,
            }
            for entry in payloads
            if isinstance(entry, dict)
        ]
    print()
    print("[order] 执行顺序/时间漂移诊断")
    if not order_audit.get("available"):
        print("  " + str(order_audit.get("reason")))
    else:
        rho = order_audit.get("detrended_spearman")
        p_value = order_audit.get("detrended_p_value")
        rho_text = f"""{_format_finite(rho, "+.2f")}""" if isinstance(rho, (int, float)) else "NA"
        p_text = (
            f"""{_format_finite(p_value, ".3f")}""" if isinstance(p_value, (int, float)) else "NA"
        )
        print(
            f"""  顺序方案={",".join(order_audit.get("order_schemes") or []) or "NA"}，带顺序记录的运行={order_audit.get("n_runs")}，区组={order_audit.get("n_blocks")}；去模式均值后 ρ(order,{metric})={rho_text}（p={p_text}）"""
        )
        for warning in order_audit.get("warnings") or []:
            print(f"  [warn] {warning}")
        if order_audit.get("verdict") == "insufficient":
            reason = order_audit.get("reason")
            if reason:
                print(f"  {reason}")
        elif order_audit.get("verdict") == "ok":
            print("  未发现强顺序相关；随机化区组平衡了时间片，但描述性诊断不能证明没有漂移")
    # 贝叶斯补充分析（--bayesian 显式开启；默认关闭时不计算、
    # 不打印、不落盘，避免额外开销与「事后挑选证据口径」的嫌疑）。
    bayesian_entries = []
    if bayesian:
        bayesian_entries = [
            entry
            for entry in (
                _bayesian_contrast(contrast, bayesian_prior_scale)
                for contrast in unique_contrasts
            )
            if entry is not None
        ]
        bayesian_summary = _bayesian_analysis_summary(bayesian_entries, bayesian_prior_scale)
        print()
        print(
            "[bayesian] JZS 贝叶斯补充分析（Cauchy(0, %.2f) 先验；证据分级按 |ln BF10|：≥1.1 实质、≥2.3 强、≥4.6 决定性，负值支持零假设）"
            % float(bayesian_prior_scale)
        )
        available_bayes = [entry for entry in bayesian_entries if entry.get("available")]
        if not bayesian_entries:
            print("  无可用配对/对比检验（贝叶斯因子需要 t 统计量与自由度）")
        elif not available_bayes:
            print("  所有对比都不可用（见 advisories）")
        for entry in available_bayes:
            label = f"""{entry.get("baseline")}→{entry.get("variant")}"""
            log_bf = entry.get("log_bayes_factor_10")
            category = str(entry.get("evidence_category"))
            prob_alt = entry.get("posterior_prob_alternative")
            bf_text = f"""lnBF10={_format_finite(log_bf, "+.2f")}（{_format_finite(entry.get("bayes_factor_10"), ".2f")}）"""
            parts_text = f"""P(H1|D)={_format_finite(prob_alt, ".2f")}"""
            if entry.get("posterior_summaries_available"):
                superior = entry.get("posterior_prob_superior")
                mean_text = _format_finite(entry.get("posterior_mean"), "+.3f")
                hdi_text = f"""[{_format_finite(entry.get("posterior_hdi95_low"), "+.3f")},{_format_finite(entry.get("posterior_hdi95_high"), "+.3f")}]"""
                parts_text += f"""，P(δ>0|D)={_format_finite(superior, ".3f")}，后验均值={mean_text}，HDI95={hdi_text}"""
            print(
                f"""  {label}: {bf_text}，{category}，{parts_text}（{entry.get("design")}，N_eff={_format_finite(entry.get("n_effective"), ".1f")}）"""
            )
        for message in bayesian_summary.get("advisories", []):
            print(f"  [note] {message}")
        print("  " + str(bayesian_summary.get("note")))
    # 结果分析扩展：跨指标一致性、机器可读裁决、精度/效率联合
    # 判定、路由专家分离的 BH-FDR、外推风险标记、帕累托前沿与
    # 层级化多重比较。全部是追加字段，不改变既有判定。
    result_extensions = build_result_analysis_extensions(
        rows,
        aggregates,
        contrasts,
        reference_for_extensions,
        metric,
        group_keys,
        hypothesis_alignment=alignment,
        hypothesis_registry=hypotheses,
        factorial_effects=factorial,
    )
    # 被去重的基线直接对比不进入 result_verdicts/cost_efficiency 的计数
    # （同一假设只算一次），但报告里的 reference_contrasts 仍需完整派生
    # 字段供 Markdown/结论卡片消费：按它自己的方向重算方向敏感的跨指标/
    # 裁决/效率字段；家族显著性已复用单因子家族的校正结果。
    for _family, _kept, duplicate in duplicate_pairs:
        _cross_metric_consistency_analysis([duplicate], metric, aggregates)
        duplicate["result_verdict"] = _result_verdict(duplicate)
        duplicate["cost_efficiency"] = _cost_efficiency_assessment(
            duplicate, higher_is_better=higher_is_better
        )
    verdict_entries = result_extensions.get("result_verdicts", {}).get("entries", [])
    divergent_entries = [
        contrast
        for contrast in unique_contrasts
        if isinstance(contrast, dict) and contrast.get("cross_metric_divergent")
    ]
    cost_efficiency_entries = result_extensions.get("cost_efficiency") or []
    routing_fdr_report = result_extensions.get("routing_specialization_fdr") or {}
    extrapolation_report = result_extensions.get("extrapolation_risk") or {}
    pareto_report = result_extensions.get("pareto_frontier") or {}
    hierarchy_report = result_extensions.get("hierarchical_multiplicity") or {}
    print()
    print(
        "[cross-metric] 跨指标一致性与综合秩效应量（同一对比在所有可用的最终评估点指标上重算；方向统一折算为「变体相对基线是改善还是变差」）"
    )
    if not divergent_entries:
        print("  OK：没有对比出现「显著指标方向相反」的分歧")
    for contrast in divergent_entries:
        cross_summary = contrast.get("cross_metric_summary") or {}
        print(
            f"""  [metric-divergence] {contrast.get("baseline")}→{contrast.get("variant")}: 族方向 {cross_summary.get("family_directions")}；分歧族 {cross_summary.get("divergent_families")}"""
        )
    for contrast in unique_contrasts:
        if not isinstance(contrast, dict):
            continue
        cross_summary = contrast.get("cross_metric_summary") or {}
        composite = cross_summary.get("composite_cliffs_delta")
        if composite is None:
            continue
        composite_iqr = cross_summary.get("composite_cliffs_delta_iqr")
        iqr_text = "" if composite_iqr is None else "，IQR " + _format_finite(composite_iqr, "+.3f")
        print(
            f"""  {contrast.get("baseline")}→{contrast.get("variant")}: 综合 Cliff's δ（{cross_summary.get("composite_n_families")} 个指标族）= {_format_finite(composite, "+.3f")}{iqr_text}（正号=变体整体更优）"""
        )
    print()
    print(
        "[hierarchical-fwer] 层级化多重比较：主假设层（预注册对比，Holm α=0.05）/ 次要假设层（登记假设的对比与全因子消融，Holm α=0.025）/ 探索层（其余，BH-FDR q=0.10）；层级由训练前声明决定，不由 p 值决定"
    )
    hierarchy_layers = hierarchy_report.get("layers") or {}
    hierarchy_excluded = hierarchy_report.get("excluded") or []
    for layer_name in ("primary", "secondary", "exploratory"):
        layer_info = hierarchy_layers.get(layer_name) or {}
        alpha = layer_info.get("alpha")
        method = layer_info.get("method")
        size = layer_info.get("family_size") or 0
        n_sig = layer_info.get("n_significant") or 0
        print(
            f"""  {layer_name}: α={_format_finite(alpha, "g")}（{method}），家族 m={size}，校正后显著 {n_sig}/{size}"""
        )
        for hierarchy_entry in layer_info.get("entries") or []:
            marker = " [significant]" if hierarchy_entry.get("significant") else ""
            adjusted = hierarchy_entry.get("adjusted_p")
            adjusted_text = (
                _format_finite(adjusted, ".3g") if isinstance(adjusted, (int, float)) else "NA"
            )
            print(
                f"""    {hierarchy_entry.get("label")}: p={_format_finite(hierarchy_entry.get("p_value"), ".3g")}，{method} 校正 p={adjusted_text}{marker}"""
            )
    for excluded_entry in hierarchy_excluded:
        print(
            f"""  [excluded] {excluded_entry.get("label")}: {excluded_entry.get("reason")}（{excluded_entry.get("note")}）"""
        )
    for message in hierarchy_report.get("advisories") or []:
        print(f"  [warn] {message}")
    print()
    print(
        "[verdict] 结果裁决（把显著性/脆弱性/缺失界/功效/等价性合成为机器可读判定；不替代人工审阅）"
    )
    verdict_counts = result_extensions.get("result_verdicts", {}).get("verdict_counts", {})
    print(
        "  判定分布: "
        + ", ".join((f"{key}={value}" for key, value in sorted(verdict_counts.items())))
    )
    for verdict_entry in verdict_entries:
        marker = ""
        if verdict_entry.get("cross_metric_divergent"):
            marker += " [metric-divergence]"
        if verdict_entry.get("cost_inefficient"):
            marker += " [cost-inefficient]"
        elif verdict_entry.get("cost_unproven"):
            marker += " [cost-unproven]"
        action = verdict_entry.get("action")
        action_text = "" if action in (None, "none") else f"；建议 {action}"
        print(
            f"""  [{verdict_entry.get("verdict")}] {verdict_entry.get("label")}{marker}{action_text}"""
        )
        for reason in verdict_entry.get("reasons") or []:
            print(f"      - {reason}")
    null_result_entries = []
    for null_contrast in unique_contrasts:
        if not isinstance(null_contrast, dict):
            continue
        if null_contrast.get("significant") or null_contrast.get("equivalent"):
            continue
        # 混杂配对只带 cells（没有 baseline/variant）：显示实验
        # 单元标签，与 Markdown 摘要、零结果登记表同一口径。
        null_baseline, null_variant = _contrast_arm_labels(null_contrast)
        null_result_entries.append(
            {
                "baseline": null_baseline,
                "variant": null_variant,
                "delta": null_contrast.get("delta"),
                "p_value_holm": null_contrast.get("p_value_holm"),
                "power_at_effect": null_contrast.get("power_at_effect"),
                "seeds_needed": null_contrast.get("seeds_needed"),
                "reason": _null_result_reason(null_contrast),
            }
        )
    print()
    print(
        "[null-result] 零结果显性登记（未显著且未等价的对比；写入 --compare-report 时会追加到 null_results_registry.jsonl，防止只报显著结果的文件柜效应）"
    )
    if not null_result_entries:
        print("  本轮没有零结果")
    for null_entry in null_result_entries:
        print(
            f"  {null_entry['baseline']}→{null_entry['variant']}: Δ={_format_finite(null_entry['delta'], '+.4f')}，Holm p={_format_finite(null_entry['p_value_holm'], '.3g')}，功效={_format_finite(null_entry['power_at_effect'], '.2f')}，原因={null_entry['reason']}"
        )
    print()
    print(
        "[cost-efficiency] 精度增益与效率代价的联合判定（gain_per_cost = 相对增益 / 额外成本倍率（cost_ratio − 1）；区间整体 ≤1 记 [cost-inefficient]、跨 1 记 [cost-unproven]；成本 ≥1.5× 才构成取舍问题）"
    )
    available_cost_entries = [entry for entry in cost_efficiency_entries if entry.get("available")]
    if not available_cost_entries:
        print("  无可用效率测量，无法做精度/效率联合判定")
    for cost_entry in available_cost_entries:
        marker = ""
        if cost_entry.get("cost_inefficient"):
            marker = " [cost-inefficient]"
        elif cost_entry.get("cost_unproven"):
            marker = " [cost-unproven]"
        print(
            f"""  {cost_entry.get("label")}: {cost_entry.get("basis")} ×{_format_finite(cost_entry.get("cost_ratio"), ".2f")}，相对增益 {_format_finite(cost_entry.get("relative_gain"), "+.2%")}，增益/额外成本 {_format_finite(cost_entry.get("gain_per_cost"), "+.3f")}{marker}"""
        )
    print()
    if pareto_report.get("available"):
        print(
            f"""[pareto] 判定指标 × 成本（{pareto_report.get("cost_basis")}）的帕累托前沿（{pareto_report.get("n_cells")} 个实验单元；超体积 HV={_format_finite(pareto_report.get("hypervolume"), ".4g")}，仅同指标同成本口径内可比）"""
        )
        for pareto_point in pareto_report.get("points") or []:
            if pareto_point.get("on_frontier"):
                print(
                    f"""  {pareto_point.get("cell")}: {_format_finite(pareto_point.get("performance"))} @ {_format_finite(pareto_point.get("cost"), ".3e")} → 前沿"""
                )
            else:
                print(
                    f"""  [pareto-dominated] {pareto_point.get("cell")}: {_format_finite(pareto_point.get("performance"))} @ {_format_finite(pareto_point.get("cost"), ".3e")} → 被 {pareto_point.get("dominated_by")} 支配（要么给出明确权衡理由，要么不应作为推荐方案）"""
                )
    else:
        print(
            "[pareto] 无可用的「判定指标 × 成本」完整测量，无法做帕累托前沿分析: "
            + str(pareto_report.get("note") or "未知原因")
        )
    if pareto_report.get("note"):
        print("  " + str(pareto_report.get("note")))
    if routing_fdr_report.get("available"):
        print()
        print(
            "[routing-fdr] 路由专家分离的 BH-FDR 校正（运行内 E 个专家为一个族；实验单元内按种子一致性汇总）"
        )
        for cell_summary in routing_fdr_report.get("cells") or []:
            consensus = ", ".join(cell_summary.get("consensus_specialized_experts") or []) or "无"
            print(
                f"""  {cell_summary.get("cell")}: 共识专门化专家 {cell_summary.get("n_consensus_specialized_experts")}/{cell_summary.get("n_experts")}（{consensus}）"""
            )
        print("  " + str(routing_fdr_report.get("note")))
    if extrapolation_report.get("available"):
        print()
        print("[extrapolation] 评估集未见标签占比（不可约外推误差）")
        if extrapolation_report.get("extrapolation_risk"):
            print(
                f"""  [extrapolation-risk] {extrapolation_report.get("n_affected")} 个运行/split 的未见标签 token 占比超过 {_format_finite(extrapolation_report.get("threshold"), ".2%")}：覆盖率不同的两臂不能直接比较指标"""
            )
        unknown_coverage_runs = extrapolation_report.get("runs_without_coverage_record") or []
        if unknown_coverage_runs:
            print(
                f"""  [note] 以下 {len(unknown_coverage_runs)} 个运行缺少标签覆盖记录，无法核对外推风险"""
            )
    # 跨对比随机效应元分析（--meta-analysis 显式开启；默认关闭时不计算、
    # 不打印、不落盘，避免额外开销与「事后挑选证据口径」的嫌疑）。
    # 汇总前先逐运行核对「训练前是否冻结了汇总口径」（预注册
    # meta_analysis 块）：未声明的运行被点名而不是默认可汇总，
    # 防止跨研究汇总变成事后补口径的二次选择性报告。
    meta_analysis_result = None
    meta_eligibility = None
    if meta_analysis:
        meta_eligibility = meta_eligibility_report(rows)
        # T6-1：只汇总去重后的唯一对比。同一 (baseline, variant) 同时出现
        # 在单因子与基线直接家族时，此前会把同一实验单元当两个独立研究：
        # k 虚增、固定效应 SE 被压小 1/√2，并可能在重复研究上计算 Egger。
        try:
            meta_analysis_result = meta_analyze_contrasts(list(unique_contrasts))
        except ValueError as error:
            # 可用研究数不足时也报告真实的 k（唯一有效研究数），而不是让
            # 读者从异常消息猜测是否把重复对比算进去了。
            unique_valid_studies = 0
            for candidate in unique_contrasts:
                if not isinstance(candidate, dict) or candidate.get("confounded", False):
                    continue
                candidate_delta = candidate.get("delta")
                if candidate_delta is None:
                    candidate_delta = candidate.get("mean_effect")
                candidate_var = candidate.get("variance")
                if candidate_var is None and candidate.get("se") is not None:
                    candidate_var = _meta_variance_from_se(candidate.get("se"))
                candidate_delta_value = (
                    _finite_float(candidate_delta) if candidate_delta is not None else None
                )
                candidate_var_value = (
                    _finite_float(candidate_var) if candidate_var is not None else None
                )
                if (
                    candidate_delta_value is not None
                    and candidate_var_value is not None
                    and candidate_var_value > 0.0
                ):
                    unique_valid_studies += 1
            meta_analysis_result = {
                "schema": "smelt-isr/meta-analysis/v1",
                "available": False,
                "reason": str(error),
                "k": unique_valid_studies,
                "n_unique_contrasts": len(unique_contrasts),
            }
        if isinstance(meta_analysis_result, dict):
            meta_analysis_result["eligibility"] = meta_eligibility
            meta_analysis_result["n_duplicate_contrasts_skipped"] = len(duplicate_pairs)
            meta_analysis_result["n_unique_contrasts"] = len(unique_contrasts)
            if duplicate_pairs:
                meta_analysis_result["duplicates_skipped"] = family_overlap.get(
                    "duplicates_skipped", []
                )
    if isinstance(meta_analysis_result, dict) and meta_analysis_result.get("available", True):
        print()
        print(
            "[meta] 跨对比随机效应元分析（DerSimonian-Laird；汇总同一效应在多个运行/套件中的估计；混杂与缺标准误的对比已剔除，不修复系统性偏差）"
        )
        print(format_meta_summary(meta_analysis_result))
        if isinstance(meta_eligibility, dict):
            print(
                "[meta-eligibility] "
                + format_meta_eligibility_summary(meta_eligibility).replace("\n", "\n  ")
            )
    elif meta_analysis_result is not None:
        print()
        print(
            "[meta] 跨对比随机效应元分析不可用："
            + str(meta_analysis_result.get("reason", "未知原因"))
        )
        if isinstance(meta_eligibility, dict):
            print(
                "[meta-eligibility] "
                + format_meta_eligibility_summary(meta_eligibility).replace("\n", "\n  ")
            )
    if (
        isinstance(meta_analysis_result, dict)
        and meta_analysis_result.get("n_duplicate_contrasts_skipped")
    ):
        print(
            f"[meta] 去重: 跳过 {int(meta_analysis_result['n_duplicate_contrasts_skipped'])} 个与单因子对比重复的基线直接对比（同一无序 (baseline, variant) 只计一次研究，不重复计入 k / 固定效应 SE / Egger）"
        )
    raise _SC_RETURN(
        {
            "factors": factors,
            "metric": metric,
            "controlled": controlled,
            "single_factor_design": single_factor_design,
            "provenance": provenance,
            "numerical_failures": numerical_failures,
            "failure_rates": failure_rates,
            "scale_guard": scale_guard_report,
            "hypothesis_registry": hypotheses,
            "hypothesis_alignment": alignment,
            "aggregates": aggregates,
            "duplicate_seed_cells": duplicate_seed_cells,
            "deterministic_conflict_cells": deterministic_conflict_cells,
            "contrasts": contrasts,
            "reference_contrasts": reference,
            "family_overlap": family_overlap,
            "baseline_preregistration": baseline_preregistration,
            "baseline_adequacy": adequacy,
            "tuning_seed_overlap": tuning_seed_overlap,
            "selection_metric_mismatch": selection_metric_mismatch,
            "metric_multiplicity": metric_multiplicity,
            "imbalance_advisory": imbalance,
            "ablation_coverage": coverage,
            "balance_scale": balance_scale,
            "factorial_effects": factorial,
            "factorial_common_step_sensitivity": common_step_sensitivity,
            "ablation_component_verdicts": component_verdicts,
            "mechanism_controls": mechanism,
            "factorial_effects_compute_matched": factorial_compute_matched,
            "missing_efficiency_cells": missing_efficiency_cells,
            "curve_diagnostics": curve_diagnostics,
            "bad_case_comparison": bad_case_comparison,
            "routing_intervention_comparison": routing_intervention_comparison,
            "compute_matched": compute_matched,
            "common_step": common_step,
            "curve_mean": curve_mean,
            "selection_bias": selection_bias,
            "run_order": order_audit,
            "equivalence_margin": equivalence_margin,
            "equivalence_margin_preregistration": margin_preregistration,
            "target_power": _TARGET_POWER,
            "power_equivalence": equivalence_entries,
            "fragility_summary": fragility_summary,
            "attrition_bounds_summary": attrition_summary,
            "bayesian_analysis": (bayesian_summary if bayesian else None),
            "meta_analysis": meta_analysis_result,
            "meta_eligibility": meta_eligibility,
            "result_extensions": result_extensions,
            "blinding_status": blinding_status,
            "n_runs": len(rows),
        }
    )
