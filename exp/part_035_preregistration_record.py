from __future__ import annotations
# NOTE: Module-level seed setting removed to prevent silent RNG state
# reset on import. The centralized seed is set once by the experiment
# entry point (set_seed(args.seed)); all stochastic paths use local
# torch.Generator().manual_seed(...) and are unaffected.


def preregistration_data_error(
    args: argparse.Namespace,
    payload: Dict[str, object],
    dataset: object,
) -> Optional[str]:
    """
    核对预注册的数据协议与本次实际加载的数据是否一致。

    只核对 ``dataset`` 上已构造出的真实指纹/比例，不接受
    「文件名相同」「路径相同」这类弱证据；清洗开关、显式
    分隔符与清单指纹也逐项核对，因为它们都会改变实际参与
    训练或评估的字节。
    """
    data = payload.get("data")
    if not isinstance(data, dict):
        return "预注册文件缺少 data 对象"

    actual_sha = getattr(dataset, "data_sha256", None)
    if not isinstance(actual_sha, str) or actual_sha.lower() != str(data["sha256"]).lower():
        return (
            f"预注册 data.sha256={data['sha256']} 与实际语料 "
            f"SHA-256={actual_sha} 不一致：冻结后才能开始确证"
            "运行，换数据必须重新预注册"
        )

    declared_policy = str(data["split_policy"])
    current_policy = str(getattr(args, "split_policy", "contiguous"))
    if declared_policy != current_policy:
        return (
            f"预注册 data.split_policy={declared_policy} 与当前 "
            f"--split-policy={current_policy} 不一致：切分口径"
            "决定了「前缀」能否被解释为时间外推"
        )

    for key in ("val_fraction", "test_fraction"):
        declared = float(data[key])  # type: ignore[arg-type]
        actual = getattr(dataset, key, None)
        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or not math.isclose(
                float(actual),
                declared,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            return f"预注册 data.{key}={declared:g} 与实际切分 {key}={actual!r} 不一致"

    declared_group = data.get("group_separator", _PREREGISTRATION_MISSING)
    current_group = getattr(args, "group_separator", None)
    # 未声明 group_separator 等价于声明「不使用群组切分」：
    # 否则预注册后再加 --group-separator 会改变切分吸附位置与
    # 实际 train/val/test 字节，绕过数据协议核对。
    if declared_group is _PREREGISTRATION_MISSING and current_group is not None:
        return (
            "预注册 data 未声明 group_separator，但当前使用了 "
            f"--group-separator={current_group!r}：群组边界会"
            "改变切分吸附位置与实际训练字节，必须在预注册中固定"
        )
    if declared_group is not _PREREGISTRATION_MISSING:
        try:
            declared_bytes = (
                None if declared_group is None else parse_group_separator(str(declared_group))
            )
            current_bytes = (
                None if current_group is None else parse_group_separator(str(current_group))
            )
        except ValueError as error:
            return f"预注册/命令行群组分隔符无效: {error}"
        if declared_bytes != current_bytes:
            return (
                "预注册 data.group_separator 与当前 "
                "--group-separator 不一致：群组边界会改变"
                "切分吸附位置与实际训练字节"
            )

    cleaning = data.get("cleaning")
    if cleaning is not None and not isinstance(cleaning, dict):
        return "data.cleaning 必须是对象"
    # 未声明的清洗开关按默认 False 解释，而不是「不核对」：
    # 只声明一个 false 开关、却启用其它清洗项，会改变实际参与
    # 训练/去重的字节范围；预注册文件不能在看到结果后通过
    # 漏写字段绕过核对。
    declared_cleaning = cleaning if isinstance(cleaning, dict) else {}
    declared_alias_values = {
        bool(declared_cleaning[key])
        for key in _CLEAN_AGAINST_TEST_ALIASES
        if key in declared_cleaning
    }
    if len(declared_alias_values) > 1:
        return (
            "预注册 data.cleaning 的两个同义开关取值相反："
            "clean_train_against_test 与 "
            "allow_eval_content_for_cleaning"
        )
    declared_effective = next(iter(declared_alias_values)) if declared_alias_values else False
    actual_effective = _clean_against_test_effective(args)
    if actual_effective != declared_effective:
        return (
            "预注册 data.cleaning."
            "clean_train_against_test/"
            "allow_eval_content_for_cleaning="
            f"{declared_effective} 与当前 {actual_effective} "
            "不一致：清洗开关会改变实际参与训练/去重的"
            "数据，不能在看到结果后再改"
        )
    for key in _PREREGISTRATION_CLEANING_BOOL_KEYS:
        if key in _CLEAN_AGAINST_TEST_ALIASES:
            continue
        expected = bool(declared_cleaning.get(key, False))
        actual = bool(getattr(args, key, False))
        if actual != expected:
            return (
                f"预注册 data.cleaning.{key}={expected} "
                f"与当前 {actual} 不一致：清洗开关会改变"
                "实际参与训练/去重的数据，不能在看到结果后"
                "再改；未声明的清洗开关按 false 处理"
            )

    numeric_defaults = {
        "near_duplicate_threshold": _NEAR_DUP_DEFAULT_THRESHOLD,
        "near_duplicate_shingle_bytes": (_NEAR_DUP_DEFAULT_SHINGLE_BYTES),
    }
    for key, default in numeric_defaults.items():
        expected = declared_cleaning.get(key, default)
        actual = getattr(args, key, default)
        try:
            same = float(expected) == float(actual)
        except (TypeError, ValueError, OverflowError):
            same = False
        if not same:
            return (
                f"预注册 data.cleaning.{key}={expected!r} "
                f"与当前 {actual!r} 不一致：近重复阈值/"
                "shingle 长度会改变删除哪些训练群组，"
                "不能在看到结果后再改；未声明时按默认值"
                f" {default!r} 核对"
            )

    declared_processing = data.get("processing")
    if declared_processing is not None:
        if not isinstance(declared_processing, dict):
            return "data.processing 必须是对象"
        actual_processing = build_data_processing_record(dataset)["protocol"]
        for key in _PREREGISTRATION_PROCESSING_REQUIRED_FIELDS:
            declared_value = declared_processing.get(key)
            actual_value = actual_processing.get(key)
            if declared_value != actual_value:
                return (
                    f"预注册 data.processing.{key}="
                    f"{declared_value!r} 与当前实际值 "
                    f"{actual_value!r} 不一致：数据清洗、样本选择"
                    "或切分内容已经改变，不能在看到结果后继续"
                    "使用原预注册"
                )

    for key, attr in (
        ("entity_manifest_sha256", "entity_manifest"),
        ("time_order_manifest_sha256", "time_order_manifest"),
    ):
        expected = data.get(key)
        if expected is None:
            continue
        path = getattr(args, attr, None)
        if not path:
            return (
                f"预注册声明了 data.{key}，但当前没有 --{attr.replace('_', '-')}：无法核对清单内容"
            )
        actual = _preregistration_file_sha256(path)
        if actual is None:
            return f"无法读取 --{attr.replace('_', '-')}={path}"
        if actual != str(expected).lower():
            return (
                f"--{attr.replace('_', '-')}={path} 的 SHA-256 "
                f"{actual} 与预注册 data.{key}={expected} 不一致"
            )

    methodology_error = preregistration_methodology_extensions_error(
        data.get("methodology_extensions"), args
    )
    if methodology_error is not None:
        return methodology_error

    # 评估窗口功效设计（part_074）：用冻结的设计输入与实际
    # val 切分重算规划，核对实际评估窗口数不少于所需、声明的
    # planned_eval_batches 与命令行一致。未声明该块时直接通过。
    evaluation_design_error = preregistration_evaluation_design_error(
        data.get("evaluation_design"), args, dataset
    )
    if evaluation_design_error is not None:
        return evaluation_design_error

    return None


def preregistration_record(
    payload: Dict[str, object],
    source: object,
    file_sha256: str,
    applied_fields: List[str],
    args: argparse.Namespace,
) -> Dict[str, object]:
    """生成写入 config.json 的预注册核对记录。"""
    power_record: Optional[Dict[str, object]] = None
    if isinstance(payload.get("power"), dict):
        declared_power = payload["power"]
        power_record = preregistration_power_plan(
            declared_power,  # type: ignore[arg-type]
            float(payload["min_effect"]),  # type: ignore[arg-type]
            len(payload["seeds"]),  # type: ignore[arg-type]
            len(payload["comparisons"]),  # type: ignore[arg-type]
            # 与结构检查同口径：等价界可声明在顶层或 power 块。
            equivalence_margin=(
                payload.get("equivalence_margin")
                if payload.get("equivalence_margin") is not None
                else (
                    declared_power.get("equivalence_margin")
                    if isinstance(declared_power, dict)
                    else None
                )
            ),
        )
        # 重算只覆盖功效数值；试点校准策略和置信水平也是
        # 预注册声明，必须随记录落盘，否则后续设计计划会退回
        # 默认的点估计，悄悄丢掉冻结的策略。
        for key in ("pilot_calibration", "pilot_confidence"):
            if key in declared_power:
                power_record[key] = declared_power[key]
    return {
        "source": str(source),
        "file_sha256": file_sha256,
        "study_id": payload.get("study_id"),
        "frozen_commit": payload.get("frozen_commit"),
        "frozen_script_sha256": payload.get("frozen_script_sha256"),
        # 完整源码树锚点：预注册声明值（如有）与当前实际
        # 指纹一并落盘。只记录 experiment.py 的 sha256 无法
        # 证明 exp/ 实现在训练前后未变。
        "frozen_source_tree_sha256": payload.get("frozen_source_tree_sha256"),
        "source_tree_sha256": _source_tree_sha256(),
        "primary_metric": payload.get("primary_metric"),
        "common_step": payload.get("common_step"),
        "direction": payload.get("direction"),
        "min_effect": payload.get("min_effect"),
        "baseline_mode": payload.get("baseline_mode"),
        "comparisons": payload.get("comparisons"),
        "seeds": payload.get("seeds"),
        "budget_match": payload.get("budget_match"),
        # 先验功效与运行顺序是训练前设计的一部分：随每个运行
        # 落盘，分析/归档时能核对「这个种子数当时是否被认为
        # 足够」以及「执行顺序是否按预注册的区组随机化」。
        "power": power_record,
        "run_order": payload.get("run_order"),
        # 训练墙钟预算声明随记录落盘：设计计划与启动门按它
        # 核对试点外推的墙钟估计，归档时能核对「当时的算力
        # 上限声明」与「设计计划的估计」是否一致。
        "compute_budget": payload.get("compute_budget"),
        # 停止规则与排除标准随记录落盘：归档/审计时能核对
        # 「运行数是否在预注册上限内」「事后排除是否只用了
        # 预声明的规则」，而不是只能凭报告自述。
        "stopping_rules": payload.get("stopping_rules"),
        "exclusion_criteria": payload.get("exclusion_criteria"),
        # 元分析前置声明随记录落盘：meta_analyze_eligible 是
        # 「该子研究在训练前冻结了汇总口径」的机械证据，
        # --compare --meta-analysis 据此点名未声明的运行，
        # 而不是事后补齐字段让所有运行都默认可汇总。
        "meta_analysis": payload.get("meta_analysis"),
        "meta_analyze_eligible": isinstance(payload.get("meta_analysis"), dict),
        "min_effect_justification": payload.get("min_effect_justification"),
        # 时间-质量目标与研究者自由度登记同样属于训练前冻结的分析
        # 口径：分析期（time_to_quality._preregistration_check）从每条
        # 运行的 preregistration_record 读取声明目标/允许指标集合，
        # 不落盘会让已冻结的声明在分析期永远看起来「未预注册」。
        "time_to_quality": payload.get("time_to_quality"),
        "analysis_degrees_of_freedom": payload.get("analysis_degrees_of_freedom"),
        "data": payload.get("data"),
        "applied_fields": list(applied_fields),
        "run_mode": getattr(args, "mode", None),
        "run_seed": getattr(args, "seed", None),
        "run_seeds": getattr(args, "seeds", None),
        "data_sha256": getattr(args, "data_sha256", None),
        "data_split_sha256": getattr(args, "data_split_sha256", None),
        "data_split_policy": getattr(args, "split_policy", "contiguous"),
        "data_verified": bool(getattr(args, "data_sha256", None) is not None),
    }


def hypothesis_preregistration_error(
    args: argparse.Namespace,
) -> Optional[str]:
    """
    假设预注册检查：在训练开始前把「预期方向、最小有意义
    效应、主判定指标」写死，避免看完结果再挑指标、解释
    方向。

    规则：
    - ``--hypothesis-direction`` / ``--hypothesis-min-effect``
      必须与 ``--primary-metric`` 一起使用；
    - ``--hypothesis-min-effect`` 必须与方向一起使用，且为
      有限正数（相对对照臂均值的比例）；
    - ``--primary-metric`` 必须是评估管线真正计算的对比指标
      （COMPARISON_METRIC_KEYS），且在 ``--hypothesis`` 文本
      里被点名（假设与判定口径必须对齐）；
    - 统计基线不参与方向/最小效应预注册，但允许用
      ``--primary-metric`` 指定 n-gram 的 val 调参口径；
    - 只读对比 / 结构自检不使用这套预注册。

    返回错误消息（应交给 parser.error 报告）或 None。
    """
    direction = getattr(args, "hypothesis_direction", None)
    min_effect = getattr(args, "hypothesis_min_effect", None)
    primary_metric = getattr(args, "primary_metric", None)
    baseline = getattr(args, "hypothesis_baseline", None)

    if primary_metric is None and direction is None and min_effect is None and baseline is None:
        return None

    if (
        args.compare is not None
        or getattr(args, "final_test_comparison", None) is not None
        or args.sanity_only
    ):
        return (
            "--primary-metric / --hypothesis-direction / "
            "--hypothesis-min-effect / --hypothesis-baseline "
            "只适用于训练入口：--compare / "
            "--final-test-comparison 只读分析与 --sanity-only "
            "结构自检不训练神经模型"
        )

    if args.statistical_baseline:
        if direction is not None or min_effect is not None:
            return (
                "--hypothesis-direction / --hypothesis-min-effect "
                "不适用于 --statistical-baseline：统计基线没有"
                "训练臂，方向与最小效应无法由该入口验证；"
                "可只用 --primary-metric 指定 n-gram 的 val "
                "调参口径"
            )
        if baseline is not None:
            return (
                "--hypothesis-baseline 不适用于 "
                "--statistical-baseline：统计基线本身就是被"
                "比较的对象，没有可预注册的对照臂"
            )
        # 统计基线的调参口径必须落在 n-gram 真正会计算的
        # 指标集合内：路由诊断/等计算量 loss 只存在于神经
        # 模型评估中，放行后会被 resolve_ngram_tuning_metric
        # 静默回退到 val_loss，预注册的主指标与实际调参口径
        # 不一致（形同未预注册）。
        if primary_metric not in _NGRAM_TUNING_METRIC_KEYS:
            return (
                f"--primary-metric={primary_metric} 不是 "
                "n-gram 统计基线可计算的调参指标；可选：" + ", ".join(_NGRAM_TUNING_METRIC_KEYS)
            )
        return None

    if primary_metric is None:
        if direction is None and min_effect is None:
            # 只预注册对照基线（未声明主指标）是合法的：
            # 它约束的是对比协议而非判定统计量。
            return None
        return (
            "--hypothesis-direction / --hypothesis-min-effect "
            "必须与 --primary-metric 一起使用：方向与最小效应"
            "需要一个明确的判定指标才有意义"
        )

    if primary_metric not in COMPARISON_METRIC_KEYS:
        return f"--primary-metric={primary_metric} 不是评估管线计算的对比指标；可选：" + ", ".join(
            COMPARISON_METRIC_KEYS
        )

    if min_effect is not None and direction is None:
        return (
            "--hypothesis-min-effect 必须与 "
            "--hypothesis-direction 一起使用：只声明最小效应"
            "而不声明方向无法判定「是否达到」"
        )

    min_effect_number = _finite_float(min_effect)
    if min_effect is not None and (min_effect_number is None or min_effect_number <= 0.0):
        return "--hypothesis-min-effect 必须是有限正数（相对对照臂均值的比例，如 0.02 = 2%）"

    hypothesis_text = args.hypothesis or ""
    mentions = hypothesis_metric_mentions(hypothesis_text)
    aligned = any(primary_metric in _hypothesis_supported_metrics(name) for name in mentions)
    if not aligned:
        return (
            f"--primary-metric={primary_metric} 没有在 "
            "--hypothesis 文本中被点名：假设必须写明用哪个"
            "指标判定成败（如「验证损失至少改善 2%」或"
            "「macro F1 提升」），否则预注册的主指标与假设"
            "无法对齐"
        )

    averaging_mismatch = hypothesis_averaging_qualifier_mismatch(
        primary_metric,
        hypothesis_text,
    )
    if averaging_mismatch is not None:
        return averaging_mismatch

    return None


def hypothesis_registry(
    rows: List[Dict[str, object]],
    metric: Optional[str] = None,
) -> Dict[str, object]:
    """
    每个实验单元登记的科学假设汇总。

    全新训练必须通过 --hypothesis 说明「预期什么改动带来什么
    效果、依据什么指标判定成败」（入口已强制），此处把各运行
    登记的假设按模式汇总，并把缺失假设的运行单独列出——没有
    假设记录的对比与「排列组合超参数」无法区分。统计基线
    （ngram）不受假设纪律约束。

    同时核对假设是否写明了判定指标：没写指标的假设无法与
    评估口径对齐（「效果更好」不可检验），运行被单独点名；
    写明了但当前评估管线不可判定的指标（如路由类指标而运行
    没有 routing_analysis 记录）同样单独点名，避免假性对齐。
    F1 / precision / recall 未注明 macro/micro/weighted 时
    同样点名（三种平均口径可能给出不同结论）；假设写明的
    口径与预注册主指标冲突时也单独点名。

    ``metric`` 为当前对比使用的判定指标（--compare-metric）：
    运行预注册了 ``--primary-metric`` 但与当前指标不一致时，
    「战胜基线」的结论可能来自事后换指标，单独列出
    （metric shopping 守卫）。旧运行没有预注册记录，无法
    核对，只提示不判罚。
    """
    cells: Dict[str, Dict[str, object]] = {}
    order: List[str] = []
    missing_runs: List[str] = []
    skipped_runs: List[str] = []
    hypotheses_without_metric: List[str] = []
    hypotheses_with_unverifiable_metric: List[str] = []
    unverifiable_details: List[str] = []
    ambiguous_averaging_runs: List[str] = []
    ambiguous_averaging_details: List[str] = []
    averaging_mismatch_runs: List[str] = []
    averaging_mismatch_details: List[str] = []
    preregistered_runs: List[str] = []
    preregistration_missing_runs: List[str] = []
    metric_mismatch_runs: List[str] = []
    metric_mismatch_details: List[str] = []

    for row in rows:
        mode = str(row.get("mode"))
        entry = cells.get(mode)
        if entry is None:
            entry = {
                "mode": mode,
                "n_runs": 0,
                "hypotheses": [],
                "hypotheses_metric_mentions": [],
                "hypotheses_without_metric_runs": [],
                "hypotheses_with_unverifiable_metric_runs": [],
                "hypotheses_with_ambiguous_averaging_runs": [],
                "hypotheses_with_averaging_mismatch_runs": [],
                "preregistered_primary_metrics": [],
                "preregistration_missing_runs": [],
                "metric_mismatch_runs": [],
                "research_questions": [],
                "missing_hypothesis_runs": [],
                "hypothesis_check_skipped_runs": [],
            }
            cells[mode] = entry
            order.append(mode)

        entry["n_runs"] += 1

        hypothesis_text = str(row.get("hypothesis") or "").strip()
        rq_text = str(row.get("research_question") or "").strip()

        if rq_text and rq_text not in entry["research_questions"]:
            entry["research_questions"].append(rq_text)

        if hypothesis_text:
            run_name = str(row.get("run"))
            mentions = hypothesis_metric_mentions(hypothesis_text)
            if hypothesis_text not in entry["hypotheses"]:
                entry["hypotheses"].append(hypothesis_text)
            known = {item["hypothesis"]: item for item in entry["hypotheses_metric_mentions"]}
            if hypothesis_text not in known:
                entry["hypotheses_metric_mentions"].append(
                    {
                        "hypothesis": hypothesis_text,
                        "metric_mentions": mentions,
                    }
                )

            # 多分类平均口径歧义：F1 / precision / recall 不注明
            # macro / micro / weighted 时三种口径可能给出不同
            # 结论，假设无法与评估口径对齐。
            ambiguous = hypothesis_ambiguous_averaging_metrics(
                hypothesis_text,
                mentions,
            )
            if ambiguous:
                entry["hypotheses_with_ambiguous_averaging_runs"].append(run_name)
                ambiguous_averaging_runs.append(run_name)
                ambiguous_averaging_details.append(f"{run_name}（" + ", ".join(ambiguous) + "）")

            # 预注册的主指标：训练前声明、训练后不可改；
            # 与当前分析指标不一致时可能是事后换指标。
            preregistered = row.get("primary_metric")
            if isinstance(preregistered, str) and preregistered:
                preregistered_runs.append(run_name)
                if preregistered not in entry["preregistered_primary_metrics"]:
                    entry["preregistered_primary_metrics"].append(preregistered)
                if metric is not None and preregistered != metric:
                    entry["metric_mismatch_runs"].append(run_name)
                    metric_mismatch_runs.append(run_name)
                    metric_mismatch_details.append(
                        f"{run_name}（预注册 {preregistered}，当前判定 {metric}）"
                    )
                averaging_mismatch = hypothesis_averaging_qualifier_mismatch(
                    preregistered,
                    hypothesis_text,
                )
                if averaging_mismatch is not None:
                    entry["hypotheses_with_averaging_mismatch_runs"].append(run_name)
                    averaging_mismatch_runs.append(run_name)
                    averaging_mismatch_details.append(f"{run_name}（{averaging_mismatch}）")
            elif mode != "ngram":
                entry["preregistration_missing_runs"].append(run_name)
                preregistration_missing_runs.append(run_name)

            if not mentions:
                entry["hypotheses_without_metric_runs"].append(run_name)
                hypotheses_without_metric.append(run_name)
                continue
            # 提到的指标必须在当前评估管线的可判定集合内：
            # 路由类指标在运行没有 routing_analysis 记录时
            # 无法判定，不能算「假设已写明判定指标」。
            unverifiable = hypothesis_metric_unverifiable(
                mentions,
                routing_available=bool(row.get("routing_available")),
            )
            if unverifiable:
                entry["hypotheses_with_unverifiable_metric_runs"].append(run_name)
                hypotheses_with_unverifiable_metric.append(run_name)
                unverifiable_details.append(f"{run_name}（" + ", ".join(unverifiable) + "）")
            continue

        if mode == "ngram":
            continue

        run_name = str(row.get("run"))
        entry["missing_hypothesis_runs"].append(run_name)
        missing_runs.append(run_name)
        if row.get("hypothesis_check_skipped"):
            entry["hypothesis_check_skipped_runs"].append(run_name)
            skipped_runs.append(run_name)

    advisories: List[str] = []
    if missing_runs:
        advisories.append(
            "以下运行没有登记科学假设（旧运行或显式跳过检查）："
            + "; ".join(missing_runs)
            + "。缺假设的对比无法与排列组合超参数区分，"
            "结论只能作为探索性结果"
        )
    if hypotheses_without_metric:
        advisories.append(
            "以下运行的假设没有写明判定指标（如验证损失 / "
            "macro F1 / PR-AUC / 召回率），无法与评估口径对齐："
            + "; ".join(hypotheses_without_metric)
            + "。可检验的假设应写出「依据什么指标、预期"
            "改善多少」"
        )
    if hypotheses_with_unverifiable_metric:
        advisories.append(
            "以下运行的假设提到的判定指标当前不可判定"
            "（路由诊断类指标需要该运行有 routing_analysis "
            "记录；dense 基线、--skip-routing-analysis 或旧"
            "运行的假设无法据此核对）："
            + "; ".join(unverifiable_details)
            + "。请改用当前评估管线真正计算的指标，或先补上"
            "对应的诊断"
        )
    if ambiguous_averaging_runs:
        advisories.append(
            "以下运行的假设提到 F1 / precision / recall "
            "但未注明平均口径（macro / micro / weighted "
            "三者结果可能差异很大，同一个实验可能一种口径"
            "显著、另一种不显著）："
            + "; ".join(ambiguous_averaging_details)
            + "。请在假设里写明判定口径，并与 --primary-metric "
            "/ --compare-metric 保持一致"
        )
    if averaging_mismatch_runs:
        advisories.append(
            "以下运行的假设写明的平均口径与预注册主指标不一致"
            "（同一个实验在不同平均口径下可能一个显著、另一个"
            "不显著，假设与判定口径必须一致）："
            + "; ".join(averaging_mismatch_details)
            + "。请把假设改为与 --primary-metric 相同的口径，"
            "或改用假设所写口径的指标"
        )
    if metric_mismatch_runs:
        advisories.append(
            f"以下运行预注册的主指标与当前判定指标 {metric} "
            "不一致（预注册主指标应在看到结果之前声明；"
            "事后改判指标属于指标选择偏差，结论只能作为"
            "探索性结果）：" + "; ".join(metric_mismatch_details)
        )
    if preregistration_missing_runs:
        advisories.append(
            "以下运行没有预注册主指标（--primary-metric，"
            "旧运行或未声明）：无法排除事后从多个指标里挑"
            "显著的那个（指标选择多重比较）；建议新实验在"
            "训练前用 --primary-metric 声明判定指标"
        )
    if skipped_runs:
        advisories.append(
            "以下运行显式跳过了假设检查（--skip-hypothesis-check）：" + "; ".join(skipped_runs)
        )

    return {
        "cells": [cells[mode] for mode in order],
        "metric": metric,
        "missing_hypothesis_runs": missing_runs,
        "hypotheses_without_metric_runs": hypotheses_without_metric,
        "hypotheses_with_unverifiable_metric_runs": (hypotheses_with_unverifiable_metric),
        "unverifiable_metric_details": unverifiable_details,
        "hypotheses_with_ambiguous_averaging_runs": (ambiguous_averaging_runs),
        "ambiguous_averaging_details": (ambiguous_averaging_details),
        "hypotheses_with_averaging_mismatch_runs": (averaging_mismatch_runs),
        "averaging_mismatch_details": (averaging_mismatch_details),
        "preregistered_runs": preregistered_runs,
        "preregistration_missing_runs": (preregistration_missing_runs),
        "metric_mismatch_runs": metric_mismatch_runs,
        "metric_mismatch_details": metric_mismatch_details,
        "hypothesis_check_skipped_runs": skipped_runs,
        "advisories": advisories,
    }


def hypothesis_alignment(
    rows: List[Dict[str, object]],
    aggregates: List[Dict[str, object]],
    contrasts: List[Dict[str, object]],
    metric: str,
) -> Dict[str, object]:
    """
    把观测到的对比结果与预注册假设（方向 + 最小效应）核对。

    只有训练前用 --primary-metric / --hypothesis-direction /
    --hypothesis-min-effect 声明过的运行才参与核对；未预注册
    的运行只登记「无法核对」。核对对象是**变体实验单元**相对
    对照单元的差值（delta = 变体均值 - 对照均值）：

    - ``refuted``：观测方向与预注册方向显著相反（Holm 校正
      后显著）——假设被数据推翻，不能靠事后改写解释；
    - ``direction_mismatch_not_significant``：方向相反但不
      显著，结论只能是「不确定」（样本不足）；
    - ``below_declared_min_effect``：方向一致但幅度小于预注册
      的最小有意义效应，不能主张支持假设（哪怕统计显著）；
    - ``min_effect_undefined``：声明了相对最小效应，但对照
      均值为零/近零或缺失，比例阈值没有可解释的尺度，结果
      不可判定（不能静默算作达到最小效应）；
    - ``supported``：方向一致、达到最小效应（若有声明）且
      校正后显著；
    - ``inconclusive_underpowered``：方向一致、达到最小效应
      但不显著，且当前设计（se/df 与家族校正后的 alpha）对
      预注册最小效应的功效低于目标（80%）：不显著是样本量
      不足的预期结果，不能解读为「无效应」，也不能解读为
      「等价」；
    - ``not_significant``／``no_effect_observed``：方向一致
      但不显著（或差值为 0），且功效足够或无法评估，证据
      不足；
    - ``conflicting_preregistration``：同一实验单元的运行给出
      了互相矛盾的方向，核对无法进行。
    """
    declarations: Dict[str, Dict[str, object]] = {}
    for row in rows:
        direction = row.get("hypothesis_direction")
        if direction not in ("decrease", "increase"):
            continue
        declarations[str(row.get("run"))] = {
            "run": str(row.get("run")),
            "primary_metric": row.get("primary_metric"),
            "direction": direction,
            "min_effect": row.get("hypothesis_min_effect"),
        }

    cell_by_label = {str(aggregate.get("label")): aggregate for aggregate in aggregates}

    checks: List[Dict[str, object]] = []
    advisories: List[str] = []
    refuted: List[str] = []
    supported: List[str] = []
    below_min_effect: List[str] = []
    min_effect_undefined: List[str] = []
    inconclusive_underpowered: List[str] = []
    min_effect_unverified: List[str] = []

    for contrast in contrasts:
        if contrast.get("confounded") or contrast.get("delta") is None:
            continue
        cell = cell_by_label.get(str(contrast.get("variant")))
        if not isinstance(cell, dict):
            continue

        cell_declarations = [
            declarations[run] for run in (cell.get("runs") or []) if run in declarations
        ]
        metric_declarations = [
            declaration
            for declaration in cell_declarations
            if declaration.get("primary_metric") == metric
        ]
        if not metric_declarations:
            continue

        declared_min_effects = [
            number
            for declaration in metric_declarations
            for number in [_finite_float(declaration.get("min_effect"))]
            if number is not None
        ]
        directions = {str(declaration["direction"]) for declaration in metric_declarations}
        entry: Dict[str, object] = {
            "baseline": contrast.get("baseline"),
            "variant": contrast.get("variant"),
            "factor": contrast.get("factor"),
            "metric": metric,
            "delta": contrast.get("delta"),
            "significant": bool(contrast.get("significant")),
            "p_value_holm": contrast.get("p_value_holm"),
            "expected_direction": None,
            # 同一实验单元的种子可能分批启动；若各自声明的
            # 最小效应不同，取最严格（最大）阈值，避免用某个
            # 宽松声明把整个单元判成 supported。
            "min_effect": (max(declared_min_effects) if declared_min_effects else None),
            "declared_by": [declaration["run"] for declaration in metric_declarations],
            "status": None,
        }

        if len(directions) > 1:
            entry["expected_direction"] = sorted(directions)
            entry["status"] = "conflicting_preregistration"
            checks.append(entry)
            advisories.append(
                f"{contrast.get('variant')} 的预注册方向互相"
                "矛盾（"
                + ", ".join(sorted(directions))
                + "）：同一实验单元的方案应有统一的预期方向，"
                "核对无法进行"
            )
            continue

        direction = next(iter(directions)) if directions else None
        if direction is None:
            continue
        entry["expected_direction"] = direction
        delta = float(contrast["delta"])
        baseline_mean = contrast.get("mean_baseline")
        min_effect = entry["min_effect"]
        threshold_abs = None
        threshold_defined = False
        if (
            isinstance(min_effect, float)
            and math.isfinite(min_effect)
            and isinstance(baseline_mean, (int, float))
            and not isinstance(baseline_mean, bool)
        ):
            baseline_abs = abs(float(baseline_mean))
            if math.isfinite(baseline_abs):
                candidate = min_effect * baseline_abs
                if math.isfinite(candidate) and candidate > _HYPOTHESIS_MIN_EFFECT_ABS_FLOOR:
                    threshold_abs = candidate
                    threshold_defined = True
        entry["min_effect_abs"] = threshold_abs
        entry["baseline_mean"] = baseline_mean

        # 最小有意义效应不能只靠「点估计超过门槛 + 相对 0
        # 显著」来主张：显著只拒绝「效应为 0」，不拒绝「效应
        # 小于等于门槛」。这里做方向调整后的门槛检验
        # H0: 改善量 <= threshold_abs，并要求其单侧 p 值显著；
        # 有区间时同时要求方向调整后的 95% 置信下界超过门槛。
        directional_delta = -delta if direction == "decrease" else delta
        ci_low = contrast.get("ci95_low")
        ci_high = contrast.get("ci95_high")
        directional_ci_low = None
        if (
            isinstance(ci_low, (int, float))
            and not isinstance(ci_low, bool)
            and isinstance(ci_high, (int, float))
            and not isinstance(ci_high, bool)
        ):
            directional_ci_low = -float(ci_high) if direction == "decrease" else float(ci_low)
        entry["directional_effect"] = directional_delta
        entry["directional_ci95_low"] = directional_ci_low
        min_effect_p_value = None
        min_effect_verified = False
        if threshold_abs is not None:
            se = contrast.get("se")
            df = contrast.get("df")
            alpha_family = contrast.get("alpha_bonferroni", _SIGNIFICANCE_LEVEL)
            if (
                isinstance(se, (int, float))
                and not isinstance(se, bool)
                and float(se) > 0.0
                and isinstance(df, (int, float))
                and not isinstance(df, bool)
            ):
                t_stat = (directional_delta - threshold_abs) / float(se)
                p_value_margin = _t_cdf(t_stat, float(df))
                if p_value_margin is not None:
                    min_effect_p_value = 1.0 - float(p_value_margin)
                    min_effect_verified = bool(min_effect_p_value <= float(alpha_family))
            if not min_effect_verified and directional_ci_low is not None:
                min_effect_verified = bool(directional_ci_low > threshold_abs)
            entry["min_effect_p_value"] = min_effect_p_value
            entry["min_effect_test"] = {
                "h0": "directional_effect <= min_effect_abs",
                "alpha": float(
                    contrast.get(
                        "alpha_bonferroni",
                        _SIGNIFICANCE_LEVEL,
                    )
                ),
                "p_value": min_effect_p_value,
                "ci95_low_directional": directional_ci_low,
                "verified": min_effect_verified,
                "criterion": (
                    "单侧门槛检验显著，或方向调整后的 95% 置信下界超过门槛；仅点估计超门槛不算"
                ),
            }
        entry["min_effect_verified"] = min_effect_verified

        conflict = (
            direction == "decrease" and delta > 0.0 or (direction == "increase" and delta < 0.0)
        )
        if delta == 0.0:
            status = "no_effect_observed"
        elif conflict:
            status = "refuted" if entry["significant"] else "direction_mismatch_not_significant"
        elif isinstance(min_effect, float) and not threshold_defined:
            # 有最小效应声明却没有可解释的对照尺度：既不能判
            # supported，也不能把「无法核对」伪装成不显著。
            status = "min_effect_undefined"
        elif threshold_abs is not None and abs(delta) < threshold_abs:
            status = "below_declared_min_effect"
        elif entry["significant"] and threshold_abs is None:
            status = "supported"
        elif entry["significant"] and min_effect_verified:
            status = "supported"
        elif entry["significant"]:
            # 点估计达到门槛且显著，但门槛本身没被统计检验
            # 支持：可能是真效应，也可能是噪声刚好把点估计
            # 推过门槛，不能声称「达到最小有意义改善」。
            status = (
                "min_effect_unverifiable"
                if entry.get("min_effect_test", {}).get("p_value") is None
                and directional_ci_low is None
                else "min_effect_not_verified"
            )
        else:
            status = "not_significant"
            # 功效核对：主指标预注册了最小效应时，「不显著」
            # 只有在设计对最小效应有足够功效时才有信息量。
            # 用家族校正后的 alpha（判定口径与 significant
            # 一致）在预注册最小效应处计算功效；se/df 不可用
            # 时退回同口径 MDE 与阈值比较。功效不足则判为
            # inconclusive_underpowered，而不是 not_significant。
            if threshold_abs is not None and threshold_abs > 0.0:
                power_known = False
                se = contrast.get("se")
                df = contrast.get("df")
                alpha_family = contrast.get("alpha_bonferroni")
                if not isinstance(alpha_family, (int, float)):
                    alpha_family = _SIGNIFICANCE_LEVEL
                if (
                    isinstance(se, (int, float))
                    and not isinstance(se, bool)
                    and isinstance(df, (int, float))
                    and not isinstance(df, bool)
                ):
                    power = _t_power(
                        threshold_abs,
                        float(se),
                        float(df),
                        alpha=float(alpha_family),
                    )
                    if power is not None:
                        power_known = True
                        entry["power_at_min_effect"] = power
                        entry["power_at_min_effect_alpha"] = float(alpha_family)
                        if power < _TARGET_POWER:
                            status = "inconclusive_underpowered"
                if not power_known:
                    mde = contrast.get("mde_80_bonferroni")
                    if not isinstance(mde, (int, float)):
                        mde = contrast.get("mde_80")
                    if (
                        isinstance(mde, (int, float))
                        and not isinstance(mde, bool)
                        and math.isfinite(float(mde))
                    ):
                        entry["mde_80_vs_min_effect"] = float(mde)
                        if float(mde) > threshold_abs:
                            status = "inconclusive_underpowered"
        entry["status"] = status
        checks.append(entry)

        label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
        if status == "refuted":
            refuted.append(
                f"{label}（Δ={delta:+.4f}，预期 {direction}，Holm p={entry['p_value_holm']}）"
            )
        elif status == "supported":
            supported.append(
                f"{label}（Δ={delta:+.4f}，预期 "
                f"{direction}"
                + (f"，最小效应 {min_effect:.2%}" if isinstance(min_effect, float) else "")
                + "）"
            )
        elif status in {
            "min_effect_not_verified",
            "min_effect_unverifiable",
        }:
            test_info = entry.get("min_effect_test") or {}
            min_effect_unverified.append(
                f"{label}（点估计 Δ={delta:+.4f} 达到门槛，但"
                "门槛本身未被统计检验支持："
                f"p={test_info.get('p_value')}，"
                f"方向调整 CI 下界="
                f"{test_info.get('ci95_low_directional')}；"
                "不能声称达到最小有意义改善）"
            )
        elif status == "below_declared_min_effect":
            below_min_effect.append(
                f"{label}（Δ={delta:+.4f}，低于预注册最小效应 "
                f"{min_effect:.2%}×对照均值="
                f"{threshold_abs:.4f}）"
            )
        elif status == "min_effect_undefined":
            baseline_text = (
                f"{float(baseline_mean):.6g}"
                if isinstance(baseline_mean, (int, float)) and not isinstance(baseline_mean, bool)
                else "缺失"
            )
            min_effect_undefined.append(
                f"{label}（Δ={delta:+.4f}，预注册最小效应 "
                f"{min_effect:.2%}×对照均值，但对照均值="
                f"{baseline_text} 为零/近零或缺失，相对阈值"
                "无法定义）"
            )
        elif status == "inconclusive_underpowered":
            power = entry.get("power_at_min_effect")
            if isinstance(power, (int, float)):
                power_text = f"，对最小效应功效≈{float(power):.2f}"
            else:
                mde = entry.get("mde_80_vs_min_effect")
                power_text = (
                    f"，家族校正 MDE≈{float(mde):.4f} > 最小效应阈值 {threshold_abs:.4f}"
                    if isinstance(mde, (int, float))
                    else ""
                )
            inconclusive_underpowered.append(
                f"{label}（Δ={delta:+.4f}，方向一致但不显著"
                f"{power_text}（目标 {_TARGET_POWER:.2f}））"
            )

    if refuted:
        advisories.append(
            "以下对比的观测效应与预注册方向显著相反（假设"
            "被数据推翻，不能靠事后改写解释；如要提出新"
            "解释，应作为新的预注册假设重新实验）：" + "; ".join(refuted)
        )
    if below_min_effect:
        advisories.append(
            "以下对比方向一致但幅度未达预注册的最小有意义"
            "效应：即使统计显著也不能主张支持假设（事先声明"
            "的最小效应正是用来区分「显著」与「有意义」）：" + "; ".join(below_min_effect)
        )
    if min_effect_undefined:
        advisories.append(
            "以下对比声明了相对最小效应，但对照均值为零/近零"
            "或缺失：比例阈值没有可解释的尺度，既不能判为达到"
            "最小效应，也不能判为不显著，结论应为不可判定：" + "; ".join(min_effect_undefined)
        )
    if inconclusive_underpowered:
        advisories.append(
            "以下对比方向一致但不显著，且当前设计对预注册"
            "最小效应的功效不足：不显著是样本量不足的预期"
            "结果，不能解读为「无效应」，也不能解读为「等价」；"
            "需要增加随机种子或降低种子间方差才能判定：" + "; ".join(inconclusive_underpowered)
        )
    if min_effect_unverified:
        advisories.append(
            "以下对比的点估计超过预注册最小效应且相对 0 显著，"
            "但「真实效应达到门槛」本身未被检验支持（门槛"
            "单侧检验不显著，或方向调整后的置信下界未超过"
            "门槛）：不能标记为 supported，需要更多种子/更长"
            "训练或重新声明一个与效应量相称的门槛：" + "; ".join(min_effect_unverified)
        )

    # 预注册主指标的口径族：频率加权的似然（val_loss / val_ppl /
    # bpb）与类平衡似然（val_macro_nll）回答的不是同一个问题
    # （整体似然 vs 稀有字节）。不平衡场景下只用其中一个判定，
    # 结论会片面：声明与判定口径不一致时必须点名。
    frequency_weighted_metrics = {
        "val_loss",
        "val_ppl",
        "val_bits_per_byte",
        _CURVE_MEAN_METRIC,
    }
    balanced_likelihood_metrics = {"val_macro_nll"}
    declared_primary_metrics = {
        str(declaration.get("primary_metric"))
        for declaration in declarations.values()
        if declaration.get("primary_metric")
    }
    for declared_metric in sorted(declared_primary_metrics):
        declared_base = _common_step_metric_base(declared_metric) or declared_metric
        if declared_base in frequency_weighted_metrics:
            advisories.append(
                f"预注册主指标 {declared_metric} 按 token 频率加权："
                "类别不平衡时它几乎只反映高频字节，稀有字节学没"
                "学会都看不出来；建议同时预注册并报告类平衡口径 "
                "val_macro_nll（对出现类等权，随机水平 log 词表"
                "大小），两者回答的问题不同，不能只报对自己有利"
                "的一个"
            )
        elif declared_base in balanced_likelihood_metrics:
            advisories.append(
                f"预注册主指标 {declared_metric} 是类平衡似然："
                "它回答「稀有字节学没学会」，与频率加权的 "
                "val_loss 回答的问题不同；结论必须同时报告两者，"
                "不能只报对自己有利的一个"
            )
    mismatched_declared = sorted(
        declared_metric for declared_metric in declared_primary_metrics if declared_metric != metric
    )
    if mismatched_declared and declarations:
        advisories.append(
            "预注册主指标（"
            + ", ".join(mismatched_declared)
            + "）与当前判定指标（"
            + str(metric)
            + "）不一致：该假设无法被当前对比核对，"
            "两个口径的结论可能方向相反；要么用预注册指标判定"
            "（--compare-metric），要么按新口径重新预注册，"
            "不能事后换口径"
        )
    if not checks:
        advisories.append(
            "没有可核对的预注册对比：运行未声明 "
            "--primary-metric/--hypothesis-direction，或声明"
            "的主指标与当前判定指标不一致；方向与最小效应"
            "核对需要训练前预注册"
        )

    status_counts: Dict[str, int] = {}
    for check in checks:
        status = str(check.get("status"))
        status_counts[status] = status_counts.get(status, 0) + 1

    return {
        "metric": metric,
        "n_checks": len(checks),
        "checks": checks,
        "status_counts": status_counts,
        "refuted": refuted,
        "supported": supported,
        "below_min_effect": below_min_effect,
        "min_effect_undefined": min_effect_undefined,
        "inconclusive_underpowered": (inconclusive_underpowered),
        "advisories": advisories,
    }


def _coverage_seed(value: object) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _coverage_float_equal(first: object, second: object) -> bool:
    try:
        left = float(first)  # type: ignore[arg-type]
        right = float(second)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isclose(
        left,
        right,
        rel_tol=0.0,
        abs_tol=1e-12,
    )


def preregistration_analysis_coverage(
    rows: List[Dict[str, object]],
    payload: Dict[str, object],
    *,
    file_sha256: Optional[str] = None,
    metric: Optional[str] = None,
    baseline_mode: Optional[str] = None,
    common_step: Optional[float] = None,
    common_step_data_dependent: bool = False,
    equivalence_margin: Optional[float] = None,
    sequential_boundary: Optional[str] = None,
) -> Dict[str, object]:
    """
    核对对比分析是否覆盖训练前预注册的全部确证单元。

    ``--compare`` 本身只汇总手头传入的运行目录，调用者可以
    少传一个失败臂、只传有利的种子，或换一个未声明的指标，
    仍然得到一份「显著」的报告。本函数把分析集合与预注册文件
    逐项对齐：声明的模式/种子单元是否齐全、每个运行落盘的
    预注册文件指纹与 study_id 是否一致、数据协议与代码树指纹
    是否仍是被冻结的版本，以及分析指标、基线、共同步数与
    等价界是否就是预注册值。

    ``sequential_boundary`` 是本轮序贯校正实际使用的边界形状
    （未运行 ``--sequential-testing`` 时为 None）：预注册
    ``stopping_rules.boundary_shape`` 声明了形状而分析用了
    别的形状，或声明了形状却根本没做序贯校正，都会被记录。

    返回结构化结果；``ok`` 为 True 仅表示没有发现偏离。调用
    方仍应把 ``errors`` 原样展示，不能只报一个布尔值。
    """
    errors: List[str] = []
    advisories: List[str] = []
    missing_comparisons: List[List[str]] = []
    missing_seed_cells: List[Dict[str, object]] = []
    extra_seed_cells: List[Dict[str, object]] = []
    prereg_mismatches: List[Dict[str, object]] = []
    data_mismatches: List[Dict[str, object]] = []

    study_id = payload.get("study_id")
    raw_comparisons = payload.get("comparisons")
    declared_pairs: List[List[str]] = []
    if isinstance(raw_comparisons, list):
        for pair in raw_comparisons:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                declared_pairs.append([str(pair[0]), str(pair[1])])
    declared_modes = sorted({arm for pair in declared_pairs for arm in pair})
    raw_seeds = payload.get("seeds")
    declared_seeds = sorted(
        {
            seed
            for seed in (
                _coverage_seed(item) for item in (raw_seeds if isinstance(raw_seeds, list) else [])
            )
            if seed is not None
        }
    )

    row_entries: List[Tuple[Dict[str, object], str, Optional[int], bool]] = []
    present_modes = set()
    deterministic_modes = set()
    seeds_by_mode: Dict[str, set] = {}
    for row in rows:
        mode = row.get("mode")
        if not isinstance(mode, str) or not mode:
            errors.append(
                "运行 " + str(row.get("run") or row.get("path")) + " 缺少 mode：无法核对预注册覆盖"
            )
            continue
        seed = _coverage_seed(row.get("seed"))
        deterministic = bool(row.get("deterministic"))
        row_entries.append((row, mode, seed, deterministic))
        present_modes.add(mode)
        if deterministic:
            deterministic_modes.add(mode)
        if seed is not None:
            seeds_by_mode.setdefault(mode, set()).add(seed)

    for first, second in declared_pairs:
        absent = [arm for arm in (first, second) if arm not in present_modes]
        if absent:
            missing_comparisons.append([first, second])
            errors.append(f"预注册对比 {first} vs {second} 缺少模式: " + ", ".join(absent))
            continue
        if first not in deterministic_modes and second not in deterministic_modes:
            common = seeds_by_mode.get(first, set()) & seeds_by_mode.get(second, set())
            if not common:
                errors.append(f"预注册对比 {first} vs {second} 没有共同种子：无法形成配对比较")

    declared_seed_set = set(declared_seeds)
    for mode in declared_modes:
        if mode not in present_modes or mode in deterministic_modes:
            continue
        observed = seeds_by_mode.get(mode, set())
        missing = sorted(declared_seed_set - observed)
        extra = sorted(observed - declared_seed_set)
        if missing:
            missing_seed_cells.append({"mode": mode, "seeds": missing})
            errors.append(
                f"模式 {mode} 缺少预注册种子: " + ", ".join(str(seed) for seed in missing)
            )
        if extra:
            extra_seed_cells.append({"mode": mode, "seeds": extra})
            errors.append(
                f"模式 {mode} 含预注册之外的种子: "
                + ", ".join(str(seed) for seed in extra)
                + "（事后追加种子会改变重复实验集合）"
            )

    unexpected_modes = sorted(present_modes - set(declared_modes))
    if unexpected_modes:
        advisories.append(
            "分析包含未在预注册 comparisons 中声明的模式: "
            + ", ".join(unexpected_modes)
            + "；这些单元只能作为探索性分析，不能混入确证结论"
        )

    declared_tree = payload.get("frozen_source_tree_sha256")
    declared_script = payload.get("frozen_script_sha256")
    for row, mode, seed, _deterministic in row_entries:
        label = str(row.get("run") or row.get("path") or "<unknown>")
        record = row.get("preregistration_record")
        if not isinstance(record, dict):
            if row.get("execution_status") == "failed":
                advisories.append(
                    f"失败运行 {label} 没有预注册落盘记录：只能按失败标记计入覆盖，不能作为证据"
                )
            else:
                prereg_mismatches.append(
                    {
                        "run": label,
                        "field": "preregistration_record",
                        "declared": "present",
                        "actual": None,
                    }
                )
            continue
        record_study = record.get("study_id")
        if record_study is not None and str(record_study) != str(study_id):
            prereg_mismatches.append(
                {
                    "run": label,
                    "field": "study_id",
                    "declared": study_id,
                    "actual": record_study,
                }
            )
        record_file = record.get("file_sha256")
        if file_sha256 is not None and (
            not isinstance(record_file, str) or record_file.lower() != file_sha256.lower()
        ):
            prereg_mismatches.append(
                {
                    "run": label,
                    "field": "file_sha256",
                    "declared": file_sha256,
                    "actual": record_file,
                }
            )
        record_mode = record.get("run_mode")
        if record_mode is not None and str(record_mode) != mode:
            prereg_mismatches.append(
                {
                    "run": label,
                    "field": "run_mode",
                    "declared": mode,
                    "actual": record_mode,
                }
            )
        record_seed = _coverage_seed(record.get("run_seed"))
        if record_seed is not None and seed is not None and record_seed != seed:
            prereg_mismatches.append(
                {
                    "run": label,
                    "field": "run_seed",
                    "declared": seed,
                    "actual": record_seed,
                }
            )
        provenance = row.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        for field, declared in (
            ("source_tree_sha256", declared_tree),
            ("script_sha256", declared_script),
        ):
            if declared is None:
                continue
            actual = provenance.get(field)
            if not isinstance(actual, str):
                advisories.append(
                    f"运行 {label} 缺少 {field}：无法核对它是否运行在预注册冻结的代码上"
                )
            elif actual.lower() != str(declared).lower():
                prereg_mismatches.append(
                    {
                        "run": label,
                        "field": field,
                        "declared": declared,
                        "actual": actual,
                    }
                )

    if prereg_mismatches:
        errors.append(
            f"{len(prereg_mismatches)} 处运行记录与预注册不一致："
            "分析集合混入了未按同一预注册启动的运行"
        )

    data = payload.get("data")
    if not isinstance(data, dict):
        errors.append("预注册文件缺少 data 对象：无法核对数据协议")
    else:
        declared_sha = data.get("sha256")
        declared_policy = data.get("split_policy")
        # 未声明 group_separator 等价于「不使用群组切分」；
        # 与 preregistration_data_error 的口径保持一致，否则
        # 预注册后补加 --group-separator 的运行会绕过覆盖核对。
        declared_group = data.get("group_separator")
        declared_cleaning = data.get("cleaning")
        if not isinstance(declared_cleaning, dict):
            declared_cleaning = {}
        alias_values = {
            bool(declared_cleaning[key])
            for key in _CLEAN_AGAINST_TEST_ALIASES
            if key in declared_cleaning
        }
        declared_clean_effective = next(iter(alias_values)) if alias_values else False
        for row, _mode, _seed, _deterministic in row_entries:
            label = str(row.get("run") or row.get("path") or "<unknown>")
            protocol = row.get("protocol")
            if not isinstance(protocol, dict):
                protocol = {}
            actual_sha = protocol.get("data_sha256")
            if (
                not isinstance(actual_sha, str)
                or not isinstance(declared_sha, str)
                or actual_sha.lower() != declared_sha.lower()
            ):
                data_mismatches.append(
                    {
                        "run": label,
                        "field": "data_sha256",
                        "declared": declared_sha,
                        "actual": actual_sha,
                    }
                )
            actual_policy = protocol.get("split_policy")
            if str(actual_policy) != str(declared_policy):
                data_mismatches.append(
                    {
                        "run": label,
                        "field": "split_policy",
                        "declared": declared_policy,
                        "actual": actual_policy,
                    }
                )
            for key in ("val_fraction", "test_fraction"):
                if not _coverage_float_equal(protocol.get(key), data.get(key)):
                    data_mismatches.append(
                        {
                            "run": label,
                            "field": key,
                            "declared": data.get(key),
                            "actual": protocol.get(key),
                        }
                    )
            actual_group = protocol.get("group_separator")
            try:
                declared_bytes = (
                    None if declared_group is None else parse_group_separator(str(declared_group))
                )
                actual_bytes = (
                    None if actual_group is None else parse_group_separator(str(actual_group))
                )
            except ValueError:
                declared_bytes = object()
                actual_bytes = object()
            if declared_bytes != actual_bytes:
                data_mismatches.append(
                    {
                        "run": label,
                        "field": "group_separator",
                        "declared": declared_group,
                        "actual": actual_group,
                    }
                )
            for key in _PREREGISTRATION_CLEANING_BOOL_KEYS:
                if key in _CLEAN_AGAINST_TEST_ALIASES:
                    continue
                expected = bool(declared_cleaning.get(key, False))
                actual = bool(protocol.get(key, False))
                if actual != expected:
                    data_mismatches.append(
                        {
                            "run": label,
                            "field": "cleaning." + key,
                            "declared": expected,
                            "actual": actual,
                        }
                    )
            actual_clean_effective = bool(
                protocol.get("clean_train_against_test", False)
                or protocol.get("allow_eval_content_for_cleaning", False)
            )
            if actual_clean_effective != declared_clean_effective:
                data_mismatches.append(
                    {
                        "run": label,
                        "field": ("cleaning.clean_train_against_test"),
                        "declared": declared_clean_effective,
                        "actual": actual_clean_effective,
                    }
                )
            for key, default in (
                (
                    "near_duplicate_threshold",
                    _NEAR_DUP_DEFAULT_THRESHOLD,
                ),
                (
                    "near_duplicate_shingle_bytes",
                    _NEAR_DUP_DEFAULT_SHINGLE_BYTES,
                ),
            ):
                expected = declared_cleaning.get(key, default)
                actual = protocol.get(key, default)
                if not _coverage_float_equal(actual, expected):
                    data_mismatches.append(
                        {
                            "run": label,
                            "field": "cleaning." + key,
                            "declared": expected,
                            "actual": actual,
                        }
                    )
            # 方法论审计扩展的冻结口径：与训练入口
            # preregistration_methodology_extensions_error 同一口径
            # （canonical 键未声明按默认核对；种子只在置换标定
            # 启用时核对，margin 只在近重复扩展启用时核对，
            # resplit_seed 只在重切分启用时核对——特性是否启用按
            # 运行 protocol 的生效取值判定；time_order_manifest_used
            # 是派生键，只在预注册声明时核对），否则旧版本训练
            # 入口漏核对的运行会在分析期被静默放行。
            declared_methodology = data.get("methodology_extensions")
            if declared_methodology is None:
                declared_methodology = {}
            if not isinstance(declared_methodology, dict):
                data_mismatches.append(
                    {
                        "run": label,
                        "field": "methodology_extensions",
                        "declared": declared_methodology,
                        "actual": None,
                    }
                )
                declared_methodology = {}
            for key in sorted(
                set(declared_methodology)
                - set(_DATA_METHODOLOGY_SETTING_DEFAULTS)
                - {"time_order_manifest_used"}
            ):
                data_mismatches.append(
                    {
                        "run": label,
                        "field": ("methodology_extensions." + key),
                        "declared": declared_methodology.get(key),
                        "actual": None,
                    }
                )
            for key, default in _DATA_METHODOLOGY_SETTING_DEFAULTS.items():
                if key == "shift_null_seed" and not (
                    _coverage_seed(protocol.get("shift_null_permutations")) or 0
                ):
                    # 覆盖核对审计的是可能被手工篡改的运行
                    # protocol：list/dict 型损坏值没有 int() 可用，
                    # 与其它字段一样宽松折叠为 0（该 key 不核对），
                    # 不让原生异常炸掉整份覆盖核对。
                    continue
                if key == ("near_dup_sensitivity_margin") and not (
                    protocol.get("near_dup_threshold_sensitivity")
                    or protocol.get("near_dup_containment_audit")
                ):
                    continue
                resplit_count = _coverage_seed(protocol.get("resplit_count")) or 0
                if key == "resplit_seed" and resplit_count < 2:
                    # 重切分未启用（次数 < 2）时 resplit_seed 不参与任何
                    # 计算；损坏的 resplit_count 同样宽松折叠为 0。
                    continue
                expected = declared_methodology.get(key, default)
                actual = protocol.get(key, default)
                if isinstance(default, float):
                    same = _coverage_float_equal(actual, expected)
                else:
                    same = actual == expected
                if not same:
                    data_mismatches.append(
                        {
                            "run": label,
                            "field": ("methodology_extensions." + key),
                            "declared": expected,
                            "actual": actual,
                        }
                    )
            if "time_order_manifest_used" in (declared_methodology):
                expected_used = bool(declared_methodology["time_order_manifest_used"])
                actual_used = bool(protocol.get("time_order_manifest_used"))
                if expected_used != actual_used:
                    data_mismatches.append(
                        {
                            "run": label,
                            "field": ("methodology_extensions.time_order_manifest_used"),
                            "declared": expected_used,
                            "actual": actual_used,
                        }
                    )
        if data_mismatches:
            errors.append(
                f"{len(data_mismatches)} 处运行数据协议与预注册不一致："
                "分析集不是预注册冻结的数据切分"
            )

    declared_metric = payload.get("primary_metric")
    metric_check = {
        "declared": declared_metric,
        "analyzed": metric,
        "ok": (metric is None or str(metric) == str(declared_metric)),
    }
    if not metric_check["ok"]:
        errors.append(
            f"分析指标 {metric} 与预注册主指标 "
            f"{declared_metric} 不一致：确证结论只能按预注册"
            "指标判定，换指标需重新预注册"
        )

    declared_baseline = payload.get("baseline_mode")
    baseline_check = {
        "declared": declared_baseline,
        "analyzed": baseline_mode,
        "ok": (baseline_mode is not None and str(baseline_mode) == str(declared_baseline)),
    }
    if baseline_mode is None:
        errors.append("无法从分析中确定对照基线：预注册覆盖核对要求明确的分析基线")
    elif not baseline_check["ok"]:
        errors.append(
            f"分析基线 {baseline_mode} 与预注册基线 "
            f"{declared_baseline} 不一致：事后更换对照臂会"
            "改变所有对比的方向与显著性"
        )

    declared_common_step = payload.get("common_step")
    common_step_check = {
        "declared": declared_common_step,
        "analyzed": common_step,
        "data_dependent": bool(common_step_data_dependent),
        "ok": (
            not common_step_data_dependent
            and common_step is not None
            and _coverage_float_equal(common_step, declared_common_step)
        ),
    }
    if common_step_data_dependent:
        errors.append(
            "分析共同步数仍由数据决定：预注册要求固定在 "
            f"{declared_common_step} 步，必须显式用 "
            "--common-step 指定预注册步数"
        )
    elif common_step is None:
        errors.append("分析没有固定共同步数：无法在预注册的比较点上判定结论")
    elif not common_step_check["ok"]:
        errors.append(
            f"分析共同步数 {common_step} 与预注册 "
            f"{declared_common_step} 不一致：跨运行比较点"
            "被事后移动"
        )

    # 与结构检查同口径：等价界可声明在顶层或 power 块。
    _declared_power_block = payload.get("power")
    declared_margin = payload.get("equivalence_margin")
    if declared_margin is None and isinstance(_declared_power_block, dict):
        declared_margin = _declared_power_block.get("equivalence_margin")
    margin_check = {
        "declared": declared_margin,
        "analyzed": equivalence_margin,
        "ok": True,
    }
    if declared_margin is not None:
        margin_check["ok"] = equivalence_margin is not None and _coverage_float_equal(
            equivalence_margin, declared_margin
        )
        if equivalence_margin is None:
            errors.append(
                "预注册声明了等价界 "
                f"{declared_margin}，但分析未设置等价界："
                "无法判断「无实质差异」是否成立"
            )
        elif not margin_check["ok"]:
            errors.append(
                f"分析等价界 {equivalence_margin} 与预注册 "
                f"{declared_margin} 不一致：看到数据后放宽"
                "等价界可以制造等价结论"
            )
    elif equivalence_margin is not None:
        advisories.append(
            "分析设置了预注册未声明的等价界 "
            f"{equivalence_margin}：TOST 等价结论属于事后"
            "分析，不能作为确证证据"
        )

    # 序贯检验边界形状：预注册声明后，分析期使用的形状必须
    # 一致。声明了却没运行序贯校正时只提示（与
    # interim_look_steps 的声明性口径一致），但不能把「没
    # 校正」说成「按声明边界校正过」。
    declared_boundary: object = None
    declared_stopping = payload.get("stopping_rules")
    if isinstance(declared_stopping, dict):
        declared_boundary = declared_stopping.get("boundary_shape")
    boundary_check = {
        "declared": declared_boundary,
        "analyzed": sequential_boundary,
        "ok": True,
    }
    if declared_boundary is not None:
        if sequential_boundary is None:
            advisories.append(
                "预注册声明了序贯检验边界形状 "
                f"stopping_rules.boundary_shape={declared_boundary}，"
                "但本轮分析未运行 --sequential-testing："
                "无法核对中期结论是否按声明边界做了 α 花费校正"
            )
        elif str(sequential_boundary) != str(declared_boundary):
            boundary_check["ok"] = False
            errors.append(
                f"分析序贯边界 {sequential_boundary} 与预注册 "
                f"stopping_rules.boundary_shape={declared_boundary}"
                " 不一致：看到结果后换更容易通过的边界形状，"
                "等价于用 α 花费公式挑选 p 值"
            )
    elif sequential_boundary is not None:
        advisories.append(
            "分析使用了预注册未声明的序贯边界形状 "
            f"{sequential_boundary}：边界形状属于事后选择，"
            "序贯校正后的结论只能作为探索性证据"
        )

    # 研究者自由度登记（analysis_degrees_of_freedom）：结构校验
    # 只保证声明本身合法；分析期必须把可表达的声明落成核对。
    # 当前可核对的是 declared_metrics（分析指标必须属于允许集合）
    # 与 declared_comparisons（声明的确认性对比必须在 comparisons
    # 中声明且分析集合覆盖其两臂）。window_policy /
    # exclusion_policy / subgroup_analysis 尚无分析期执行点，
    # 如实写入 not_enforced，不把「已声明」冒充成「已核对」。
    adof = payload.get("analysis_degrees_of_freedom")
    adof_check: Dict[str, object] = {
        "declared": isinstance(adof, dict),
        "declared_metrics": [],
        "declared_comparisons": [],
        "metric_declared": None,
        "declared_comparisons_in_comparisons": None,
        "declared_comparisons_missing_arms": [],
        "analyzed_comparisons_not_declared": [],
        "enforced": [],
        "not_enforced": ["window_policy", "exclusion_policy", "subgroup_analysis"],
    }
    if isinstance(adof, dict):
        raw_declared_metrics = adof.get("declared_metrics")
        if isinstance(raw_declared_metrics, list):
            declared_metrics = [
                str(item)
                for item in raw_declared_metrics
                if isinstance(item, str) and item
            ]
            adof_check["declared_metrics"] = declared_metrics
            if declared_metrics:
                adof_check["enforced"].append("declared_metrics")
                if metric is not None:
                    metric_declared = str(metric) in set(declared_metrics)
                    adof_check["metric_declared"] = metric_declared
                    if not metric_declared:
                        errors.append(
                            f"分析指标 {metric} 不在预注册 "
                            "analysis_degrees_of_freedom.declared_metrics="
                            f"{declared_metrics} 中：超出声明集合的指标只能作"
                            "探索性证据，不能作为确证判定指标"
                        )
        raw_declared_comparisons = adof.get("declared_comparisons")
        if isinstance(raw_declared_comparisons, list):
            declared_adof_pairs: List[List[str]] = []
            malformed_pairs: List[object] = []
            for pair in raw_declared_comparisons:
                if (
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2
                    and all(isinstance(arm, str) and arm for arm in pair)
                ):
                    declared_adof_pairs.append([str(pair[0]), str(pair[1])])
                else:
                    malformed_pairs.append(pair)
            adof_check["declared_comparisons"] = declared_adof_pairs
            if malformed_pairs:
                errors.append(
                    "analysis_degrees_of_freedom.declared_comparisons 含"
                    "格式非法的条目: " + repr(malformed_pairs)
                )
            if declared_adof_pairs:
                adof_check["enforced"].append("declared_comparisons")
                declared_pair_keys = {tuple(sorted(pair)) for pair in declared_pairs}
                adof_pair_keys = {tuple(sorted(pair)) for pair in declared_adof_pairs}
                declared_pair_display = {
                    tuple(sorted(pair)): pair for pair in declared_pairs
                }
                adof_pair_display = {
                    tuple(sorted(pair)): pair for pair in declared_adof_pairs
                }
                in_comparisons = adof_pair_keys <= declared_pair_keys
                adof_check["declared_comparisons_in_comparisons"] = in_comparisons
                if not in_comparisons:
                    undeclared_pairs = sorted(adof_pair_keys - declared_pair_keys)
                    undeclared_text = ", ".join(
                        f"{adof_pair_display.get(key, key)[0]}→"
                        f"{adof_pair_display.get(key, key)[1]}"
                        for key in undeclared_pairs
                    )
                    errors.append(
                        "预注册 analysis_degrees_of_freedom.declared_comparisons "
                        "含未在 comparisons 中声明的对比: "
                        + undeclared_text
                    )
                missing_pairs = [
                    pair
                    for pair in declared_adof_pairs
                    if any(arm not in present_modes for arm in pair)
                ]
                adof_check["declared_comparisons_missing_arms"] = missing_pairs
                if missing_pairs:
                    errors.append(
                        "分析集合缺少 analysis_degrees_of_freedom.declared_comparisons "
                        "声明的确认性对比: "
                        + ", ".join(f"{a}→{b}" for a, b in missing_pairs)
                    )
                # declared_comparisons 是确认性子集而非全部可能对比：
                # 分析中额外出现的对比只能作为探索性证据，这里只给
                # 提示，不把合法探索性对比判成覆盖失败。
                analyzed_pair_keys = {
                    tuple(sorted((str(first), str(second))))
                    for first in present_modes
                    for second in present_modes
                    if first != second
                } & {
                    tuple(sorted((str(pair[0]), str(pair[1]))))
                    for pair in declared_pairs
                }
                undeclared_analyzed = sorted(analyzed_pair_keys - adof_pair_keys)
                adof_check["analyzed_comparisons_not_declared"] = [
                    list(pair) for pair in undeclared_analyzed
                ]
                if undeclared_analyzed:
                    analyzed_text = ", ".join(
                        f"{declared_pair_display.get(key, key)[0]}→"
                        f"{declared_pair_display.get(key, key)[1]}"
                        for key in undeclared_analyzed
                    )
                    advisories.append(
                        "分析包含未在 "
                        "analysis_degrees_of_freedom.declared_comparisons 中"
                        "列出的对比: " + analyzed_text
                        + "；不在声明集合内的对比只能作为探索性证据"
                    )

    failed_runs = sum(
        1
        for row, _mode, _seed, _deterministic in row_entries
        if row.get("execution_status") == "failed"
    )
    return {
        "schema": "smelt-isr/preregistration-coverage/v1",
        "study_id": study_id,
        "preregistration_file_sha256": file_sha256,
        "declared_comparisons": declared_pairs,
        "declared_modes": declared_modes,
        "declared_seeds": declared_seeds,
        "analyzed_modes": sorted(present_modes),
        "analyzed_seed_cells": {
            mode: sorted(seeds) for mode, seeds in sorted(seeds_by_mode.items())
        },
        "n_runs": len(rows),
        "n_failed_runs": failed_runs,
        "missing_comparisons": missing_comparisons,
        "missing_seed_cells": missing_seed_cells,
        "extra_seed_cells": extra_seed_cells,
        "unexpected_modes": unexpected_modes,
        "preregistration_mismatches": prereg_mismatches,
        "data_mismatches": data_mismatches,
        "metric_check": metric_check,
        "baseline_check": baseline_check,
        "common_step_check": common_step_check,
        "equivalence_margin_check": margin_check,
        "sequential_boundary_check": boundary_check,
        "analysis_degrees_of_freedom_check": adof_check,
        "ok": not errors,
        "errors": errors,
        "advisories": advisories,
    }


def print_preregistration_analysis_coverage(
    coverage: Dict[str, object],
) -> None:
    """打印预注册分析覆盖核对结果。"""
    study_id = coverage.get("study_id")
    digest = coverage.get("preregistration_file_sha256")
    digest_text = str(digest)[:12] + "..." if isinstance(digest, str) else "NA"
    print(f"[prereg-coverage] 预注册分析覆盖核对（study_id={study_id}，file_sha256={digest_text}）")
    declared_comparisons = coverage.get("declared_comparisons") or []
    declared_modes = coverage.get("declared_modes")
    declared_seeds = coverage.get("declared_seeds")
    analyzed_modes = coverage.get("analyzed_modes")
    print(
        "  声明: "
        f"{len(declared_comparisons)} 个对比，"
        f"模式={declared_modes}，"
        f"种子={declared_seeds}；"
        f"分析: {coverage.get('n_runs')} 个运行，"
        f"模式={analyzed_modes}，"
        f"失败={coverage.get('n_failed_runs')}"
    )
    for message in coverage.get("errors") or []:
        print("  [fail] " + str(message))
    for message in coverage.get("advisories") or []:
        print("  [warn] " + str(message))
    if coverage.get("ok") is True:
        boundary_check = coverage.get("sequential_boundary_check")
        boundary_note = ""
        if isinstance(boundary_check, dict):
            declared = boundary_check.get("declared")
            analyzed = boundary_check.get("analyzed")
            if declared is not None:
                boundary_note = f"；序贯边界={analyzed}（预注册 {declared}）"
        print(
            "  OK：分析集合覆盖预注册的全部对比、种子单元与"
            "数据/指标/基线/共同步数/等价界" + boundary_note
        )
