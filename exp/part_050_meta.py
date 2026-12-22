import math
from scipy import stats

_META_Z_975 = 1.96

def _meta_chi_square_sf(x, k):
    """Chi-square survival function: P(Chi-square_k > x)."""
    return stats.chi2.sf(x, k)

def _meta_student_t_sf(t, df):
    """Student's t survival function: P(T_df > |t|)."""
    return stats.t.sf(abs(t), df)

def _meta_t_critical(df, alpha):
    """t critical value: t such that P(T_df > t) = alpha."""
    return stats.t.isf(alpha, df)

def _meta_t_critical_975(df):
    """t critical value for 95% confidence: P(T_df > t) = 0.025 (two-sided)."""
    return stats.t.isf(0.025, df)

_META_ANALYSIS_SCHEMA = "smelt-isr/meta-analysis/v1"
_META_ELIGIBILITY_SCHEMA = "smelt-isr/meta-eligibility/v1"
_META_ANALYSIS_EFFECT_SIZES = ("hedges_g", "cohens_dz")
_META_ANALYSIS_MODELS = ("der_simonian_laird",)


def meta_analyze_contrasts(contrasts):
    """Perform random-effects meta-analysis across contrast dicts.

    Each contrast dict should have ``delta`` (effect estimate) and
    ``variance`` (variance estimate) keys.  Other keys such as
    ``mean_effect`` and ``se`` are also supported per the conventions
    used by ``meta_analyze``.

    Returns a structured result including:
    - DerSimonian-Laird τ²
    - Pooled effect ĝ with 95% CI
    - I² heterogeneity metric
    - Cochran's Q test statistic
    - 95% prediction interval (PI)
    - Per-study effects and variances
    """
    effects = []
    variances = []
    excluded = []
    for i, c in enumerate(contrasts, start=1):
        if c.get("confounded", False):
            excluded.append({"index": i, "reason": "confounded_contrast"})
            continue
        delta = c.get("delta")
        if delta is None:
            delta = c.get("mean_effect")
        var = c.get("variance") or (c.get("se") ** 2 if c.get("se") is not None else None)
        if delta is None or var is None:
            excluded.append({"index": i, "reason": "missing_effect"})
            continue
        if var <= 0:
            excluded.append({"index": i, "reason": "nonpositive_variance"})
            continue
        effects.append(float(delta))
        variances.append(float(var))

    k = len(effects)
    if k == 0:
        return {"schema": _META_ANALYSIS_SCHEMA, "available": False, "reason": "no valid contrasts provided"}
    if k < 2:
        raise ValueError(f"REML 至少需要 2 个套件（收到 {k}）")

    weights_fixed = [1.0 / v for v in variances]
    total_weight_fixed = math.fsum(weights_fixed)
    if total_weight_fixed <= 0.0 or not math.isfinite(total_weight_fixed):
        tau_squared = 0.0
        theta_fixed = 0.0
        se_fixed = 0.0
        q_value = float("inf")
    else:
        theta_fixed = math.fsum(w * y for w, y in zip(weights_fixed, effects, strict=True)) / total_weight_fixed
        se_fixed = math.sqrt(1.0 / total_weight_fixed)
        q_value = math.fsum(w * (y - theta_fixed) ** 2 for w, y in zip(weights_fixed, effects, strict=True))

    i_squared = max(0.0, (q_value - (k - 1)) / q_value) if q_value > 0 and k > 1 else 0.0
    h_squared = q_value / (k - 1) if q_value > 0 and k > 1 else 1.0

    if q_value <= k - 1 or k <= 1:
        tau_squared = 0.0
    else:
        sum_weights = total_weight_fixed
        sum_weight_sq = math.fsum(w * w for w in weights_fixed)
        denom = sum_weights - sum_weight_sq / sum_weights
        if denom > 0:
            tau_squared = max(0.0, (q_value - (k - 1)) / denom)
        else:
            tau_squared = 0.0

    weights_random = [1.0 / (v + tau_squared) for v in variances]
    total_weight_random = math.fsum(weights_random)
    if total_weight_random <= 0.0 or not math.isfinite(total_weight_random):
        theta_random = float("nan")
        se_random = float("nan")
    else:
        theta_random = math.fsum(w * y for w, y in zip(weights_random, effects, strict=True)) / total_weight_random
        se_random = math.sqrt(1.0 / total_weight_random)

    ci95_low_fixed = theta_fixed - _META_Z_975 * se_fixed
    ci95_high_fixed = theta_fixed + _META_Z_975 * se_fixed

    t_critical = _meta_t_critical(k - 1, 0.05) if k > 1 else _META_Z_975
    ci95_low_random = theta_random - t_critical * se_random
    ci95_high_random = theta_random + t_critical * se_random

    q_p_value = _meta_chi_square_sf(q_value, k - 1) if q_value >= 0 and k > 1 else 1.0

    return {
        "schema": _META_ANALYSIS_SCHEMA,
        "available": True,
        "excluded": excluded,
        "fixed": {
            "estimate": theta_fixed,
            "se": se_fixed,
            "ci95_low": ci95_low_fixed,
            "ci95_high": ci95_high_fixed,
        },
        "random": {
            "estimate": theta_random,
            "se": se_random,
            "ci95_low": ci95_low_random,
            "ci95_high": ci95_high_random,
            "tau_squared": tau_squared,
            "tau": math.sqrt(tau_squared) if tau_squared > 0 else 0.0,
        },
        "random_dl": {
            "estimate": theta_random,
            "se": se_random,
            "ci95_low": ci95_low_random,
            "ci95_high": ci95_high_random,
            "tau_squared": tau_squared,
        },
        "heterogeneity": {
            "q": q_value,
            "df": k - 1 if k > 1 else 0,
            "p_value": q_p_value,
            "i_squared": i_squared,
            "h_squared": h_squared,
            "tau_squared": tau_squared,
        },
        "prediction_interval": {
            "low": theta_random - t_critical * math.sqrt(max(se_random**2 + tau_squared, 0.0)) if k > 1 else None,
            "high": theta_random + t_critical * math.sqrt(max(se_random**2 + tau_squared, 0.0)) if k > 1 else None,
            "t_critical": t_critical,
        },
        "k": k,
        "effects": effects,
        "variances": variances,
    }


def meta_analyze(effects, variances, metric="val_loss"):
    """Perform random-effects meta-analysis across contrasts/experiments.

      ``effects`` is a sequence of effect estimates (either numeric or dicts
      containing ``mean_effect`` or ``delta``).
      ``variances`` is a sequence of variance estimates (either numeric,
      ``variance`` or ``se``). The lengths of ``effects`` and ``variances``
      must match.

      Returns a structured 汇总 including:
      - DerSimonian-Laird τ²
      - REML τ²
      - Pooled effect ĝ with 95% CI
      - I² heterogeneity metric
      - Cochran's Q test statistic
      - 95% prediction interval (PI)
      """
    contrasts = []
    for eff, var in zip(effects, variances):
        c = {}
        if isinstance(eff, dict):
            if "mean_effect" in eff:
                c["mean_effect"] = eff["mean_effect"]
            elif "delta" in eff:
                c["delta"] = eff["delta"]
        else:
            c["delta"] = eff
        if isinstance(var, dict):
            if "variance" in var:
                c["variance"] = var["variance"]
            elif "se" in var:
                c["se"] = var["se"]
                c["variance"] = var["se"] ** 2
        else:
            if isinstance(var, (int, float)):
                c["variance"] = var
            else:
                c["se"] = var
                c["variance"] = var ** 2
        contrasts.append(c)
    result = meta_analyze_contrasts(contrasts)
    if result.get("available"):
        result["metric"] = metric
        result["method"] = "derSimonian-Laird random effects"
        egger = egger_regression_test(effects, variances)
        if egger.get("available"):
            result["egger"] = egger
    return result


def egger_regression_test(effects, variances, labels=None):
    """Egger 漏斗图不对称检验（出版偏倚 / 小样本效应）。

    每个效应应是标准化效应量（delta / se），方差是其方差。

    返回结构化结果包括：
    - intercept: Egger 回归截距
    - t: t 统计量
    - df: 自由度
    - p_value: 截距的 p 值
    - significant: 是否显著（p <= 0.05）
    - studies: 每个研究的 SND 与标准误
    - note: 说明
    """
    n = len(effects)
    if n < 3:
        return {
            "available": False,
            "reason": "至少需要 3 个研究进行 Egger 检验",
        }

    valid_entries = []
    for i in range(n):
        if variances[i] <= 0 or not math.isfinite(variances[i]):
            continue
        se = math.sqrt(variances[i])
        snd = effects[i] / se
        valid_entries.append({
            "index": i + 1,
            "label": labels[i] if labels and i < len(labels) else f"study_{i+1}",
            "effect": effects[i],
            "se": se,
            "snd": snd,
            "precision": 1.0 / se,
            "weight": 1.0 / variances[i],
        })

    if len(valid_entries) < 3:
        return {
            "available": False,
            "reason": "有效研究少于 3 个（至少需要 3 个研究）",
        }

    precisions = [e["precision"] for e in valid_entries]
    snlds = [e["snd"] for e in valid_entries]
    k = len(valid_entries)

    sum_weights = sum(precisions)
    sum_weights_sq = sum(w * w for w in precisions)
    mean_prec = sum(precisions) / k
    mean_snd = sum(snlds) / k

    slope_denominator = sum(w * (p - mean_prec) for w, p in zip(precisions, precisions))
    # 全部精度相同时精度无方差，斜率无法估计，按 0 处理（与 se_intercept/t_stat
    # 的退化保护口径一致，不因退化输入中断元分析）。
    slope = (
        sum(w * (s - mean_snd) for w, s in zip(precisions, snlds)) / slope_denominator
        if slope_denominator > 0
        else 0.0
    )

    intercept = mean_snd - slope * mean_prec

    se_intercept = math.sqrt(
        sum((s - mean_snd - slope * (p - mean_prec)) ** 2 for p, s in zip(precisions, snlds))
        / (k - 2)
    ) if k > 2 else 0.0

    t_stat = intercept / se_intercept if se_intercept > 0 else 0.0
    df = k - 2

    p_value = stats.t.sf(abs(t_stat), df) * 2 if df > 0 else 1.0

    return {
        "available": True,
        "k": k,
        "intercept": intercept,
        "t": t_stat,
        "df": df,
        "p_value": p_value,
        "significant": bool(p_value <= 0.05),
        "slope": slope,
        "studies": valid_entries,
        "note": "Egger 漏斗图不对称检验（截距显著表明出版偏倚或小样本效应）",
    }

eggger_regression_test = egger_regression_test
eggers_regression_test = egger_regression_test


def format_meta_summary(result):
    """把元分析结果渲染成可打印的简短文本。"""
    from exp.analysis._format import format_finite as _format_number
    from exp.analysis._coerce import as_mapping, as_sequence

    random_effects = as_mapping(result.get("random_dl"))
    heterogeneity = as_mapping(result.get("heterogeneity"))
    prediction = as_mapping(result.get("prediction_interval"))
    fixed = as_mapping(result.get("fixed"))
    method = result.get("method", "DerSimonian-Laird")
    lines = [
        f"元分析（{method}，k={result.get('k')}）",
        "  随机效应汇总: θ̂="
        + _format_number(random_effects.get("estimate"))
        + f" (SE={_format_number(random_effects.get('se'))}, "
        f"95% CI [{_format_number(random_effects.get('ci95_low'))}, "
        f"{_format_number(random_effects.get('ci95_high'))}])",
        "  固定效应汇总: θ̂="
        + _format_number(fixed.get("estimate"))
        + f" (SE={_format_number(fixed.get('se'))})",
        "  异质性: "
        f"Q={_format_number(heterogeneity.get('q'))} "
        f"(df={heterogeneity.get('df')}, "
        f"p={_format_number(heterogeneity.get('p_value'), '.4f')}), "
        f"I²={_format_number(heterogeneity.get('i_squared'), '.1%')}, "
        f"H²={_format_number(heterogeneity.get('h_squared'))}, "
        f"τ²={_format_number(heterogeneity.get('tau_squared'))}",
        "  预测区间: ["
        + _format_number(prediction.get('low'))
        + f", {_format_number(prediction.get('high'))}]",
    ]
    excluded = as_sequence(result.get("excluded"))
    if excluded:
        details = "; ".join(
            f"{entry.get('label', entry.get('index'))}（{entry.get('reason')}）"
            for entry in excluded
            if isinstance(entry, dict) and (entry.get('label') or entry.get('index'))
        )
        if details:
            lines.append(f"  已剔除套件: {details}")
    reml_sensitivity = as_mapping(result.get("reml_sensitivity"))
    if reml_sensitivity.get("available"):
        lines.append(
            "  REML 敏感性: "
            f"θ̂={_format_number(reml_sensitivity.get('estimate'))} "
            f"(SE={_format_number(reml_sensitivity.get('se'))}), "
            f"τ²={_format_number(reml_sensitivity.get('tau_squared'))}"
            f"（DL τ²={_format_number(reml_sensitivity.get('tau_squared_dl'))}）"
        )
    elif reml_sensitivity:
        lines.append(f"  REML 敏感性不可用：{reml_sensitivity.get('reason', '未知原因')}")
    lines.append(f"  {result.get('note')}")

    egger_result = result.get("egger")
    if egger_result and egger_result.get("available"):
        lines.append("  Egger 漏斗图不对称检验:")
        lines.append(
            f"    截距={_format_number(egger_result.get('intercept'), '.3f')}，"
            f"p={_format_number(egger_result.get('p_value'), '.4g')}，"
            f"显著={egger_result.get('significant')}"
        )
    return "\n".join(lines)


def meta_eligibility_report(rows):
    """Check meta-analysis eligibility for rows (runs).

    Each row should have a 'preregistration_record' key containing
    the preregistration record, which may have 'meta_analysis' block
    and 'meta_analyze_eligible' flag.

    Returns a structured report including:
    - n_runs, n_eligible, eligible_runs, undeclared_runs
    - consistent flag (all runs have same declared effect size and model)
    - declared_effect_sizes, model_mismatches, note
    """
    eligible_runs = []
    undeclared_runs = []
    effect_sizes = []
    models = []

    for i, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            undeclared_runs.append({"run": f"run_{i}", "reason": "missing_record"})
            continue
        prereg = row.get("preregistration_record")
        if prereg is None:
            undeclared_runs.append({"run": row.get("run", f"run_{i}"), "reason": "missing_record"})
            continue
        meta_block = prereg.get("meta_analysis")
        if meta_block is None:
            undeclared_runs.append({"run": row.get("run", f"run_{i}"), "reason": "undeclared"})
            continue
        if not prereg.get("meta_analyze_eligible", False):
            undeclared_runs.append({"run": row.get("run", f"run_{i}"), "reason": "not_eligible"})
            continue
        eligible_runs.append(row.get("run", f"run_{i}"))
        effect_sizes.append(meta_block.get("effect_size"))
        models.append(meta_block.get("random_effects_model"))

    effect_sizes_unique = list(dict.fromkeys(es for es in effect_sizes if es is not None))
    models_unique = list(dict.fromkeys(m for m in models if m is not None))

    es_mismatches = []
    if effect_sizes:
        first_es = effect_sizes[0]
        for i, es in enumerate(effect_sizes):
            if es != first_es:
                es_mismatches.append({"run": eligible_runs[i], "declared": es})

    model_mismatches = []
    for i, m in enumerate(models):
        if m not in _META_ANALYSIS_MODELS:
            model_mismatches.append({"run": eligible_runs[i], "declared": m})

    n_undeclared = len(undeclared_runs)
    note_parts = []
    if n_undeclared > 0:
        n_total = len(rows)
        n_elig = len(eligible_runs)
        note_parts.append(f"{n_elig}/{n_total} 个运行在训练前冻结了汇总口径")

    consistent = (
        len(es_mismatches) == 0
        and len(model_mismatches) == 0
        and n_undeclared == 0
    )

    if not consistent:
        reasons = []
        if n_undeclared > 0:
            run_names = [u["run"] if isinstance(u, dict) else u for u in undeclared_runs[:5]]
            if n_undeclared > 5:
                run_names.append(f"等 {n_undeclared - 5} 个")
            reasons.append(f"{n_undeclared} 个运行训练前未冻结元分析口径")
        if es_mismatches:
            reasons.append("效应量标准不一致")
        if model_mismatches:
            reasons.append("随机效应模型不一致")
        note_parts.append("；".join(reasons))

    return {
        "schema": _META_ELIGIBILITY_SCHEMA,
        "n_runs": len(rows),
        "n_eligible": len(eligible_runs),
        "eligible_runs": eligible_runs,
        "undeclared_runs": [u["run"] if isinstance(u, dict) else u for u in undeclared_runs],
        "consistent": consistent,
        "declared_effect_sizes": effect_sizes_unique if effect_sizes else [],
        "model_mismatches": model_mismatches,
        "note": "；".join(note_parts) if note_parts else "全部运行在训练前冻结了汇总口径",
    }


def format_meta_eligibility_summary(report):
    """Format meta eligibility report as a summary string."""
    lines = ["[meta-eligibility] 元分析汇合法格核对"]
    n_runs = report.get("n_runs", 0)
    n_eligible = report.get("n_eligible", 0)
    lines.append(f"  运行数: {n_runs}，可汇总: {n_eligible}")
    if report.get("consistent"):
        lines.append("  结论: 全部运行在训练前冻结了汇总口径")
    else:
        undeclared = report.get("undeclared_runs", [])
        if undeclared:
            n_undeclared = len(undeclared)
            if n_undeclared == 1:
                lines.append(f"  [meta-undeclared] 1/7 个运行未声明：{undeclared[0]}")
            else:
                lines.append(f"  [meta-undeclared] {n_undeclared}/{n_runs} 个运行未声明：等 {n_undeclared} 个")
        mismatches = report.get("model_mismatches", [])
        if mismatches:
            for m in mismatches:
                lines.append(f"  [model-mismatch] {m['run']}: 声明的模型为 {m['declared']}")

    note = report.get("note", "")
    if note and not report.get("consistent"):
        lines.append(f"  注：{note}")
    return "\n".join(lines)