import math

from ._helpers import _finite_float

_META_Z_975 = 1.96


def _meta_variance_from_se(se: object) -> object:
    """由标准误安全构造方差；非数值/None/溢出返回 None。

    直接 `se ** 2` 在 se=None 或字符串时会抛 TypeError，损坏记录
    不应中断整份元分析：这里统一折叠成「缺失方差」，由上层剔除。
    """
    se_value = _finite_float(se)
    if se_value is None:
        return None
    variance = se_value * se_value
    return variance if math.isfinite(variance) else None


def _meta_lgamma(value):
    if value <= 0.0:
        raise ValueError("lgamma 参数必须为正")
    return math.lgamma(value)


def _meta_gamma_upper_regularized(shape, value):
    """正则化上不完全 Gamma 函数 Q(shape, value)（NR 算法，无 SciPy 依赖）。"""
    if shape <= 0.0 or value < 0.0:
        raise ValueError("gamma 参数非法")
    if value == 0.0:
        return 1.0
    if value < shape + 1.0:
        # 级数计算 P，再取补。
        total = 1.0 / shape
        term = total
        index = 1
        while index <= 1000:
            term *= value / (shape + index)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            index += 1
        p_value = total * math.exp(-value + shape * math.log(value) - _meta_lgamma(shape))
        return max(0.0, min(1.0, 1.0 - p_value))
    # 连分式计算 Q。
    tiny = 1e-300
    b_value = value + 1.0 - shape
    c_value = 1.0 / tiny
    d_value = 1.0 / b_value
    h_value = d_value
    for index in range(1, 1001):
        an = -index * (index - shape)
        b_value += 2.0
        d_value = an * d_value + b_value
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = b_value + an / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1.0 / d_value
        delta = d_value * c_value
        h_value *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q_value = math.exp(-value + shape * math.log(value) - _meta_lgamma(shape)) * h_value
    return max(0.0, min(1.0, q_value))


def _meta_betai(a_value, b_value, x_value):
    """正则化不完全 Beta 函数 I_x(a, b)（NR 算法）。"""
    if a_value <= 0.0 or b_value <= 0.0:
        raise ValueError("beta 参数必须为正")
    if x_value <= 0.0:
        return 0.0
    if x_value >= 1.0:
        return 1.0
    ln_beta = (
        _meta_lgamma(a_value + b_value)
        - _meta_lgamma(a_value)
        - _meta_lgamma(b_value)
    )
    front = math.exp(
        ln_beta + a_value * math.log(x_value) + b_value * math.log1p(-x_value)
    )
    if x_value < (a_value + 1.0) / (a_value + b_value + 2.0):
        return front * _meta_beta_continued(a_value, b_value, x_value) / a_value
    return 1.0 - front * _meta_beta_continued(b_value, a_value, 1.0 - x_value) / b_value


def _meta_beta_continued(a_value, b_value, x_value):
    """Lentz 连分式计算 betacf。"""
    tiny = 1e-300
    qab = a_value + b_value
    qap = a_value + 1.0
    qam = a_value - 1.0
    c_value = 1.0
    d_value = 1.0 - qab * x_value / qap
    if abs(d_value) < tiny:
        d_value = tiny
    d_value = 1.0 / d_value
    h_value = d_value
    for index in range(1, 301):
        m2 = 2 * index
        aa = index * (b_value - index) * x_value / ((qam + m2) * (a_value + m2))
        d_value = 1.0 + aa * d_value
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = 1.0 + aa / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1.0 / d_value
        h_value *= d_value * c_value
        aa = -(a_value + index) * (qab + index) * x_value / ((a_value + m2) * (qap + m2))
        d_value = 1.0 + aa * d_value
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = 1.0 + aa / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1.0 / d_value
        delta = d_value * c_value
        h_value *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h_value


def _meta_chi_square_sf(x, k):
    """Chi-square survival function: P(Chi-square_k > x)."""
    if not math.isfinite(x):
        return 0.0 if x > 0 else 1.0
    if k < 1:
        raise ValueError("卡方自由度必须 >= 1")
    if x <= 0.0:
        return 1.0
    return max(0.0, min(1.0, _meta_gamma_upper_regularized(0.5 * k, 0.5 * x)))


def _meta_student_t_sf(t, df):
    """Student's t survival function: P(T_df > |t|)."""
    if df < 1:
        raise ValueError("t 分布自由度必须 >= 1")
    x_value = df / (df + t * t)
    tail = 0.5 * _meta_betai(0.5 * df, 0.5, x_value)
    return max(0.0, min(1.0, tail))


def _meta_t_critical(df, alpha):
    """t critical value: t such that P(T_df > t) = alpha."""
    if df < 1:
        raise ValueError("t 分布自由度必须 >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha 必须在 (0, 1) 区间内")
    if alpha == 0.5:
        return 0.0
    # P(T > |t|) 随 |t| 单调递减；alpha > 0.5 时临界值为负，
    # 由对称性 P(T > -c) = 1 - P(T > c) 换算。
    target = alpha if alpha < 0.5 else 1.0 - alpha
    low = 0.0
    high = 1.0
    while _meta_student_t_sf(high, df) >= target:
        high *= 2.0
        if high > 1.0e300:
            raise ValueError("t 临界值在上界内未收敛")
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _meta_student_t_sf(middle, df) > target:
            low = middle
        else:
            high = middle
    critical = 0.5 * (low + high)
    return critical if alpha < 0.5 else -critical


def _meta_t_critical_975(df):
    """t critical value for 95% confidence: P(T_df > t) = 0.025 (two-sided)."""
    return _meta_t_critical(df, 0.025)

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
    - Egger 漏斗图不对称检验（纳入研究数 ≥3、效应/variance 有效且
      SND–精度非精确共线时；精确共线导致截距标准误为 0 时返回
      unavailable，不输出 p=1 的假证据）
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
        # 显式 variance（包括 0/负值）优先于 se 推导：旧的 `or` 会把
        # variance=0.0 当成缺失并改用 se，漏掉 nonpositive_variance
        # 的剔除。只有 variance 缺失时才用 se 的平方。
        var = c.get("variance")
        if var is None:
            se_value = c.get("se")
            if se_value is not None:
                var = _meta_variance_from_se(se_value)
        delta_value = _finite_float(delta) if delta is not None else None
        var_value = _finite_float(var) if var is not None else None
        if delta_value is None or var_value is None:
            excluded.append({"index": i, "reason": "missing_effect"})
            continue
        if var_value <= 0:
            excluded.append({"index": i, "reason": "nonpositive_variance"})
            continue
        effects.append(delta_value)
        variances.append(var_value)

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

    # 双侧 95% 区间需要 t_{0.975}（单侧尾部 0.025）；_meta_t_critical
    # 的 alpha 是单侧上尾概率，传 0.05 会得到 t_{0.95}（实际 90% 区间）。
    t_critical = _meta_t_critical_975(k - 1) if k > 1 else _META_Z_975
    ci95_low_random = theta_random - t_critical * se_random
    ci95_high_random = theta_random + t_critical * se_random

    q_p_value = _meta_chi_square_sf(q_value, k - 1) if q_value >= 0 and k > 1 else 1.0

    result = {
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
    # Egger 必须与 DL 汇总同口径：只使用上面真正纳入的研究（已剔除
    # confounded / 缺效应 / 非正方差），不能回读原始 contrasts。放在
    # 这里而不是仅放在 ``meta_analyze``：生产 ``--compare --meta-analysis``
    # 与 ``scripts/meta_sensitivity.py`` 都直接调用本函数，只有本函数
    # 计算 Egger，CLI/脚本报告才会真正带上出版偏倚检验。
    egger = egger_regression_test(
        list(result["effects"]),
        list(result["variances"]),
    )
    if egger.get("available"):
        result["egger"] = egger
    return result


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
    effect_list = list(effects)
    variance_list = list(variances)
    if len(effect_list) != len(variance_list):
        raise ValueError(
            f"effects 与 variances 长度必须一致（收到 {len(effect_list)} vs "
            f"{len(variance_list)}）：长度不一致会让 zip 静默截断套件，"
            "汇总结果与输入不一致"
        )
    contrasts = []
    for eff, var in zip(effect_list, variance_list, strict=True):
        c = {}
        if isinstance(eff, dict):
            if eff.get("confounded"):
                # 保留混杂标记：meta_analyze_contrasts 必须像接收
                # 原始对比记录一样把它剔除，不能因包装层而静默纳入。
                c["confounded"] = True
            if eff.get("mean_effect") is not None:
                c["mean_effect"] = eff["mean_effect"]
            elif eff.get("delta") is not None:
                c["delta"] = eff["delta"]
            elif "mean_effect" in eff:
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
                c["variance"] = _meta_variance_from_se(var["se"])
        else:
            if var is None:
                c["variance"] = None
            elif _finite_float(var) is not None:
                c["variance"] = var
            else:
                # 非数值/损坏方差：按缺失处理，不在这里抛 TypeError。
                c["variance"] = None
        contrasts.append(c)
    result = meta_analyze_contrasts(contrasts)
    if result.get("available"):
        result["metric"] = metric
        result["method"] = "derSimonian-Laird random effects"
        # Egger 已由 meta_analyze_contrasts 用纳入研究计算并写入
        # result["egger"]，这里不再重复计算，避免两处口径漂移。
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

    退化输入的处理：
    - 全部精度相同（斜率不可识别）保持既有约定：``available=True``、
      ``t=0``、``p=1``，不伪造显著性；
    - SND 与精度精确共线（残差方差≈0，截距标准误为 0）时，t 统计量
      无定义（无限大而非 0），返回 ``available=False``、
      ``reason="zero_residual_variance"``，避免把 ``p=1`` 当作
      「无不对称证据」呈现。
    """
    effect_values = list(effects)
    variance_values = list(variances)
    n = len(effect_values)
    if n < 3:
        return {
            "available": False,
            "reason": "至少需要 3 个研究进行 Egger 检验",
        }

    valid_entries = []
    for i in range(n):
        effect_value = _finite_float(effect_values[i])
        variance_value = (
            _finite_float(variance_values[i]) if i < len(variance_values) else None
        )
        if effect_value is None or variance_value is None or variance_value <= 0:
            continue
        se = math.sqrt(variance_value)
        if se <= 0.0 or not math.isfinite(se):
            continue
        snd = effect_value / se
        if not math.isfinite(snd):
            continue
        valid_entries.append({
            "index": i + 1,
            "label": labels[i] if labels and i < len(labels) else f"study_{i+1}",
            "effect": effect_value,
            "se": se,
            "snd": snd,
            "precision": 1.0 / se,
            "weight": 1.0 / variance_value,
        })

    if len(valid_entries) < 3:
        return {
            "available": False,
            "reason": "有效研究少于 3 个（至少需要 3 个研究）",
        }

    precisions = [e["precision"] for e in valid_entries]
    snlds = [e["snd"] for e in valid_entries]
    k = len(valid_entries)

    # 经典 Egger 回归是 SND 对精度的**不加权** OLS：逐研究的
    # ``weight`` 只作为记录随 studies 落盘，不进入斜率/截距。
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

    # 截距标准误必须是 OLS 截距的标准误，而不是残差标准差：
    # se(β₀) = σ̂·sqrt(1/k + p̄²/Σ(pᵢ−p̄)²)，σ̂² = RSS/(k−2)。
    # 只用 σ̂ 会漏掉 1/k + p̄²/Sxx 因子（精度均值越大、精度越集中，
    # 截距越不确定），t/p 随之系统性失真。Σ(pᵢ−p̄)² 即 slope_denominator。
    residual_variance = (
        sum((s - mean_snd - slope * (p - mean_prec)) ** 2 for p, s in zip(precisions, snlds))
        / (k - 2)
    ) if k > 2 else 0.0
    df = k - 2

    # 完美线性拟合（残差方差为 0，含浮点舍入量级）与「精度全相同」是
    # 两种不同的退化：前者 se_intercept = 0 意味着 t 无定义（无限大而非
    # 0），旧实现走 ``t=0`` 分支会把精确线性关系误报成 p=1、
    # significant=False，读起来像「没有不对称证据」。这里显式判为不可用；
    # 相对阈值同时覆盖 k>=5 时因浮点舍入残留 ~1e-31 残差方差的情形。
    snd_scale = max((abs(s) for s in snlds), default=0.0)
    residual_std = math.sqrt(max(residual_variance, 0.0))
    if slope_denominator > 0 and residual_std <= 1e-12 * snd_scale:
        return {
            "available": False,
            "reason": "zero_residual_variance",
            "k": k,
            "intercept": intercept,
            "slope": slope,
            # 保持 Egger 结果字段形状可读：t/p/significant 显式置空，
            # 而不是 0/1/False（后者会被误读为「检验完成且无证据」）。
            "t": None,
            "df": df,
            "p_value": None,
            "significant": None,
            "studies": valid_entries,
            "note": (
                "SND 与精度精确共线（残差方差≈0）：截距标准误为 0，Egger 截距"
                "检验退化，无法做显著性判定；不应把 p=1 解释为无不对称证据。"
            ),
        }

    if slope_denominator > 0:
        se_intercept = math.sqrt(
            residual_variance * (1.0 / k + mean_prec * mean_prec / slope_denominator)
        )
    else:
        # 全部精度相同：设计矩阵两列共线，截距与斜率不可分，截距
        # 标准误无定义；检验不可用（t=0），不伪造显著性。
        se_intercept = 0.0

    t_stat = intercept / se_intercept if se_intercept > 0 else 0.0

    p_value = _meta_student_t_sf(abs(t_stat), df) * 2 if df > 0 else 1.0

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
    method = result.get("method") or "DerSimonian-Laird"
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
    # meta_analyze_contrasts 的结果没有 note 键（或为 None）：不能无条件
    # 追加，否则 --compare 的 [meta] 小节会多打印一行 "None"。
    note = result.get("note")
    if isinstance(note, str) and note.strip():
        lines.append(f"  {note}")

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
        if not isinstance(prereg, dict):
            # 旧版/手工损坏记录可能把 preregistration_record 写成字符串或
            # 列表；直接 .get 会抛 AttributeError。按无效记录登记，
            # 不中断整份合资格核对。
            undeclared_runs.append({"run": row.get("run", f"run_{i}"), "reason": "invalid_record"})
            continue
        meta_block = prereg.get("meta_analysis")
        if meta_block is None:
            undeclared_runs.append({"run": row.get("run", f"run_{i}"), "reason": "undeclared"})
            continue
        if not isinstance(meta_block, dict):
            # 外层 record 合法但 meta_analysis 块损坏（如字符串）：按无效
            # 记录登记，而不是让 .get 抛 AttributeError。
            undeclared_runs.append({"run": row.get("run", f"run_{i}"), "reason": "invalid_record"})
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

    # 所有运行必须声明同一随机效应模型：白名单之外（schema 已拒绝，
    # 但手工/旧记录仍可能出现）或与首个声明不同的模型都算不一致。
    model_mismatches = []
    first_model = models[0] if models else None
    for i, m in enumerate(models):
        if m not in _META_ANALYSIS_MODELS or m != first_model:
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
        "declared_models": models_unique if models else [],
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
                lines.append(f"  [meta-undeclared] 1/{n_runs} 个运行未声明：{undeclared[0]}")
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
