import contextlib
import math

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import scipy.stats as st
except ImportError:
    st = None

_MIN_SAMPLES = 2
_OVERFLOW_THRESHOLD_HIGH = 1.0e150
_OVERFLOW_THRESHOLD_LOW = 1.0e-150
_WILCOXON_EXACT_THRESHOLD = 25


def _sample_std(values: list[float]) -> float | None:
    """样本标准差（n-1 分母）；溢出或非有限返回 None。"""
    n = len(values)
    if n < _MIN_SAMPLES:
        return None
    try:
        mean = sum(v / n for v in values)
    except OverflowError:
        return None
    max_abs = max(abs(x - mean) for x in values)
    if max_abs == 0.0:
        return 0.0

    result: float | None = None
    # 偏差幅度跨越溢出/下溢阈值时按 max_abs 缩放，避免平方溢出；
    # 缩放后再开方乘回。两个分支的算术路径保持独立，仅共享
    # 「try 求方差 → 校验有限 → suppress 开方」的守卫结构。
    scaled = max_abs > _OVERFLOW_THRESHOLD_HIGH or max_abs < _OVERFLOW_THRESHOLD_LOW
    scale = max_abs if scaled else None
    try:
        if scale is None:
            var = sum((x - mean) ** 2 for x in values) / (n - 1)
        else:
            var = sum(((x - mean) / scale) ** 2 for x in values) / (n - 1)
    except OverflowError:
        var = None
    if var is not None and math.isfinite(var) and var >= 0:
        with contextlib.suppress(OverflowError, ValueError):
            result = math.sqrt(var) if scale is None else math.sqrt(var) * scale

    return result


def _bootstrap_ci(
    values: list[float], replicates: int, alpha: float, stat_fn
) -> tuple[float, float] | None:
    """非参数 bootstrap 置信区间（百分位法）。

    返回 (low, high)。输入应已是配对差分或单样本统计量序列。
    """
    n = len(values)
    if n < _MIN_SAMPLES or replicates <= 0:
        return None
    rng = __import__("random").Random(0)
    stats = []
    for _ in range(replicates):
        sample = [rng.choice(values) for _ in range(n)]
        stats.append(stat_fn(sample))
    stats.sort()
    lo = int((alpha / 2) * replicates)
    hi = int((1 - alpha / 2) * replicates) - 1
    lo = max(0, min(lo, len(stats) - 1))
    hi = max(0, min(hi, len(stats) - 1))
    return (stats[lo], stats[hi])


def _trapezoid_mean(x: list[float], y: list[float]) -> float | None:
    """梯形积分求曲线下面积，再除以 x 跨度得到时均值。

    x, y 同长；x 严格单调递增；返回 None 表示无法计算。
    """
    if len(x) < _MIN_SAMPLES or len(x) != len(y):
        return None
    area = 0.0
    for i in range(len(x) - 1):
        dx = x[i + 1] - x[i]
        if dx <= 0:
            return None
        area += (y[i] + y[i + 1]) * 0.5 * dx
    span = x[-1] - x[0]
    if span <= 0:
        return None
    return area / span


def _common_step_interpolate(runs, target_step):
    """在共同步数 target_step 处对各运行的验证曲线做线性插值。

    runs: list of (steps, values)，steps 严格单调递增。
    返回 list of (run_idx, interpolated_value)；超出范围或无法插值的运行被跳过。
    """
    out = []
    for idx, (steps, values) in enumerate(runs):
        if not steps or not values or len(steps) != len(values):
            continue
        if target_step < steps[0] or target_step > steps[-1]:
            continue
        for i in range(len(steps) - 1):
            if steps[i] <= target_step <= steps[i + 1]:
                t = (target_step - steps[i]) / (steps[i + 1] - steps[i])
                val = values[i] + t * (values[i + 1] - values[i])
                out.append((idx, val))
                break
    return out


def _mean_diff_t_tail(mean_diff: float, se: float, df: float) -> tuple[float, float, float, float]:
    """由 (mean_diff, se, df) 组装线性效应四元组。

    se 退化为 0 时给出确定性边界：方向由 mean_diff 符号决定
    （t → ±inf，p → 0/1）；否则走常规 t 检验尾部概率。
    """
    if se == 0:
        return (
            mean_diff,
            0.0,
            float("inf") if mean_diff != 0 else 0.0,
            0.0 if mean_diff != 0 else 1.0,
        )
    t_stat = mean_diff / se
    p = 2 * st.t.sf(abs(t_stat), df=df)
    return (mean_diff, se, t_stat, p)


def _linear_effect_common_seeds(
    control: list[float], treatment: list[float]
) -> tuple[float, float, float, float] | None:
    """配对种子的线性效应估计（均值差 + 标准误 + t 值 + p 值）。

    control, treatment: 同长序列，对应同一随机种子的配对观测。
    返回 (mean_diff, se, t_stat, p_two_sided)；若样本量不足返回 None。
    """
    n = len(control)
    if n < _MIN_SAMPLES or n != len(treatment):
        return None
    diffs = [t - c for c, t in zip(control, treatment, strict=False)]
    mean_diff = sum(diffs) / n
    var = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var / n)
    return _mean_diff_t_tail(mean_diff, se, df=n - 1)


def _linear_effect_no_common_seed(
    control: list[float], treatment: list[float]
) -> tuple[float, float, float, float] | None:
    """非配对种子的线性效应估计（Welch t 检验）。

    control, treatment: 两个独立样本序列。
    返回 (mean_diff, se, t_stat, p_two_sided)；若样本量不足返回 None。
    """
    n1, n2 = len(control), len(treatment)
    if n1 < _MIN_SAMPLES or n2 < _MIN_SAMPLES:
        return None
    mean1 = sum(control) / n1
    mean2 = sum(treatment) / n2
    var1 = sum((x - mean1) ** 2 for x in control) / (n1 - 1)
    var2 = sum((x - mean2) ** 2 for x in treatment) / (n2 - 1)
    se = math.sqrt(var1 / n1 + var2 / n2)
    mean_diff = mean2 - mean1
    df = (var1 / n1 + var2 / n2) ** 2 / ((var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1))
    return _mean_diff_t_tail(mean_diff, se, df=max(1.0, df))


def _binom_upper_bound(k: int, n: int, alpha: float) -> float | None:
    """Clopper-Pearson 单侧上界：P(X >= k | p) <= alpha。

    返回上界 p；若无法计算返回 None。

    k=0 时，P(X >= 0 | p) = 1 对所有 p 成立，但 Clopper-Pearson 上界
    来自互补事件：由 P(X = 0 | p) = (1-p)^n = alpha 解得
    p_upper = 1 - alpha^(1/n)，这等价于 Beta(alpha; 1, n)。
    但文档定义的语义是 P(X >= k | p) <= alpha，对 k=0 即
    P(X >= 0 | p) = 1 <= alpha 无解（alpha < 1），因此上界恒为 1.0。
    若实际意图为"观察到 0 次成功时，对 p 的单侧上界"（即
    P(X = 0 | p) <= alpha → p >= 1 - alpha^(1/n)），应使用
    scipy.stats.beta.ppf(1 - alpha, 1, n) = 1 - alpha^(1/n)。
    这里保持与 k > 0 分支相同的 Beta 分位数公式，使口径一致。
    """
    if n <= 0 or k < 0 or k > n:
        return None
    # 统一用 Beta 分位数公式：k=0 时 Beta(1-alpha; 1, n) = 1 - alpha^(1/n)
    return float(st.beta.ppf(1.0 - alpha, max(k, 1), n - max(k, 1) + 1))


def _wilcoxon_signed_rank(diffs: list[float]) -> tuple[float, float]:
    """Wilcoxon 符号秩检验（双侧）。

    diffs: 配对差分序列。零差分被丢弃；返回 (statistic, p_two_sided)。
    与 scipy.stats.wilcoxon 口径一致：统计量为 min(W+, W-)，正态近似路径
    使用 tie-corrected variance。
    """
    nz = [d for d in diffs if d != 0]
    if len(nz) < _MIN_SAMPLES:
        return (0, 1.0)
    abs_diffs = [abs(d) for d in nz]
    ranks = _midranks(abs_diffs)
    w_plus = sum(r for d, r in zip(nz, ranks, strict=False) if d > 0)
    n = len(nz)
    total_rank = sum(ranks)
    w_minus = total_rank - w_plus
    # scipy convention: statistic = min(W+, W-)
    stat = min(w_plus, w_minus)
    if n <= _WILCOXON_EXACT_THRESHOLD:
        dist = st.wilcoxon(nz, zero_method="pratt", alternative="two-sided")
        return (stat, dist.pvalue)
    mu = n * (n + 1) / 4.0
    # Tie-corrected variance: subtract sum(t_j*(t_j^2-1))/48 for each tie group
    tie_groups = _tie_group_sizes(abs_diffs)
    base_var = n * (n + 1) * (2 * n + 1) / 24.0
    tie_correction = sum(t * (t * t - 1) for t in tie_groups) / 48.0
    variance = base_var - tie_correction
    if variance <= 0.0:
        # Degenerate case: all values tied — no meaningful test
        return (stat, 1.0)
    sigma = math.sqrt(variance)
    # scipy uses z = (stat - mu) / sigma without continuity correction for
    # consistency with the exact path; we match that convention here.
    z = (stat - mu) / sigma
    p = 2 * st.norm.sf(abs(z))
    return (stat, p)


def _tie_group_sizes(values: list[float]) -> list[int]:
    """从排序后的值序列中提取 tie group 的大小（仅返回 size > 1 的组）。"""
    if not values:
        return []
    sorted_vals = sorted(values)
    groups = []
    i = 0
    while i < len(sorted_vals):
        j = i
        while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        group_size = j - i
        if group_size > 1:
            groups.append(group_size)
        i = j
    return groups


def _midranks(values: list[float]) -> list[float]:
    """平均秩（处理 ties）。

    返回与 values 同长的秩序列（1-based）。
    """
    pairs = sorted((v, i) for i, v in enumerate(values))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[pairs[k][1]] = avg
        i = j
    return ranks


def _exact_sign_test(positive: int, negative: int) -> tuple[float, float]:
    """精确符号检验（双侧）。

    返回 (p_value, resolution)。resolution = 1 / 2**n 表示最小可区分 p 值。
    """
    n = positive + negative
    if n == 0:
        return (1.0, 1.0)
    k = min(positive, negative)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    p = 2 * tail / (2**n)
    return (min(1.0, p), 1.0 / (2**n))


def _sorted_ranks(p_values: list[float]) -> list[tuple[float, int]]:
    """按 p 值升序排列并保留原下标：(p, original_index) 序列。"""
    return sorted((p, i) for i, p in enumerate(p_values))


def _map_sorted_back(indexed: list[tuple[float, int]], sorted_adjusted: list[float]) -> list[float]:
    """把排序序上的校正 p 值映射回原始输入顺序。"""
    corrected = [0.0] * len(indexed)
    for rank, (_, original_index) in enumerate(indexed):
        corrected[original_index] = sorted_adjusted[rank]
    return corrected


def _holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni 校正（step-down）。

    输入原始 p 值列表；返回校正后 p 值列表（同阶）。
    单调性在排序序（升序 p）上以 cummax 执行，确保较小原始 p 值
    对应不超过较大原始 p 值的校正后 p 值，然后映射回原顺序。
    """
    if not p_values:
        return []
    indexed = _sorted_ranks(p_values)
    m = len(indexed)
    sorted_adjusted = [0.0] * m
    for rank, (p, _) in enumerate(indexed):
        sorted_adjusted[rank] = min(1.0, p * (m - rank))
    # 在排序序（升序 p）上执行 cummax，保证 step-down 单调性
    for rank in range(1, m):
        sorted_adjusted[rank] = max(sorted_adjusted[rank], sorted_adjusted[rank - 1])
    return _map_sorted_back(indexed, sorted_adjusted)


def _bh_correction(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR 校正（step-up）。

    输入原始 p 值列表；返回校正后 q 值列表（同阶）。
    单调性在排序序（升序 p）上以 cummin（从最大秩到最小秩）执行，
    确保较小原始 p 值对应不超过较大原始 p 值的校正后 q 值，然后映射回原顺序。
    """
    if not p_values:
        return []
    indexed = _sorted_ranks(p_values)
    m = len(indexed)
    sorted_adjusted = [0.0] * m
    for rank in range(m):
        p = indexed[rank][0]
        q = p * m / (rank + 1)
        sorted_adjusted[rank] = min(1.0, q)
    # 在排序序上从最大秩到最小秩执行 cummin，保证 step-up 单调性
    for rank in range(m - 2, -1, -1):
        sorted_adjusted[rank] = min(sorted_adjusted[rank], sorted_adjusted[rank + 1])
    return _map_sorted_back(indexed, sorted_adjusted)


def _cliffs_delta(x: list[float], y: list[float]) -> float | None:
    """Cliff's δ 效应量（非参数）。

    返回 (-1, 1) 之间的值；0 表示无差异，正值表示 y 倾向于大于 x。
    非有限值会被过滤掉；若过滤后任一为空则返回 None。
    """

    def _filter_finite(seq):
        return [v for v in seq if isinstance(v, (int, float)) and math.isfinite(v)]

    xf = _filter_finite(x)
    yf = _filter_finite(y)
    n1, n2 = len(xf), len(yf)
    if n1 == 0 or n2 == 0:
        return None
    greater = sum(1 for a in xf for b in yf if b > a)
    less = sum(1 for a in xf for b in yf if b < a)
    return (greater - less) / (n1 * n2)


def _attrition_bounds(
    observed_control: list[float],
    observed_treatment: list[float],
    missing_control: int,
    missing_treatment: int,
) -> tuple[float, float] | None:
    """计算缺失敏感性界（部分识别）。

    假设缺失结果落在已观测联合范围内。返回 (lower, upper)；若无界返回 None。
    """
    all_obs = observed_control + observed_treatment
    if not all_obs:
        return None
    lo, hi = min(all_obs), max(all_obs)
    n_c = len(observed_control) + missing_control
    n_t = len(observed_treatment) + missing_treatment
    if n_c == 0 or n_t == 0:
        return None
    mean_c_min = (sum(observed_control) + missing_control * lo) / n_c
    mean_c_max = (sum(observed_control) + missing_control * hi) / n_c
    mean_t_min = (sum(observed_treatment) + missing_treatment * lo) / n_t
    mean_t_max = (sum(observed_treatment) + missing_treatment * hi) / n_t
    lower = mean_t_min - mean_c_max
    upper = mean_t_max - mean_c_min
    return (lower, upper)


def _finite_float(value: object) -> float | None:
    """转换为有限浮点数；无法转换、溢出或非有限时返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        try:
            f = float(value)
        except OverflowError:
            return None
        return f if math.isfinite(f) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _safe_ratio(num: float, denom: float) -> float | None:
    """安全除法：分母为 0 或任一为非有限时返回 None。"""
    if not math.isfinite(num) or not math.isfinite(denom) or denom == 0:
        return None
    return num / denom


def _json_safe(obj, _seen=None) -> object:
    """把对象递归转成 JSON 可序列化形式（处理 set、numpy、NaN/Inf 等）。

    对于 JSON，NaN/Inf 不能序列化；这里统一转成 null 保持字段可见，
    同时不引入非标准 JSON 字面量。

    _seen: internal parameter to track visited object ids and detect cycles.
    """
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return "<circular>"
    _seen.add(obj_id)
    try:
        result: object
        if obj is None or isinstance(obj, (bool, int, str)):
            result = obj
        elif isinstance(obj, float):
            result = obj if math.isfinite(obj) else None
        elif isinstance(obj, dict):
            result = {str(k): _json_safe(v, _seen) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            result = [_json_safe(x, _seen) for x in obj]
        elif isinstance(obj, (set, frozenset)):
            result = [_json_safe(x, _seen) for x in sorted(obj, key=repr)]
        else:
            result = _json_safe_numpy(obj)
        return result
    finally:
        _seen.discard(obj_id)


def _json_safe_numpy(obj) -> object:
    if np is not None:
        if isinstance(obj, np.ndarray):
            return _json_safe(obj.tolist())
        if isinstance(obj, (np.integer, np.floating)):
            return _json_safe(obj.item())
        if isinstance(obj, np.bool_):
            return bool(obj)
    return str(obj)


def _normalize_numpy(value) -> tuple[str, object] | None:
    vtype = type(value)
    vname = vtype.__name__

    if vname.startswith("int") or vname.startswith("uint"):
        return ("number", int(value))
    if vname.startswith("float"):
        fval = float(value)
        if math.isfinite(fval):
            if fval.is_integer():
                return ("number", int(fval))
            return ("number", fval)
        return (
            "nonfinite",
            "nan" if math.isnan(fval) else ("inf" if fval > 0 else "-inf"),
        )
    if vname == "bool":
        return ("bool", bool(value))
    return None


def _normalize_number(value) -> tuple[str, object] | None:
    if isinstance(value, int):
        return ("number", value)
    if isinstance(value, float):
        if math.isfinite(value):
            if value.is_integer():
                return ("number", int(value))
            return ("number", value)
        if math.isnan(value):
            return ("nonfinite", "nan")
        return ("nonfinite", "inf" if value > 0 else "-inf")
    return None


def _stable_factor_key(value):
    """把因子值转换成可哈希、可比较的稳定表示。

    正常因子值来自 JSON（标量、列表、字典），但旧配置/手工
    编辑的计划可能混入 set 或其它不可哈希对象。后者若原样
    返回，会让 ``planned_comparisons_for_plan`` 等把稳定键
    放进 set/dict 的地方抛 TypeError；这里统一降级为可哈希
    且确定性的表示。
    """
    if isinstance(value, (list, tuple)):
        return tuple(_stable_factor_key(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return (
            "set",
            tuple(
                sorted(
                    (_stable_factor_key(item) for item in value),
                    key=repr,
                )
            ),
        )
    if isinstance(value, dict):
        return tuple(
            sorted(
                ((key, _stable_factor_key(item)) for key, item in value.items()),
                key=lambda pair: repr(pair[0]),
            )
        )
    if isinstance(value, bool):
        return ("bool", value)

    vtype = type(value)
    vmodule = vtype.__module__
    result = None

    if vmodule == "numpy":
        result = _normalize_numpy(value)

    if result is None:
        result = _normalize_number(value)

    if result is None:
        try:
            hash(value)
        except TypeError:
            result = ("unhashable", repr(value))
        else:
            result = ("value", value)

    return result


def _row_factor_value(
    row: dict[str, object],
    key: str,
):
    """读取因子值：优先行级字段（mode/k1/k2/seed/...），
    回退到受控变量协议（lr/batch_size/...）。
    """
    if key in row:
        return row.get(key)

    protocol = row.get("protocol") or {}
    if isinstance(protocol, dict):
        return protocol.get(key)

    return None


def _finite_values(values: list[object]) -> list[float] | None:
    """提取有限浮点数列表；无有限值或输入非序列时返回 None。"""
    if not isinstance(values, (list, tuple)):
        return None
    out = []
    for v in values:
        f = _finite_float(v)
        if f is not None:
            out.append(f)
    return out if out else None


def _mean(values: list[float]) -> float | None:
    """计算均值；空列表或非有限结果返回 None。"""
    if not values:
        return None
    try:
        n = len(values)
        if n == 0:
            return None
        m = sum(v / n for v in values)
        return m if math.isfinite(m) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _format_factor_value(value) -> str:
    """把因子值格式化成表格里的一格文本。"""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)
