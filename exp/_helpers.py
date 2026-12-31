"""SMELT-ISR 跨拆分文件复用的共享助手。

本模块集中放置**被 ruff / mypy 静态检查**的共享助手：数值归一化、
统计口径、多重性校正、JSON 序列化、内容指纹、原子写入，以及
只读入口与训练/分析入口之间的命令行互斥策略。拆分文件
（``exp/part_*.py``）通过 ``from ._helpers import ...`` 复用它们，
避免同一份统计/序列化/开关策略在几十个 part 里各写一遍。

约定：

- **纯函数**：不读全局状态、不产生文件副作用（原子写入是唯一例外，
  且显式以「写文件」命名），便于在 exec 组合命名空间里跨 part 复用；
- **宽松取值**：来自 JSON / 外部记录的值一律先窄化——取不到、类型不对
  或非有限都折叠成 ``None`` 或空容器，而不是抛异常，让调用方不必
  在每个字段上重复写 ``isinstance`` 分支；
- **同名不同义**：本模块的 ``_safe_ratio`` / ``_cliffs_delta`` /
  ``_exact_sign_test`` / ``_attrition_bounds`` 与拆分文件里的同名函数
  是**两套实现**——本模块的版本面向「外部数据」做宽松取值与过滤，
  part 内的版本面向实验内部结构做严格校验并返回报告字典。修改前
  先确认调用点属于哪一侧。

分区顺序与下方小节标题一一对应：
数值归一化 → 统计口径 → 多重性校正 → JSON 序列化 → 因子键 →
指纹与原子写入 → 命令行互斥检查。
"""

from collections.abc import Callable, Mapping, Sequence
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Any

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
_HASH_CHUNK_BYTES = 1024 * 1024
_T_DIST_NORMAL_APPROX_DF_THRESHOLD = 30
_DEFAULT_ALPHA = 0.05
_Z_975 = 1.96  # 97.5% quantile of standard normal for two-sided 95%
_ALPHA_01 = 0.01  # 1% significance level
_ALPHA_10 = 0.1  # 10% significance level
_Z_995 = 2.576  # 99.5% quantile for two-sided 99%
_Z_95 = 1.645  # 95% quantile for two-sided 90%


# ============================================================
# Numerical normalization
# ============================================================


def _finite_float(value: object) -> float | None:
    """Convert to a finite float; returns None if conversion fails or value is non-finite.

    Handles booleans (explicitly returns None), integers, floats, and arbitrary
    objects that can be coerced via float().  Overflow, NaN, Inf all produce None.
    """
    if isinstance(value, bool):
        return None
    # numpy bool_ is a subclass of int, not bool; reject it explicitly
    if np is not None and isinstance(value, np.bool_):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def inference_p_value(
    result: Mapping[str, object],
) -> tuple[float | None, str]:
    """挑选用于显著性判定的 p 值及其来源。

    退化样本（零方差、极端分离）下参数检验没有定义，用 ``p=0``
    冒充「极强证据」会系统性高估显著性。此时退回配对符号翻转
    检验的 p 值（同一对称性假设下的精确/蒙特卡洛口径，最小可达
    p 值受种子数限制），并把来源记录下来，让报告能说明判定依据。
    """
    parametric = _finite_float(result.get("p_value"))
    if parametric is not None:
        return parametric, "parametric"
    randomization = _finite_float(result.get("randomization_p_value"))
    if randomization is not None:
        return randomization, "randomization_sign_flip"
    return None, "unavailable"


def _format_finite(
    value: object,
    spec: str = ".4f",
    scale: float = 1.0,
) -> str:
    """Format finite numeric values for terminal display; return "-" for bad/overflow values.

    Report values may come from hand-edited or old JSON (containing integers beyond
    float range and NaN/Inf); a single bad record cannot break the entire table.
    """
    number = _finite_float(value)
    if number is None:
        return "-"
    scaled = number * scale
    if not math.isfinite(scaled):
        return "-"
    return format(scaled, spec)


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
        # Constant input has an exact mean by definition.  The scaled sum
        # path is not exact for all denominators (e.g. six copies of -0.5
        # sum to -0.49999999999999994), which can make downstream zero-
        # variance checks fail on perfectly degenerate samples.
        if math.isfinite(values[0]) and all(value == values[0] for value in values):
            return float(values[0])
        n = len(values)
        try:
            # math.fsum matches Python 3.12's compensated float sum and avoids
            # the per-element division rounding that made _mean([3.0, 2.0, 1.0])
            # return 1.9999999999999998 on Python 3.10/3.11.
            m = math.fsum(values) / n
        except OverflowError:
            # Huge but finite values can overflow the intermediate fsum;
            # the divided sum avoids that while preserving the old fallback.
            m = sum(v / n for v in values)
        return m if math.isfinite(m) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _sample_std(values: list[float]) -> float | None:
    """Sample standard deviation (n-1 denominator); returns None on overflow/non-finite.

    Uses a scaling guard for max_abs outside normal range to avoid squaring to
    overflow; the scaling is reversed after variance computation.  The two-arithmetic-
    path structure (try variance → verify finite → suppress sqrt) is preserved
    exactly as before.
    """
    n = len(values)
    if n < _MIN_SAMPLES:
        return None
    try:
        # Same exactness guard as _mean: equal inputs must yield exactly
        # zero spread, otherwise the tiny rounding residue is mistaken for
        # real variance and the t-test produces a huge t / tiny p instead of
        # reporting noise-free separation.
        if math.isfinite(values[0]) and all(value == values[0] for value in values):
            return 0.0
        mean = sum(v / n for v in values)
    except (TypeError, ValueError, OverflowError):
        return None
    max_abs = max(abs(x - mean) for x in values)
    # 精确零检查：直接比较 max_abs 是否为 0.0，避免 np.isclose 的默认 atol=1e-8 误判
    if max_abs == 0.0:
        return 0.0

    result: float | None = None
    # Magnitude outside normal range: scale to avoid square overflow;
    # scale back after sqrt.  The try/finite/suppress guard structure is unchanged.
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


def _safe_ratio(num: float, denom: float) -> float | None:
    """Safe division: returns None if denominator is zero or either operand is non-finite.

    This is the 'external data' version — permissive: any non-finite or zero
    denominator yields None, and the caller is responsible for handling it.
    """
    if not math.isfinite(num) or not math.isfinite(denom) or denom == 0:
        return None
    return num / denom


def _safe_count(value: object) -> int:
    """Convert a count from old/damaged records to a non-negative integer; bad values become 0.

    bad_cases records are plain JSON from metrics.jsonl; manual editing, old versions,
    or crash-left-half-records may write count fields as NaN/Infinity/string/list.
    Reports must skip these values rather than letting the whole ``--compare``
    raise ValueError/TypeError.
    """
    number = _finite_float(value)
    if number is None or number < 0.0:
        return 0
    return int(number)


def _normalize_finite_number(number: float) -> tuple[str, object]:
    """把一个浮点数归一化成 ``(kind, value)``。

    有限整数归一化成 ``int``（避免 1.0 与 1 在指纹/排序上不一致），
    有限小数保留 ``float``；非有限值归一化成 ``"nan"`` /
    ``"inf"`` / ``"-inf"`` 标签。
    """
    if math.isfinite(number):
        if number.is_integer():
            return ("number", int(number))
        return ("number", number)
    if math.isnan(number):
        return ("nonfinite", "nan")
    return ("nonfinite", "inf" if number > 0 else "-inf")


# ============================================================
# Statistical conventions
# ============================================================


def _bootstrap_ci(
    values: list[float], replicates: int, alpha: float, stat_fn: Callable[[list[float]], float]
) -> tuple[float, float] | None:
    """Non-parametric bootstrap confidence interval (percentile method).

    Returns (low, high).  Input should already be a sequence of paired differences
    or single-sample statistics.  A deterministic RNG seed (0) is used so results
    are reproducible across processes.  Uses linear interpolation between order
    statistics for better accuracy with small replicate counts.
    """
    if not isinstance(values, (list, tuple)):
        return None
    n = len(values)
    if n < _MIN_SAMPLES or replicates <= 0:
        return None
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0.0 <= alpha <= 1.0:
        return None
    rng = random.Random(0)
    stats = []
    for _ in range(replicates):
        sample = [rng.choice(values) for _ in range(n)]
        stats.append(stat_fn(sample))
    stats.sort()
    # Percentile method with linear interpolation (matching numpy/scipy convention)
    # For percentile P (0-1), index = P * (N - 1), interpolate between floor and ceil
    n_stats = len(stats)
    if n_stats == 1:
        return (stats[0], stats[0])
    lo_p = alpha / 2
    hi_p = 1 - alpha / 2
    lo_idx_f = lo_p * (n_stats - 1)
    hi_idx_f = hi_p * (n_stats - 1)
    lo_idx = math.floor(lo_idx_f)
    hi_idx = math.floor(hi_idx_f)
    # 插值分数必须在索引夹取**之后**计算：alpha=0 等退化输入会把
    # hi_idx_f 推到 n_stats-1，若先算 frac（为 0）再夹取索引，
    # 上界会静默丢掉最大统计量（应为 stats[n_stats-1]）。
    lo_idx = max(0, min(lo_idx, n_stats - 2))
    hi_idx = max(0, min(hi_idx, n_stats - 2))
    lo_frac = lo_idx_f - lo_idx
    hi_frac = hi_idx_f - hi_idx
    low = stats[lo_idx] + lo_frac * (stats[lo_idx + 1] - stats[lo_idx])
    high = stats[hi_idx] + hi_frac * (stats[hi_idx + 1] - stats[hi_idx])
    return (low, high)


def _trapezoid_mean(x: list[float], y: list[float]) -> float | None:
    """Trapezoidal integration: area under (x, y) curve divided by x-span for
    a time-mean.

    x and y same length; x strictly monotonically increasing; returns None if
    unable to compute.  The x[i+1] > x[i] guard preserves exact previous
    behaviour — flat or reversed steps abort.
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


def _common_step_interpolate(
    runs: list[tuple[list[float], list[float]]],
    target_step: float,
) -> list[tuple[int, float]]:
    """Linear interpolation of each run's validation curve at the common step target_step.

    runs: list of (steps, values), steps strictly monotonically increasing.
    Returns list of (run_idx, interpolated_value); runs outside range or where
    interpolation is not possible are skipped.
    """
    out: list[tuple[int, float]] = []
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
    if not math.isfinite(df) or df <= 0:
        return (mean_diff, se, float("nan"), float("nan"))
    if se == 0:
        return (
            mean_diff,
            0.0,
            float("inf") if mean_diff != 0 else 0.0,
            0.0 if mean_diff != 0 else 1.0,
        )
    t_stat = mean_diff / se
    if st is not None:
        p = 2 * st.t.sf(abs(t_stat), df=df)
    else:
        # Fallback: Hill (1970) approximation for t-distribution tail probability
        # when scipy unavailable. More accurate than plain normal approximation.
        # z = t * (1 - 1/(4*df)) / sqrt(1 + t^2/(2*df))
        # p = 2 * (1 - Phi(z)) where Phi is standard normal CDF.
        t_abs = abs(t_stat)
        if df > 0:
            z = t_abs * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + t_abs * t_abs / (2.0 * df))
        else:
            z = t_abs
        p = math.erfc(z / math.sqrt(2.0))
    return (mean_diff, se, t_stat, p)


def _linear_effect_common_seeds(
    control: list[float], treatment: list[float]
) -> tuple[float, float, float, float] | None:
    """Paired-seed linear effect estimate (mean diff + SE + t + p).

    control, treatment: same-length sequences, paired by the same random seed.
    Returns (mean_diff, se, t_stat, p_two_sided); returns None if sample size
    is insufficient.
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
    """Unpaired-seed linear effect estimate (Welch's t test).

    control, treatment: two independent sample sequences.
    Returns (mean_diff, se, t_stat, p_two_sided); returns None if sample size
    is insufficient for either arm.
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
    denom = (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
    df = float("inf") if denom == 0 else (var1 / n1 + var2 / n2) ** 2 / denom
    return _mean_diff_t_tail(mean_diff, se, df=max(1.0, df))


def _binom_upper_bound(k: int, n: int, alpha: float) -> float | None:
    """Clopper-Pearson 单侧上界（置信水平 1-alpha）。

    返回最小的 p，使得 P(X <= k | p) >= alpha。
    等价于 Beta(1 - alpha; k + 1, n - k) 分位数。

    返回上界 p；若无法计算返回 None。
    """
    if n <= 0 or k < 0 or k > n:
        return None
    # 标准 Clopper-Pearson 单侧上界：Beta(1 - alpha; k + 1, n - k)
    # 对 k=n，n - k = 0，Beta 分布第二参数为 0 无效，上界为 1.0
    if k == n:
        return 1.0
    # 契约：仅支持三个预置置信水平，未知 alpha 显式返回 None（与 scipy 是否
    # 可用无关，避免以错误置信水平伪造界）。
    if alpha == _DEFAULT_ALPHA:
        z = 1.645  # one-sided 95%
    elif alpha == _ALPHA_01:
        z = 2.326  # one-sided 99%
    elif alpha == _ALPHA_10:
        z = 1.282  # one-sided 90%
    else:
        return None
    if st is not None:
        return float(st.beta.ppf(1.0 - alpha, k + 1, n - k))
    # Fallback: normal approximation to binomial (Wilson score interval upper bound)
    # This is an approximation; exact Clopper-Pearson requires scipy.
    p_hat = k / n
    denominator = 1 + z**2 / n
    centre = p_hat + z**2 / (2 * n)
    adjustment = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
    upper = (centre + adjustment) / denominator
    return min(1.0, upper)


def _tie_group_bounds(sorted_values: list[float]) -> list[tuple[int, int]]:
    """在**已排序**的序列里找出相等值分组。

    返回 ``[(start, stop), ...]`` 列表，``stop`` 为开区间；每个元素
    代表一段取值相同的连续区间。``_midranks`` 与 ``_tie_group_sizes``
    共用这一份扫描逻辑，避免两处各自实现「并列分组」。
    """
    bounds: list[tuple[int, int]] = []
    total = len(sorted_values)
    start = 0
    while start < total:
        stop = start + 1
        while stop < total and sorted_values[stop] == sorted_values[start]:
            stop += 1
        bounds.append((start, stop))
        start = stop
    return bounds


def _tie_group_sizes(values: list[float]) -> list[int]:
    """从排序后的值序列中提取 tie group 的大小（仅返回 size > 1 的组）。"""
    if not values:
        return []
    return [stop - start for start, stop in _tie_group_bounds(sorted(values)) if stop - start > 1]


def _midranks(values: list[float]) -> list[float]:
    """Average ranks (handling ties).

    Returns a rank sequence with the same length as values (1-based).
    Tied values receive the average of their positions.
    """
    pairs = sorted((v, i) for i, v in enumerate(values))
    ranks = [0.0] * len(values)
    for start, stop in _tie_group_bounds([pair[0] for pair in pairs]):
        avg = (start + 1 + stop) / 2.0
        for k in range(start, stop):
            ranks[pairs[k][1]] = avg
    return ranks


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
    if n <= _WILCOXON_EXACT_THRESHOLD and st is not None:
        dist = st.wilcoxon(nz, zero_method="pratt", alternative="two-sided")
        return (stat, dist.pvalue)
    # Fallback for n > threshold without scipy: use normal approximation
    # with continuity correction (matching scipy default and the wrapper
    # in part_023_factorial_helpers.py).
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
    # Continuity correction: rank sum is discrete, use (|deviation| - 0.5)
    deviation = abs(stat - mu)
    z = max(0.0, deviation - 0.5) / sigma
    # Normal approximation fallback with continuity correction
    p = 2 * st.norm.sf(z) if st is not None else 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
    return (stat, p)


def _exact_sign_test(positive: int, negative: int) -> tuple[float, float]:
    """Exact two-sided sign test.

    Returns (p_value, resolution).  resolution = 1 / 2**n is the minimum
    distinguishable p-value at n = positive + negative trials; it indicates
    the granularity of the p-value scale.
    """
    n = positive + negative
    if n == 0:
        return (1.0, 1.0)
    k = min(positive, negative)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    p = 2 * tail / (2**n)
    return (min(1.0, p), 1.0 / (2**n))


def _cliffs_delta(x: list[float], y: list[float]) -> float | None:
    """Cliff's delta effect size (non-parametric).

    Returns a value in (-1, 1); 0 indicates no difference, positive means y
    tends to be larger than x.  Non-finite values are filtered out; if either
    filtered sequence is empty the result is None.
    """

    def _filter_finite(seq: list[float]) -> list[float]:
        # 显式排除 bool：与模块统一窄化入口 _finite_float 的口径
        # 一致（isinstance(True, int) 为真，不排除的话外部 JSON
        # 指标里的布尔字段会被当成 1.0/0.0 混入序比较）。
        return [
            v
            for v in seq
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        ]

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
    if missing_control < 0 or missing_treatment < 0:
        return None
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
    if lower > upper:
        return None
    return (lower, upper)


# ============================================================
# Multiplicity correction
# ============================================================


def _sorted_ranks(p_values: list[float]) -> list[tuple[float, int]]:
    """按 p 值升序排列并保留原下标：(p, original_index) 序列。"""
    return sorted((p, i) for i, p in enumerate(p_values))


def _map_sorted_back(indexed: list[tuple[float, int]], sorted_adjusted: list[float]) -> list[float]:
    """把排序序上的校正 p 值映射回原始输入顺序。"""
    corrected = [0.0] * len(indexed)
    for rank, (_, original_index) in enumerate(indexed):
        corrected[original_index] = sorted_adjusted[rank]
    return corrected


def _stepwise_correction(p_values: list[float], *, step_down: bool) -> list[float]:
    """step-down / step-up 多重性校正的共同骨架。

    两条路径共享「按 p 值升序排名 → 按名次缩放 → 强制单调 → 映射回
    原输入顺序」；差别只在缩放公式与单调化方向：

    - **step-down**（Holm）：第 i 名（0 起）乘 ``m - i``，再从前向后
      取累积最大值，保证校正后的 p 值随原始 p 值单调不减；
    - **step-up**（BH）：第 i 名乘 ``m / (i + 1)``，再从后向前取累积
      最小值，保证校正后的 q 值随原始 p 值单调不增。
    """
    if not p_values:
        return []
    indexed = _sorted_ranks(p_values)
    m = len(indexed)
    sorted_adjusted = [0.0] * m
    if step_down:
        running = 0.0
        for rank, (p, _) in enumerate(indexed):
            running = max(running, min(1.0, p * (m - rank)))
            sorted_adjusted[rank] = running
    else:
        running = 1.0
        for rank in range(m - 1, -1, -1):
            p = indexed[rank][0]
            running = min(running, 1.0, p * m / (rank + 1))
            sorted_adjusted[rank] = running
    return _map_sorted_back(indexed, sorted_adjusted)


def _holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni 校正（step-down）。

    输入原始 p 值列表；返回校正后 p 值列表（同阶）。
    单调性在排序序（升序 p）上以 cummax 执行，确保较小原始 p 值
    对应不超过较大原始 p 值的校正后 p 值，然后映射回原顺序。
    """
    return _stepwise_correction(p_values, step_down=True)


def _bh_correction(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR 校正（step-up）。

    输入原始 p 值列表；返回校正后 q 值列表（同阶）。
    单调性在排序序（升序 p）上以 cummin（从最大秩到最小秩）执行，
    确保较小原始 p 值对应不超过较大原始 p 值的校正后 q 值，然后映射回原顺序。
    """
    return _stepwise_correction(p_values, step_down=False)


# ============================================================
# JSON serialization
# ============================================================


def _json_safe(obj: object, _seen: set[int] | None = None) -> object:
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


def _json_safe_numpy(obj: object) -> object:
    """把 numpy 标量/数组转成 JSON 原生类型；非 numpy 对象回退为字符串。"""
    if np is not None:
        if isinstance(obj, np.ndarray):
            return _json_safe(obj.tolist())
        if isinstance(obj, (np.integer, np.floating)):
            return _json_safe(obj.item())
        if isinstance(obj, np.bool_):
            return bool(obj)
    return str(obj)


# ============================================================
# Factor keys
# ============================================================


def _normalize_numpy(value: object) -> tuple[str, object] | None:
    """归一化 numpy 标量（按类型名判断，未安装 numpy 时同样可用）。"""
    vname = type(value).__name__
    if vname.startswith("int") or vname.startswith("uint"):
        return ("number", int(value))  # type: ignore[call-overload]
    if vname.startswith("float"):
        return _normalize_finite_number(float(value))  # type: ignore[arg-type]
    if vname == "bool":
        return ("bool", bool(value))
    return None


def _normalize_number(value: object) -> tuple[str, object] | None:
    """归一化 Python 内建数值；bool 按 int 处理（调用方需先排除 bool）。"""
    if isinstance(value, int):
        return ("number", value)
    if isinstance(value, float):
        return _normalize_finite_number(value)
    return None


def _stable_factor_key(
    value: object,
) -> tuple[str, object] | tuple[str, object, object] | tuple[str, tuple[object, ...]]:
    """把因子值转换成可哈希、可比较的稳定表示。

    正常因子值来自 JSON（标量、列表、字典），但旧配置/手工
    编辑的计划可能混入 set 或其它不可哈希对象。后者若原样
    返回，会让 ``planned_comparisons_for_plan`` 等把稳定键
    放进 set/dict 的地方抛 TypeError；这里统一降级为可哈希
    且确定性的表示。
    """
    if isinstance(value, (list, tuple)):
        return tuple(_stable_factor_key(item) for item in value)  # type: ignore[return-value]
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
        )  # type: ignore[return-value]
    if isinstance(value, bool):
        return ("bool", value)

    result: (
        tuple[str, object] | tuple[str, object, object] | tuple[str, tuple[object, ...]] | None
    ) = None
    if type(value).__module__ == "numpy":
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
) -> object | None:
    """读取因子值：优先行级字段（mode/k1/k2/seed/...），
    回退到受控变量协议（lr/batch_size/...）。
    """
    if key in row:
        return row.get(key)

    protocol = row.get("protocol") or {}
    if isinstance(protocol, dict):
        return protocol.get(key)

    return None


def _format_factor_value(value: object) -> str:
    """把因子值格式化成表格里的一格文本。"""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


# ============================================================
# Fingerprinting and atomic writes
# ============================================================


def _sha256_text(text: str) -> str:
    """文本的 SHA-256 十六进制摘要（UTF-8 编码）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    """流式计算文件 SHA-256，避免把大检查点整块读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plan_fingerprint(payload: Mapping[str, Any], excluded: tuple[str, ...]) -> str:
    """计划类文档的规范化内容指纹。

    ``excluded`` 列出**不参与内容身份**的键：通常是「结果字段」与
    「写入时间」——它们由生成过程决定，改写它们不应改变文档身份。
    写入与核对必须使用同一套规范化规则；否则一个被改写、但 id 字段
    没有同步更新的文件会仅凭字段值通过核对。
    """
    core = {key: value for key, value in payload.items() if key not in excluded}
    return _sha256_text(
        json.dumps(
            _json_safe(core),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _write_json_atomically(
    path: Path,
    payload: object,
    *,
    sort_keys: bool = False,
    trailing_newline: bool = True,
) -> None:
    """原子写出 JSON：先写临时文件再 os.replace，失败不留半截文件。

    ``sort_keys`` 控制是否按键排序输出；``trailing_newline`` 控制是否
    在文件末尾补一个换行。不同调用方对文件字节的既有约定不同（归档
    清单要求稳定键序并以换行收尾，调参报告保持插入序且不补换行），
    因此这里保留为显式开关而不是全局统一一种行为。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(
                _json_safe(payload),
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=sort_keys,
            )
            if trailing_newline:
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


# ============================================================
# Repository location and git access
# ============================================================


def _repo_root() -> Path:
    """定位仓库根目录（``experiment.py`` 所在的那一层目录）。

    仓库有三种可能的入口：被 exec 组合进 ``exp`` 命名空间时
    ``exp.__file__`` 指向 ``<repo>/experiment.py``；作为独立子模块
    导入时 ``__file__`` 是 ``<repo>/exp/<file>.py``；以源码树形式
    安装时可能根本没有 ``experiment.py``。三种情况都要得到同一目录，
    否则源码树指纹会指向错误位置、静默产出空指纹（空串的 SHA-256），
    归档看起来成功实则无效。
    """
    entry = Path(__file__).resolve()
    package_root = entry.parent.parent if entry.parent.name == "exp" else entry.parent
    if (package_root / "experiment.py").is_file():
        return package_root
    for parent in entry.parents:
        if (parent / "experiment.py").is_file():
            return parent
    return package_root


def _git_output(*args: str, timeout: float = 15.0) -> str | None:
    """在仓库根目录运行 git 命令并返回 stdout；失败时返回 None。

    git 不可用、命令超时或返回非零退出码都折叠成 ``None``，让调用方
    把「没有版本信息」当作缺失处理，而不是让整份对比报告崩掉。
    """
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(_repo_root()),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


# ============================================================
# CLI mutual exclusion checks
# ============================================================

# 只读入口（清单归档、运行级审计、环境核对）与训练/分析入口不能
# 混用：混用时用户很容易以为「生成了审计报告」而实际又启动了一次
# 训练，或反过来把训练参数静默忽略。下面三张表是这套互斥策略的
# 唯一事实来源——同一个 CLI 标志在不同入口下的语义相同，逐处
# 手写 ``getattr`` 样板容易让某一处漏改。
#
# 取值方式：
# - ``path``：属性值非 None 即视为启用（``--data`` / ``--out`` 等）；
# - ``flag``：属性值为真即视为启用（``--sanity-only`` 等布尔开关）。
_FLAG_ATTRIBUTES: dict[str, tuple[str, str]] = {
    "--allow-preregistration-coverage-deviation": (
        "allow_preregistration_coverage_deviation",
        "flag",
    ),
    "--audit-run": ("audit_run", "path"),
    "--audit-data": ("audit_data", "path"),
    "--audit-preregistration": ("audit_preregistration", "path"),
    "--audit-report": ("audit_report", "path"),
    "--audit-source": ("audit_source", "path"),
    "--audit-strict": ("audit_strict", "flag"),
    "--check-data-plan": ("check_data_plan", "path"),
    "--check-design-history": ("check_design_history", "path"),
    "--check-environment": ("check_environment", "path"),
    "--check-environment-strict": ("check_environment_strict", "flag"),
    "--check-seed-set": ("check_seed_set", "path"),
    "--check-source": ("check_source", "path"),
    "--compare": ("compare", "path"),
    "--compare-csv": ("compare_csv", "path"),
    "--compare-preregistration": ("compare_preregistration", "path"),
    "--compare-report": ("compare_report", "path"),
    "--data": ("data", "path"),
    "--data-plan": ("data_plan", "path"),
    "--data-manifest": ("data_manifest", "path"),
    "--design-history-append": ("design_history_append", "path"),
    "--design-pilot-runs": ("design_pilot_runs", "path"),
    "--design-readiness": ("design_readiness", "flag"),
    "--evaluate-test": ("evaluate_test", "flag"),
    "--expect-manifest-sha256": ("expect_manifest_sha256", "path"),
    "--export-repro-package": ("export_repro_package", "path"),
    "--final-test-comparison": ("final_test_comparison", "path"),
    "--gen-preregistration": ("gen_preregistration", "path"),
    "--out": ("out", "path"),
    "--paper-arch": ("paper_arch", "path"),
    "--paper-cell": ("paper_cell", "path"),
    "--paper-protocol": ("paper_protocol", "flag"),
    "--plan-design": ("plan_design", "flag"),
    "--plan-evaluation-windows": ("plan_evaluation_windows", "flag"),
    "--print-source-fingerprint": ("print_source_fingerprint", "flag"),
    "--preregistration": ("preregistration", "path"),
    "--record-peek": ("record_peek", "path"),
    "--resume": ("resume", "path"),
    "--sanity-only": ("sanity_only", "flag"),
    "--seeds": ("seeds", "path"),
    "--statistical-baseline": ("statistical_baseline", "flag"),
    "--suite-ablation": ("suite_ablation", "flag"),
    "--suite-baseline-tuning": ("suite_baseline_tuning", "flag"),
    "--suite-modes": ("suite_modes", "path"),
    "--unblind-with": ("unblind_with", "path"),
    "--verify-manifest": ("verify_manifest", "path"),
    "--verify-manifest-strict": ("verify_manifest_strict", "flag"),
    "--write-data-plan": ("write_data_plan", "path"),
    "--write-data-manifest": ("write_data_manifest", "path"),
    "--write-manifest": ("write_manifest", "path"),
}

# 三张冲突表（清单归档 / 运行级审计 / 环境核对）由下面几个**开关族**
# 组合而成。各族内部及表内拼接顺序即 ``_active_flags`` 输出冲突的
# 顺序（对比报告的既有排版依赖它），新增开关时请加进对应的族，
# 不要在表里原地展开重复字面量。
#
# - 对比分析族：``--compare`` 系列与预注册偏离豁免；
# - 训练族：sanity / 统计基线 / 调参 / 预注册 / 设计规划 / 套件开关；
# - 数据与产物 IO 族：数据、输出目录、种子、断点续跑与产物落盘开关；
# - 清单族、环境族：两个只读入口自身的开关。
_ANALYSIS_FAMILY_FLAGS: tuple[str, ...] = (
    "--compare",
    "--compare-report",
    "--compare-csv",
    "--compare-preregistration",
    "--allow-preregistration-coverage-deviation",
    "--final-test-comparison",
)

_TRAINING_FAMILY_FLAGS: tuple[str, ...] = (
    "--sanity-only",
    "--statistical-baseline",
    "--suite-baseline-tuning",
    "--preregistration",
    "--plan-design",
    "--design-pilot-runs",
    "--suite-modes",
    "--suite-ablation",
)

_IO_FAMILY_FLAGS: tuple[str, ...] = (
    "--data",
    "--out",
    "--seeds",
    "--resume",
    "--evaluate-test",
    "--paper-cell",
    "--paper-protocol",
    "--paper-arch",
    "--write-data-plan",
    "--check-data-plan",
    "--data-plan",
)

_MANIFEST_FAMILY_FLAGS: tuple[str, ...] = (
    "--write-manifest",
    "--verify-manifest",
    "--expect-manifest-sha256",
    "--verify-manifest-strict",
)

_ENVIRONMENT_FAMILY_FLAGS: tuple[str, ...] = (
    "--check-environment",
    "--check-environment-strict",
)

# 只读/归档/规划/记帐入口：这些入口都会在主流程里短路返回（或独立
# 执行），互相组合时先执行的入口会正常退出，后面的入口与参数被
# 静默忽略。因此把它们作为一组统一判定，任何时刻最多激活一个。
_READ_ONLY_ENTRY_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("--print-source-fingerprint", "print_source_fingerprint", "flag"),
    ("--check-source", "check_source", "path"),
    ("--gen-preregistration", "gen_preregistration", "path"),
    ("--audit-run", "audit_run", "path"),
    ("--unblind-with", "unblind_with", "path"),
    ("--check-environment", "check_environment", "path"),
    ("--write-manifest", "write_manifest", "path"),
    ("--verify-manifest", "verify_manifest", "path"),
    ("--export-repro-package", "export_repro_package", "path"),
    ("--write-data-plan", "write_data_plan", "path"),
    ("--check-data-plan", "check_data_plan", "path"),
    ("--plan-evaluation-windows", "plan_evaluation_windows", "flag"),
    ("--write-data-manifest", "write_data_manifest", "path"),
    ("--data-manifest", "data_manifest", "path"),
    ("--design-history-append", "design_history_append", "path"),
    ("--check-design-history", "check_design_history", "path"),
    ("--record-peek", "record_peek", "path"),
    ("--check-seed-set", "check_seed_set", "path"),
    ("--compare", "compare", "path"),
    ("--final-test-comparison", "final_test_comparison", "path"),
    ("--plan-design", "plan_design", "flag"),
    ("--design-readiness", "design_readiness", "flag"),
)


def _unique_flags(*groups: Sequence[str]) -> tuple[str, ...]:
    """按首次出现顺序合并多组旗标，避免冲突清单出现重复项。"""
    return tuple(dict.fromkeys(flag for group in groups for flag in group))


def _read_only_entry_labels(exclude: Sequence[str] = ()) -> tuple[str, ...]:
    """只读入口旗标表（可排除某入口自身的开关，避免自冲突）。"""
    excluded = set(exclude)
    return tuple(
        label for label, _attribute, _kind in _READ_ONLY_ENTRY_FLAGS if label not in excluded
    )


def read_only_entry_conflict_error(args: object) -> str | None:
    """检查多个只读/归档/核对入口是否被同时指定。

    主流程里这些入口各自在参数校验后 ``raise _SC_RETURN(None)``
    短路返回；若同时传入两个，先执行的入口会正常退出，另一个
    入口（以及它的输出参数）会被静默忽略。调用方应在任何入口
    执行前调用本函数，组合时返回可直接交给 ``parser.error`` 的
    错误文本。
    """
    active: list[str] = []
    for label, attribute, kind in _READ_ONLY_ENTRY_FLAGS:
        value = getattr(args, attribute, None)
        enabled = bool(value) if kind == "flag" else value is not None
        if enabled:
            active.append(label)
    if len(active) > 1:
        return (
            "以下只读/归档/核对入口不能同时使用（同时指定时先执行的入口会"
            "静默忽略其余入口与参数）: " + ", ".join(active)
        )
    return None


# 清单归档模式（--write-manifest / --verify-manifest）的冲突集合。
_MANIFEST_CONFLICT_FLAGS: tuple[str, ...] = _unique_flags(
    _ANALYSIS_FAMILY_FLAGS,
    _TRAINING_FAMILY_FLAGS,
    _IO_FAMILY_FLAGS,
    _read_only_entry_labels(("--write-manifest", "--verify-manifest")),
)

# 运行级审计模式（--audit-run）的冲突集合：与清单模式相同的部分
# 之外，还要禁止清单自身的开关与环境核对开关（两者同样是只读
# 入口，混用会让审计范围变得含糊）。
_AUDIT_CONFLICT_FLAGS: tuple[str, ...] = _unique_flags(
    _ANALYSIS_FAMILY_FLAGS,
    _MANIFEST_FAMILY_FLAGS,
    _ENVIRONMENT_FAMILY_FLAGS,
    _TRAINING_FAMILY_FLAGS,
    _IO_FAMILY_FLAGS,
    _read_only_entry_labels(("--audit-run",)),
)

# 环境核对模式（--check-environment）的冲突集合。尾部各开关的排列
# 与另两张表不同（历史报告顺序），保持原样以稳定输出排版。
_ENVIRONMENT_CONFLICT_FLAGS: tuple[str, ...] = _unique_flags(
    _MANIFEST_FAMILY_FLAGS,
    _ANALYSIS_FAMILY_FLAGS,
    (
        "--preregistration",
        "--data",
        "--out",
        "--seeds",
        "--resume",
        "--evaluate-test",
        "--plan-design",
        "--design-pilot-runs",
        "--suite-modes",
        "--suite-ablation",
        "--suite-baseline-tuning",
        "--statistical-baseline",
        "--sanity-only",
        "--paper-cell",
        "--paper-protocol",
        "--paper-arch",
        "--write-data-plan",
        "--check-data-plan",
        "--data-plan",
    ),
    _read_only_entry_labels(("--check-environment",)),
)


def _active_flags(args: object, labels: Sequence[str]) -> list[str]:
    """挑出已启用的命令行开关（保持 ``labels`` 给出的顺序）。

    开关的取值方式查 :data:`_FLAG_ATTRIBUTES`；未登记的标签按
    「路径型」处理（非 None 即启用），避免新增开关时静默失效。
    """
    active: list[str] = []
    for label in labels:
        attribute, kind = _FLAG_ATTRIBUTES.get(
            label,
            (label.lstrip("-").replace("-", "_"), "path"),
        )
        value = getattr(args, attribute, None)
        enabled = bool(value) if kind == "flag" else value is not None
        if enabled:
            active.append(label)
    return active


# ============================================================
# 训练循环数值恢复
# ============================================================


def skip_step_with_scaler(scaler: Any) -> None:
    """非有限损失/梯度步之后让 AMP GradScaler 走完一次更新。

    训练循环每一步都会调用 ``scaler.unscale_(optimizer)``；当本步
    因损失或梯度非有限而跳过优化器更新时，仍必须调用一次
    ``scaler.update()``：它在检测到 inf/NaN 时把 loss scale 乘以
    backoff_factor，并把该优化器的阶段复位。若直接跳过 update，下
    一步的 ``unscale_()`` 会抛 "unscale_() has already been called on
    this optimizer since the last update()"，训练在第二个非有限步就
    崩溃，scale 也永不下调、溢出会无限重复。这里不调用
    ``scaler.step``：梯度有限但损失非有限的步同样不应更新参数。

    ``scaler`` 为 None（未启用混合精度）时不做任何事。
    """
    if scaler is None:
        return
    scaler.update()
