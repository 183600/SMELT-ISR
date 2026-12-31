"""BCa（偏差校正 + 加速）bootstrap 区间——补齐 percentile 区间的
已声明方法学缺口。

仓库里全部 bootstrap/置换区间（群组聚类、评估窗口、路由干预、
负对照）都是 **percentile** 区间（``exp/part_011_metrics.py`` 的
``_percentile_interval``，线性插值）。``seed_stability`` 的口径
声明明确记载了该选择遗留的缺口：percentile 区间对偏态/有偏的
抽样分布存在**与重分次数 B 无关的系统偏差**，且「BCa 未实现」。
本模块补上这一层：对逐种子配对差值的均值（或任意统计量）计算
Efron (1987) 的 BCa 区间，作为主管线区间的**事后敏感性对照**。

方法（配对差值 d₁..dₙ，统计量 θ̂，默认均值）：

1. **偏差校正 z₀**：θ*₍ᵦ₎ 为 B 次有放回重抽的统计量，
   z₀ = Φ⁻¹(#{θ* < θ̂} / B)——bootstrap 分布中位数相对点估计的
   偏移，换算成标准正态分位；
2. **加速 a**： jackknife。θ̂₍ᵢ₎ 为留一统计量，
   a = Σ(θ̄ⱼ - θ̂₍ᵢ₎)³ / (6·[Σ(θ̄ⱼ - θ̂₍ᵢ₎)²]^(3/2))——统计量对
   单点扰动的敏感度偏度，小 n 时主导区间端点的非线性位移；
3. **调整分位**：对置信水平 α 端的标准正态分位 z_α，取
   α* = Φ( z₀ + (z₀ + z_α) / (1 - a·(z₀ + z_α)) )，
   区间端点取 bootstrap 分布的 α* 分位（线性插值，与 percentile
   口径一致）。

退化与回退策略（全部显式落盘，不静默）：

- 样本数 < 2、点估计非有限：``available=false``；
- 全部重抽统计量相同（零重抽样方差）：回退 percentile，
  ``fallback="zero_resample_variance"``；
- 偏差计数占比为 0 或 1（z₀ 非有限）：回退 percentile，
  ``fallback="degenerate_bias_share"``；
- 加速分母为 0（jackknife 无离散度）：a=0，BCa 退化为 BC（仅
  偏差校正），记 ``notes``；
- 调整分位分母 1 - a·(z₀+z_α) ≤ 0：回退 percentile，
  ``fallback="acceleration_out_of_range"``；
- 调整分位夹取到 [1/(B+1), B/(B+1)]：区间端点不外推到
  bootstrap 支撑之外（保守约定，记入 ``clamped``）。

确定性：重抽用局部 ``random.Random(seed)``（不触碰全局 RNG）；
对比层的逐对比种子由 ``blake2b(标签|基线种子)`` 派生（与路由
干预 bootstrap 种子同一约定）。同输入同种子逐位一致。

口径声明（重要）：

- 本模块是**事后敏感性证据**：不改变任何 Holm/TOST/多重校正
  判定，不进入任何 p 值家族，预注册口径的显著性判定仍以主管线
  （配对 t + 符号翻转 + Holm）为准；
- 与主管线 CI 的 0 覆盖比较只在同为 95% 水平时有意义（主管线
  ``ci95_*`` 是 95% 约定）；其他水平只报告 BCa 区间本身；
- BCa 对 n≥3 的配对差值最有意义；n=2 时 jackknife 加速恒为 0
  （仅剩偏差校正），报告会记 ``notes``。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，与 ``exp/analysis`` 包内其它模块一样由 pytest + unittest
运行时门兜底。
"""

from __future__ import annotations

from hashlib import blake2b
import math
import random
import statistics
from typing import TYPE_CHECKING, Any, Callable

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence, count_labels
from exp.analysis._format import format_finite as _format

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BCA_BOOTSTRAP_SCHEMA = "smelt-isr/bca-bootstrap/v1"
BCA_CONTRAST_SENSITIVITY_SCHEMA = "smelt-isr/bca-contrast-sensitivity/v1"

# 重分次数与置信水平的合法范围（与 seed_stability 的 bootstrap
# 充分性诊断同一量级约定：B<100 时区间边界抖动已不可判读）。
_DEFAULT_RESAMPLES = 10_000
_MIN_RESAMPLES = 100
_MAX_RESAMPLES = 1_000_000
_MIN_LEVEL = 0.5
_MAX_LEVEL = 0.999
# BCa 至少需要 2 个样本（jackknife 留一可定义）；n=2 时加速恒 0。
_MIN_SAMPLES = 2
# 主管线对比 CI 的固定水平（95% 约定）：只有该水平下才做 0 覆盖比较。
_PIPELINE_CI_LEVEL = 0.95

_NORM = statistics.NormalDist()


def _mean_statistic(values: Sequence[float]) -> float:
    """默认统计量：均值（fsum 保证浮点求和确定性）。"""
    return math.fsum(values) / float(len(values))


def validate_bca_bootstrap_options(
    *,
    n_resamples: int = _DEFAULT_RESAMPLES,
    level: float = _PIPELINE_CI_LEVEL,
) -> str | None:
    """校验 BCa 选项；非法时返回错误信息，合法返回 None。"""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        return "--bca-resamples 必须是整数"
    if n_resamples < _MIN_RESAMPLES:
        return f"--bca-resamples 至少为 {_MIN_RESAMPLES}：重分次数过小时区间边界本身不可判读"
    if n_resamples > _MAX_RESAMPLES:
        return f"--bca-resamples 不能超过 {_MAX_RESAMPLES}"
    number = as_finite_float(level)
    if number is None or not (_MIN_LEVEL < number < _MAX_LEVEL):
        return (
            f"--bca-level 必须在 ({_MIN_LEVEL}, {_MAX_LEVEL}) 开区间内："
            "0/1 端点的分位数外推到 bootstrap 支撑之外没有意义"
        )
    return None


def _quantile_linear(sorted_values: list[float], q: float) -> float:
    """线性插值分位数（与 ``_percentile_interval`` 的 torch 口径一致）。"""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    position = q * float(n - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - float(lower)
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _call_statistic(
    statistic: Callable[[Sequence[float]], float],
    values: Sequence[float],
) -> tuple[float | None, str | None]:
    """调用自定义统计量并折叠异常/非有限返回值。

    返回 ``(值, 失败原因)``：成功时为 ``(float, None)``；抛异常或无法转成
    浮点（如返回 ``None``）时为 ``(None, "statistic_failed")``；返回
    NaN/inf 时为 ``(None, "statistic_nonfinite")``。自定义统计量属于外部
    可调用对象，任何失败都按模块契约退化，绝不能让异常逃出
    ``bca_bootstrap_interval``。
    """
    try:
        value = float(statistic(values))
    except Exception:
        return None, "statistic_failed"
    if not math.isfinite(value):
        return None, "statistic_nonfinite"
    return value, None


def _estimate_statistic(
    statistic: Callable[[Sequence[float]], float],
    finite: list[float],
) -> tuple[float | None, str | None]:
    """全样本点估计；统计量失败时返回 (None, 降级原因)。"""
    if not finite:
        return None, None
    value, failure = _call_statistic(statistic, finite)
    if value is not None:
        return value, None
    return None, (
        "estimate_nonfinite" if failure == "statistic_nonfinite" else "estimate_statistic_failed"
    )


def _percentile_interval(
    resamples: list[float], low_q: float, high_q: float
) -> tuple[float, float]:
    ordered = sorted(resamples)
    return (
        _quantile_linear(ordered, low_q),
        _quantile_linear(ordered, high_q),
    )


def _resample_distribution(
    finite: list[float],
    statistic: Callable[[Sequence[float]], float],
    n_resamples: int,
    rng: random.Random,
) -> tuple[list[float], str | None]:
    """B 次有放回重抽的统计量分布（局部 RNG，确定性）。

    返回 ``(分布, 失败原因)``；统计量在任一次重抽中抛异常或返回非有限值
    时分布不可用，由调用方按退化报告处理（不把 NaN/inf 混进分位数）。
    """
    n = len(finite)
    distribution: list[float] = []
    for _ in range(n_resamples):
        value, failure = _call_statistic(statistic, [finite[rng.randrange(n)] for _ in range(n)])
        if value is None:
            return [], failure or "statistic_failed"
        distribution.append(value)
    return distribution, None


def _prepare_bca_resamples(
    finite: list[float],
    statistic: Callable[[Sequence[float]], float],
    n_resamples: int,
    seed: int | None,
) -> tuple[list[float], str | None]:
    """重抽统计量分布；统计量失败时返回 (空列表, 降级原因)。"""
    rng = random.Random(0 if seed is None else int(seed))
    resamples, failure = _resample_distribution(finite, statistic, int(n_resamples), rng)
    if failure is None:
        return resamples, None
    return [], (
        "resample_statistic_nonfinite"
        if failure == "statistic_nonfinite"
        else "resample_statistic_failed"
    )


def _jackknife_values(
    samples: list[float], statistic: Callable[[Sequence[float]], float]
) -> tuple[list[float], list[str]]:
    """留一统计量 θ̂₍ᵢ₎；自定义统计量的任何失败都按退化处理。"""
    notes: list[str] = []
    values: list[float] = []
    for index in range(len(samples)):
        left_out = samples[:index] + samples[index + 1 :]
        try:
            value = float(statistic(left_out))
        except Exception:
            notes.append("jackknife_statistic_failed")
            return [], notes
        if not math.isfinite(value):
            notes.append("jackknife_statistic_nonfinite")
            return [], notes
        values.append(value)
    return values, notes


def _acceleration(jackknife: list[float]) -> tuple[float, list[str]]:
    """jackknife 加速 a；分母为 0 时返回 0（退化为 BC）。

    Efron (1987) 的约定：分子为 Σ(θ̄ − θ̂₍ᵢ₎)³（均值减留一值），
    符号与「统计量对单点扰动的敏感度偏度」一致。
    """
    notes: list[str] = []
    mean = math.fsum(jackknife) / float(len(jackknife))
    deviations = [mean - value for value in jackknife]
    sum_sq = math.fsum(dev * dev for dev in deviations)
    if sum_sq <= 0.0:
        notes.append("zero_jackknife_dispersion")
        return 0.0, notes
    sum_cubed = math.fsum(dev * dev * dev for dev in deviations)
    value = sum_cubed / (6.0 * (sum_sq**1.5))
    if not math.isfinite(value):
        notes.append("acceleration_nonfinite")
        return 0.0, notes
    return value, notes


def _adjusted_alpha(z0: float, acceleration: float, z_end: float) -> float | None:
    """BCa 调整分位 α* = Φ(z₀ + (z₀+z_α)/(1 - a·(z₀+z_α)))。"""
    total = z0 + z_end
    denominator = 1.0 - acceleration * total
    if denominator <= 0.0:
        return None
    return float(_NORM.cdf(z0 + total / denominator))


def _bias_correction_z0(resamples: list[float], estimate: float) -> tuple[float, float] | None:
    """偏差校正 (z₀, 占比)；偏差计数占比为 0/1 时非有限，返回 None。"""
    bias_share = sum(1 for value in resamples if value < estimate) / float(len(resamples))
    if bias_share <= 0.0 or bias_share >= 1.0:
        return None
    return float(_NORM.inv_cdf(bias_share)), bias_share


def _unavailable_report(reason: str, **extra: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": BCA_BOOTSTRAP_SCHEMA,
        "available": False,
        "reason": reason,
        "method": "bca",
    }
    report.update(extra)
    return report


def _unavailable_reason(
    option_error: str | None,
    finite: list[float],
    estimate: float | None,
    estimate_failure: str | None = None,
) -> str | None:
    """按序给出「不可计算 BCa」的原因；全部通过时返回 None。"""
    if option_error is not None:
        return option_error
    n = len(finite)
    if n == 0:
        return "no_finite_samples"
    if n == 1:
        return "single_sample"
    if n < _MIN_SAMPLES:
        return f"insufficient_samples({n})"
    if estimate is None or not math.isfinite(estimate):
        return estimate_failure or "estimate_nonfinite"
    return None


def _with_percentile_fallback(report: dict[str, Any], reason: str, note: str) -> dict[str, Any]:
    """把一份可用的报告降级为 percentile 回退（原因与说明落盘）。"""
    report["fallback"] = reason
    report["interval"] = dict(report["percentile_interval"])
    report["notes"].append(note)
    return report


def bca_bootstrap_interval(
    samples: Sequence[object],
    *,
    statistic: Callable[[Sequence[float]], float] | None = None,
    n_resamples: int = _DEFAULT_RESAMPLES,
    level: float = _PIPELINE_CI_LEVEL,
    seed: int | None = 0,
) -> dict[str, Any]:
    """对样本统计量计算 BCa bootstrap 区间（确定性）。

    ``statistic`` 缺省为均值；传入可调用对象时对其施加 jackknife
    （自定义统计量抛异常/返回非有限值时整份报告按退化处理：全样本调用
    失败返回 ``estimate_statistic_failed`` 或 ``estimate_nonfinite``，
    重抽阶段失败返回 ``resample_statistic_failed`` /
    ``resample_statistic_nonfinite``）。
    ``seed`` 为 None 时按 0 处理（确定性默认）；重抽只使用局部
    ``random.Random``，不触碰全局 RNG 状态。
    """
    option_error = validate_bca_bootstrap_options(n_resamples=n_resamples, level=level)
    finite: list[float] = []
    for value in as_sequence(samples):
        number = as_finite_float(value)
        if number is not None:
            finite.append(number)
    n = len(finite)
    stat = _mean_statistic if statistic is None else statistic
    # 全样本点估计失败（抛异常/None → estimate_statistic_failed，
    # NaN/inf → estimate_nonfinite）按契约降级为不可用报告。
    estimate, estimate_failure = _estimate_statistic(stat, finite)
    unavailable = _unavailable_reason(option_error, finite, estimate, estimate_failure)
    resamples: list[float] = []
    if unavailable is None:
        resamples, unavailable = _prepare_bca_resamples(finite, stat, n_resamples, seed)
    if unavailable is not None or estimate is None:
        return _unavailable_report(unavailable or "estimate_nonfinite", n=n)
    half = (1.0 - level) / 2.0
    percentile_low, percentile_high = _percentile_interval(resamples, half, 1.0 - half)

    report: dict[str, Any] = {
        "schema": BCA_BOOTSTRAP_SCHEMA,
        "available": True,
        "method": "bca",
        "n": n,
        "n_resamples": int(n_resamples),
        "level": float(level),
        "seed": 0 if seed is None else int(seed),
        "estimate": estimate,
        "percentile_interval": {"low": percentile_low, "high": percentile_high},
        "fallback": None,
        "notes": [],
    }
    if max(resamples) - min(resamples) <= 0.0:
        return _with_percentile_fallback(
            report,
            "zero_resample_variance",
            "全部重抽统计量相同：BCa 与 percentile 都退化为该点",
        )

    bias = _bias_correction_z0(resamples, estimate)
    if bias is None:
        return _with_percentile_fallback(
            report,
            "degenerate_bias_share",
            "偏差计数占比为 0/1（z0 非有限）：回退 percentile 区间",
        )
    z0, bias_share = bias
    report["bias_share"] = bias_share
    report["z0"] = z0

    jackknife, notes = _jackknife_values(finite, stat)
    report["notes"].extend(notes)
    if not jackknife:
        return _with_percentile_fallback(report, "jackknife_unavailable", "留一统计量不可计算")
    acceleration, accel_notes = _acceleration(jackknife)
    report["acceleration"] = acceleration
    report["notes"].extend(accel_notes)

    alpha_low = _adjusted_alpha(z0, acceleration, float(_NORM.inv_cdf(half)))
    alpha_high = _adjusted_alpha(z0, acceleration, float(_NORM.inv_cdf(1.0 - half)))
    if alpha_low is None or alpha_high is None:
        return _with_percentile_fallback(
            report,
            "acceleration_out_of_range",
            "调整分位分母 1-a(z0+z)<=0：回退 percentile 区间",
        )
    report["adjusted_alpha"] = {"low": alpha_low, "high": alpha_high}

    rank_floor = 1.0 / (float(n_resamples) + 1.0)
    rank_ceiling = float(n_resamples) / (float(n_resamples) + 1.0)
    clamped_low = min(max(alpha_low, rank_floor), rank_ceiling)
    clamped_high = min(max(alpha_high, rank_floor), rank_ceiling)
    if clamped_low != alpha_low or clamped_high != alpha_high:
        report["clamped"] = True

    interval_low, interval_high = _percentile_interval(resamples, clamped_low, clamped_high)
    if interval_low > interval_high:
        interval_low, interval_high = interval_high, interval_low
    report["interval"] = {"low": interval_low, "high": interval_high}
    return report


def format_bca_bootstrap_summary(report: Mapping[str, Any]) -> list[str]:
    """把单份 BCa 区间报告渲染成终端摘要行。"""
    if not report.get("available"):
        return [f"[bca] 不可用：{report.get('reason', 'unknown')}"]
    interval = as_mapping(report.get("interval"))
    percentile = as_mapping(report.get("percentile_interval"))
    header = (
        f"[bca] estimate={_format(report.get('estimate'))} "
        f"bca=[{_format(interval.get('low'))}, {_format(interval.get('high'))}] "
        f"percentile=[{_format(percentile.get('low'))}, {_format(percentile.get('high'))}]"
    )
    if report.get("fallback"):
        header += f" fallback={report.get('fallback')}"
    return [
        header,
        (
            f"[bca] z0={_format(report.get('z0'))} "
            f"a={_format(report.get('acceleration'))} "
            f"bias_share={_format(report.get('bias_share'), '.3f', 1.0)} "
            f"B={report.get('n_resamples')} seed={report.get('seed')}"
        ),
    ]


def _derived_contrast_seed(baseline: object, variant: object, seed_base: int) -> int:
    """逐对比种子：blake2b(标签|基线种子) 派生（确定性、可复算）。"""
    payload = (f"{BCA_CONTRAST_SENSITIVITY_SCHEMA}|{baseline}|{variant}|{int(seed_base)}").encode()
    digest = blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _zero_crossing_verdict(pipeline: Mapping[str, Any], bca: Mapping[str, Any]) -> str | None:
    """主管线 CI 与 BCa 区间的 0 覆盖对照（同为 95% 才有意义）。"""
    pl = as_finite_float(pipeline.get("low"))
    ph = as_finite_float(pipeline.get("high"))
    bl = as_finite_float(bca.get("low"))
    bh = as_finite_float(bca.get("high"))
    if pl is None or ph is None or bl is None or bh is None:
        return None
    pipeline_excludes = pl > 0.0 or ph < 0.0
    bca_excludes = bl > 0.0 or bh < 0.0
    if pipeline_excludes and bca_excludes:
        return "both_exclude_zero"
    if pipeline_excludes:
        return "pipeline_exclude_bca_include"
    if bca_excludes:
        return "pipeline_include_bca_exclude"
    return "both_include_zero"


def _contrast_bca_entry(
    row: Mapping[str, Any],
    *,
    n_resamples: int,
    level: float,
    seed_base: int,
) -> tuple[dict[str, Any], str | None, bool]:
    """单个对比的 BCa 敏感性条目；返回 (entry, 判定, 是否回退)。"""
    paired = [
        number
        for number in (
            as_finite_float(value) for value in as_sequence(row.get("paired_differences"))
        )
        if number is not None
    ]
    baseline = row.get("baseline")
    variant = row.get("variant")
    if len(paired) < _MIN_SAMPLES:
        return (
            {
                "baseline": baseline,
                "variant": variant,
                "available": False,
                "reason": "no_paired_differences",
            },
            None,
            False,
        )
    contrast_seed = _derived_contrast_seed(baseline, variant, seed_base)
    bca = bca_bootstrap_interval(
        paired,
        n_resamples=n_resamples,
        level=level,
        seed=contrast_seed,
    )
    entry: dict[str, Any] = {
        "baseline": baseline,
        "variant": variant,
        "n": len(paired),
        "delta": row.get("delta"),
        "available": bool(bca.get("available")),
        "bca": bca,
        "confounded": bool(row.get("confounded")),
    }
    zero_crossing: str | None = None
    comparison_note: str | None = None
    pipeline_low = as_finite_float(row.get("ci95_low"))
    pipeline_high = as_finite_float(row.get("ci95_high"))
    if pipeline_low is not None and pipeline_high is not None:
        if abs(level - _PIPELINE_CI_LEVEL) < 1e-12:
            pipeline_interval = {"low": pipeline_low, "high": pipeline_high}
            entry["pipeline_interval"] = pipeline_interval
            zero_crossing = _zero_crossing_verdict(
                pipeline_interval, as_mapping(bca.get("interval"))
            )
        else:
            comparison_note = "pipeline ci95_* 是 95% 约定；level≠0.95 时不做 0 覆盖比较"
    entry["comparison_note"] = comparison_note
    entry["zero_crossing"] = zero_crossing
    bca_interval = as_mapping(bca.get("interval"))
    percentile_interval = as_mapping(bca.get("percentile_interval"))
    if (
        bca.get("available")
        and bca_interval
        and percentile_interval
        and float(percentile_interval["high"]) > float(percentile_interval["low"])
    ):
        bca_width = float(bca_interval["high"]) - float(bca_interval["low"])
        pct_width = float(percentile_interval["high"]) - float(percentile_interval["low"])
        entry["width_shift_relative"] = (bca_width - pct_width) / pct_width
    return entry, zero_crossing, bool(bca.get("fallback"))


def run_bca_contrast_sensitivity(
    contrasts: Sequence[object],
    *,
    metric: str = "val_loss",
    n_resamples: int = _DEFAULT_RESAMPLES,
    level: float = _PIPELINE_CI_LEVEL,
    seed: int = 0,
) -> dict[str, Any]:
    """对对比行集合逐项补算 BCa 区间，并与主管线 CI 做 0 覆盖对照。

    输入是 ``comparison_analysis.json`` 里 ``reference_contrasts`` /
    ``contrasts`` 家族的对比行（需要 ``paired_differences``）。
    输出是可落盘的敏感性报告：headline 判定不变，只回答
    「把 percentile/t 区间换成 BCa 后，结论的区间证据是否改变」。
    """
    option_error = validate_bca_bootstrap_options(n_resamples=n_resamples, level=level)
    report: dict[str, Any] = {
        "schema": BCA_CONTRAST_SENSITIVITY_SCHEMA,
        "metric": metric,
        "level": float(level),
        "n_resamples": int(n_resamples),
        "seed_base": int(seed),
        "available": False,
        "entries": [],
        "verdict_counts": {},
        "n_fallbacks": 0,
        "advisories": [],
    }
    if option_error is not None:
        report["reason"] = option_error
        return report

    entries: list[dict[str, Any]] = []
    verdict_counts: dict[str, int] = {}
    n_fallbacks = 0
    for contrast in as_sequence(contrasts):
        row = as_mapping(contrast)
        entry, verdict, fallback = _contrast_bca_entry(
            row, n_resamples=n_resamples, level=level, seed_base=int(seed)
        )
        entries.append(entry)
        if verdict is not None:
            count_labels(verdict_counts, verdict)
        if fallback:
            n_fallbacks += 1

    n_analyzed = sum(1 for entry in entries if entry.get("available"))
    advisories: list[str] = []
    if verdict_counts.get("pipeline_exclude_bca_include"):
        advisories.append(
            "存在主管线 95% CI 不含 0、BCa 区间含 0 的对比：这些对比的"
            "区间证据对区间构造方式敏感，应在报告中披露（headline 判定"
            "仍以预注册口径为准）"
        )
    if verdict_counts.get("pipeline_include_bca_exclude"):
        advisories.append(
            "存在主管线 95% CI 含 0、BCa 区间不含 0 的对比：BCa 证据更强，"
            "但不改变预注册口径的判定，可作为加种子前的旁证"
        )
    if n_fallbacks:
        advisories.append(
            f"{n_fallbacks} 个对比的 BCa 计算触发退化回退（详情见各自 fallback 字段）"
        )
    report.update(
        {
            "available": n_analyzed > 0,
            "n_contrasts": len(entries),
            "n_analyzed": n_analyzed,
            "entries": entries,
            "verdict_counts": verdict_counts,
            "n_fallbacks": n_fallbacks,
            "advisories": advisories,
        }
    )
    if not n_analyzed:
        report["reason"] = "no_contrasts_with_paired_differences"
    return report


def format_bca_sensitivity_summary(report: Mapping[str, Any]) -> list[str]:
    """把对比层敏感性报告渲染成终端摘要行。"""
    if not report.get("available"):
        return [f"[bca-sensitivity] 不可用：{report.get('reason', 'unknown')}"]
    lines = [
        (
            f"[bca-sensitivity] metric={report.get('metric')} "
            f"level={_format(report.get('level'), '.2f', 1.0)} "
            f"B={report.get('n_resamples')} "
            f"对比 {report.get('n_contrasts')} 项 / 可分析 {report.get('n_analyzed')} 项 / "
            f"回退 {report.get('n_fallbacks')} 项"
        )
    ]
    verdict_counts = as_mapping(report.get("verdict_counts"))
    if verdict_counts:
        lines.append(
            "[bca-sensitivity] 0 覆盖对照："
            + ", ".join(f"{key}={value}" for key, value in sorted(verdict_counts.items()))
        )
    lines.extend(
        f"[bca-sensitivity][advisory] {advisory}"
        for advisory in as_sequence(report.get("advisories"))
    )
    for item in as_sequence(report.get("entries")):
        row = as_mapping(item)
        if not row.get("available"):
            continue
        bca = as_mapping(row.get("bca"))
        interval = as_mapping(bca.get("interval"))
        pipeline = as_mapping(row.get("pipeline_interval"))
        label = f"{row.get('baseline')}→{row.get('variant')}"
        if pipeline:
            lines.append(
                f"[bca-sensitivity] {label}: "
                f"pipeline=[{_format(pipeline.get('low'))}, {_format(pipeline.get('high'))}] "
                f"bca=[{_format(interval.get('low'))}, {_format(interval.get('high'))}] "
                f"zero_crossing={row.get('zero_crossing')}"
            )
        else:
            fallback = bca.get("fallback")
            suffix = "" if not fallback else f" fallback={fallback}"
            lines.append(
                f"[bca-sensitivity] {label}: "
                f"bca=[{_format(interval.get('low'))}, {_format(interval.get('high'))}]"
                f"{suffix}"
            )
    return lines
