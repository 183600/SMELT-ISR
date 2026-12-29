"""多重宇宙分析（specification curve / multiverse analysis）。

预注册锁定了**主分析口径**（判定指标、方向、最小效应、共同步数、
等价界），但分析阶段仍然保留一批「同样可辩护、却没有被预注册
锁定」的选择：换一个判定指标、换一个稳健位置估计量（截尾均值/
中位数）……这些残余的「分析者自由度」是 p-hacking 的最后一个
入口。本模块把可从已归档指标直接复算的规范集合枚举出来，报告
**效应与显著性在规范之间的分布**，并核对预注册口径在多重宇宙里
是典型值还是离群值（Steegen et al. 2016; Simonsohn et al. 2020）。

两个规范轴（全部只读复用 ``--compare`` 已算出的证据，不重算主
判定）：

- **指标轴**：同一对比在所有可用的最终评估点指标上的效应剖面
  （复用 ``cross_metric`` 的逐指标条目；同源指标族内的指标高度
  相关，份额统计按族去相关披露，不当作独立证据）；
- **估计量轴**：对逐种子配对差值分别取均值（与主 t 检验同口径）、
  20% 对称截尾均值与中位数，各附确定性配对 bootstrap 95% 区间。

口径声明：

- 这是**描述性稳健性展示**，不是新的确证检验：不进入 Holm 家族、
  不改变任何显著性/等价性判定，也不产生可声称的确认性 p 值；
- 规范之间共享同一批种子与同一批数据，份额不是独立证据的个数；
- 预注册主口径仍是唯一的确认性口径；多重宇宙的作用是回答
  「如果当初换一个同样可辩护的口径，结论还会一样吗」，并在
  主口径位于规范分布尾部时给出预警。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from collections.abc import Callable, Mapping, Sequence
import hashlib
import math
import random
import statistics
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence, count_labels
from exp.analysis._format import format_count_pairs as _count_text
from exp.analysis._format import format_finite as _format_number

MULTIVERSE_SCHEMA = "smelt-isr/multiverse-analysis/v1"

_ALPHA = 0.05
_DEFAULT_TRIM = 0.2
_DEFAULT_N_BOOTSTRAP = 2000
# 对称截尾比例的合法上界：每侧截去 floor(n*trim) 个观测，比例
# 超过 0.5 时两侧会互相越过（只剩不足一个观测）。0.475 留出
# 「至少保留中位两个观测」的余量。
_MAX_TRIM = 0.475
_MIN_BOOTSTRAP = 100
# 估计量规范的最低配对种子数：与主统计管线的 _MIN_SEEDS_FOR_STATS
# 同口径——配对差值少于 3 个时不做任何稳健估计量，避免把 n=2 的
# 「截尾=均值=中位数」伪装成三份证据。
_MIN_PAIRS_FOR_SPEC = 3
_MIN_PAIRS_FOR_CI = 2
# 离群围栏需要的「其余指标规范」个数：围栏基于四分位，规范太少时
# 围栏没有意义。
_MIN_SPECS_FOR_FENCE = 4
_TRIM_BOTH_SIDES = 2
_CI_LOWER_QUANTILE = 0.025
_CI_UPPER_QUANTILE = 0.975


def validate_multiverse_options(
    *,
    trim: float = _DEFAULT_TRIM,
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
) -> str | None:
    """校验多重宇宙分析的选项；非法时返回错误信息。"""
    trim_value = as_finite_float(trim)
    if trim_value is None or not 0.0 < trim_value <= _MAX_TRIM:
        return (
            f"--multiverse-trim 必须落在 (0, {_MAX_TRIM}]：每侧按"
            "该比例对称截尾，比例过大时只剩不足一个观测"
        )
    if n_bootstrap < 0:
        return "--multiverse-bootstrap 不能为负（0 = 关闭区间重采样）"
    if 0 < n_bootstrap < _MIN_BOOTSTRAP:
        return (
            f"--multiverse-bootstrap 至少为 {_MIN_BOOTSTRAP}（百分位"
            "区间在重分次数过少时不可判读），或显式设为 0 关闭"
        )
    return None


def _trimmed_mean(values: Sequence[float], trim: float) -> float | None:
    """对称截尾均值；截尾把样本掏空时退回中位数（并保持有限）。"""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    cut = math.floor(n * trim)
    if _TRIM_BOTH_SIDES * cut >= n:
        cut = (n - 1) // 2
    kept = ordered[cut : n - cut]
    if not kept:
        return None
    return sum(kept) / len(kept)


def _bootstrap_seed(label: str, estimator: str) -> int:
    digest = hashlib.blake2b(
        f"multiverse|{label}|{estimator}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big")


def _paired_bootstrap_ci(
    values: Sequence[float],
    estimator: str,
    statistic: Callable[[Sequence[float]], float | None],
    *,
    n_bootstrap: int,
    label: str,
) -> tuple[float | None, float | None, str | None]:
    """配对差值上的确定性百分位 bootstrap 区间（估计量轴专用）。

    重采样单位是「种子对」：有放回抽取 n 个配对差值再重算
    统计量。随机种子由对比标签与估计量名确定性派生，不消耗
    全局 RNG，同输入永远得到同一区间。
    """
    if n_bootstrap <= 0:
        return None, None, "bootstrap_disabled"
    n = len(values)
    if n < _MIN_PAIRS_FOR_CI:
        return None, None, "insufficient_pairs"
    rng = random.Random(_bootstrap_seed(label, estimator))
    replicates: list[float] = []
    for _ in range(n_bootstrap):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        value = statistic(sample)
        if value is None or not math.isfinite(value):
            continue
        replicates.append(value)
    if len(replicates) < _MIN_BOOTSTRAP:
        return None, None, "insufficient_valid_replicates"
    replicates.sort()
    low_index = max(0, math.floor(_CI_LOWER_QUANTILE * len(replicates)) - 1)
    high_index = min(
        len(replicates) - 1,
        math.ceil(_CI_UPPER_QUANTILE * len(replicates)) - 1,
    )
    return replicates[low_index], replicates[high_index], None


def _sign(value: float | None) -> int:
    number = as_finite_float(value)
    if number is None or number == 0.0:
        return 0
    return 1 if number > 0.0 else -1


def _metric_comparable_effect(
    entry: Mapping[str, Any],
    default_higher_is_better: bool,
) -> tuple[float | None, str | None]:
    """提取可跨指标比较的无量纲改善效应量。

    优先 ``improvement_hedges_g``（已按改善方向折算），缺失时退回
    ``improvement_cliffs_delta``，再退回按指标方向折算的
    ``relative_delta``；三者均缺失时返回 ``(None, None)``，调用方
    不得用原始 Δ 跨量纲构造 IQR 围栏。
    """
    hedges = as_finite_float(entry.get("improvement_hedges_g"))
    if hedges is not None:
        return hedges, "improvement_hedges_g"
    cliffs = as_finite_float(entry.get("improvement_cliffs_delta"))
    if cliffs is not None:
        return cliffs, "improvement_cliffs_delta"
    relative = as_finite_float(entry.get("relative_delta"))
    if relative is not None:
        higher_is_better = entry.get("higher_is_better")
        if not isinstance(higher_is_better, bool):
            higher_is_better = default_higher_is_better
        # relative_delta 是原始 delta / |mean_baseline|；按改善方向折算。
        return (
            relative if higher_is_better else -relative,
            "relative_delta",
        )
    return None, None


def _metric_specs(
    contrast: Mapping[str, Any],
    *,
    default_higher_is_better: bool = False,
) -> list[dict[str, Any]]:
    """指标轴规范：复用 cross_metric 的逐指标条目，不重算。"""
    cross = as_mapping(contrast.get("cross_metric"))
    entries = as_sequence(cross.get("metrics"))
    specs: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        improvement = as_finite_float(entry.get("improvement"))
        if improvement is None:
            continue
        entry_higher_is_better = entry.get("higher_is_better")
        if not isinstance(entry_higher_is_better, bool):
            entry_higher_is_better = default_higher_is_better
        comparable, measure = _metric_comparable_effect(entry, entry_higher_is_better)
        p_value = as_finite_float(entry.get("p_value"))
        specs.append(
            {
                "axis": "metric",
                "spec": str(entry.get("metric")),
                "family": str(entry.get("family") or "other"),
                # improvement 保留原始指标单位的 Δ，供展示与既有份额口径；
                # 跨指标离群围栏只能使用 comparable_improvement（无量纲）。
                "improvement": improvement,
                "raw_improvement": improvement,
                "comparable_improvement": comparable,
                "comparable_measure": measure,
                "p_value": p_value,
                "significant": bool(entry.get("significant")) and p_value is not None,
            }
        )
    return specs


def _estimator_specs(
    contrast: Mapping[str, Any],
    *,
    higher_is_better: bool,
    trim: float,
    n_bootstrap: int,
) -> list[dict[str, Any]]:
    """估计量轴规范：对逐种子配对差值取稳健位置估计量。"""
    raw = contrast.get("paired_differences")
    if not isinstance(raw, (list, tuple)):
        return []
    differences = [value for value in (as_finite_float(item) for item in raw) if value is not None]
    if len(differences) < _MIN_PAIRS_FOR_SPEC:
        return []
    # 配对差值是 variant−baseline（原始指标方向）；统一折算成
    # 「改善」方向，与指标轴的 improvement 同口径：越低越好的
    # 指标取相反数，越高越好的指标保持原值。
    oriented = [-value if not higher_is_better else value for value in differences]
    label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
    estimators: list[tuple[str, Callable[[Sequence[float]], float | None]]] = [
        ("paired_mean", lambda vals: (sum(vals) / len(vals)) if vals else None),
        (
            f"paired_trimmed_{trim:.2f}",
            lambda vals: _trimmed_mean(vals, trim),
        ),
        ("paired_median", lambda vals: statistics.median(vals) if vals else None),
    ]
    specs: list[dict[str, Any]] = []
    for name, statistic in estimators:
        estimate = statistic(oriented)
        if estimate is None or not math.isfinite(estimate):
            continue
        low, high, reason = _paired_bootstrap_ci(
            oriented,
            name,
            statistic,
            n_bootstrap=n_bootstrap,
            label=label,
        )
        excludes_zero = low is not None and high is not None and (low > 0.0 or high < 0.0)
        specs.append(
            {
                "axis": "estimator",
                "spec": name,
                "improvement": estimate,
                "ci95_low": low,
                "ci95_high": high,
                "ci_excludes_zero": excludes_zero,
                "ci_unavailable_reason": reason,
            }
        )
    return specs


def _primary_improvement(contrast: Mapping[str, Any], *, higher_is_better: bool) -> float | None:
    delta = as_finite_float(contrast.get("delta"))
    if delta is None:
        return None
    # 与 _cross_metric_effect_profile 同口径：improvement 折算成
    # 「变体相对基线是改善还是变差」——越低越好的指标取相反数。
    return -delta if not higher_is_better else delta


def _contrast_comparable_effect(
    contrast: Mapping[str, Any],
    *,
    higher_is_better: bool,
) -> tuple[float | None, str | None]:
    """从对比自身字段回退无量纲改善效应量（Hedges g / Cliff's δ / relative Δ）。"""
    primary = _primary_improvement(contrast, higher_is_better=higher_is_better)
    if primary is None:
        return None, None
    hedges = as_finite_float(contrast.get("hedges_g"))
    if hedges is not None and hedges != 0.0:
        sign = 1.0 if primary > 0.0 else (-1.0 if primary < 0.0 else 0.0)
        return sign * abs(hedges), "improvement_hedges_g"
    cliffs = as_finite_float(contrast.get("cliffs_delta"))
    if cliffs is not None:
        return (
            cliffs if not higher_is_better else -cliffs,
            "improvement_cliffs_delta",
        )
    relative = as_finite_float(contrast.get("relative_delta"))
    if relative is not None:
        return (
            relative if higher_is_better else -relative,
            "relative_delta",
        )
    return None, None


def _primary_comparable_effect(
    contrast: Mapping[str, Any],
    metric_entries: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    higher_is_better: bool,
) -> tuple[float | None, str | None]:
    """主口径指标的无量纲改善效应量（用于跨指标围栏）。

    优先读 cross_metric 里主指标条目的 ``comparable_improvement``；
    缺失时回退对比自身字段（Hedges g 只有幅度，用主口径改善方向
    定符号；Cliff's δ 与 relative_delta 按指标方向折算）。全部缺失
    时返回 ``(None, None)``，调用方应把围栏标为不可用，绝不能退回
    原始 Δ 跨量纲比较。
    """
    for spec in metric_entries:
        if str(spec.get("spec")) != str(metric):
            continue
        value = as_finite_float(spec.get("comparable_improvement"))
        if value is not None:
            return value, str(spec.get("comparable_measure") or "")
    return _contrast_comparable_effect(contrast, higher_is_better=higher_is_better)


def _attach_metric_outlier_fence(
    payload: dict[str, Any],
    *,
    metric: str,
    metric_entries: Sequence[Mapping[str, Any]],
    primary: float | None,
    primary_comparable: float | None,
    primary_comparable_measure: str | None,
    significant: bool,
) -> None:
    """用无量纲指标效应量计算主口径 IQR 离群围栏并写入 payload。"""
    if primary is None or not significant:
        return
    other_metric_comparable = [
        (spec, float(spec["comparable_improvement"]))
        for spec in metric_entries
        if spec.get("spec") != str(metric)
        and as_finite_float(spec.get("comparable_improvement")) is not None
    ]
    fence_reason: str | None = None
    if primary_comparable is None or not primary_comparable_measure:
        fence_reason = "primary_metric_effect_size_missing"
    else:
        comparable_values = [
            value
            for spec, value in other_metric_comparable
            if spec.get("comparable_measure") == primary_comparable_measure
        ]
        if len(comparable_values) < _MIN_SPECS_FOR_FENCE:
            fence_reason = "insufficient_comparable_metric_effects"
        else:
            _, _, low_fence, high_fence = _iqr_fences(comparable_values)
            payload["fences"] = {
                "low": low_fence,
                "high": high_fence,
                "axis": "metric",
                "measure": primary_comparable_measure,
                "n_specs_in_fence": len(comparable_values),
                "primary_comparable_improvement": primary_comparable,
            }
            payload["primary_spec_outlier"] = bool(
                primary_comparable < low_fence or primary_comparable > high_fence
            )
    if fence_reason is not None:
        payload["fence_unavailable_reason"] = fence_reason
        payload["reasons"].append(
            "指标轴离群围栏未计算（"
            + fence_reason
            + "）：缺少可跨指标比较的无量纲效应量，"
            "不能用原始 Δ 直接比较不同量纲指标"
        )


def _iqr_fences(values: Sequence[float]) -> tuple[float, float, float, float]:
    """规范效应的四分位与 1.5×IQR 围栏（Tukey 离群判据）。"""
    ordered = sorted(values)
    n = len(ordered)

    def quantile(probability: float) -> float:
        position = (n - 1) * probability
        low_index = math.floor(position)
        high_index = math.ceil(position)
        if low_index == high_index:
            return ordered[low_index]
        weight = position - low_index
        return ordered[low_index] * (1.0 - weight) + ordered[high_index] * weight

    q1 = quantile(0.25)
    q3 = quantile(0.75)
    iqr = q3 - q1
    return q1, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _contrast_multiverse(
    contrast: Mapping[str, Any],
    *,
    metric: str,
    higher_is_better: bool,
    trim: float,
    n_bootstrap: int,
) -> dict[str, Any]:
    """单个对比的多重宇宙规范集与裁决。"""
    baseline = contrast.get("baseline")
    variant = contrast.get("variant")
    label = f"{baseline}→{variant}"
    primary = _primary_improvement(contrast, higher_is_better=higher_is_better)
    metric_entries = _metric_specs(
        contrast,
        default_higher_is_better=higher_is_better,
    )
    primary_comparable, primary_comparable_measure = _primary_comparable_effect(
        contrast,
        metric_entries,
        metric,
        higher_is_better=higher_is_better,
    )
    estimator_entries = _estimator_specs(
        contrast,
        higher_is_better=higher_is_better,
        trim=trim,
        n_bootstrap=n_bootstrap,
    )
    specs = metric_entries + estimator_entries
    payload: dict[str, Any] = {
        "label": label,
        "baseline": baseline,
        "variant": variant,
        "confounded": bool(contrast.get("confounded")),
        "primary_improvement": primary,
        "primary_comparable_improvement": primary_comparable,
        "primary_comparable_measure": primary_comparable_measure,
        "primary_significant": bool(contrast.get("significant")),
        "n_metric_specs": len(metric_entries),
        "n_estimator_specs": len(estimator_entries),
        "n_specs": len(specs),
        "metric_specs": metric_entries,
        "estimator_specs": estimator_entries,
        "spec_curve": [],
        "share_improving": None,
        "share_significant_metric_specs": None,
        "share_ci_excluding_zero_estimator_specs": None,
        "spec_median_improvement": None,
        "primary_spec_outlier": None,
        "fences": None,
        "fence_unavailable_reason": None,
        "verdict": "not_evaluable",
        "reasons": [],
    }
    if contrast.get("confounded"):
        payload["verdict"] = "confounded"
        payload["reasons"].append("混杂对比不可归因：多重宇宙只对单因子对比有意义")
        return payload
    if not specs:
        payload["reasons"].append("没有可枚举的规范（缺 cross_metric 剖面或逐种子配对差值）")
        return payload
    improvements = [
        float(spec["improvement"])
        for spec in specs
        if as_finite_float(spec.get("improvement")) is not None
    ]
    payload["spec_curve"] = sorted(
        specs,
        key=lambda spec: -(float(spec.get("improvement") or 0.0)),
    )
    payload["share_improving"] = (
        sum(1 for value in improvements if value > 0.0) / len(improvements)
        if improvements
        else None
    )
    significant_metric = [spec for spec in metric_entries if spec["significant"]]
    payload["share_significant_metric_specs"] = (
        len(significant_metric) / len(metric_entries) if metric_entries else None
    )
    ci_specs = [spec for spec in estimator_entries if spec.get("ci95_low") is not None]
    payload["share_ci_excluding_zero_estimator_specs"] = (
        sum(1 for spec in ci_specs if spec["ci_excludes_zero"]) / len(ci_specs)
        if ci_specs
        else None
    )
    payload["spec_median_improvement"] = statistics.median(improvements) if improvements else None
    # 主口径离群判定只在指标轴做，且必须用无量纲效应量；缺少可比
    # 效应量时不触发围栏并显式记录原因（详见 _attach_metric_outlier_fence）。
    _attach_metric_outlier_fence(
        payload,
        metric=metric,
        metric_entries=metric_entries,
        primary=primary,
        primary_comparable=primary_comparable,
        primary_comparable_measure=primary_comparable_measure,
        significant=bool(contrast.get("significant")),
    )
    median_improvement = payload["spec_median_improvement"]
    primary_sign = _sign(primary)
    median_sign = _sign(median_improvement)
    if primary_sign * median_sign == -1:  # 两符号都非零且相反
        payload["verdict"] = "divergent"
        payload["reasons"].append(
            f"主口径方向与多重宇宙中位数方向相反（主口径 {_format_number(primary)}，"
            f"规范中位数 {_format_number(median_improvement)}）：换一个同样"
            "可辩护的口径，结论方向会翻转"
        )
    elif payload["primary_spec_outlier"]:
        payload["verdict"] = "primary_outlier"
        payload["reasons"].append(
            "预注册主口径（分析指标）位于其余指标规范的 1.5×IQR "
            "围栏之外：它可能是规范分布里的有利离群值，结论应披露"
            "这一事实"
        )
    else:
        payload["verdict"] = "consistent"
        payload["reasons"].append("主口径方向与多重宇宙一致，且不在规范分布尾部")
    payload["metric"] = metric
    return payload


def run_multiverse_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    higher_is_better: bool,
    trim: float = _DEFAULT_TRIM,
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
) -> dict[str, Any]:
    """枚举可辩护的分析规范并汇总规范曲线（只读，不重算主判定）。

    ``contrasts`` 是 ``--compare`` 的对比记录（单因子 +
    ``--compare-baseline`` 直接对比）。指标轴复用每个对比已算出的
    ``cross_metric`` 剖面；估计量轴从逐种子配对差值复算三个稳健
    位置估计量。返回结构随 ``comparison_analysis.json`` 的
    ``multiverse_analysis`` 落盘。
    """
    payload: dict[str, Any] = {
        "schema": MULTIVERSE_SCHEMA,
        "metric": metric,
        "trim": float(trim),
        "n_bootstrap": n_bootstrap,
        "available": False,
        "reason": None,
        "n_contrasts": 0,
        "n_evaluable_contrasts": 0,
        "entries": [],
        "verdict_counts": {},
        "n_divergent": 0,
        "n_primary_outlier": 0,
        "advisories": [],
        "note": (
            "多重宇宙分析是描述性稳健性展示：规范之间共享同一批"
            "种子与数据（指标族内的指标还高度相关），份额不是"
            "独立证据个数；不进入 Holm 家族、不改变显著性/等价性"
            "判定。预注册主口径仍是唯一确认性口径"
        ),
    }
    error = validate_multiverse_options(trim=trim, n_bootstrap=n_bootstrap)
    if error is not None:
        payload["reason"] = error
        return payload
    records = [contrast for contrast in contrasts if isinstance(contrast, Mapping)]
    payload["n_contrasts"] = len(records)
    if not records:
        payload["reason"] = "没有可分析的对比"
        return payload
    entries = [
        _contrast_multiverse(
            contrast,
            metric=str(metric),
            higher_is_better=bool(higher_is_better),
            trim=trim,
            n_bootstrap=n_bootstrap,
        )
        for contrast in records
    ]
    payload["entries"] = entries
    verdict_counts: dict[str, int] = {}
    for entry in entries:
        count_labels(verdict_counts, entry.get("verdict"))
    payload["verdict_counts"] = verdict_counts
    evaluable = [
        entry
        for entry in entries
        if entry.get("verdict") in ("consistent", "divergent", "primary_outlier")
    ]
    payload["n_evaluable_contrasts"] = len(evaluable)
    payload["n_divergent"] = verdict_counts.get("divergent", 0)
    payload["n_primary_outlier"] = verdict_counts.get("primary_outlier", 0)
    payload["available"] = any(entry.get("n_specs", 0) > 0 for entry in entries)
    if not payload["available"]:
        payload["reason"] = "所有对比都缺少规范证据（cross_metric 剖面与逐种子配对差值均不可用）"
        return payload
    advisories: list[str] = payload["advisories"]
    for entry in entries:
        label = str(entry.get("label"))
        if entry.get("verdict") == "divergent":
            advisories.append(
                f"[multiverse-divergent] {label}：主口径与规范中位数方向相反，结论对口径选择不稳健"
            )
        elif entry.get("verdict") == "primary_outlier":
            advisories.append(
                f"[multiverse-outlier] {label}：主口径显著且位于其余指标"
                "规范的 IQR 围栏之外，应在报告中披露"
            )
    return payload


def format_multiverse_summary(report: Mapping[str, Any]) -> list[str]:
    """把多重宇宙分析渲染成终端可打印的多行文本。"""
    lines = [
        f"[multiverse] 多重宇宙分析（specification curve；指标轴 + 估计量轴，"
        f"截尾比例 {report.get('trim')}，bootstrap {report.get('n_bootstrap')} 次）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason')}")
        return lines
    counts = as_mapping(report.get("verdict_counts"))
    lines.append(f"  裁决分布: {_count_text(counts)}")
    for entry in as_sequence(report.get("entries")):
        if not isinstance(entry, Mapping):
            continue
        label = str(entry.get("label"))
        n_specs = entry.get("n_specs")
        if not n_specs:
            lines.append(f"  {label}: 无可枚举规范")
            continue
        if entry.get("confounded"):
            lines.append(f"  [confounded] {label}: 混杂对比不参与多重宇宙")
            continue
        share = entry.get("share_improving")
        share_text = _format_number(share, ".0%") if as_finite_float(share) is not None else "NA"
        median_text = _format_number(entry.get("spec_median_improvement"), "+.4g")
        marker = {
            "divergent": "[multiverse-divergent]",
            "primary_outlier": "[multiverse-outlier]",
            "confounded": "[confounded]",
        }.get(str(entry.get("verdict")), "")
        lines.append(
            f"  {marker} {label}: {n_specs} 个规范，{share_text} 指向改善，"
            f"规范中位数改善 {median_text}（主口径 "
            f"{_format_number(entry.get('primary_improvement'), '+.4g')}，"
            f"{entry.get('verdict')}）"
        )
    lines.extend(f"  {advisory}" for advisory in as_sequence(report.get("advisories")))
    lines.append(f"  说明：{report.get('note')}")
    return lines
