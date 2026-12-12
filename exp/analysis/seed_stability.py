"""种子抽样稳定性与重分充分性诊断（结果分析的「分析自身可靠性」层）。

已有的结果分析能力回答的是「在这批种子上结论是什么」：脆弱性分析
（leave-one-out / 删 k 个种子）回答「删掉几个种子显著性会丢」，功效
/MDE 回答「平均意义上要不要加种子」。但两个更基本的问题从未被
量化：

1. **种子抽样稳定性**——「如果当初抽到的是另一批同样大小的种子，
   方向与显著性还会一样吗」。leave-one-out 只覆盖「删」的单个视角，
   不覆盖「换」：把现有配对差值做**全部平衡对半切分**（每对半研究
   各拿 n/2 个种子），统计两个半研究在方向与显著性上互相矛盾的
   比例——这是对「结论是否依赖恰好抽到的这批种子」的穷举式回答，
   不引入任何蒙特卡洛噪声；
2. **重分充分性**——管线里的 bootstrap/置换区间（估计量轴、评估
   窗口、路由干预、负对照）都依赖重分次数 B，但 B=500/2000 是
   约定俗成，报告从未给出「区间边界已经稳定」的证据。本模块对
   逐种子配对差值的均值做 R 次独立重分的百分位 bootstrap，量化
   区间边界的蒙特卡洛误差，并在不足时按 1/√B 标度给出建议的 B。

口径声明：

- 两个诊断都是**描述性证据**：不改变 Holm/TOST/多重校正的任何
  判定，不进入任何 p 值家族；
- 对半切分只在「这批种子内部」重排，估计的是**给定种子总体的
  抽样敏感性**，不是新实验的重复概率（后者属功效/预测区间口径）；
- bootstrap 充分性只量化**重分噪声**（同一份数据重复重分的区间
  抖动），不代表统计误差本身；percentile 区间对偏态分布还有与 B
  无关的系统偏差（BCa 未实现），诊断不修复它；
- 阈值（方向不稳 5%、显著性不稳 50%、蒙特卡洛相对误差 5%）是
  本仓库的约定值，随结果一起落盘，便于复核与调整。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import hashlib
from itertools import combinations
import math
import random
import statistics
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence
from exp.analysis._format import format_finite as _format_number
from exp.part_023_factorial_helpers import _two_sided_t_p_value

SEED_STABILITY_SCHEMA = "smelt-isr/seed-stability/v1"
BOOTSTRAP_ADEQUACY_SCHEMA = "smelt-isr/bootstrap-adequacy/v1"

_ALPHA = 0.05
# 对半切分每侧至少 2 个观测；配对差值少于 4 个时切分没有意义
# （与主统计管线的 _MIN_SEEDS_FOR_STATS=3 不同口径：这里需要
# 「两个半研究」各自可检验，n=3 会出现 1+2 的切分，1 个观测的
# 半研究没有标准误）。
_MIN_SEEDS_FOR_SPLIT = 4
_MIN_SEEDS_FOR_PREDICTION = 3
# n 不超过该值时**穷举**全部平衡对半切分（去重互补对后约
# C(n-1, n//2 - 1) 份）；更大的 n（实际种子数很少超过 16）改用
# 确定性随机抽样，抽样份数由 max_splits 控制。
_MAX_EXACT_N = 16
# 半研究至少包含的观测数：更少时半研究 t 检验没有标准可定义。
_MIN_HALF_OBSERVATIONS = 2
_DEFAULT_MAX_SPLITS = 100_000
# 方向不稳阈值：超过 5% 的半研究均值与全样本方向相反（或两个半
# 研究互相反向）→ 结论方向对种子抽样敏感。n=6 时 10 份切分、20 个
# 半研究，1 个反向（5%）视为噪声水平，2 个起（10%）判不稳。
_DIRECTION_UNSTABLE_SHARE = 0.05
# 显著性不稳阈值：全样本显著的对比，若超过一半的切分出现
# 「恰有一个半研究显著」，显著性结论本身在种子重抽样下不稳。
_SIGNIFICANCE_UNSTABLE_SHARE = 0.5
# bootstrap 充分性：区间边界的蒙特卡洛标准误相对区间宽度超过 5%
# → 建议加大 B。MC 误差按 1/√B 缩小，建议值按该标度外推。
_TARGET_REL_MC_SE = 0.05
_MIN_BOOTSTRAP = 100
_MIN_REPLICATIONS = 2
_MAX_REPLICATIONS = 64
_MAX_RECOMMENDED_B = 1_000_000
_CI_LOWER_QUANTILE = 0.025
_CI_UPPER_QUANTILE = 0.975
# 显著对比的「下一个种子方向翻转」提示阈值：翻转概率超过 20% 时
# 即使当前裁决 stable，也应在扩种子前把该风险写进结论。
_NEXT_FLIP_ADVISORY = 0.2
# t 临界值二分搜索的上界：t 值超过 1e8 时双侧 p 值已下溢为 0。
_T_QUANTILE_HIGH_CAP = 1e8


def validate_seed_stability_options(
    *,
    min_seeds: int = _MIN_SEEDS_FOR_SPLIT,
    max_splits: int = _DEFAULT_MAX_SPLITS,
) -> str | None:
    """校验种子稳定性分析的选项；非法时返回错误信息。"""
    if min_seeds < _MIN_SEEDS_FOR_SPLIT:
        return (
            f"--seed-stability-min-seeds 至少为 {_MIN_SEEDS_FOR_SPLIT}："
            "平衡对半切分要求每个半研究至少拿到 2 个配对差值"
        )
    if min_seeds > _MAX_EXACT_N + 8:
        return (
            f"--seed-stability-min-seeds 不能超过 {_MAX_EXACT_N + 8}："
            "种子数更多的对比切分空间过大，没有可判读的切分结论"
        )
    if max_splits < 1:
        return "--seed-stability-max-splits 至少为 1"
    return None


def validate_bootstrap_adequacy_options(
    *,
    n_bootstrap: int = 2000,
    replications: int = 4,
) -> str | None:
    """校验 bootstrap 充分性诊断的选项；非法时返回错误信息。"""
    if n_bootstrap < 0:
        return "--bootstrap-diagnostics-b 不能为负（0 = 关闭诊断）"
    if 0 < n_bootstrap < _MIN_BOOTSTRAP:
        return (
            f"--bootstrap-diagnostics-b 至少为 {_MIN_BOOTSTRAP}"
            "（重分次数过少时区间本身不可判读），或显式设为 0 关闭"
        )
    if replications < _MIN_REPLICATIONS:
        return (
            f"--bootstrap-diagnostics-replicates 至少为 {_MIN_REPLICATIONS}："
            "需要至少两次独立重分才能估计区间边界的蒙特卡洛标准误"
        )
    if replications > _MAX_REPLICATIONS:
        return f"--bootstrap-diagnostics-replicates 最多为 {_MAX_REPLICATIONS}"
    return None


def _derive_seed(label: str, purpose: str) -> int:
    digest = hashlib.blake2b(
        f"seed-stability|{label}|{purpose}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big")


def _format_count(value: object) -> str:
    """整数计数的展示格式；缺失/损坏时返回 "NA"。"""
    number = as_finite_float(value)
    if number is None:
        return "NA"
    return str(int(number))


def _paired_differences(contrast: Mapping[str, Any]) -> list[float]:
    """从对比记录读取逐种子配对差值（非有限值丢弃）。"""
    raw = contrast.get("paired_differences")
    if not isinstance(raw, (list, tuple)):
        return []
    return [value for value in (as_finite_float(item) for item in raw) if value is not None]


def _contrast_label(contrast: Mapping[str, Any]) -> str:
    return f"{contrast.get('baseline')}→{contrast.get('variant')}"


def _balanced_partitions(n: int, max_splits: int) -> tuple[str, Iterator[tuple[int, ...]], int]:
    """枚举 n 个配对差值的全部平衡对半切分（互补对去重）。

    返回 ``(method, iterator, n_partitions)``：``method`` 为
    ``exact`` 时迭代器穷举所有切分（每个无序切分恰好一次——
    每份切分里 0 号位置恰属于一侧，枚举「含 0 且大小为
    n//2 或 n−n//2」的子集即可）；``method`` 为 ``sampled`` 时
    用确定性派生种子随机抽 max_splits 份。n 太大或切分空间
    超过 max_splits 时退回抽样，避免组合爆炸。
    """
    k_small = n // 2
    k_large = n - k_small
    sizes = {k_small, k_large}
    exact_count = 0
    for size in sizes:
        for subset in combinations(range(n), size):
            if 0 in subset:
                exact_count += 1
    if n <= _MAX_EXACT_N and exact_count <= max_splits:
        return "exact", _exact_partition_iterator(n, sizes), exact_count
    sampled = min(max_splits, 100_000)
    return (
        "sampled",
        _sampled_partition_iterator(n, k_small, sampled),
        sampled,
    )


def _exact_partition_iterator(n: int, sizes: set[int]) -> Iterator[tuple[int, ...]]:
    for size in sorted(sizes):
        for subset in combinations(range(n), size):
            if 0 in subset:
                yield subset


def _sampled_partition_iterator(n: int, k: int, n_draws: int) -> Iterator[tuple[int, ...]]:
    rng = random.Random(_derive_seed("partition", f"n={n}"))
    for _ in range(n_draws):
        indices = list(range(n))
        rng.shuffle(indices)
        yield tuple(sorted(indices[:k]))


def _half_t_test(values: Sequence[float]) -> tuple[float | None, float | None]:
    """半研究的单样本 t 检验：返回 (均值, 双侧 p)。

    半研究内没有变异（sd=0）时检验不可定义：p 返回 None，
    调用方按「无法在该半研究上检出效应」处理，不计入显著。
    """
    n = len(values)
    if n < _MIN_HALF_OBSERVATIONS:
        return (values[0] if values else None), None
    mean = sum(values) / n
    sd = statistics.stdev(values)
    if not math.isfinite(sd) or sd == 0.0:
        return mean, None
    t_stat = mean / (sd / math.sqrt(n))
    return mean, _two_sided_t_p_value(t_stat, float(n - 1))


def _split_half_block(values: Sequence[float], max_splits: int) -> dict[str, Any] | None:
    """全部平衡对半切分的方向/显著性一致性统计。"""
    n = len(values)
    full_mean = sum(values) / n
    full_sign = 0 if full_mean == 0.0 else (1 if full_mean > 0.0 else -1)
    method, iterator, n_partitions = _balanced_partitions(n, max_splits)
    n_halves = 0
    n_half_sign_disagree = 0
    n_halves_significant = 0
    n_splits_opposite = 0
    n_splits_one_significant = 0
    max_abs_half_deviation = 0.0
    for subset in iterator:
        complement_mask = [True] * n
        for index in subset:
            complement_mask[index] = False
        half_a = [values[i] for i in subset]
        half_b = [values[i] for i, keep in enumerate(complement_mask) if keep]
        mean_a, p_a = _half_t_test(half_a)
        mean_b, p_b = _half_t_test(half_b)
        if mean_a is None or mean_b is None:
            continue
        n_halves += 2
        sign_a = 0 if mean_a == 0.0 else (1 if mean_a > 0.0 else -1)
        sign_b = 0 if mean_b == 0.0 else (1 if mean_b > 0.0 else -1)
        if full_sign != 0:
            if sign_a != full_sign:
                n_half_sign_disagree += 1
            if sign_b != full_sign:
                n_half_sign_disagree += 1
        if sign_a * sign_b == -1:
            n_splits_opposite += 1
        significant_a = p_a is not None and p_a <= _ALPHA
        significant_b = p_b is not None and p_b <= _ALPHA
        if significant_a:
            n_halves_significant += 1
        if significant_b:
            n_halves_significant += 1
        if significant_a != significant_b:
            n_splits_one_significant += 1
        max_abs_half_deviation = max(
            max_abs_half_deviation,
            abs(mean_a - full_mean),
            abs(mean_b - full_mean),
        )
    if n_halves == 0:
        return None
    payload: dict[str, Any] = {
        "method": method,
        "n_partitions": n_partitions,
        "n_halves_evaluated": n_halves,
        "share_half_sign_disagrees_full": (
            n_half_sign_disagree / n_halves if full_sign != 0 else None
        ),
        "share_splits_halves_opposite_sign": n_splits_opposite / n_partitions
        if n_partitions
        else None,
        "share_splits_exactly_one_half_significant": (
            n_splits_one_significant / n_partitions if n_partitions else None
        ),
        "share_halves_significant": n_halves_significant / n_halves,
        "max_abs_half_mean_deviation": max_abs_half_deviation,
        "max_abs_half_mean_deviation_relative": (
            abs(max_abs_half_deviation / full_mean) if full_mean != 0.0 else None
        ),
        "alpha": _ALPHA,
    }
    return payload


def _t_cdf(x: float, df: float) -> float | None:
    """Student t 分布的 CDF（借助对称性与双侧尾概率）。"""
    two_sided = _two_sided_t_p_value(x, df)
    if two_sided is None:
        return None
    if x < 0.0:
        return 0.5 * two_sided
    return 1.0 - 0.5 * two_sided


def _t_critical_two_sided(level: float, df: float) -> float | None:
    """双侧置信水平 level 对应的 t 临界值（在双侧尾概率上二分）。"""
    tail = 1.0 - level
    low, high = 0.0, 1.0
    for _ in range(64):
        p_value = _two_sided_t_p_value(high, df)
        if p_value is None:
            return None
        if p_value <= tail:
            break
        high *= 2.0
        if high > _T_QUANTILE_HIGH_CAP:
            break
    for _ in range(200):
        middle = 0.5 * (low + high)
        p_value = _two_sided_t_p_value(middle, df)
        if p_value is None:
            return None
        if p_value > tail:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _prediction_block(values: Sequence[float]) -> dict[str, Any] | None:
    """下一个种子的 t 预测区间与「方向翻车」概率。

    X = mean + s·sqrt(1 + 1/n)·T_{n-1}：预测区间比均值的置信
    区间宽 sqrt(n+1) 倍，直接回答「再跑一个种子，配对差值大概率
    落在哪」。P(新种子方向与当前均值相反) 由同一分布给出。
    """
    n = len(values)
    mean = sum(values) / n
    sd = statistics.stdev(values)
    if not math.isfinite(sd) or sd <= 0.0:
        return None
    df = float(n - 1)
    t_critical = _t_critical_two_sided(0.95, df)
    if t_critical is None:
        return None
    se_mean = sd / math.sqrt(n)
    prediction_scale = sd * math.sqrt(1.0 + 1.0 / n)
    ratio = abs(mean) / prediction_scale
    # P(X 与 mean 反号) = 0.5 · P(|T| ≥ ratio)（两种符号同一公式）。
    p_flip_tail = _two_sided_t_p_value(ratio, df)
    p_flip = 0.5 * p_flip_tail if p_flip_tail is not None else None
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "df": df,
        "ci95_mean": [
            mean - t_critical * se_mean,
            mean + t_critical * se_mean,
        ],
        "prediction_interval_95_next_seed": [
            mean - t_critical * prediction_scale,
            mean + t_critical * prediction_scale,
        ],
        "p_next_seed_opposite_sign": p_flip,
    }


def _contrast_seed_stability(
    contrast: Mapping[str, Any],
    *,
    min_seeds: int,
    max_splits: int,
) -> dict[str, Any]:
    """单个对比的种子抽样稳定性诊断。"""
    label = _contrast_label(contrast)
    values = _paired_differences(contrast)
    n = len(values)
    payload: dict[str, Any] = {
        "label": label,
        "baseline": contrast.get("baseline"),
        "variant": contrast.get("variant"),
        "confounded": bool(contrast.get("confounded")),
        "n_paired": n,
        "significant": bool(contrast.get("significant")),
        "split_half": None,
        "split_half_reason": None,
        "prediction": None,
        "prediction_reason": None,
        "verdict": "not_evaluable",
        "reasons": [],
    }
    if contrast.get("confounded"):
        payload["verdict"] = "confounded"
        payload["reasons"].append("混杂对比不可归因：种子稳定性诊断只对单因子对比有意义")
        return payload
    if n < _MIN_SEEDS_FOR_SPLIT:
        payload["split_half_reason"] = (
            f"配对差值少于 {_MIN_SEEDS_FOR_SPLIT} 个，平衡对半切分没有意义"
        )
    elif len(set(values)) == 1:
        payload["split_half_reason"] = "全部配对差值相同，方向/显著性不随切分变化（确定性）"
        payload["prediction_reason"] = payload["split_half_reason"]
    else:
        payload["split_half"] = _split_half_block(values, max_splits)
    if n < _MIN_SEEDS_FOR_PREDICTION:
        payload["prediction_reason"] = (
            f"配对差值少于 {_MIN_SEEDS_FOR_PREDICTION} 个，无法估计预测区间"
        )
    else:
        payload["prediction"] = _prediction_block(values)
    if payload["split_half"] is None:
        payload["reasons"].append(payload["split_half_reason"] or "对半切分不可用")
        return payload
    split_half = payload["split_half"]
    sign_disagree = as_finite_float(split_half.get("share_half_sign_disagrees_full"))
    opposite = as_finite_float(split_half.get("share_splits_halves_opposite_sign"))
    one_significant = as_finite_float(split_half.get("share_splits_exactly_one_half_significant"))
    if (sign_disagree is not None and sign_disagree > _DIRECTION_UNSTABLE_SHARE) or (
        opposite is not None and opposite > _DIRECTION_UNSTABLE_SHARE
    ):
        payload["verdict"] = "direction_unstable"
        detail = []
        if sign_disagree is not None:
            detail.append(f"{_format_number(sign_disagree, '.1%')} 的半研究方向与全样本相反")
        if opposite is not None and opposite > 0.0:
            detail.append(f"{_format_number(opposite, '.1%')} 的切分里两个半研究方向互相矛盾")
        payload["reasons"].append(
            "方向对种子抽样敏感（" + "；".join(detail) + "）："
            "换一批同样大小的种子，结论方向可能翻转"
        )
        return payload
    if (
        payload["significant"]
        and one_significant is not None
        and (one_significant > _SIGNIFICANCE_UNSTABLE_SHARE)
    ):
        payload["verdict"] = "significance_unstable"
        payload["reasons"].append(
            f"{_format_number(one_significant, '.1%')} 的对半切分出现"
            "「恰有一个半研究显著」：显著性结论在种子重抽样下不稳，"
            "应优先扩种子而不是解释显著性"
        )
        return payload
    payload["verdict"] = "stable"
    payload["reasons"].append(
        f"全部 {_format_count(split_half.get('n_partitions'))} 份平衡对半切分中，"
        f"方向与显著性的不一致比例未超过阈值（方向 "
        f"{_format_number(sign_disagree, '.1%')}、显著性 "
        f"{_format_number(one_significant, '.1%')}）"
    )
    return payload


def run_seed_stability_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    min_seeds: int = _MIN_SEEDS_FOR_SPLIT,
    max_splits: int = _DEFAULT_MAX_SPLITS,
) -> dict[str, Any]:
    """枚举全部平衡对半切分，量化结论对种子抽样的敏感性。

    ``contrasts`` 是 ``--compare`` 的对比记录（单因子 +
    ``--compare-baseline`` 直接对比）。只读复用逐种子配对差值，
    不重算主判定；返回结构随 ``comparison_analysis.json`` 的
    ``seed_stability`` 落盘。
    """
    payload: dict[str, Any] = {
        "schema": SEED_STABILITY_SCHEMA,
        "available": False,
        "reason": None,
        "min_seeds": int(min_seeds),
        "max_splits": int(max_splits),
        "alpha": _ALPHA,
        "n_contrasts": 0,
        "n_evaluable_contrasts": 0,
        "verdict_counts": {},
        "n_direction_unstable": 0,
        "n_significance_unstable": 0,
        "entries": [],
        "advisories": [],
        "note": (
            "对半切分只在「这批种子内部」重排，估计的是给定种子"
            "总体的抽样敏感性，不是新实验的重复概率；阈值（方向 "
            f"{_DIRECTION_UNSTABLE_SHARE:.0%}、显著性 "
            f"{_SIGNIFICANCE_UNSTABLE_SHARE:.0%}）是仓库约定值，"
            "本诊断不改变 Holm/TOST/多重校正的任何判定"
        ),
    }
    error = validate_seed_stability_options(min_seeds=min_seeds, max_splits=max_splits)
    if error is not None:
        payload["reason"] = error
        return payload
    records = [contrast for contrast in contrasts if isinstance(contrast, Mapping)]
    payload["n_contrasts"] = len(records)
    if not records:
        payload["reason"] = "没有可分析的对比"
        return payload
    entries = [
        _contrast_seed_stability(contrast, min_seeds=min_seeds, max_splits=max_splits)
        for contrast in records
    ]
    payload["entries"] = entries
    verdict_counts: dict[str, int] = {}
    for entry in entries:
        verdict = str(entry.get("verdict"))
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
    payload["verdict_counts"] = verdict_counts
    evaluable = [
        entry
        for entry in entries
        if entry.get("verdict") in ("stable", "direction_unstable", "significance_unstable")
    ]
    payload["n_evaluable_contrasts"] = len(evaluable)
    payload["n_direction_unstable"] = verdict_counts.get("direction_unstable", 0)
    payload["n_significance_unstable"] = verdict_counts.get("significance_unstable", 0)
    payload["available"] = any(entry.get("split_half") is not None for entry in entries)
    if not payload["available"]:
        payload["reason"] = "所有对比都缺少可切分的逐种子配对差值（或种子数不足）"
        return payload
    advisories: list[str] = payload["advisories"]
    for entry in entries:
        label = str(entry.get("label"))
        verdict = str(entry.get("verdict"))
        if verdict == "direction_unstable":
            advisories.append(
                f"[seed-unstable-direction] {label}：对半切分方向矛盾比例"
                f"超阈值，结论方向对种子抽样敏感"
            )
        elif verdict == "significance_unstable":
            advisories.append(
                f"[seed-unstable-significance] {label}：过半对半切分只有"
                "一侧显著，显著性结论依赖这批种子的具体构成"
            )
        elif verdict == "stable":
            prediction = as_mapping(entry.get("prediction"))
            p_flip = as_finite_float(prediction.get("p_next_seed_opposite_sign"))
            if entry.get("significant") and p_flip is not None and p_flip > _NEXT_FLIP_ADVISORY:
                advisories.append(
                    f"[seed-next-flip] {label}：当前显著，但按 t 预测分布，"
                    f"下一个种子的配对差值有 "
                    f"{_format_number(p_flip, '.1%')} 的概率与当前"
                    "均值方向相反——扩种子前应把该风险写进结论"
                )
    return payload


def format_seed_stability_summary(report: Mapping[str, Any]) -> list[str]:
    """把种子稳定性诊断渲染成终端可打印的多行文本。"""
    lines = [
        f"[seed-stability] 种子抽样稳定性（平衡对半切分，min_seeds="
        f"{report.get('min_seeds')}，max_splits={report.get('max_splits')}，"
        f"α={report.get('alpha')}）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason')}")
        return lines
    counts = as_mapping(report.get("verdict_counts"))
    count_text = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    lines.append(f"  裁决分布: {count_text}")
    for entry in as_sequence(report.get("entries")):
        if not isinstance(entry, Mapping):
            continue
        label = str(entry.get("label"))
        verdict = str(entry.get("verdict"))
        if verdict == "confounded":
            lines.append(f"  [confounded] {label}: 混杂对比不参与种子稳定性诊断")
            continue
        split_half = as_mapping(entry.get("split_half"))
        if not split_half:
            lines.append(f"  {label}: 不可评估（{entry.get('split_half_reason')}）")
            continue
        marker = {
            "direction_unstable": "[seed-unstable-direction]",
            "significance_unstable": "[seed-unstable-significance]",
        }.get(verdict, "")
        lines.append(
            f"  {marker} {label}: {entry.get('n_paired')} 个配对差值，"
            f"{_format_count(split_half.get('n_partitions'))} 份切分"
            f"（{split_half.get('method')}），半研究方向与全样本相反 "
            f"{_format_number(split_half.get('share_half_sign_disagrees_full'), '.1%')}"
            f"，半研究显著率 {_format_number(split_half.get('share_halves_significant'), '.1%')}"
            f" → {verdict}"
        )
        prediction = as_mapping(entry.get("prediction"))
        if prediction:
            interval = as_sequence(prediction.get("prediction_interval_95_next_seed"))
            low = interval[0] if len(interval) > 0 else None
            high = interval[1] if len(interval) > 1 else None
            lines.append(
                f"    下一个种子预测区间 95%: [{_format_number(low, '+.4g')}, "
                f"{_format_number(high, '+.4g')}]，方向翻转概率 "
                f"{_format_number(prediction.get('p_next_seed_opposite_sign'), '.1%')}"
            )
    lines.extend(f"  {advisory}" for advisory in as_sequence(report.get("advisories")))
    lines.append(f"  说明：{report.get('note')}")
    return lines


def _bootstrap_mean_percentile_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float] | None:
    """配对差值均值的百分位 bootstrap 区间（一次独立重分）。"""
    n = len(values)
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_bootstrap):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        replicates.append(sum(sample) / n)
    replicates.sort()
    low_index = max(0, math.floor(_CI_LOWER_QUANTILE * len(replicates)) - 1)
    high_index = min(
        len(replicates) - 1,
        math.ceil(_CI_UPPER_QUANTILE * len(replicates)) - 1,
    )
    return replicates[low_index], replicates[high_index]


def _collect_bootstrap_bounds(
    values: Sequence[float],
    label: str,
    *,
    n_bootstrap: int,
    replications: int,
) -> tuple[list[float], list[float]] | None:
    """R 次独立重分的区间边界；有效复制不足时返回 None。"""
    lows: list[float] = []
    highs: list[float] = []
    for replication in range(replications):
        seed = _derive_seed(label, f"bootstrap-{replication}")
        bounds = _bootstrap_mean_percentile_ci(values, n_bootstrap=n_bootstrap, seed=seed)
        if bounds is None:
            continue
        lows.append(bounds[0])
        highs.append(bounds[1])
    if len(lows) < _MIN_REPLICATIONS:
        return None
    return lows, highs


def _contrast_bootstrap_adequacy(
    contrast: Mapping[str, Any],
    *,
    n_bootstrap: int,
    replications: int,
) -> dict[str, Any]:
    """单个对比的 bootstrap 区间蒙特卡洛充分性诊断。"""
    label = _contrast_label(contrast)
    values = _paired_differences(contrast)
    payload: dict[str, Any] = {
        "label": label,
        "baseline": contrast.get("baseline"),
        "variant": contrast.get("variant"),
        "confounded": bool(contrast.get("confounded")),
        "n_paired": len(values),
        "verdict": "not_evaluable",
        "reason": None,
        "mc_se_low": None,
        "mc_se_high": None,
        "rel_mc_se": None,
        "ci_width_mean": None,
        "bounds_low_mean": None,
        "bounds_high_mean": None,
        "recommended_b": None,
    }
    if contrast.get("confounded"):
        payload["reason"] = "混杂对比不可归因"
        return payload
    if len(values) < _MIN_SEEDS_FOR_PREDICTION:
        payload["reason"] = f"配对差值少于 {_MIN_SEEDS_FOR_PREDICTION} 个"
        return payload
    if len(set(values)) == 1:
        payload["verdict"] = "adequate"
        payload["reason"] = "全部配对差值相同，区间边界与重分种子无关"
        return payload
    bounds = _collect_bootstrap_bounds(
        values, label, n_bootstrap=n_bootstrap, replications=replications
    )
    if bounds is None:
        payload["reason"] = "有效重分复制不足"
        return payload
    lows, highs = bounds
    mc_se_low = statistics.stdev(lows)
    mc_se_high = statistics.stdev(highs)
    mean_low = sum(lows) / len(lows)
    mean_high = sum(highs) / len(highs)
    width = mean_high - mean_low
    rel_mc_se = (
        max(mc_se_low, mc_se_high) / width
        if width > 0.0
        else (0.0 if max(mc_se_low, mc_se_high) == 0.0 else None)
    )
    payload.update(
        {
            "mc_se_low": mc_se_low,
            "mc_se_high": mc_se_high,
            "ci_width_mean": width,
            "bounds_low_mean": mean_low,
            "bounds_high_mean": mean_high,
            "rel_mc_se": rel_mc_se,
        }
    )
    if rel_mc_se is None:
        payload["reason"] = "区间宽度为 0 且边界存在抖动，相对误差不可定义"
    elif rel_mc_se <= _TARGET_REL_MC_SE:
        payload["verdict"] = "adequate"
    else:
        payload["verdict"] = "increase_b"
        payload["recommended_b"] = min(
            _MAX_RECOMMENDED_B,
            math.ceil(n_bootstrap * (rel_mc_se / _TARGET_REL_MC_SE) ** 2),
        )
    return payload


def run_bootstrap_adequacy_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 2000,
    replications: int = 4,
) -> dict[str, Any]:
    """量化 bootstrap 区间边界的蒙特卡洛误差是否足够小。

    对每个对比的逐种子配对差值均值做 ``replications`` 次独立重分
    （各 ``n_bootstrap`` 次有放回重采样，子种子由对比标签确定性
    派生），统计区间边界的跨复制标准误；相对区间宽度超过目标
    （默认 5%）时按 1/√B 标度给出建议的 B。返回结构随
    ``comparison_analysis.json`` 的 ``bootstrap_diagnostics`` 落盘。
    """
    payload: dict[str, Any] = {
        "schema": BOOTSTRAP_ADEQUACY_SCHEMA,
        "available": False,
        "reason": None,
        "n_bootstrap": int(n_bootstrap),
        "replications": int(replications),
        "level": 0.95,
        "target_rel_mc_se": _TARGET_REL_MC_SE,
        "n_contrasts": 0,
        "n_evaluable": 0,
        "verdict_counts": {},
        "entries": [],
        "excluded": [],
        "advisories": [],
        "note": (
            "诊断只量化重分噪声（同一份数据重复重分的区间抖动），"
            "不代表统计误差本身；percentile 区间对偏态分布还有与 B "
            "无关的系统偏差。蒙特卡洛误差按 1/√B 缩小，建议值按该"
            "标度外推。本诊断不改变任何显著性/等价性判定"
        ),
    }
    error = validate_bootstrap_adequacy_options(n_bootstrap=n_bootstrap, replications=replications)
    if error is not None:
        payload["reason"] = error
        return payload
    if n_bootstrap == 0:
        payload["reason"] = "bootstrap 诊断已通过 --bootstrap-diagnostics-b 0 显式关闭"
        return payload
    records = [contrast for contrast in contrasts if isinstance(contrast, Mapping)]
    payload["n_contrasts"] = len(records)
    if not records:
        payload["reason"] = "没有可分析的对比"
        return payload
    entries: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for contrast in records:
        entry = _contrast_bootstrap_adequacy(
            contrast,
            n_bootstrap=n_bootstrap,
            replications=replications,
        )
        if entry.get("verdict") == "not_evaluable":
            excluded.append(
                {
                    "label": entry.get("label"),
                    "reason": entry.get("reason"),
                }
            )
            continue
        entries.append(entry)
    payload["entries"] = entries
    payload["excluded"] = excluded
    verdict_counts: dict[str, int] = {}
    for entry in entries:
        verdict = str(entry.get("verdict"))
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
    payload["verdict_counts"] = verdict_counts
    payload["n_evaluable"] = len(entries)
    payload["available"] = bool(entries)
    if not entries:
        if excluded:
            # 全部对比都被排除时必须有明确 reason：缺了它，
            # 汇总层只能显示「不可用：未知原因」，读者无法区分
            # 「数据不足被排除」与「实现未知故障」。
            payload["reason"] = (
                "全部对比都因配对差值不足/混杂而无法评估"
                "（见 excluded）：bootstrap 充分性诊断要求每个"
                f"对比至少有 {_MIN_SEEDS_FOR_PREDICTION} 个配对差值"
            )
        else:
            payload["reason"] = "没有可评估的对比"
    advisories: list[str] = payload["advisories"]
    for entry in entries:
        if entry.get("verdict") != "increase_b":
            continue
        advisories.append(
            f"[bootstrap-increase-b] {entry.get('label')}：区间边界的蒙特"
            f"卡洛相对误差 {_format_number(entry.get('rel_mc_se'), '.1%')}"
            f" 超过目标 {_TARGET_REL_MC_SE:.0%}，建议 B≥"
            f"{entry.get('recommended_b')}（当前 {n_bootstrap}）"
        )
    return payload


def format_bootstrap_adequacy_summary(report: Mapping[str, Any]) -> list[str]:
    """把 bootstrap 充分性诊断渲染成终端可打印的多行文本。"""
    lines = [
        f"[bootstrap-diagnostics] 重分充分性（B={report.get('n_bootstrap')}"
        f"×{report.get('replications')} 次独立复制，目标相对 MC 误差 "
        f"{_format_number(report.get('target_rel_mc_se'), '.0%')}）"
    ]
    if not report.get("available"):
        reason = report.get("reason") or "未知原因"
        lines.append(f"  不可用：{reason}")
        excluded = as_sequence(report.get("excluded"))
        if excluded:
            lines.append("  已排除对比：")
            lines.extend(
                f"    {item.get('label')}（{item.get('reason')}）"
                for item in excluded
                if isinstance(item, Mapping)
            )
        return lines
    counts = as_mapping(report.get("verdict_counts"))
    count_text = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    lines.append(f"  裁决分布: {count_text}")
    for entry in as_sequence(report.get("entries")):
        if not isinstance(entry, Mapping):
            continue
        marker = "[bootstrap-increase-b]" if entry.get("verdict") == "increase_b" else ""
        lines.append(
            f"  {marker} {entry.get('label')}: 区间 [{_format_number(entry.get('bounds_low_mean'), '+.4g')}, "
            f"{_format_number(entry.get('bounds_high_mean'), '+.4g')}]，"
            f"MC SE（低/高）= {_format_number(entry.get('mc_se_low'), '.2g')}/"
            f"{_format_number(entry.get('mc_se_high'), '.2g')}，相对误差 "
            f"{_format_number(entry.get('rel_mc_se'), '.1%')}"
            + (f"，建议 B≥{entry.get('recommended_b')}" if entry.get("recommended_b") else "")
            + f" → {entry.get('verdict')}"
        )
    lines.extend(
        f"  [excluded] {item.get('label')}（{item.get('reason')}）"
        for item in as_sequence(report.get("excluded"))
        if isinstance(item, Mapping)
    )
    lines.extend(f"  {advisory}" for advisory in as_sequence(report.get("advisories")))
    lines.append(f"  说明：{report.get('note')}")
    return lines
