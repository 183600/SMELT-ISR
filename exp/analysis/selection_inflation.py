"""跨臂择优的选择膨胀审计（selection across arms / maxT restricted permutation）。

跑 K 个变体、报告与基线相比最好的那一个，是 ML 实验最常见的报告
方式。已有防护各有边界：Holm 家族校正只保护**预注册的固定检验
家族**；Type S/M（``type_errors``）量化的是「显著性过滤」对单个
显著结果的扭曲；多宇宙分析（``multiverse``）枚举的是「分析口径」
的选择，不是「方法/臂」的选择。没有一处回答：

    **「在 K 个臂里挑最优」这个动作本身，会把报告的效应抬高多少？**

本模块用随机化推断的 maxT 思路（Westfall & Young 1993, single-step
maxT）给出该问题的经验答案。与 ``restricted_permutation`` 同一假设
家族——H0（臂与基线无差异）下，每个共同 seed 的配对差值分布关于
0 对称：

- **统计量**：T = max_arm effect_arm，其中 effect_arm 是该臂配对
  差值均值按「有利方向」折算后的值（loss 类取负、accuracy 类取正，
  正值 = 优于基线）；
- **择优零分布**：对种子×臂差值矩阵做**整行符号翻转**（同一个
  ε_s 同时作用于该 seed 在所有臂上的差值，保留臂间相关结构），
  每次翻转后重新取 K 个臂的最大效应。n ≤ 16 时精确枚举 2^n 个
  翻转模式（无随机数，逐位可复现）；n > 16 时种子化蒙特卡洛
  （局部 ``random.Random``，不触碰全局 RNG 状态，p 值按保守
  (k+1)/(R+1) 约定）；
- **选择校正 p**（p_select）：P_0(max ≥ T_obs)。它回答的不是
  「某个臂显著吗」（那由逐对比 t + Holm 判定），而是「**最好的
  这个**臂的优势是否超出纯择优能制造的范围」；
- **选择膨胀因子**：T_obs / mean_0(max)——观测最优效应是「纯靠
  挑选」期望效应的多少倍（类比 Type M 夸大因子，但选择源是臂间
  择优而非显著性过滤）；
- **赢家稳定性**：对共同种子做确定性 bootstrap 重采样，统计每个
  臂成为最优者的频率。赢家身份不稳定时，「选对了臂」这件事本身
  就是噪声。

边界声明（重要）：

- 本模块是**探索性诊断**，不改变任何 Holm/Holm-BH 显著性判定、
  不改变 TOST 等价性判定，也不进入任何检验家族；
- 行翻转假设的是「联合零假设」（所有臂均与基线无差异）下差值
  矩阵关于整行翻转对称；部分零假设（部分臂有真实效应）下
  p_select 只作族级参考，单臂结论仍以逐对比判定为准；
- 种子在各臂间不齐时取**共同种子交集**并披露剔除数——这是配对
  结构的保守收缩，被剔除种子的差异不再进入本审计。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，与 ``exp/analysis`` 包内其它模块一样由 pytest + unittest
运行时门兜底。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence, count_labels
from exp.analysis._format import format_finite as _format_number

SELECTION_INFLATION_SCHEMA = "smelt-isr/selection-inflation/v1"

#: 精确枚举的最大共同种子数（2^16 = 65536 个整行翻转模式）。
MAX_EXACT_SEEDS = 16

_DEFAULT_N_PERMUTATIONS = 2000
_DEFAULT_N_BOOTSTRAP = 2000
_DEFAULT_ALPHA = 0.05
_DEFAULT_SEED = 20261129

#: 赢家稳定性阈值：bootstrap 重采样下最优臂出现频率低于该值时，
#: 「选对了臂」本身被视为对种子抽样敏感。
_WINNER_STABILITY_THRESHOLD = 0.6

#: 膨胀因子的警示阈值（与 type_errors 的夸大因子分级一致）：
#: 观测最优效应超过纯择优期望 50% 时，点估计需要折扣解读。
_INFLATION_HIGH = 1.5

_P_QUANTILES = (("p05", 0.05), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p95", 0.95))

_MIN_COMMON_SEEDS = 2

_HISTOGRAM_BINS = 32

#: 判定为「同一效应」的相对容差（归一化到观测/效应尺度后再比较；
#: 固定绝对容差会把 1e-13 量级的真实差异全部判成并列，与
#: ``restricted_permutation`` 的修复保持同一口径）。
_TIE_TOLERANCE = 1e-12


def validate_selection_inflation_options(
    n_permutations: int,
    n_bootstrap: int,
    alpha: float,
    max_exact_seeds: int = MAX_EXACT_SEEDS,
) -> str | None:
    """校验择优膨胀审计的选项；返回错误说明（供 CLI 使用）或 ``None``。"""
    if int(n_permutations) < 1:
        return "置换次数必须 ≥ 1（蒙特卡洛 p 值分辨率 1/(R+1)）"
    if int(n_bootstrap) < 1:
        return "赢家稳定性 bootstrap 重采样次数必须 ≥ 1"
    if not 0.0 < float(alpha) < 1.0:
        return "alpha 必须落在 (0, 1)"
    if int(max_exact_seeds) < 2:
        return "精确枚举的种子数上限必须 ≥ 2"
    return None


def _benefit_sign(metric: str, higher_is_better: bool | None) -> tuple[float, bool]:
    """解析「有利方向」：返回 (符号, 是否 higher_is_better)。

    缺省时沿用受控协议注册表（``exp.part_022`` 的指标方向集合）：
    loss/ppl/bpb/路由重合度等越低越好，其余（accuracy/F1 等未列出
    的指标）越高越好。
    """
    from exp.analysis.time_to_quality import metric_is_lower_better

    if higher_is_better is None:
        higher_is_better = not metric_is_lower_better(metric)
    return (1.0 if higher_is_better else -1.0), bool(higher_is_better)


def _collect_arm_deltas(
    contrasts: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, float]], list[dict[str, Any]]]:
    """把对比记录按 (baseline, variant) 聚合成 {seed: 差值} 映射。

    同一键出现多条对比（如同一臂对同时出现在 single_factor 与
    reference 家族里）时按 seed 求均值合并并记录；混杂、缺
    ``paired_differences``/``paired_seeds`` 或长度不一致的对比剔除
    并记录原因，不静默丢弃。
    """
    sums: dict[tuple[str, str], dict[str, float]] = {}
    counts: dict[tuple[str, str], dict[str, int]] = {}
    skipped: list[dict[str, Any]] = []
    merged_keys: set[tuple[str, str]] = set()
    for contrast in contrasts:
        if not isinstance(contrast, Mapping):
            continue
        baseline = contrast.get("baseline")
        variant = contrast.get("variant")
        label = f"{baseline}→{variant}"
        if contrast.get("confounded"):
            skipped.append({"label": label, "reason": "混杂对比无法归因到单一因子"})
            continue
        deltas = as_sequence(contrast.get("paired_differences"))
        seeds = as_sequence(contrast.get("paired_seeds"))
        if not deltas or not seeds or len(deltas) != len(seeds):
            skipped.append(
                {
                    "label": label,
                    "reason": "缺少 aligned 的 paired_differences/paired_seeds（旧运行或未配对）",
                }
            )
            continue
        key = (str(baseline), str(variant))
        if key in merged_keys:
            skipped.append({"label": label, "reason": "重复对比：与先前条目按 seed 均值合并"})
        merged_keys.add(key)
        bucket_sum = sums.setdefault(key, {})
        bucket_count = counts.setdefault(key, {})
        for seed, delta in zip(seeds, deltas, strict=True):
            value = as_finite_float(delta)
            if value is None:
                continue
            seed_key = str(seed)
            bucket_sum[seed_key] = bucket_sum.get(seed_key, 0.0) + value
            bucket_count[seed_key] = bucket_count.get(seed_key, 0) + 1
    merged: dict[tuple[str, str], dict[str, float]] = {}
    for key, bucket_sum in sums.items():
        merged[key] = {
            seed_key: bucket_sum[seed_key] / counts[key][seed_key] for seed_key in bucket_sum
        }
    return merged, skipped


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    """线性插值分位数（输入必须已升序排序）。"""
    count = len(sorted_values)
    if count == 1:
        return sorted_values[0]
    position = probability * (count - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _observed_best(
    arms: Sequence[tuple[str, list[float]]],
    benefit_sign: float,
    n_seeds: int,
) -> float:
    """观测统计量：各臂有利方向效应（均值×方向符号）的最大值。"""
    scale = benefit_sign / n_seeds
    return max(scale * math.fsum(deltas) for _, deltas in arms)


def _relative_tie_tolerance(scale: float) -> float:
    """按效应量级缩放的并列判定容差。

    尺度为 0 时返回 0（全零差值下只有精确相等才算并列）；非有限尺度
    也不做任何「近似相等」放宽。这样把整组差值整体放大/缩小 k 倍时，
    ``p_select``、赢家稳定性与膨胀因子保持不变，避免固定 1e-12 绝对
    容差在极小量级下把所有翻转模式都算成「达到观测值」。
    """
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    return _TIE_TOLERANCE * scale


def _exact_null_max(
    arms: Sequence[tuple[str, list[float]]],
    benefit_sign: float,
    n_seeds: int,
) -> list[float]:
    """精确枚举 2^n 个整行翻转模式下的 max 统计量（无随机数）。

    利用子集和恒等式把每臂的翻转和展开成 O(2^n) 的 DP：位 ``i``
    置 1 表示该 seed 的差值翻转为负，翻转和 = 总和 − 2×被翻转子集和。
    """
    total_patterns = 1 << n_seeds
    scale = benefit_sign / n_seeds
    arm_effects: list[list[float]] = []
    for _, deltas in arms:
        total = math.fsum(deltas)
        subsum = [0.0] * total_patterns
        for mask in range(1, total_patterns):
            low = mask & -mask
            index = low.bit_length() - 1
            subsum[mask] = subsum[mask ^ low] + deltas[index]
        arm_effects.append([scale * (total - 2.0 * value) for value in subsum])
    return [max(effects[mask] for effects in arm_effects) for mask in range(total_patterns)]


def _monte_carlo_null_max(
    arms: Sequence[tuple[str, list[float]]],
    benefit_sign: float,
    n_seeds: int,
    n_permutations: int,
    seed: int,
) -> list[float]:
    """种子化蒙特卡洛整行翻转的 max 统计量（局部 RNG，保守计数）。"""
    rng = random.Random(int(seed))
    null_max: list[float] = []
    scale = benefit_sign / n_seeds
    for _ in range(int(n_permutations)):
        bits = rng.getrandbits(n_seeds)
        best = -math.inf
        for _, deltas in arms:
            effect = scale * math.fsum(
                -delta if (bits >> index) & 1 else delta for index, delta in enumerate(deltas)
            )
            best = max(best, effect)
        null_max.append(best)
    return null_max


def _winner_stability(
    arms: Sequence[tuple[str, list[float]]],
    benefit_sign: float,
    n_seeds: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """共同种子 bootstrap 重采样下的赢家频率（确定性、局部 RNG）。

    与零分布翻转共用 ``seed`` 派生但独立流化（异或固定偏移），两次
    调用逐位一致；重采样并列（最优效应差在容差内）计入 ``n_ties``，
    不计入任何臂。
    """
    rng = random.Random(int(seed) ^ 0x5EEDB007)
    frequencies = {label: 0 for label, _ in arms}
    ties = 0
    scale = benefit_sign / n_seeds
    for _ in range(int(n_bootstrap)):
        sample = [rng.randrange(n_seeds) for _ in range(n_seeds)]
        effects = [
            (label, scale * math.fsum(deltas[index] for index in sample)) for label, deltas in arms
        ]
        best_value = max(value for _, value in effects)
        effect_scale = max((abs(value) for _, value in effects), default=0.0)
        tie_tolerance = _relative_tie_tolerance(effect_scale)
        winners = [label for label, value in effects if value >= best_value - tie_tolerance]
        if len(winners) != 1:
            ties += 1
        else:
            frequencies[winners[0]] += 1
    stability = max(frequencies.values()) / int(n_bootstrap) if n_bootstrap else 0.0
    return {
        "n_bootstrap": int(n_bootstrap),
        "n_ties": ties,
        "winner_frequencies": frequencies,
        "stability": stability,
    }


def _histogram(values: Sequence[float], bins: int = _HISTOGRAM_BINS) -> dict[str, Any]:
    """零分布的等宽直方图（供绘图与归档，不存原始大数组）。"""
    if not values:
        return {"n_bins": 0, "bin_edges": [], "counts": []}
    low = min(values)
    high = max(values)
    if high <= low:
        return {"n_bins": 1, "bin_edges": [low, high], "counts": [len(values)]}
    width = (high - low) / bins
    edges = [low + width * index for index in range(bins + 1)]
    counts = [0] * bins
    for value in values:
        slot = min(int((value - low) / width), bins - 1)
        counts[slot] += 1
    return {"n_bins": bins, "bin_edges": edges, "counts": counts}


def _group_verdict(
    p_select: float | None,
    stability: float | None,
    n_variants: int,
    alpha: float,
) -> tuple[str, str]:
    """合成机器可读裁决（描述性；不改任何 Holm/TOST 判定）。"""
    if n_variants < 2:
        return "single_variant", "只有一个变体，不存在臂间择优"
    if p_select is None:
        return "not_evaluable", "共同种子不足或零分布不可用"
    if p_select > alpha:
        return (
            "explained_by_selection",
            "观测最优效应落在「K 个纯噪声臂择优」的常见范围内："
            "最优臂的优势可能只是挑出来的，不能按真实效应报告",
        )
    if stability is not None and stability < _WINNER_STABILITY_THRESHOLD:
        return (
            "winner_unstable",
            "存在超出择优噪声的效应，但赢家身份对种子抽样敏感"
            "（bootstrap 下最优臂频繁更换）：应报告全体臂而不是单点冠军",
        )
    return "selection_robust", "最优臂优势超出纯择优范围且赢家身份稳定"


def run_selection_inflation_analysis(  # noqa: PLR0915
    contrasts: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    higher_is_better: bool | None = None,
    alpha: float = _DEFAULT_ALPHA,
    n_permutations: int = _DEFAULT_N_PERMUTATIONS,
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
    seed: int = _DEFAULT_SEED,
    max_exact_seeds: int = MAX_EXACT_SEEDS,
) -> dict[str, Any]:
    """对全部「变体 vs 同一基线」的对比做跨臂择优选择膨胀审计。

    单一编排入口：按基线分组 → 臂内按共同 seed 对齐 → 择优零分布
    （n ≤ 16 精确枚举，否则种子化蒙特卡洛）→ p_select / 膨胀因子 /
    赢家稳定性。步骤固定且有先后依赖（分组决定零分布的输入，零
    分布决定 p 值与膨胀因子），拆分会打散分组与推断顺序，故对
    复杂度告警整体豁免（见 def 行 noqa）。没有任何组能评估时
    ``available=False`` 并给出原因，不抛异常。

    只读：复用对比记录里已算出的配对差值（``paired_differences`` ×
    ``paired_seeds``），不重算任何主判定。
    """
    benefit_sign, higher = _benefit_sign(metric, higher_is_better)
    payload: dict[str, Any] = {
        "schema": SELECTION_INFLATION_SCHEMA,
        "available": False,
        "reason": None,
        "metric": metric,
        "higher_is_better": higher,
        "alpha": float(alpha),
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "max_exact_seeds": int(max_exact_seeds),
        "groups": [],
        "skipped": [],
        "n_evaluable_groups": 0,
        "verdict_counts": {},
        "advisories": [],
        "note": (
            "p_select 回答「最好的臂是否超出纯择优能制造的范围」"
            "（Westfall–Young maxT 整行符号翻转），不是逐臂显著性——"
            "单臂结论仍以逐对比 t + Holm 判定为准；本审计是探索性"
            "诊断，不改变任何显著性/等价性判定"
        ),
    }
    advisories: list[str] = payload["advisories"]
    merged, skipped = _collect_arm_deltas(contrasts)
    payload["skipped"] = skipped
    by_baseline: dict[str, dict[str, dict[str, float]]] = {}
    for (baseline, variant), bucket in merged.items():
        by_baseline.setdefault(baseline, {})[variant] = bucket
    groups: list[dict[str, Any]] = []
    for baseline in sorted(by_baseline):
        arms_map = by_baseline[baseline]
        n_variants = len(arms_map)
        group: dict[str, Any] = {
            "baseline": baseline,
            "n_variants": n_variants,
            "arms": [],
            "common_seeds": [],
            "n_seeds_dropped": {},
            "available_group": False,
            "p_select": None,
        }
        if n_variants < 2:
            verdict, verdict_reason = _group_verdict(None, None, n_variants, alpha)
            group.update({"verdict": verdict, "verdict_reason": verdict_reason})
            groups.append(group)
            count_labels(payload["verdict_counts"], verdict)
            continue
        common_seeds: set[str] = set.intersection(*(set(bucket) for bucket in arms_map.values()))
        common_seeds_sorted = sorted(common_seeds)
        for variant in sorted(arms_map):
            bucket = arms_map[variant]
            group["n_seeds_dropped"][variant] = len(bucket) - len(common_seeds_sorted)
            if common_seeds_sorted:
                mean_delta = math.fsum(bucket[seed] for seed in common_seeds_sorted) / len(
                    common_seeds_sorted
                )
            else:
                mean_delta = None
            group["arms"].append(
                {
                    "variant": variant,
                    "n_pairs": len(common_seeds_sorted),
                    "mean_delta": mean_delta,
                    "effect": benefit_sign * mean_delta if mean_delta is not None else None,
                }
            )
        group["common_seeds"] = common_seeds_sorted
        if len(common_seeds_sorted) < _MIN_COMMON_SEEDS:
            group.update(
                {
                    "verdict": "not_evaluable",
                    "verdict_reason": (
                        f"共同种子交集不足（{len(common_seeds_sorted)} < "
                        f"{_MIN_COMMON_SEEDS}）；各臂种子数为 "
                        + ", ".join(str(len(bucket)) for bucket in arms_map.values())
                    ),
                }
            )
            groups.append(group)
            count_labels(payload["verdict_counts"], "not_evaluable")
            continue
        arm_pairs = [
            (entry["variant"], [arms_map[entry["variant"]][seed] for seed in common_seeds_sorted])
            for entry in group["arms"]
        ]
        n_seeds = len(common_seeds_sorted)
        observed = _observed_best(arm_pairs, benefit_sign, n_seeds)
        if n_seeds <= int(max_exact_seeds):
            null_max = _exact_null_max(arm_pairs, benefit_sign, n_seeds)
            flip_mode = "exact"
            n_draws = 1 << n_seeds
            null_scale = max(
                [abs(observed), *(abs(value) for value in null_max)],
                default=0.0,
            )
            tie_tolerance = _relative_tie_tolerance(null_scale)
            exceeded = sum(1 for value in null_max if value >= observed - tie_tolerance)
            p_select = exceeded / n_draws
        else:
            null_max = _monte_carlo_null_max(arm_pairs, benefit_sign, n_seeds, n_permutations, seed)
            flip_mode = "monte_carlo"
            n_draws = int(n_permutations)
            null_scale = max(
                [abs(observed), *(abs(value) for value in null_max)],
                default=0.0,
            )
            tie_tolerance = _relative_tie_tolerance(null_scale)
            exceeded = sum(1 for value in null_max if value >= observed - tie_tolerance)
            p_select = (exceeded + 1) / (n_draws + 1)
        best_arm = max(arm_pairs, key=lambda pair: benefit_sign * math.fsum(pair[1]))[0]
        sorted_null = sorted(null_max)
        null_mean = math.fsum(null_max) / len(null_max)
        # 膨胀因子的分母判零同样按相对尺度：观测/零分布都在 1e-13
        # 量级时 null_mean=1e-14 仍是有效分母（比值如 7.31×），不能
        # 因固定 1e-12 阈值被当成不可计算。
        inflation_scale = max(
            [abs(observed), *(abs(value) for value in null_max)],
            default=0.0,
        )
        inflation = (
            observed / null_mean if null_mean > _relative_tie_tolerance(inflation_scale) else None
        )
        stability_report = _winner_stability(arm_pairs, benefit_sign, n_seeds, n_bootstrap, seed)
        verdict, verdict_reason = _group_verdict(
            p_select, stability_report["stability"], n_variants, alpha
        )
        group.update(
            {
                "flip_mode": flip_mode,
                "n_draws": n_draws,
                "observed_best_arm": best_arm,
                "observed_best_effect": observed,
                "null_max_mean": null_mean,
                "null_max_median": _quantile(sorted_null, 0.5),
                "null_max_quantiles": {
                    name: _quantile(sorted_null, probability) for name, probability in _P_QUANTILES
                },
                "null_max_histogram": _histogram(null_max),
                "p_select": p_select,
                "selection_inflation_factor": inflation,
                "winner_stability": stability_report,
                "verdict": verdict,
                "verdict_reason": verdict_reason,
                "available_group": True,
            }
        )
        groups.append(group)
        count_labels(payload["verdict_counts"], verdict)
        payload["n_evaluable_groups"] += 1
        if verdict == "explained_by_selection":
            advisories.append(
                f"{baseline}：最优臂 {best_arm} 的效应（{_format_number(observed, '+.4g')}）"
                f"落在纯择优零分布的常见范围内（p_select={p_select:.3f}，"
                f"K={n_variants} 个臂）——「跑多个变体挑最好的」在这种"
                "噪声水平下经常能造出同样的差距"
            )
        if inflation is not None and inflation >= _INFLATION_HIGH:
            advisories.append(
                f"{baseline}：择优膨胀因子 ≈ {inflation:.2f}×——报告的最优"
                "效应比纯择优期望高一半以上，点估计应按 Type M 口径折扣"
                "解读，量级以复现运行与预注册最小效应为准"
            )
        if (
            stability_report["stability"] < _WINNER_STABILITY_THRESHOLD
            and verdict != "explained_by_selection"
        ):
            advisories.append(
                f"{baseline}：赢家稳定性 ≈ {stability_report['stability']:.0%}（阈值 "
                f"{_WINNER_STABILITY_THRESHOLD:.0%}）——最优臂身份对种子抽样"
                "敏感，建议报告全部臂而不是单点冠军"
            )
        total_dropped = sum(group["n_seeds_dropped"].values())
        if total_dropped:
            advisories.append(
                f"{baseline}：种子不齐，审计只保留各臂共同种子（n={n_seeds}，"
                f"共剔除 {total_dropped} 个臂×种子观测）——被剔除种子的差异"
                "不进入本审计"
            )
    payload["groups"] = groups
    if payload["n_evaluable_groups"]:
        payload["available"] = True
    else:
        payload["reason"] = (
            "没有可评估的基线组：需要 ≥2 个变体共享同一基线、且每个臂有 ≥2 个共同种子的配对差值"
        )
    return payload


def format_selection_inflation_summary(report: Mapping[str, Any]) -> list[str]:
    """把择优膨胀审计渲染成终端可打印的多行文本。"""
    direction = "higher-is-better" if report.get("higher_is_better") else "lower-is-better"
    lines = [
        f"[selection] 跨臂择优选择膨胀审计（metric={report.get('metric')}，"
        f"方向={direction}，可评估 {report.get('n_evaluable_groups', 0)} 组）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
    for group in as_sequence(report.get("groups")):
        if not isinstance(group, Mapping):
            continue
        n_variants = group.get("n_variants")
        if n_variants is not None and int(n_variants) < 2:
            lines.append(f"  [skip] {group.get('baseline')}：只有 1 个变体，不存在臂间择优")
            continue
        if not group.get("available_group"):
            lines.append(
                f"  [skip] {group.get('baseline')}：{group.get('verdict_reason') or '不可评估'}"
            )
            continue
        quantiles = as_mapping(group.get("null_max_quantiles"))
        stability = as_mapping(group.get("winner_stability")).get("stability")
        lines.append(
            f"  {group.get('baseline')}：K={n_variants} 个臂，"
            f"共同种子 n={len(as_sequence(group.get('common_seeds')))}，"
            f"翻转={group.get('flip_mode')}（{group.get('n_draws')} draws）"
        )
        lines.append(
            f"    观测最优: {group.get('observed_best_arm')} "
            f"effect={_format_number(group.get('observed_best_effect'), '+.4g')}；"
            f"纯择优零分布: mean={_format_number(group.get('null_max_mean'), '.4g')}，"
            f"p50={_format_number(quantiles.get('p50'), '.4g')}，"
            f"p95={_format_number(quantiles.get('p95'), '.4g')}"
        )
        lines.append(
            f"    p_select={_format_number(group.get('p_select'), '.4f')}，"
            f"膨胀因子={_format_number(group.get('selection_inflation_factor'), '.2f')}×，"
            f"赢家稳定性={_format_number(stability, '.0%')}"
            f" → [{group.get('verdict')}]"
        )
        lines.append(f"    判读: {group.get('verdict_reason')}")
    lines.extend(f"  [warn] {advisory}" for advisory in as_sequence(report.get("advisories")))
    lines.append(f"  说明：{report.get('note')}")
    return lines
