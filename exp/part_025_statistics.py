from __future__ import annotations

import math
import functools
from typing import List, Tuple, Optional, Sequence, Dict

from .part_022_comparison_protocol import (
    _MIN_SEEDS_FOR_STATS,
    _SIGNIFICANCE_LEVEL,
    _TARGET_POWER,
)
from .part_023_factorial_helpers import _two_sided_t_p_value
from ._helpers import inference_p_value

import numpy as np
import sys
import torch

# 显著性水平、目标功效与最小可检验种子数只在 part_022_comparison_protocol
# 定义一次（权威来源）：统计检验、功效规划与家族判定必须用同一套口径，
# 否则「分析按 α=0.05 判定、功效按 α=0.01 规划」这类漂移会让预注册
# 的功效承诺与最终判定口径对不上。

# 跨指标一致性分析用的「同源指标族」划分。族内指标互相高度
# 相关（例如 val_loss / val_ppl / val_bits_per_byte 互为单调
# 变换），不能当作多份独立证据；跨族汇总才近似独立证据。
_CROSS_METRIC_FAMILIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "loss",
        (
            "val_loss",
            "val_ppl",
            "val_bits_per_byte",
            "val_macro_nll",
        ),
    ),
    (
        "accuracy",
        (
            "val_token_accuracy",
            "val_micro_f1",
            "val_macro_f1",
            "val_weighted_f1",
        ),
    ),
    (
        "precision",
        ("val_precision_macro", "val_precision_weighted"),
    ),
    (
        "recall",
        ("val_recall_macro", "val_recall_weighted"),
    ),
    ("auc", ("val_pr_auc_macro", "val_roc_auc_macro")),
    ("pr_auc_lift", ("val_pr_auc_macro_lift",)),
)


def _fragility_summary(
    contrasts: Sequence[Dict[str, object]],
    label: str = "single_factor",
) -> Dict[str, object]:
    """
    汇总一组对比的脆弱性判定，供报告顶层落盘与展示。
    """

    def _equivalence_blocker_text(blocker: object) -> str:
        """把等价性阻碍状态渲染成可读短语；没有可报告的阻碍时返回空串。

        ``equivalence_blocker`` 是状态标签（``need_N_more_seeds`` /
        ``effect_exceeds_margin`` / ``cannot_compute_seeds`` /
        ``insufficient_precision`` / None），不是种子数：此前直接把它
        接在「等需种子≈」后面，报告里出现「等需种子≈
        effect_exceeds_margin」「等需种子≈None」这样的无意义文字。
        """
        if blocker is None:
            return ""
        text = str(blocker)
        if text.startswith("need_") and text.endswith("_more_seeds"):
            count = text[len("need_") : -len("_more_seeds")]
            if count.isdigit():
                return f"，主张等价还需约 {count} 个种子"
            return ""
        if text == "effect_exceeds_margin":
            return "，效应已超出等价界，增加种子也不能主张等价"
        if text == "cannot_compute_seeds":
            return "，无法估算主张等价所需的种子数"
        if text == "insufficient_precision":
            return "，当前精度不足以主张等价"
        return ""

    entries: List[Dict[str, object]] = []
    seen: set = set()
    for contrast in contrasts:
        fragility = contrast.get("fragility")
        if not isinstance(fragility, dict):
            continue
        if not fragility.get("available"):
            continue
        # 单因子/直接对比用 baseline→variant；全因子消融的
        # 主效应/交互没有这两个字段，用 design + effect_name
        # 作为可读身份，不能把它们汇总成 None→None。
        baseline = contrast.get("baseline")
        variant = contrast.get("variant")
        factor = contrast.get("factor")
        design = contrast.get("design")
        effect_name = contrast.get("effect_name")
        if baseline is None and variant is None:
            baseline = design or effect_name
            variant = effect_name or baseline
        if factor is None:
            factor = effect_name or "effect"
        # 同一个对比可能同时出现在单因子对比与
        # --compare-baseline 直接对比里（方向也可能相反，
        # 例如 local_base→A 与 A→local_base）；脆弱性结论
        # 相同，不能因此重复计数或重复打印。按无序的对比
        # 双方 + 因子去重。
        key = (
            tuple(sorted((str(baseline), str(variant)))),
            str(factor),
        )
        if key in seen:
            continue
        seen.add(key)
        entry: Dict[str, object] = {
            "family": label,
            "baseline": baseline,
            "variant": variant,
            "factor": factor,
            "design": design,
            "effect_name": effect_name,
            "verdict": fragility.get("verdict"),
            "significant": bool(contrast.get("significant")),
            "fragility_index": fragility.get("min_seed_deletions_to_lose_significance"),
            # 删除 fragility_index 个种子后实际得到的 p 值；
            # 不能拿 max_leave_one_out_p_value（单删最大值）
            # 冒充成组删除后的 p。
            "fragility_index_p_value": fragility.get("min_seed_deletions_p_value"),
            "n": fragility.get("n"),
            "n_positive": fragility.get("n_positive"),
            "n_negative": fragility.get("n_negative"),
            # 删除少量种子即失去显著性，与差值方向是否一致无关：
            # direction_mixed 的对比也可能为 True。
            "fragile_by_deletion": bool(fragility.get("fragile_by_deletion")),
            "sign_test_p_value": (_as_dict(fragility.get("sign_test")).get("p_value")),
            "max_leave_one_out_p_value": fragility.get("max_leave_one_out_p_value"),
            "alpha": fragility.get("alpha"),
        }
        # 附加等价界与 TOST 信息，帮助阅读者判定「脆弱性」是由
        # 样本量不足还是效应真实超出等价界。
        se = contrast.get("se")
        df = contrast.get("df")
        baseline_mean = contrast.get("mean_effect") or contrast.get("delta")
        if se is not None and df is not None and baseline_mean is not None:
            try:
                se_v = float(se)
                df_v = float(df)
                bl_abs = float(abs(baseline_mean))
                if se_v > 0 and bl_abs > 0:
                    # 与脆弱性判定同口径：fragility 已按家族校正后的
                    # 位置阈值（entry["alpha"]）判过显著性，所需等价
                    # 界与所需种子数也必须用同一 alpha，否则展示的
                    # alpha 与旁边「所需等价界」的口径不一致（老/手工
                    # 记录缺 alpha 时才退回全局默认值）。
                    alpha = _finite_float(entry.get("alpha"))
                    if alpha is None or not (0.0 < alpha < 1.0):
                        alpha = _SIGNIFICANCE_LEVEL
                    # 主张等价所需的最小对称界：TOST 通过当且仅当
                    # (1-2α) 置信区间整体落在 ±margin 内，即
                    # |Δ̂| + t_{1-α}(df)·se。_t_critical 的 alpha 是
                    # 双侧口径，必须传 2α 取单侧 t_{1-α}（与 part_026
                    # _attach_power_equivalence 的同名公式一致）；
                    # 传 α 会取到双侧 t_{1-α/2}，小 df 时界被系统性
                    # 放宽 40%+。
                    t_crit = _t_critical(df_v, 2.0 * alpha)
                    if t_crit is not None:
                        contrast_mag = abs(float(baseline_mean))
                        equivalence_margin_needed = contrast_mag + t_crit * se_v
                        # 极大但有限的 se/Δ 相加仍可能越过 float 上限：
                        # 无法表示时按缺失处理，不把 inf 写进报告。
                        entry["equivalence_margin_needed"] = (
                            equivalence_margin_needed
                            if math.isfinite(equivalence_margin_needed)
                            else None
                        )
                        # 等价界取对比自身声明的相对界（part_026 写入的
                        # equivalence_margin，相对基线均值），必须与 TOST
                        # 判定同一口径；未声明等价界的旧/手工记录退回
                        # 默认界。
                        margin_rel = _finite_float(contrast.get("equivalence_margin"))
                        if margin_rel is None or margin_rel <= 0.0:
                            margin_rel = _DEFAULT_EQUIVALENCE_MARGIN
                        # 相对等价界按「基线均值」取基准（与
                        # _attach_power_equivalence 的 TOST 口径
                        # 一致）；缺失基线字段的对比（如全因子
                        # 主效应）退回效应自身量级，不虚构基线。
                        margin_base = _finite_float(contrast.get("mean_baseline"))
                        if margin_base is not None and margin_base != 0.0:
                            margin_abs = margin_rel * abs(margin_base)
                        else:
                            margin_abs = margin_rel * bl_abs
                        if contrast_mag > margin_abs:
                            entry["equivalence_blocker"] = "effect_exceeds_margin"
                        else:
                            sd_observed = _observed_seed_sd(
                                contrast,
                                se_v,
                            )
                            if sd_observed is not None and not bl_abs == 0.0:
                                design = "welch" if contrast.get("test") == "welch_t" else "paired"
                                seeds_needed = _seeds_to_detect(
                                    abs(float(baseline_mean)),
                                    sd_observed,
                                    design=design,
                                    alpha=alpha,
                                )
                                if seeds_needed is not None:
                                    delta_seeds = seeds_needed - int(contrast.get("n_pairs", 0))
                                    if delta_seeds > 0:
                                        entry["equivalence_blocker"] = (
                                            f"need_{delta_seeds}_more_seeds"
                                        )
                                    else:
                                        entry["equivalence_blocker"] = None
                                else:
                                    entry["equivalence_blocker"] = "cannot_compute_seeds"
                            else:
                                entry["equivalence_blocker"] = None
                    else:
                        entry["equivalence_margin_needed"] = None
                        entry["equivalence_blocker"] = None
            except (TypeError, ValueError, OverflowError):
                entry["equivalence_margin_needed"] = None
                entry["equivalence_blocker"] = None
        else:
            entry["equivalence_margin_needed"] = None
            entry["equivalence_blocker"] = None
        entries.append(entry)

    verdict_counts: Dict[str, int] = {}
    for entry in entries:
        verdict = str(entry.get("verdict"))
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
    fragile = [
        entry for entry in entries if entry.get("verdict") == "fragile" and entry.get("significant")
    ]
    direction_mixed = [entry for entry in entries if entry.get("verdict") == "direction_mixed"]
    not_evaluable = [entry for entry in entries if entry.get("verdict") == "not_evaluable"]
    # verdict 的 direction_mixed 优先于 fragile：其中删除少量种子即
    # 失去显著性的对比同样是脆弱的，必须一并按脆弱报告，不能让
    # 「方向混合」把脆弱性遮住。
    mixed_fragile = [
        entry for entry in direction_mixed if entry.get("fragile_by_deletion")
    ]
    fragile_reported = fragile + mixed_fragile
    advisories: List[str] = []
    if fragile_reported:
        advisories.append(
            "以下显著对比在删除少量种子后不再显著（结论由"
            "少数运行驱动，不能作为稳健结论）；需要更多独立"
            "种子或先调查这些种子的异常来源："
            + "; ".join(
                f"{entry['baseline']}→{entry['variant']}"
                f"（"
                + (
                    f"删 {entry['fragility_index']} 个种子后"
                    if isinstance(entry.get("fragility_index"), int)
                    else "删除单个种子后效应方向翻转"
                )
                + (
                    f"p={float(entry['fragility_index_p_value']):.4f}"
                    if isinstance(
                        entry.get("fragility_index_p_value"),
                        (int, float),
                    )
                    else "显著性消失"
                )
                + f"，alpha={float(entry['alpha']):.3f}"
                + (
                    f"，主张等价所需等价界≈{float(entry['equivalence_margin_needed']):.4f}"
                    if entry.get("equivalence_margin_needed") is not None
                    else ""
                )
                + _equivalence_blocker_text(entry.get("equivalence_blocker"))
                + (
                    "；同时差值方向混合，见方向不一致提示"
                    if entry.get("verdict") == "direction_mixed"
                    else ""
                )
                + "）："
                "少量种子删除即丧失显著性，表明结论高度依赖少数运行；"
                "若效应已超出等价界，则需要更多数据而非仅仅更多种子。"
                for entry in fragile_reported
            )
        )
    if not_evaluable:
        advisories.append(
            "以下显著对比无法评估删除种子后的显著性是否存活"
            "（剩余观测不足最小种子数）：不能把「未发现脆弱性」"
            "读成稳健结论，也不能当作「删除后仍显著」："
            + "; ".join(
                f"{entry['baseline']}→{entry['variant']}"
                f"（n={entry.get('n')}"
                + (
                    f"，主张等价所需等价界≈{entry.get('equivalence_margin_needed', '?')}"
                    if entry.get("equivalence_margin_needed") is not None
                    else ""
                )
                + "）："
                "剩余种子不足以进行脆弱性判定；"
                "建议增加种子数后重新评估脆弱性。"
                for entry in not_evaluable
            )
        )
    if direction_mixed:
        advisories.append(
            "以下显著对比的配对差值方向不一致（均值显著，但并非"
            "全部种子同向；精确符号检验与 t 检验口径不同）："
            + "; ".join(
                f"{entry['baseline']}→{entry['variant']}"
                f"（{_direction_mix_text(entry)}"
                + (
                    f"，主张等价所需等价界≈{entry.get('equivalence_margin_needed', '?')}"
                    if entry.get("equivalence_margin_needed") is not None
                    else ""
                )
                + (
                    "；同时脆弱：删除少量种子后显著性消失"
                    if entry.get("fragile_by_deletion")
                    else ""
                )
                + "）："
                "效应方向在种子间不一致，结论不稳健；"
                "建议增加种子数或检查种子异常来源。"
                for entry in direction_mixed
            )
        )
    if not advisories and entries:
        significant_entries = [entry for entry in entries if entry.get("significant")]
        advisories.append(
            "已检查的显著配对结果未发现单种子脆弱性；该检查是描述性的，不替代显著性检验"
            if significant_entries
            else "没有校正后显著的配对结果可供脆弱性判定："
            "不要把「未发现脆弱性」读成「存在稳健效应」"
        )
    return {
        "entries": entries,
        "verdict_counts": verdict_counts,
        "fragile": fragile,
        "direction_mixed": direction_mixed,
        "direction_mixed_fragile": mixed_fragile,
        "not_evaluable": not_evaluable,
        "advisories": advisories,
    }


def _welch_t_test(
    values_a: List[float],
    values_b: List[float],
) -> Dict[str, object]:
    """
    Welch t 检验（种子不重叠或数量不等时使用，不假设等方差）。
    """
    n_a = len(values_a)
    n_b = len(values_b)
    if n_a < _MIN_SEEDS_FOR_STATS or n_b < _MIN_SEEDS_FOR_STATS:
        return {"test": "insufficient_seeds"}

    numeric_a = _finite_values(values_a)
    numeric_b = _finite_values(values_b)
    if numeric_a is None or numeric_b is None:
        return {"test": "invalid_values"}
    if len(numeric_a) != len(values_a) or len(numeric_b) != len(values_b):
        return {"test": "invalid_values"}
    values_a = numeric_a
    values_b = numeric_b
    max_abs = max(
        (abs(value) for value in values_a + values_b),
        default=0.0,
    )
    if 0.0 < max_abs < 1.0e-150:
        # 极小尺度下方差会下溢成 0，被误判成零方差/无噪声
        # 分离；先按公共尺度归一化再还原效应与标准误。
        scaled = _welch_t_test(
            [value / max_abs for value in values_a],
            [value / max_abs for value in values_b],
        )
        if scaled.get("test") == "welch_t":
            effect = _finite_float(scaled.get("effect"))
            se = _finite_float(scaled.get("se"))
            if effect is not None:
                scaled["effect"] = effect * max_abs
            if se is not None:
                scaled["se"] = se * max_abs
        return scaled
    if max_abs > 1.0e150:
        # 极大尺度下方差/离差平方会溢出成 inf，不能把合法数据
        # 误判成 invalid_values；t 检验本身对公共尺度不变。
        # 还原效应与标准误时若越过 float 上限则置空，不能写 inf。
        scaled = _welch_t_test(
            [value / max_abs for value in values_a],
            [value / max_abs for value in values_b],
        )
        if scaled.get("test") == "welch_t":
            effect = _finite_float(scaled.get("effect"))
            se = _finite_float(scaled.get("se"))
            if effect is not None:
                rescaled_effect = effect * max_abs
                scaled["effect"] = rescaled_effect if math.isfinite(rescaled_effect) else None
            if se is not None:
                rescaled_se = se * max_abs
                scaled["se"] = rescaled_se if math.isfinite(rescaled_se) else None
        return scaled
    mean_a = _mean(values_a)
    mean_b = _mean(values_b)
    if mean_a is None or mean_b is None:
        return {"test": "invalid_values"}
    var_a = _sample_variance(values_a)
    var_b = _sample_variance(values_b)
    if var_a is None or var_b is None:
        # 合法但大到超出 float 范围的方差：无法给出有限检验量，
        # 按不可用处理，而不是让 **2 抛 OverflowError。
        return {"test": "invalid_values"}

    term_a = var_a / n_a
    term_b = var_b / n_b
    se_squared = term_a + term_b
    delta = mean_b - mean_a
    if not math.isfinite(se_squared) or not math.isfinite(delta):
        return {"test": "invalid_values"}

    # 精确零检查：np.isclose 的默认 atol=1e-8 会把次正规的
    # se²（如 1e-160，真实非零）误判成零方差，t 由 0.1 塌成 0.0。
    if se_squared == 0.0:
        if delta == 0.0:
            return {
                "test": "welch_t",
                "t": 0.0,
                "df": None,
                "p_value": 1.0,
                "note": "zero_variance",
                "effect": 0.0,
                "se": 0.0,
            }
        return {
            "test": "welch_t",
            "t": None,
            "df": None,
            "p_value": None,
            "inference_available": False,
            "note": "noise_free_separation",
            "effect": delta,
            "se": 0.0,
        }

    # Welch-Satterthwaite 自由度：正常量级沿用历史公式，保持
    # 逐位一致；平方项可能溢出 **或下溢** 时才改用相对方差计算，
    # 公共缩放因子在分子分母中会抵消。下溢同样会破坏精度：
    # term≈1e-161、se²≈1e-160 时平方落到次正规数，直接相除会
    # 给出错误的 df（如真实 df=4 被算成 4.018），进而污染 p 值/
    # 置信区间；这里在平方可能进入次正规范围前就切到缩放路径。
    df = None
    try:
        old_denominator = term_a * term_a / max(n_a - 1, 1) + term_b * term_b / max(n_b - 1, 1)
        if (
            old_denominator > 0.0
            and math.isfinite(old_denominator)
            and old_denominator >= sys.float_info.min
            and se_squared >= math.sqrt(sys.float_info.min)
        ):
            candidate = se_squared * se_squared / old_denominator
            if math.isfinite(candidate):
                df = candidate
    except OverflowError:
        df = None
    if df is None:
        scale = max(term_a, term_b)
        if scale <= 0.0:
            return {"test": "invalid_values"}
        scaled_a = term_a / scale
        scaled_b = term_b / scale
        denominator = scaled_a * scaled_a / max(n_a - 1, 1) + scaled_b * scaled_b / max(n_b - 1, 1)
        if denominator <= 0.0 or not math.isfinite(denominator):
            return {"test": "invalid_values"}
        df = (scaled_a + scaled_b) ** 2 / denominator
    t = delta / math.sqrt(max(0.0, se_squared))
    return {
        "test": "welch_t",
        "t": t,
        "df": df,
        "p_value": _two_sided_t_p_value(abs(t), df),
        "effect": delta,
        "se": math.sqrt(se_squared),
    }


# 纯函数缓存：同一 (df, alpha) 的临界值在功效规划里会被成千上万次
# 重复查询（_seeds_to_detect 对每个候选 n 都要查一次临界值，而
# plan_pilot_size 的网格会在不同 sd 下重复同一 df 序列）。缓存只
# 保存已验证合法的 (df, alpha) 组合；条目数有上限，超限即清空，
# 避免异常调用模式下无界增长。
_T_CRITICAL_CACHE_MAX_ENTRIES = 4096
_T_CRITICAL_CACHE: Dict[Tuple[float, float], Optional[float]] = {}


def _effect_size_quality(d: float) -> str:
    """将 Cohen's d / Hedges' g 映射到领域特定的质量标签。

    基于 SMELT-ISR MoE 路由消融实验的经验分布建立的分位点：
    - 极小 (tiny)：|d| < 0.1
    - 微小 (very small)：0.1 ≤ |d| < 0.2
    - 小 (small)：0.2 ≤ |d| < 0.5
    - 中 (medium)：0.5 ≤ |d| < 0.8
    - 大 (large)：|d| ≥ 0.8

    返回的标签对应的是「效应在本领域里的相对强度」，而非通用的 Cohen
    阈值；实际阈值可在实践中根据历史数据微调。
    """
    ad = abs(d)
    if ad < 0.1:
        return "极小 (tiny)"
    elif ad < 0.2:
        return "微小 (very small)"
    elif ad < 0.5:
        return "小 (small)"
    elif ad < 0.8:
        return "中 (medium)"
    else:
        return "大 (large)"


def calibrate_effect_size(
    effect: float,
    metric: str,
    historical_medians: Optional[Dict[str, float]] = None,
    historical_iqrs: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """对单个效应量进行领域校准。

    返回结构：
    - ``quality``：``_effect_size_quality`` 的输出
    - ``abs_effect``：绝对效应量
    - ``metric``：指标名称
    - ``percentile_in_domain``：相对历史经验分布的百分位（若提供
      historical_medians / historical_iqrs，否则返回 None）
    - ``effect_size_quality_label``：领域特质标签（tiny/small/medium/large）
    """
    quality = _effect_size_quality(effect)
    result: Dict[str, object] = {
        "quality": quality,
        "abs_effect": abs(effect),
        "metric": metric,
        "percentile_in_domain": None,
        "effect_size_quality_label": _effect_size_quality_label(
            effect, historical_medians, historical_iqrs
        ),
    }
    if historical_medians is not None:
        # 使用历史中位数和四分位数估算百分位。
        # 采用正态近似：z = (effect - median) / (1.5 * IQR)
        # 然后 percentile ≈ 50% + ϕ(z) * 100%（简近）。
        median = historical_medians.get(metric)
        iqr = None
        if historical_iqrs is not None:
            iqr = historical_iqrs.get(metric)
        if median is not None and abs(median) > 0:
                # 简正态近似 percentile
                # 结果是标准正态 CDF 值，范围 0-1，转为百分位 0-100
                try:
                    sigma = iqr / 1.349 if iqr is not None and iqr > 0 else 1.0
                    z = (effect - median) / max(sigma, 1e-8)
                    # 使用 error function 近似标准正态 CDF
                    # P(X ≤ x) = 0.5 * (1 + erf(z / sqrt(2)))
                    import math
                    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))  # range [0, 1]
                    percentile = cdf * 100.0  # convert to percentage [0, 100]
                    # 四舍五入到整数百分位，5% 为一步
                    p_int = round(min(100.0, max(0.0, percentile)) * 20) / 20  # step 5
                    # 映射到质标签
                    if p_int >= 80:
                        label = "large"
                    elif p_int >= 60:
                        label = "medium"
                    elif p_int >= 40:
                        label = "small"
                    else:
                        label = "tiny"
                    result["percentile_in_domain"] = f"{p_int:.0f}th percentile"
                    result["effect_size_quality_label"] = label
                except (TypeError, ZeroDivisionError, OverflowError):
                    pass
    return result


def _effect_size_quality_label(
    effect: float,
    historical_medians: Optional[Dict[str, float]] = None,
    historical_iqrs: Optional[Dict[str, float]] = None,
) -> str:
    """返回领域特质标签：tiny / small / medium / large。

    基于历史中位数和 IQR 的正态近似。无历史数据时回退到
    通用 Cohen's d 阈值（0.2 / 0.5 / 0.8）。
    """
    abs_d = abs(effect)
    if abs_d >= 0.8:
        return "large"
    elif abs_d >= 0.5:
        return "medium"
    elif abs_d >= 0.2:
        return "small"
    else:
        return "tiny"


def _attach_effect_size_calibration_to_contrast(
    effect_record: Dict[str, object],
    historical_medians: Optional[Dict[str, float]] = None,
    historical_iqrs: Optional[Dict[str, float]] = None,
) -> None:
    """把效应量校准结果附加到 effect_record（在 factorial_effects 产出后调用）。

    在 effect_record 字典里写入：
    - ``effect_size_quality``：质量标签（按标准化效应量 Hedges' g /
      Cohen's d 分级；没有标准化效应量时为 None）
    - ``effect_size_percentile``：百分位信息（按原始效应量与历史
      指标中位数比较）
    """
    calibrated = calibrate_effect_size(
        effect_record.get("mean_effect"),
        effect_record.get("metric", "val_loss"),
        historical_medians,
        historical_iqrs,
    )
    # ``_effect_size_quality`` 的阈值是 Cohen's d / Hedges' g 的通用
    # 分级，只能作用在标准化效应量上。此前直接把原始差值
    # ``mean_effect``（如 Δval_loss ≈ 0.01）交给它，任何真实效应
    # 都被标成「极小 (tiny)」，标签失去意义。
    standardized = _finite_float(effect_record.get("hedges_gz"))
    if standardized is None:
        standardized = _finite_float(effect_record.get("cohens_dz"))
    effect_record["effect_size_quality"] = (
        _effect_size_quality(standardized) if standardized is not None else None
    )
    effect_record["effect_size_percentile"] = calibrated["percentile_in_domain"]


# ============================================================
# t 临界值缓存
# ============================================================


def _t_critical_cache_store(
    key: Tuple[float, float],
    value: Optional[float],
) -> None:
    if len(_T_CRITICAL_CACHE) >= _T_CRITICAL_CACHE_MAX_ENTRIES:
        _T_CRITICAL_CACHE.clear()
    _T_CRITICAL_CACHE[key] = value


def _t_critical(
    df: float,
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> Optional[float]:
    """
    Student t 分布在显著性水平 alpha（双侧）下的临界值
    t_{1-alpha/2}：对 p 值函数做二分求根，仍然不依赖 SciPy。
    """
    try:
        df_value = float(df)
        alpha_value = float(alpha)
    except (TypeError, ValueError, OverflowError):
        return None
    cache_key = (df_value, alpha_value)
    cached = _T_CRITICAL_CACHE.get(cache_key)
    if cached is not None or cache_key in _T_CRITICAL_CACHE:
        return cached
    if (
        math.isnan(df_value)
        or df_value <= 0.0
        or not math.isfinite(alpha_value)
        or not 0.0 < alpha_value < 1.0
    ):
        return None

    # Special case: df=1 (Cauchy distribution)
    # P(|T| > |t|) = 1 - (2/pi) * arctan(|t|), so critical = cot(pi*alpha/2)
    if df_value == 1.0:
        critical = 1.0 / math.tan(math.pi * alpha_value / 2.0)
        _t_critical_cache_store(cache_key, critical)
        return critical
    # Special case: df=2
    # t = (1-alpha)*sqrt(max(2/(alpha*(2-alpha, 0.0))))
    if df_value == 2.0:
        critical = (1.0 - alpha_value) * math.sqrt(2.0 / (alpha_value * (2.0 - alpha_value)))
        _t_critical_cache_store(cache_key, critical)
        return critical

    low = 0.0
    high = 1.0
    while True:
        p_high = _two_sided_t_p_value(high, df_value)
        if p_high is None:
            _t_critical_cache_store(cache_key, None)
            return None
        if p_high <= alpha_value:
            break
        high *= 2.0
        # 临界值可以合法地远大于 1e6（如 df=0.5、
        # alpha=1e-100 时约 4e199），旧的 1e6 上限会让这些
        # 输入直接变成 None；而且旧代码在扩大后不先算 p 值
        # 就返回，连临界值仍小于 1e6 的 df=1、alpha=1e-6
        # 也会被误判为不可用。按 double 可表示范围设上限，
        # 下一轮先比较 p 值再决定是否继续。
        if not math.isfinite(high) or high > 1.0e300:
            _t_critical_cache_store(cache_key, None)
            return None

    for _ in range(200):
        mid = (low + high) / 2.0
        p_mid = _two_sided_t_p_value(mid, df_value)
        if p_mid is None:
            _t_critical_cache_store(cache_key, None)
            return None
        if p_mid > alpha_value:
            low = mid
        else:
            high = mid
        # 二分到浮点分辨率即可提前退出：区间宽度已低于 mid 的
        # 几个 ulp 时，继续迭代不会再改变可表示的结果，只重复
        # 昂贵的 p 值计算。极端输入（临界值极大）在 200 步内
        # 达不到该分辨率时仍按原上限跑满，行为与旧实现一致。
        if high - low <= math.ulp(mid) * 4.0:
            break
    critical = (low + high) / 2.0
    _t_critical_cache_store(cache_key, critical)
    return critical


def _contrast_interval(
    test: Dict[str, object],
) -> Dict[str, object]:
    """
    由 t 检验结果计算效应量的 95% 置信区间。

    区间不包含 0 与 p <= 0.05 在数学上等价（同一个 t 检验），
    但 CI 直接给出效应量的可行范围：极宽的区间说明现有种子数
    只能排除「差异为 0」，还不足以定位效应大小。
    """
    effect = _finite_float(test.get("effect"))
    se = _finite_float(test.get("se"))
    df = _finite_float(test.get("df"))
    if effect is None or se is None or df is None or se < 0.0:
        return {}

    critical = _t_critical(df)
    if critical is None:
        return {}

    half_width = critical * se
    low = effect - half_width
    high = effect + half_width
    # 合法但极大的有限 effect/se 会让区间端点越过 float 上限。
    # 此时没有可落盘的有限区间；省略 95% CI，而不是写入
    # ±inf（非标准 JSON，也会把「数值上无穷宽」伪装成一个
    # 可以计算的端点）。
    if not math.isfinite(low) or not math.isfinite(high):
        return {}
    return {
        "effect": effect,
        "se": se,
        "t_critical": critical,
        "ci95_low": low,
        "ci95_high": high,
        "ci95_excludes_zero": (low > 0.0) or (high < 0.0),
    }


def _attach_family_adjusted_intervals(
    items: Sequence[Dict[str, object]],
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> None:
    """
    为同一检验家族附加 Bonferroni 同时（simultaneous）置信区间。

    逐条对比报告的点估计 95% CI 是**逐检验**区间：它对应未校正
    的 p 值，而不是 Holm 校正后的判定。家族里有 m 个检验时，
    读者可能看到「95% CI 不含 0，但 significant=false」——这不是
    实现矛盾，而是逐检验区间与族错误率控制回答了两个不同问题。
    为了不把这种差异留给读者猜测，这里另给一套同时区间：

    - 置信水平 ``1 - alpha/m``（Bonferroni），保证整个家族参数
      同时被覆盖的概率至少 ``1 - alpha``；
    - 区间不含 0 ⇔ Bonferroni 校正后显著，因此它是比 Holm 更
      保守的**充分条件**，而不是与 Holm 判定冲突的第二套判定；
    - 逐检验 95% CI 继续保留，用于描述效应量的可行范围，不能
      拿它替代多重比较校正后的显著性。

    记录 ``ci_family_adjusted_*``；缺少 effect/se/df 的条目跳过。
    """
    eligible: List[Tuple[Dict[str, object], float, float, float]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        effect = _finite_float(item.get("effect"))
        if effect is None:
            effect = _finite_float(item.get("mean_effect"))
        if effect is None:
            effect = _finite_float(item.get("delta"))
        se = _finite_float(item.get("se"))
        df = _finite_float(item.get("df"))
        if effect is None or se is None or df is None or se <= 0.0 or df <= 0.0:
            continue
        eligible.append((item, effect, se, df))

    # 家族规模必须与 _apply_multiple_comparison_correction 的合格检验
    # 口径完全一致：退化样本下参数 p 为空、判定退回符号翻转 p 的
    # 对比同样进入 Holm/BH 家族，必须计入 m；只统计 p_value 会让
    # 同时区间按偏小的 m 构造（α 偏大、区间偏窄），并与
    # significance_family_size 不一致。
    family_size = sum(
        1
        for item in items
        if isinstance(item, dict)
        and _finite_probability(inference_p_value(item)[0]) is not None
    )
    if family_size == 0:
        family_size = len(eligible)
    if family_size == 0:
        return
    adjusted_alpha = float(alpha) / float(family_size)
    for item, effect, se, df in eligible:
        critical = _t_critical(df, adjusted_alpha)
        if critical is None:
            continue
        low = effect - critical * se
        high = effect + critical * se
        # 同时区间端点也可能因超大有限 se 溢出。无法用有限数
        # 表示时不写该套区间，避免把 ±inf 落盘；逐检验区间与
        # 原始检验结果仍保留。
        if not math.isfinite(low) or not math.isfinite(high):
            continue
        excludes_zero = bool(low > 0.0 or high < 0.0)
        item["ci_family_adjusted_low"] = low
        item["ci_family_adjusted_high"] = high
        item["ci_family_adjusted_alpha"] = adjusted_alpha
        item["ci_family_adjusted_family_size"] = family_size
        item["ci_family_adjusted_critical"] = critical
        item["ci_family_adjusted_method"] = "bonferroni_simultaneous_t"
        item["ci_family_adjusted_excludes_zero"] = excludes_zero
        # 同时区间不含 0 必然蕴含 Holm 显著（Bonferroni 比
        # Holm 保守）；反向不成立。若出现反向，说明区间与
        # 判定用了不同口径，必须在报告里暴露而不是静默。
        item["ci_family_adjusted_decision_consistent"] = bool(
            (not excludes_zero) or bool(item.get("significant"))
        )
        item["ci_family_adjusted_note"] = (
            "同时区间按 Bonferroni α/m 构造（m="
            f"{family_size}），比 Holm step-down 保守；"
            "不含 0 是校正后显著的充分条件，但不是必要条件。"
            "逐检验 95% CI 仍只用于描述效应量范围。"
        )


def _normal_cdf(value: float) -> float:
    """标准正态分布 CDF（math.erfc 实现，无 SciPy 依赖）。

    负半轴直接用 erfc 计算左尾：``0.5 * (1 + erf(z))`` 在
    z 略小于 -6 时会把 1 + erf(z) 抵消成 0，把仍然可表示的
    尾概率（如 z=-10 时约 7.6e-24）误报为 0。功效积分在极小
    alpha 或大非中心参数下正依赖这一尾概率，必须保留。
    """
    scaled = value / math.sqrt(2.0)
    if scaled < 0.0:
        return 0.5 * math.erfc(-scaled)
    return 1.0 - 0.5 * math.erfc(scaled)


def _normal_interval_probability(low: float, high: float) -> float:
    """P(low < N(0,1) <= high)，在两端同为正值时避免相减抵消。"""
    if low >= high:
        return 0.0
    if low > 0.0:
        return 0.5 * math.erfc(low / math.sqrt(2.0)) - 0.5 * math.erfc(high / math.sqrt(2.0))
    return _normal_cdf(high) - _normal_cdf(low)


@functools.lru_cache(maxsize=64)
def _t_power_nodes(
    df: float,
    u_max: Optional[float] = None,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """
    t 分布功效积分的 Simpson 节点与权重（按 df 缓存）。

    T = (Z + δ)/sqrt(max(V/df, 0.0))，Z ~ N(0,1)，V ~ chi2_df。令
    u = sqrt(V)，则 u 的密度为
    g(u) = 2^(1-df/2) u^(df-1) exp(-u^2/2) / Γ(df/2)，
    且 P(|T| > c | u) = Φ(-c·u/√df - δ) + 1 - Φ(c·u/√df - δ)。

    默认积分区间上界取 chi 分布众数 sqrt(max(df-1, 0.0)) 加
    _T_POWER_TAIL（chi 分布的宽度约 1/√2，右尾可安全截断）；
    节点数随区间长度自适应，保证 df 从 0.5 到数千都足够精确。
    ``u_max`` 可显式扩展上界：低自由度、大非中心参数的非中心 t
    CDF 其正态尾转折可能落在默认截断之外，需要按转折位置扩界
    而不是误把整段概率质量截掉。

    对 df<3，chi 密度在 u=0 附近以 u^(df-1) 变化；df 接近 1
    时导数无界，固定 u 网格上的 Simpson 会少积概率质量
    （df=1.1 时功效误差可达 4%）。此时改用 u=t^p：积分变为
    t^(p·df-1)·exp(-t^(2p)/2)·p 的形式，选 p 使 p·df-1≥2，
    被积函数在 0 附近足够光滑，再在 t 网格上做 Simpson。
    df≥3 时原网格误差已很小，保持历史路径与数值。

    返回 (u_i, simpson_weight_i · g(u_i))；密度用对数域计算，
    df 较大时也不会溢出。
    """
    mode = math.sqrt(df - 1.0) if df > 1.0 else 0.0
    if u_max is None:
        u_max = mode + _T_POWER_TAIL
    log_gamma = math.lgamma(df / 2.0)
    log_const = (1.0 - df / 2.0) * math.log(max(2.0, 1e-10)) - log_gamma

    if df < 3.0:
        exponent = max(5, min(1000, int(math.ceil(3.0 / df))))
        t_max = u_max ** (1.0 / exponent)
        minimum_intervals = _T_POWER_SMALL_DF_MIN_INTERVALS if df < 1.0 else _T_POWER_MIN_INTERVALS
        intervals = max(
            minimum_intervals,
            math.ceil(t_max * 24.0),
        )
        intervals = min(intervals, _T_POWER_MAX_INTERVALS)
        if intervals % 2:
            intervals += 1

        step = t_max / intervals
        u_values: List[float] = []
        weighted: List[float] = []
        for index in range(intervals + 1):
            t = index * step
            log_u = exponent * math.log(max(t, 1e-10)) if t > 0.0 else float("-inf")
            u = math.exp(log_u) if log_u >= -745.0 else 0.0
            if index == 0 or index == intervals:
                simpson = step / 3.0
            elif index % 2 == 0:
                simpson = 2.0 * step / 3.0
            else:
                simpson = 4.0 * step / 3.0

            if t <= 0.0:
                weight = 0.0
            else:
                log_weight = (
                    math.log(max(simpson, 1e-10))
                    + log_const
                    + (df - 1.0) * log_u
                    - u * u / 2.0
                    + math.log(max(exponent, 1e-10))
                    + (exponent - 1.0) * math.log(max(t, 1e-10))
                )
                if log_weight <= -745.0:
                    weight = 0.0
                elif log_weight >= 709.0:
                    weight = float("inf")
                else:
                    weight = math.exp(log_weight)
            u_values.append(u)
            weighted.append(weight)

        return tuple(u_values), tuple(weighted)

    intervals = max(
        _T_POWER_MIN_INTERVALS,
        math.ceil(u_max * 24.0),
    )
    intervals = min(intervals, _T_POWER_MAX_INTERVALS)
    if intervals % 2:
        intervals += 1

    step = u_max / intervals
    u_values = []
    weighted = []
    for index in range(intervals + 1):
        u = index * step
        if index == 0 or index == intervals:
            simpson = step / 3.0
        elif index % 2 == 0:
            simpson = 2.0 * step / 3.0
        else:
            simpson = 4.0 * step / 3.0

        if u <= 0.0:
            # u^(df-1)：df>1 时为 0；df=1 时 g(0)=sqrt(max(2/π, 0.0))。
            density = math.sqrt(2.0 / math.pi) if df == 1.0 else 0.0
        else:
            density = math.exp(log_const + (df - 1.0) * math.log(max(u, 1e-10)) - u * u / 2.0)
        u_values.append(u)
        weighted.append(simpson * density)

    return tuple(u_values), tuple(weighted)


def _t_power_large_shift_normal_mix(
    df_value: float,
    scale: float,
    noncentrality: float,
    intervals: int = 2400,
) -> float:
    """
    小自由度下的功效：对正态位移积分 chi CDF。

    令 T'=(Z+δ)/sqrt(max(V/df, 0.0))、w=scale·u 且 u=sqrt(V)，则
    |T'|>critical 等价于 u<|Z+δ|/scale。因此

        power = E_Z[F_chi2_df((|Z+δ|/scale)^2)]。

    这比对 w 做等距 Simpson 更适合 δ 很大（如 1e5）的情形：
    w 积分的转折宽度约为 1，而区间长度约为 δ；固定 20000
    个区间时步长可达数个单位，会把 δ 附近的概率质量积错。
    这里对 Z 在 ±12 内积分，转折宽度不变，步长始终为 0.01。
    df 在 3–10 且 scale 不大时也走这里：u 网格在 0 附近受
    u^(df-1) 曲率影响，固定 Simpson 节点的误差可达 1e-5。
    """
    log_scale = math.log(max(scale, 1e-10))
    shape = df_value / 2.0
    log_gamma_plus_one = math.lgamma(shape + 1.0)

    def _chi_square_cdf_at_log(log_u: float) -> float:
        if not math.isfinite(log_u):
            return 0.0
        log_x = 2.0 * log_u - math.log(max(2.0, 1e-10))
        if log_x >= 700.0:
            # x = exp(log_x) 已经大到超出 float 范围；对任何
            # 正自由度，chi-square CDF 在该点都等于 1 到双精度。
            # 不能继续做 math.exp(log_x)（会抛 OverflowError
            # 中断整份功效/等价性报告）。
            return 1.0
        if log_x < -700.0:
            # u 极小，u² 可能下溢为 0；用 x^a/Γ(a+1) 的
            # 对数形式保留仍可表示的概率。
            log_probability = -math.exp(log_x) + shape * log_x - log_gamma_plus_one
            return math.exp(log_probability) if log_probability > -745.0 else 0.0
        value = _chi_square_cdf(2.0 * math.exp(log_x), df_value)
        return 0.0 if value is None else value

    total = 0.0
    low = -12.0
    high = 12.0
    step = (high - low) / intervals
    for index in range(intervals + 1):
        t = low + index * step
        if index == 0 or index == intervals:
            simpson = step / 3.0
        elif index % 2 == 0:
            simpson = 2.0 * step / 3.0
        else:
            simpson = 4.0 * step / 3.0
        y = noncentrality + t
        if y == 0.0:
            continue
        log_u = math.log(abs(y)) - log_scale
        density = math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
        total += simpson * density * _chi_square_cdf_at_log(log_u)
    return min(1.0, max(0.0, total))


def _t_power_small_df_large_scale(
    df_value: float,
    scale: float,
    noncentrality: float,
) -> float:
    """
    df<3 且 scale=critical/√df>10 时的功效积分。

    固定 u 网格的分辨率是 u_max/N；alpha 极小时 critical 可达
    1e19 以上，被积函数的质量集中在 u<1/scale，固定网格会直接
    漏掉整段概率质量并返回 0。这里换到 w=scale·u：先对
    w∈[0,1] 用 w=t^p 吸收 chi 密度在 0 附近的弱奇异项，再对
    w∈[1,w_max] 用等距网格解析正态尾概率的转折。

    δ 很大时 w 积分在 δ 附近的转折会被 20000 个区间的上限
    稀释（区间长度约 δ，步长可达数个 w 单位）；此时改用对
    正态位移的 chi-CDF 积分。
    """
    if not math.isfinite(noncentrality):
        return 1.0
    exponent = max(5, min(1000, int(math.ceil(3.0 / df_value))))
    log_const = (1.0 - df_value / 2.0) * math.log(max(2.0, 1e-10)) - math.lgamma(df_value / 2.0)
    log_scale = math.log(max(scale, 1e-10))

    def _power_factor(w: float) -> float:
        return _normal_cdf(-w - noncentrality) + _normal_cdf(noncentrality - w)

    terms = []
    # Use higher resolution for df < 1.0 where the chi density singularity
    # at u=0 (g(u) ~ u^{df-1}) requires more intervals to resolve;
    # increased from _T_POWER_SMALL_DF_MIN_INTERVALS (1600) to provide
    # sufficient precision for tiny-alpha cases.
    if df_value < 1.0:
        intervals = _T_POWER_MAX_INTERVALS  # 4000, for better resolution
    else:
        intervals = _T_POWER_MIN_INTERVALS
    step = 1.0 / intervals
    for index in range(intervals + 1):
        t = index * step
        if index == 0 or index == intervals:
            simpson = step / 3.0
        elif index % 2 == 0:
            simpson = 2.0 * step / 3.0
        else:
            simpson = 4.0 * step / 3.0
        if t <= 0.0:
            # Integrand is 0 at t=0 for df>0 (exponent*df-1 > 0 after transform);
            # include the endpoint with weight 0 to keep Simpson's rule correct.
            continue
        log_w = exponent * math.log(max(t, 1e-10))
        log_u = log_w - log_scale
        w = math.exp(log_w) if log_w >= -745.0 else 0.0
        factor = _power_factor(w)
        if factor <= 0.0:
            continue
        log_weight = (
            math.log(max(simpson, 1e-10))
            + log_const
            + (df_value - 1.0) * log_u
            - math.exp(2.0 * log_u) / 2.0
            - log_scale
            + math.log(max(exponent, 1e-10))
            + (exponent - 1.0) * math.log(max(t, 1e-10))
            + math.log(max(factor, 1e-10))
        )
        if log_weight > -745.0:
            terms.append(math.exp(log_weight))

    u_max = math.sqrt(df_value - 1.0) + _T_POWER_TAIL if df_value > 1.0 else _T_POWER_TAIL
    w_max = min(
        scale * u_max,
        noncentrality + _T_POWER_TAIL,
    )
    if not math.isfinite(w_max):
        return 1.0
    if w_max > 1.0:
        intervals = max(
            200,
            int(math.ceil((w_max - 1.0) / 0.02)),
        )
        intervals = min(intervals, 20000)
        if intervals % 2:
            intervals += 1
        step = (w_max - 1.0) / max(intervals, 1)  # guard against zero intervals
        for index in range(intervals + 1):
            w = 1.0 + index * step
            if index == 0 or index == intervals:
                simpson = step / 3.0
            elif index % 2 == 0:
                simpson = 2.0 * step / 3.0
            else:
                simpson = 4.0 * step / 3.0
            factor = _power_factor(w)
            if factor <= 0.0:
                continue
            # Compute log_u in log space to avoid underflow when scale is huge
            log_u = math.log(max(w, 1e-12)) - log_scale
            log_weight = (
                math.log(max(simpson, 1e-10))
                + log_const
                + (df_value - 1.0) * log_u
                - math.exp(2.0 * log_u) / 2.0
                - log_scale
                + math.log(max(factor, 1e-10))
            )
            if log_weight > -745.0:
                terms.append(math.exp(log_weight))
    total = math.fsum(terms)
    return min(1.0, max(0.0, total))


def _t_power(
    effect: float,
    se: float,
    df: float,
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> Optional[float]:
    """
    双侧 t 检验在给定效应量下的统计功效（非中心 t 分布）。

    非中心参数 δ = |effect|/se；功效 = P(|T| > t 临界值)。
    效应量与 df 不可用时返回 None。数值积分与 SciPy 的
    ``nct`` 口径一致：δ=0 时功效恰为 alpha；δ 增大时单调
    趋近 1。
    """
    try:
        effect_value = abs(float(effect))
        se_value = float(se)
        df_value = float(df)
        alpha_value = float(alpha)
    except (TypeError, ValueError, OverflowError):
        return None

    if (
        not math.isfinite(effect_value)
        or not math.isfinite(se_value)
        or se_value < 0.0
        or math.isnan(df_value)
        or not (0.0 < alpha_value < 0.5)
    ):
        return None
    if df_value <= 0.0:
        return None
    if se_value <= 0.0:
        # 零标准误：非零效应必然被检出；零效应必然不显著。
        return 1.0 if effect_value > 0.0 else alpha_value
    # 精确零检查：np.isclose 的默认 atol=1e-8 会把 1e-10 这类
    # 非零极小效应量误判成零，跳过非中心参数计算直接返回 alpha，
    # 实际功效可能远高于 alpha。
    if effect_value == 0.0:
        # 非中心参数恰为 0 时低功效积分在数值上仍可能因网格
        # 截断而偏离 alpha；这是可精确知道的值，直接返回。
        return alpha_value

    noncentrality = effect_value / se_value
    if math.isinf(noncentrality):
        # se 小到 δ 溢出：非中心参数趋于无穷，任何有限临界值
        # 都必然被超过。不能把 inf 带进正态混合积分（那里的
        # chi CDF 在 inf 处会返回 0，反而给出零功效）。
        return 1.0
    if not math.isfinite(df_value) or df_value >= _T_POWER_NORMAL_DF:
        # 自由度趋于无穷时非中心 t 退化为均值 δ 的正态分布；
        # 同时避开大 df 下固定 u 网格漏掉 chi 密度尖峰的问题。
        critical = _t_critical(float("inf"), alpha_value)
        if critical is None:
            return None
        power = _normal_cdf(-critical - noncentrality) + _normal_cdf(noncentrality - critical)
        return min(1.0, max(0.0, power))

    critical = _t_critical(df_value, alpha_value)
    if critical is None:
        return None

    scale = critical / math.sqrt(max(0.0, df_value))

    if scale > 10.0 and noncentrality > 16.0:
        return _t_power_large_shift_normal_mix(df_value, scale, noncentrality)

    if 3.0 <= df_value < 10.0 and 2.0 < scale <= 10.0:
        # df 在 3–10、临界值较大时，u 网格上的正态转折宽度
        # 约为 1/scale，800–4000 个 Simpson 节点只能把功效
        # 算到约 1e-5 相对误差。改对正态位移积分 chi CDF，
        # 1200 个区间即可稳定到约 1e-9。
        return _t_power_large_shift_normal_mix(
            df_value,
            scale,
            noncentrality,
            intervals=1200,
        )

    if scale > 10.0 and df_value >= 3.0:
        # alpha 很小 / df 较小时临界值巨大，固定 u 网格在
        # u≈0 附近完全分辨不出被积函数的尖峰，会低估功效。
        # 换到 w = scale·u 后按 w 做 Simpson：被积函数在
        # w≈0 附近变成多项式尺度，且 w > δ+12 后正态尾概率
        # 已可忽略，可安全截断。
        #
        # df<3 时改走 ``_t_power_nodes`` 的 t=u^(1/p) 变换：
        # chi 密度在 0 附近的弱奇异项已被变换吸收，既不依赖
        # 固定 u 网格，也不需要尖峰尺度重参数化。
        u_max = math.sqrt(df_value - 1.0) + _T_POWER_TAIL if df_value > 1.0 else _T_POWER_TAIL
        w_max = min(
            scale * u_max,
            noncentrality + _T_POWER_TAIL,
        )
        target_step = 0.02 * min(1.0, scale)
        intervals = max(
            200,
            int(math.ceil(w_max / target_step)),
        )
        if intervals % 2:
            intervals += 1
        intervals = min(intervals, 20000)
        step = w_max / intervals
        log_scale = math.log(max(scale, 1e-10))
        log_const = (1.0 - df_value / 2.0) * math.log(max(2.0, 1e-10)) - math.lgamma(df_value / 2.0)
        total = 0.0
        for index in range(intervals + 1):
            w = index * step
            if index == 0 or index == intervals:
                simpson = step / 3.0
            elif index % 2 == 0:
                simpson = 2.0 * step / 3.0
            else:
                simpson = 4.0 * step / 3.0
            if w <= 0.0:
                # w=0 corresponds to u=0; density is 0 for df>=3
                density = 0.0
            else:
                # Compute log_u in log space to avoid underflow when scale is huge
                log_u = math.log(max(w, 1e-12)) - log_scale
                density = math.exp(
                    log_const + (df_value - 1.0) * log_u - math.exp(2.0 * log_u) / 2.0
                )
            total += (
                simpson
                * density
                * (_normal_cdf(-w - noncentrality) + _normal_cdf(noncentrality - w))
                / scale
            )
        return min(1.0, max(0.0, total))

    if scale > 10.0:
        return _t_power_small_df_large_scale(
            df_value,
            scale,
            noncentrality,
        )

    u_values, weighted = _t_power_nodes(df_value)
    total = 0.0
    for u, weight in zip(u_values, weighted):
        # 精确零检查：Simpson 尾权重可以是 1e-30 量级的真实非零值，
        # np.isclose 的默认 atol 会把它们整体过滤掉，功效被低估。
        if weight == 0.0:
            continue
        shift = scale * u
        total += weight * (_normal_cdf(-shift - noncentrality) + _normal_cdf(noncentrality - shift))
    return min(1.0, max(0.0, total))


# 求解最小可检出效应时的初始非中心参数上界。alpha 经家族
# 校正后可能很小，δ=100 未必足够（如 df=1、alpha=1e-6 时
# 临界值本身约 6.4e5），因此还会按临界值扩大并继续倍增。
_MDE_MAX_NONCENTRALITY = 100.0


def _minimum_detectable_effect(
    se: float,
    df: float,
    target_power: float = _TARGET_POWER,
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> Optional[float]:
    """
    当前设计（se、df 给定）在目标功效下能检出的最小真实
    效应量（绝对口径，与指标同单位）。

    对非中心参数 δ 二分：δ 越大功效越高。观测到的 |Δ| 小于
    MDE 时，「不显著」是功效不足的预期结果，不能解读为
    「无差异」；要在当前种子数下缩小 MDE，需要增加随机种子
    或降低种子间方差。
    """
    try:
        se_value = float(se)
        df_value = float(df)
        target = float(target_power)
    except (TypeError, ValueError, OverflowError):
        return None

    if (
        not math.isfinite(se_value)
        or se_value < 0.0
        or math.isnan(df_value)
        or not math.isfinite(target)
        or df_value <= 0.0
        or not (0.0 < target < 1.0)
    ):
        return None
    if se_value <= 0.0:
        # 零标准误：任意非零效应都以功效 1 被检出。
        return 0.0

    critical = _t_critical(df_value, alpha)
    if critical is None:
        return None

    # 功效只取决于 δ=effect/se，统一在 se=1 的尺度上计算，
    # 避免 effect=mid·se 在大 se 下先溢出成 inf。初始上界取
    # 临界值的两倍；目标功效更高时再倍增到足够大。
    low = 0.0
    high = max(_MDE_MAX_NONCENTRALITY, 2.0 * critical)
    if not math.isfinite(high):
        return None
    while True:
        power_high = _t_power(high, 1.0, df_value, alpha)
        if power_high is None:
            return None
        if power_high >= target:
            break
        low = high
        high *= 2.0
        if not math.isfinite(high) or high > 1.0e300:
            return None

    for _ in range(80):
        mid = (low + high) / 2.0
        power_mid = _t_power(mid, 1.0, df_value, alpha)
        if power_mid is None:
            return None
        if power_mid < target:
            low = mid
        else:
            high = mid
        # 二分到 δ 的浮点分辨率即可提前退出；此后的迭代不会再
        # 改变括号，只重复昂贵的功效积分。
        if high - low <= math.ulp(mid) * 4.0:
            break
    mde = ((low + high) / 2.0) * se_value
    return mde if math.isfinite(mde) else None


def _seeds_to_detect(
    effect: float,
    sd: float,
    target_power: float = _TARGET_POWER,
    alpha: float = _SIGNIFICANCE_LEVEL,
    max_seeds: int = 128,
    design: str = "paired",
) -> Optional[int]:
    """
    要在目标功效下检出给定效应量所需的种子数（近似：把观测
    到的种子间标准差当作真值）。

    ``design="paired"``：同一种子上的配对比较，n 为配对数，
    se = sd/√n、df = n-1。

    ``design="welch"``：两臂独立种子、每臂 n 个（等分配），
    se = sd·√(2/ max(n, 1))、df ≈ 2(n-1)。配对公式会低估所需种子数，
    不能把配对口径直接套到 Welch 对比上。

    用于回答「不显著到底是没效应还是种子太少」：若当前种子
    数远小于所需种子数，结论只能是「该规模下无法判定」。
    sd=0（无种子间方差）返回 1；效应为 0 时返回 None。
    """
    try:
        effect_value = abs(float(effect))
        sd_value = float(sd)
        target = float(target_power)
    except (TypeError, ValueError, OverflowError):
        return None

    if (
        not math.isfinite(effect_value)
        or not math.isfinite(sd_value)
        or sd_value < 0.0
        or not math.isfinite(target)
        or not (0.0 < target < 1.0)
    ):
        return None
    if effect_value <= 0.0:
        return None
    if sd_value <= 0.0:
        return 1
    if design not in ("paired", "welch"):
        raise ValueError("所需种子数的设计口径必须是 paired 或 welch")

    for n in range(_MIN_SEEDS_FOR_STATS, max_seeds + 1):
        if design == "welch":
            se = sd_value * math.sqrt(2.0 / float(n))
            df = float(2 * (n - 1))
        else:
            se = sd_value / math.sqrt(float(n))
            df = float(n - 1)
        power = _t_power(
            effect_value,
            se,
            df,
            alpha,
        )
        if power is not None and power >= target:
            return n
    return None


def _t_cdf(t: float, df: float) -> Optional[float]:
    """
    Student t 分布 CDF F(t)：由双侧尾概率换算（无 SciPy 依赖）。

    P(|T| >= |t|) = 2·(1 - F(|t|))，因此 t>0 时
    F(t) = 1 - p(|t|)/2，t<0 时 F(t) = p(|t|)/2。
    """
    two_sided = _two_sided_t_p_value(t, df)
    if two_sided is None:
        return None
    if t >= 0.0:
        return 1.0 - two_sided / 2.0
    return two_sided / 2.0


def _noncentral_t_cdf_large_shift(
    value: float,
    df: float,
    noncentrality: float,
) -> float:
    """大 ``|value|/sqrt(df)`` 下按正态参数积分非中心 t CDF。"""
    a = value / math.sqrt(max(0.0, df))
    # 积分变量换成 x=a*u-δ 后，正态 CDF 只在 x∈[-40,40] 内
    # 有可表示的质量；对应 u 的上界是 (40+δ)/a（a>0）或
    # (40-δ)/(-a)（a<0）。默认 u_max=众数+12 只覆盖 chi 密度
    # 本身，非中心参数很大时转折点会落在更远的 chi 尾部：
    # 例如 df=766、δ≈97、t≈52.6 时主导区间在 u≈44，而默认
    # 上界仅 39.7，会把 CDF 低估十几个数量级。按转折点上界
    # 扩界后再做 x 积分，剩余尾部仍由下面的 chi CDF/生存函数
    # 精确补上。
    u_max = math.sqrt(max(df - 1.0, 0.0)) + _T_POWER_TAIL
    if a > 0.0:
        tail_cutoff = (40.0 + noncentrality) / a
    elif a < 0.0:
        tail_cutoff = (40.0 - noncentrality) / (-a)
    else:
        # a == 0: value == 0, noncentral_t CDF equals normal CDF
        return _normal_cdf(-noncentrality)
    if tail_cutoff is not None and math.isfinite(tail_cutoff) and tail_cutoff > u_max:
        u_max = tail_cutoff
    log_const = (1.0 - df / 2.0) * math.log(max(2.0, 1e-10)) - math.lgamma(df / 2.0)

    def density(u: float) -> float:
        if u <= 0.0:
            return 0.0
        log_density = log_const + (df - 1.0) * math.log(max(u, 1e-10)) - u * u / 2.0
        return math.exp(log_density) if log_density > -745.0 else 0.0

    def normal_cdf(argument: float) -> float:
        return 0.5 * math.erfc(-argument / math.sqrt(2.0))

    total = 0.0
    if a > 0.0:
        low = max(-noncentrality, -40.0)
        high = min(a * u_max - noncentrality, 40.0)
        if high > low:
            width = high - low
            step = min(0.02, a / 50.0)
            intervals = max(2, math.ceil(width / step))
            if intervals % 2:
                intervals += 1
            step = width / intervals
            for index in range(intervals + 1):
                argument = low + index * step
                u = (argument + noncentrality) / a
                integrand = density(u) / a * normal_cdf(argument)
                if index == 0 or index == intervals:
                    total += step / 3.0 * integrand
                elif index % 2 == 0:
                    total += 2.0 * step / 3.0 * integrand
                else:
                    total += 4.0 * step / 3.0 * integrand

        cutoff = (40.0 + noncentrality) / a
        if cutoff < u_max:
            if cutoff <= 0.0:
                total += 1.0
            elif cutoff >= math.sqrt(sys.float_info.max):
                # cutoff² 超出 float 范围；df < _T_POWER_NORMAL_DF
                # 时 chi-square 在该点的上尾已远低于可表示范围。
                total += 0.0
            else:
                survival = _chi_square_survival(
                    cutoff * cutoff,
                    df,
                )
                if survival is not None:
                    total += survival
    else:
        scale = -a
        low = max(
            -scale * u_max - noncentrality,
            -40.0,
        )
        high = min(-noncentrality, 40.0)
        if high > low:
            width = high - low
            step = min(0.02, scale / 50.0)
            intervals = max(2, math.ceil(width / step))
            if intervals % 2:
                intervals += 1
            step = width / intervals
            for index in range(intervals + 1):
                argument = low + index * step
                u = (argument + noncentrality) / a
                integrand = density(u) / scale * normal_cdf(argument)
                if index == 0 or index == intervals:
                    total += step / 3.0 * integrand
                elif index % 2 == 0:
                    total += 2.0 * step / 3.0 * integrand
                else:
                    total += 4.0 * step / 3.0 * integrand

        cutoff = (-40.0 - noncentrality) / scale
        if cutoff > 0.0:
            if cutoff >= math.sqrt(sys.float_info.max):
                # cutoff² 超出 float 范围；df < _T_POWER_NORMAL_DF
                # 时该点以下的 chi-square 概率在双精度下为 1。
                total += 1.0
            else:
                lower = _chi_square_cdf(
                    min(cutoff, u_max) ** 2,
                    df,
                )
                if lower is not None:
                    total += lower
    return min(1.0, max(0.0, total))


# ---------------------------------------------------------------------------
# 贝叶斯补充分析（P0，--bayesian）
#
# 目标：在频率派判定（Holm 校正 + TOST）之外，并行提供证据强度
# 度量。默认关闭、不改变任何现有判定，只在显式开启时计算。
#
# 模型：JZS（Jeffreys-Zellner-Siow）默认先验，标准化效应
# δ ~ Cauchy(0, r)（等价地 g ~ InvGamma(1/2, r²/2)）。单侧/配对
# 设计下 Bayes 因子有 Rouder et al. (2009) 的一维积分形式：
#
#   BF10 = ∫₀^∞ (1+Ng)^(-1/2)·(1+t²/((1+Ng)ν))^(-N/2)·π(g) dg
#          / (1+t²/ν)^(-N/2)
#
# 其中 N 为有效样本量（配对：种子对数；Welch：n₁n₂/(n₁+n₂)），
# ν 为 t 检验自由度，π(g) = r/√(2π)·g^(-3/2)·exp(-r²/(2g))。
# 作代换 g = 1/u² 后积分化为 [0,∞) 上光滑函数
#
#   (2r/√(2π))·∫₀^∞ exp(-r²u²/2)·L(1/u²) du
#
# （u→0 时 L ∝ u/√N → 0，u→∞ 时高斯项迅速衰减），用复合
# Simpson 求积即可精确到机器精度量级，无 SciPy 依赖。
#
# 后验量（P(δ>0|D)、分位数、HDI）直接在 δ 网格上对
#
#   p(δ | t) ∝ f_nct(t; ν, δ·√N) · Cauchy(δ; r)
#
# 做确定性求积（f_nct 用 (z, V) 混合表示计算，只需正态密度与
# χ² 密度）。注意不能按 (ȳ, SS) 的共轭 NIG 更新来构造后验：
# t 不是 (ȳ, SS) 的充分统计量替身，给定 (ȳ, SS) 的后验比给定
# t 的后验系统性更窄，会高估后验精度并夸大 P(δ>0)。
# P(δ>0) 由网格 CDF 插值，HDI 用 δ 网格上的最短覆盖区间计算
# （后验一般不对称，等尾区间不等于 HDI）。
# ---------------------------------------------------------------------------

_JZS_DEFAULT_PRIOR_SCALE = 0.7071067811865476  # Cauchy(0, 1/√2)「中等」先验
_BAYES_QUAD_NODES = 513  # u 空间 Simpson 节点数（奇数）
_BAYES_TAIL_LOG_CUT = 41.45  # exp(-r²u²/2) < e^-41.45 ≈ 1e-18 处截断
_BAYES_Y_SIGMA_CUT = 12.0  # χ²_N 网格覆盖到均值 + 12 个标准差
_BAYES_DELTA_SPAN_SD = 10.0  # δ 网格覆盖后验均值 ± 10 个后验标准差
_BAYES_DELTA_GRID = 401  # δ 网格点数（CDF/HDI/密度）
_BAYES_EVIDENCE_THRESHOLDS = (
    (4.6, "decisive"),
    (2.3, "strong"),
    (1.1, "substantial"),
    (0.69, "weak"),
)
_BAYES_MAX_T = 1.0e6
# math.exp 的安全上界（与 exp/analysis/bayesian.py 的 _MAX_SAFE_EXP
# 一致）：log BF10 超过该界时线性尺度 BF10 不可表示，必须饱和处理，
# 不能直接 math.exp 抛 OverflowError，也不能写出非标准 JSON 的 inf。
_BAYES_MAX_SAFE_EXP = 709.0


def _bayes_evidence_category(
    log_bf10: float,
) -> str:
    """按 |ln BF10| 给出 Jeffreys 风格的证据分级。"""
    magnitude = abs(float(log_bf10))
    target = "alternative" if log_bf10 > 0.0 else "null"
    for threshold, label in _BAYES_EVIDENCE_THRESHOLDS:
        if magnitude >= threshold:
            return f"{label}_evidence_for_{target}"
    return f"anecdotal_evidence_for_{target}"


def _jzs_u_nodes_kernel(
    t_value: float,
    n_value: float,
    df_value: float,
    scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    返回 u 空间求积节点、被积函数值与 Simpson 权重。

    被积函数 = exp(-r²u²/2)·(1+N/u²)^(-1/2)·(1+t²/((1+N/u²)ν))^(-N/2)，
    它同时是 BF10 分子积分的被积函数与 g 后验权重的（未归一化）
    核：π(g)L(g) 在 g=1/u² 代换下就是这个函数乘以常数 2r/√(2π)。

    积分区间分两段复合：[0, u_transition] 用细网格解析
    L(1/u²) 从 0 过渡到渐近值的区域（过渡尺度 ~√N），其余到
    u_max（高斯截断）用粗网格。先验尺度 r 很小时 u_max 远大于
    √N，单段网格会完全跳过过渡区，使 BF 产生百分之几的误差；
    两段复合后该误差消失。u_max ≤ 过渡点时退化为单段。
    """
    r = float(scale)
    u_max = math.sqrt(2.0 * _BAYES_TAIL_LOG_CUT) / r
    u_transition = 12.0 * math.sqrt(float(n_value))
    nodes = int(_BAYES_QUAD_NODES)
    if nodes % 2 == 0:
        nodes += 1

    def _integrand(u: "np.ndarray") -> "np.ndarray":
        values = np.zeros_like(u, dtype=np.float64)
        positive = u > 0.0
        inner = u[positive]
        one_plus_ng = 1.0 + n_value / np.square(inner)
        lam2 = 1.0 + t_value * t_value / (one_plus_ng * df_value)
        # Rouder et al. (2009) JZS：t 的条件边缘密度指数是
        # -(ν+1)/2（ν = df），不是 -N/2。配对/单样本设计里
        # ν+1 == N，两者一致；Welch 设计里 N = n₁n₂/(n₁+n₂)，
        # 与 ν+1 无关，用 N/2 会系统性算错 BF（分子分母同时
        # 错，且错误不抵消）。
        values[positive] = (
            np.exp(-0.5 * (r * r) * np.square(inner))
            * (one_plus_ng**-0.5)
            * np.power(lam2, -0.5 * (float(df_value) + 1.0))
        )
        return values

    def _simpson_weights(span: float, count: int) -> "np.ndarray":
        weights = np.ones(count, dtype=np.float64)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        return weights * (span / max(count - 1, 1e-12) / 3.0)

    if u_max <= u_transition:
        u = np.linspace(0.0, u_max, nodes)
        kernel = _integrand(u)
        return u, kernel, _simpson_weights(u_max, nodes)
    first = np.linspace(0.0, u_transition, nodes)
    second = np.linspace(u_transition, u_max, nodes)
    u = np.concatenate((first, second[1:]))
    kernel = np.concatenate((_integrand(first), _integrand(second[1:])))
    weights_first = _simpson_weights(u_transition, nodes)
    weights_second = _simpson_weights(u_max - u_transition, nodes)
    # 两个 panel 共享过渡节点 u_transition：复合 Simpson 在该
    # 节点上的权重必须是两侧端点权重之和（h1/3 + h2/3）。只保留
    # 一侧（丢掉 second[0]）会把积分系统性低估 (h2/3)·f(u_t)；
    # 先验尺度较小时 f(u_t) 并不小，误差不可忽略。
    weights_first[-1] += weights_second[0]
    weights = np.concatenate((weights_first, weights_second[1:]))
    return u, kernel, weights


def _jzs_log_bayes_factor_10(
    t_value: float,
    n_value: float,
    df_value: float,
    scale: float = _JZS_DEFAULT_PRIOR_SCALE,
) -> Optional[float]:
    """
    计算 JZS Bayes 因子 BF10 的自然对数（配对/单样本 t 口径）。

    返回 None 表示数值上不可计算（t 非有限、自由度/样本量非法
    或积分下溢），调用方应把该对比标记为不可用而不是写入
    非有限数值。
    """
    t_value = _finite_float(t_value)
    n_value = _finite_float(n_value)
    df_value = _finite_float(df_value)
    scale = _finite_float(scale)
    if t_value is None or n_value is None or df_value is None:
        return None
    if scale is None or scale <= 0.0:
        return None
    if n_value <= 0.0 or df_value <= 0.0:
        return None
    if abs(t_value) > _BAYES_MAX_T:
        return None
    _u, kernel, weights = _jzs_u_nodes_kernel(t_value, n_value, df_value, scale)
    integral = float(np.dot(kernel, weights)) * (2.0 * scale / math.sqrt(2.0 * math.pi))
    if not math.isfinite(integral) or integral <= 0.0:
        return None
    # 分母 (1+t²/ν)^(-(ν+1)/2) 在 log 域计算，避免大 t 下溢。
    # 指数是 (ν+1)/2（Rouder et al. 2009 的 JZS 口径）：配对/
    # 单样本设计里 ν+1 == N，与旧实现数值一致；Welch 设计里
    # ν+1 ≠ N，必须用自由度而不是有效样本量。
    log_denominator = -0.5 * (float(df_value) + 1.0) * math.log1p(t_value * t_value / df_value)
    log_numerator = math.log(max(integral, 1e-10))
    log_bf = log_numerator - log_denominator
    if not math.isfinite(log_bf):
        return None
    return log_bf


def _jzs_posterior_mixture(
    t_value: float,
    n_value: float,
    df_value: float,
    scale: float = _JZS_DEFAULT_PRIOR_SCALE,
) -> Optional[Dict[str, object]]:
    """
    构造标准化效应 δ = μ/σ 的后验网格表示（精确口径）。

    分析期只有 (t, N, ν) 三个量，因此后验必须以「给定 t 统计量」
    为条件：

        p(δ | t) ∝ f_nct(t; ν, δ·√N) · Cauchy(δ; r)

    注意不能按 (ȳ, SS) 的共轭 NIG 更新来构造：t 不是 (ȳ, SS)
    的充分统计量替身，p(δ | g, ȳ, SS) 比 p(δ | g, t) 系统性地
    更窄（SS 携带了 σ² 的额外信息），会高估后验精度并夸大
    P(δ>0)。这里直接在 δ 网格上对被积函数做确定性求积：

    - 非中心 t 密度用 (z, V) 混合表示计算：
      t = z/√(V/ν)，z ~ N(δ√N, 1)，V ~ χ²_ν，即
      f_nct(t; ν, λ) = ∫ φ(t·s − λ)·s·χ²pdf(v; ν) dv，
      s = √(v/ν)；只需正态密度与 χ² 密度，无 SciPy 依赖；
    - δ 网格两段自适应：先在宽网格上取粗糙矩，再在
      「粗糙均值 ± 覆盖半径」的细网格上归一化。

    返回 dict：``delta_grid`` / ``density`` / ``cdf``（网格上的
    归一化密度与累积分布）、``mean`` / ``sd``（网格矩）、以及
    ``n_effective`` / ``df`` / ``prior_scale``。不满足前置条件
    或数值不可用时返回 None。
    """
    t_value = _finite_float(t_value)
    n_value = _finite_float(n_value)
    df_value = _finite_float(df_value)
    scale = _finite_float(scale)
    if t_value is None or n_value is None or df_value is None or scale is None or scale <= 0.0:
        return None
    if n_value < 2.0 or df_value <= 0.0:
        return None
    if abs(t_value) > _BAYES_MAX_T:
        return None
    if df_value < 2.0:
        # χ² 密度在 v→0 发散（ν<2）：v 网格无法精确积分；
        # 上游网格调优要求的种子数远高于此，返回不可用而不是
        # 给出带系统误差的后验。
        return None

    def _unnorm_density(grid: "np.ndarray") -> "np.ndarray":
        """p(δ|t) 的未归一化密度（δ 网格 × v 积分）。"""
        # v 网格覆盖到 ν + 12√(2ν)（χ² 密度均值 + 12 个标准差）。
        v_max = df_value + _BAYES_Y_SIGMA_CUT * math.sqrt(2.0 * df_value)
        v_nodes_count = 257
        v = np.linspace(0.0, v_max, v_nodes_count)
        v_weights = np.ones(v_nodes_count, dtype=np.float64)
        v_weights[1:-1:2] = 4.0
        v_weights[2:-1:2] = 2.0
        v_weights[0] = 1.0
        v_weights[-1] = 1.0
        v_weights = v_weights * (v_max / max(v_nodes_count - 1, 1e-12) / 3.0)
        # χ²_ν 密度（ν ≥ 2 保证 v→0 处有限）。
        if df_value == 2.0:
            log_chi = -0.5 * v - math.log(2.0)
        else:
            log_chi = (
                (0.5 * df_value - 1.0) * np.log(np.clip(v, 1e-300, None))
                - 0.5 * v
                - 0.5 * df_value * math.log(2.0)
                - math.lgamma(0.5 * df_value)
            )
        chi_density = np.exp(log_chi)
        s = np.sqrt(v / df_value)
        # φ(t·s − δ·√N)：|argument| > ~38 时下溢为 0（该 v 节点
        # 对该 δ 无贡献，属正常截断）。
        argument = t_value * s[None, :] - np.asarray(grid)[:, None] * math.sqrt(n_value)
        normal = np.exp(-0.5 * np.square(argument)) / math.sqrt(2.0 * math.pi)
        integrand = normal * (s * chi_density * v_weights)[None, :]
        return integrand.sum(axis=1)

    def _cauchy_log(grid: "np.ndarray") -> "np.ndarray":
        standard = np.asarray(grid) / scale
        return -math.log(math.pi * scale) - np.log1p(np.square(standard))

    # 第一遍：宽网格上的粗糙矩（后验尾部是高斯衰减——似然在
    # |δ|→∞ 时以 exp(-Nδ²/2) 级别压过 Cauchy 先验的多项式尾，
    # 因此 ±(粗糙 sd × 25) 之外的质量可忽略）。
    center0 = t_value / math.sqrt(n_value)
    sd_scale = max(
        1.0 / math.sqrt(n_value),
        0.7 * scale,
    )
    width0 = 25.0 * sd_scale + 6.0 * scale
    grid0 = np.linspace(center0 - width0, center0 + width0, 801)
    density0 = _unnorm_density(grid0) * np.exp(_cauchy_log(grid0))
    total0 = _trapz_integral(density0, grid0)
    if not math.isfinite(total0) or total0 <= 0.0:
        return None
    density0 = density0 / total0
    mean0 = _trapz_integral(density0 * grid0, grid0)
    variance0 = _trapz_integral(density0 * np.square(grid0 - mean0), grid0)
    if not math.isfinite(mean0) or not math.isfinite(variance0):
        return None
    sd0 = math.sqrt(max(variance0, 0.0))

    # 第二遍：以粗糙均值为中心、按粗糙 sd 定覆盖半径的细网格。
    width1 = 12.0 * max(sd0, 1e-12) + 3.0 * scale
    grid1 = np.linspace(mean0 - width1, mean0 + width1, 2001)
    density = _unnorm_density(grid1) * np.exp(_cauchy_log(grid1))
    total = _trapz_integral(density, grid1)
    if not math.isfinite(total) or total <= 0.0:
        return None
    density = density / total
    mean = _trapz_integral(density * grid1, grid1)
    variance = _trapz_integral(density * np.square(grid1 - mean), grid1)
    if not math.isfinite(mean) or not math.isfinite(variance):
        return None
    sd = math.sqrt(max(variance, 0.0))
    increments = 0.5 * (density[1:] + density[:-1]) * np.diff(grid1)
    cdf = np.concatenate(([0.0], np.cumsum(increments)))
    cdf = np.clip(cdf, 0.0, 1.0)
    return {
        "delta_grid": grid1,
        "density": density,
        "cdf": cdf,
        "mean": mean,
        "sd": sd,
        "n_effective": n_value,
        "df": df_value,
        "prior_scale": scale,
    }


def _jzs_posterior_summaries(
    t_value: float,
    n_value: float,
    df_value: float,
    scale: float = _JZS_DEFAULT_PRIOR_SCALE,
) -> Optional[Dict[str, object]]:
    """
    从 δ 网格后验中计算 P(δ>0|D)、后验均值/标准差与 95% HDI。

    HDI 在 δ 网格上用滑动窗口求最短 95% 覆盖区间；后验在
    t≠0 时不对称，等尾区间一般不是 HDI，这里直接算最短区间。
    分位数同时给出（等尾 95% 区间），供与 HDI 对照。
    """
    mixture = _jzs_posterior_mixture(t_value, n_value, df_value, scale)
    if mixture is None:
        return None
    delta_grid = mixture["delta_grid"]
    density = mixture["density"]
    cdf = mixture["cdf"]
    mean = float(mixture["mean"])
    sd = float(mixture["sd"])
    if sd <= 0.0:
        return None
    # P(δ>0|D)：由网格 CDF 在 0 处插值（网格端点覆盖 ±12 sd
    # 以上，插值误差可忽略）。
    prob_superior = float(1.0 - np.interp(0.0, delta_grid, cdf))
    prob_superior = min(1.0, max(0.0, prob_superior))
    # 等尾 95% 分位区间（线性插值反演 CDF）。
    quantile_low = float(np.interp(0.025, cdf, delta_grid))
    quantile_high = float(np.interp(0.975, cdf, delta_grid))
    # HDI：均匀 δ 网格上的滑动窗口求最短 95% 质量区间。窗口
    # [start, stop) 的质量对应网格点 start 到 stop 之间的梯形
    # 质量与宽度，端点口径一致。
    window_mass = 0.95 * _trapz_integral(density, delta_grid)
    cumulative = np.concatenate(
        (
            [0.0],
            np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(delta_grid)),
        )
    )
    best_low = quantile_low
    best_high = quantile_high
    best_width = None
    start = 0
    for stop in range(1, len(delta_grid)):
        while start < stop and cumulative[stop] - cumulative[start] >= window_mass:
            width = delta_grid[stop] - delta_grid[start]
            if best_width is None or width < best_width:
                best_width = width
                best_low = float(delta_grid[start])
                best_high = float(delta_grid[stop])
            start += 1
    if best_width is None:
        # 网格总质量不足 95%（极端平坦）：退回等尾区间。
        best_low = quantile_low
        best_high = quantile_high
    elif abs(mean) <= 1e-12:
        # t=0 时后验关于 0 对称，最短窗口在网格对齐下可能取到
        # 两个等宽的非对称镜像；对称化以匹配解析事实。
        half_width = 0.5 * (best_high - best_low)
        best_low = mean - half_width
        best_high = mean + half_width
    return {
        "posterior_prob_superior": prob_superior,
        "posterior_mean": mean,
        "posterior_sd": sd,
        "posterior_hdi95_low": best_low,
        "posterior_hdi95_high": best_high,
        "posterior_eti95_low": quantile_low,
        "posterior_eti95_high": quantile_high,
        "posterior_method": "exact_jzs_delta_grid_quadrature",
    }


def _trapz_integral(
    values: "np.ndarray",
    grid: "np.ndarray",
) -> float:
    """均匀/非均匀网格上的梯形积分（不依赖 np.trapz 版本差异）。"""
    values = np.asarray(values, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    if values.size < 2:
        return 0.0
    return float(np.dot(0.5 * (values[1:] + values[:-1]), np.diff(grid)))


def _bayesian_contrast(
    contrast: Dict[str, object],
    prior_scale: float = _JZS_DEFAULT_PRIOR_SCALE,
) -> Optional[Dict[str, object]]:
    """
    为单个对比记录构造 JZS 贝叶斯补充分析。

    只读：不改写对比记录本身。配对设计（paired_t）用种子对数
    作为有效样本量；Welch 设计用 n₁n₂/(n₁+n₂)。任一必要字段
    缺失或非有限时返回带 ``available=False`` 与原因的记录，
    不抛异常，保证报告其余部分不受影响。
    """
    if not isinstance(contrast, dict):
        return None
    if contrast.get("confounded"):
        return {
            "available": False,
            "reason": "confounded_contrast",
        }
    test_name = str(contrast.get("test") or "")
    t_value = _finite_float(contrast.get("t"))
    df_value = _finite_float(contrast.get("df"))
    if t_value is None or df_value is None or df_value <= 0.0:
        return {
            "available": False,
            "reason": "missing_or_invalid_t_statistic",
        }
    if test_name == "paired_t":
        n_pairs = _finite_float(contrast.get("n_pairs"))
        if n_pairs is None or n_pairs < 2.0:
            return {
                "available": False,
                "reason": "insufficient_paired_seeds",
            }
        n_effective = n_pairs
        design = "paired"
    elif test_name == "welch_t":
        n_baseline = _finite_float(contrast.get("n_baseline"))
        n_variant = _finite_float(contrast.get("n_variant"))
        if n_baseline is None or n_variant is None or n_baseline < 1.0 or n_variant < 1.0:
            return {
                "available": False,
                "reason": "missing_group_sizes",
            }
        n_effective = (n_baseline * n_variant) / (n_baseline + n_variant)
        design = "welch"
        if n_effective < 1.0:
            return {
                "available": False,
                "reason": "insufficient_effective_sample_size",
            }
    else:
        return {
            "available": False,
            "reason": f"unsupported_test:{test_name or 'unknown'}",
        }
    log_bf10 = _jzs_log_bayes_factor_10(t_value, n_effective, df_value, prior_scale)
    if log_bf10 is None:
        return {
            "available": False,
            "reason": "bayes_factor_not_finite",
        }
    # BF10 在线性尺度可能越过 float 上限（例如大样本下 log BF10 远大于
    # 709，直接 math.exp 抛 OverflowError；写成 inf 又会破坏严格 JSON）。
    # 与 exp/analysis/bayesian.py 的 _MAX_SAFE_EXP 同口径饱和到有限值，
    # 并把 P(H1|D)=BF10/(1+BF10) 直接饱和到 1.0。
    if log_bf10 >= _BAYES_MAX_SAFE_EXP:
        bf10 = math.exp(_BAYES_MAX_SAFE_EXP)
        posterior_prob_alternative = 1.0
    else:
        bf10 = math.exp(log_bf10)
        if math.isfinite(bf10):
            posterior_prob_alternative = bf10 / (1.0 + bf10)
        else:
            # 兜底：数学上 log_bf10 < 上界时不应发生，但保持报告可
            # JSON 序列化且后验概率落在 [0, 1]。
            bf10 = math.exp(_BAYES_MAX_SAFE_EXP)
            posterior_prob_alternative = 1.0
    entry: Dict[str, object] = {
        "available": True,
        "baseline": contrast.get("baseline"),
        "variant": contrast.get("variant"),
        "factor": contrast.get("factor"),
        "design": design,
        "test": test_name,
        "t": t_value,
        "df": df_value,
        "n_effective": n_effective,
        "delta": _finite_float(contrast.get("delta")),
        "prior": {
            "family": "cauchy",
            "scale": float(prior_scale),
            "standardized_effect": "delta = variant - baseline",
        },
        "log_bayes_factor_10": log_bf10,
        "bayes_factor_10": bf10,
        "evidence_category": _bayes_evidence_category(log_bf10),
        # 等先验几率（P(H1)=P(H0)=0.5）下的后验模型概率：
        # P(H1|D) = BF10/(1+BF10)。这是模型层面的概率，不是
        # 「效应为正」的概率，后者见 posterior_prob_superior。
        "posterior_prob_alternative": posterior_prob_alternative,
    }
    summaries = _jzs_posterior_summaries(t_value, n_effective, df_value, prior_scale)
    if summaries is None:
        entry["posterior_summaries_available"] = False
        entry["posterior_summaries_reason"] = "posterior_quadrature_failed"
    else:
        entry["posterior_summaries_available"] = True
        entry.update(summaries)
    return entry


def _result_fingerprints(
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """收集本轮结果的追溯指纹（数据/切分/代码/环境）。

    人类可读的结果摘要必须能回答「这份结论对应哪份数据、哪份
    代码、哪个环境」；指纹不一致时不能只报一个值——那会把
    不可归因的对比伪装成同一份实验。
    """
    keys = (
        "data_sha256",
        "split_sha256",
        "effective_train_sha256",
        "seq_len",
        "source_tree_sha256",
        "script_sha256",
        "environment_id",
        "git_commit",
    )
    fingerprints: Dict[str, object] = {}
    for key in keys:
        values: List[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            protocol = row.get("protocol")
            value = None
            if isinstance(protocol, dict):
                value = protocol.get(key)
            if value is None:
                value = row.get(key)
            if value is None:
                continue
            text = str(value)
            if text not in values:
                values.append(text)
        if not values:
            continue
        fingerprints[key] = values[0] if len(values) == 1 else values
    fingerprints["consistent"] = all(
        not isinstance(value, list) for key, value in fingerprints.items() if key != "consistent"
    )
    fingerprints["note"] = (
        "同一键出现多个取值时列出全部：该轮对比涉及多份数据/代码/环境，结论不能整体归因"
    )
    return fingerprints


def _extrapolation_risk_report(
    rows: List[Dict[str, object]],
    threshold: float = 1e-4,
) -> Dict[str, object]:
    """评估集「未见标签」占比与外推风险标记。

    字节级 LM 只能通过上下文降低**已见**标签的 NLL；训练集从未
    出现的字节类在评估 token 上的 NLL 存在不可约的下界（只能
    退到平滑/先验）。这部分误差与方法优劣无关，却会直接进入
    指标均值：覆盖率不同的两臂，指标差里混着「谁的评估集更
    可预测」，不能直接当成方法收益。

    判定：任一运行/任一 split 的 ``unseen_label_token_share``
    超过阈值即标记 ``[extrapolation-risk]``，并给出受影响运行
    与占比。没有标签覆盖记录（旧运行）时只报告「不可核对」，
    不假装没有风险。
    """
    affected: List[Dict[str, object]] = []
    unknown_runs: List[str] = []
    max_share: Optional[float] = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        coverage = row.get("label_coverage")
        if not isinstance(coverage, dict) or not coverage:
            unknown_runs.append(str(row.get("run")))
            continue
        for split, info in coverage.items():
            if not isinstance(info, dict):
                continue
            share = _finite_float(info.get("unseen_label_token_share"))
            if share is None:
                continue
            if max_share is None or share > max_share:
                max_share = share
            if share > threshold:
                affected.append(
                    {
                        "run": str(row.get("run")),
                        "split": str(split),
                        "unseen_label_token_share": share,
                        "unseen_label_classes": info.get("unseen_label_classes"),
                    }
                )
    return {
        "available": bool(affected) or bool(unknown_runs),
        "threshold": float(threshold),
        "max_unseen_label_token_share": max_share,
        "affected_runs": affected,
        "n_affected": len(affected),
        "runs_without_coverage_record": unknown_runs,
        "extrapolation_risk": bool(affected),
        "marker": "[extrapolation-risk]" if affected else None,
        "note": (
            "未见标签的 NLL 含不可约的外推误差：覆盖率不同的两臂"
            "不能直接比较指标。阈值以上的占比会被标出；没有标签"
            "覆盖记录（旧运行）时只能报告「不可核对」"
        ),
    }


# 帕累托前沿分析的成本基准优先级：FLOPs 是结构确定量、跨环境
# 可比，参数量次之；计时字段受硬件/负载影响，只作最后回退并在
# 报告里注明「仅同一环境内可比」。
_PARETO_COST_BASIS: Tuple[str, ...] = (
    "flops_per_forward",
    "n_params",
    "latency_ms_per_forward",
)


def _pareto_frontier_report(
    aggregates: Sequence[Dict[str, object]],
    metric: str,
    higher_is_better: bool,
) -> Dict[str, object]:
    """各实验单元在「判定指标 × 成本」平面上的帕累托前沿分析。

    结果分析阶段只看「涨了多少」不足以支撑选型：一个方案即便
    显著更优，若成本倍数更大，也可能在精度/效率平面上被支配。
    这里以聚合后的判定指标均值为一维、效率测量均值为另一维，
    计算帕累托最优集与超体积（HV），并把每个被支配单元的
    支配者显式列出（``[pareto-dominated]``）。

    方向处理：性能统一折算为「越小越好」后参与支配判定
    （higher_is_better 指标取相反数）；报告保留原始方向字段，
    下游绘图可直接使用原值。

    成本基准按 ``_PARETO_COST_BASIS`` 优先级选取：全部单元都有
    FLOPs 测量时用 FLOPs，否则回退参数量/计时；任一单元缺所选
    成本测量即判 ``available=False``，不能拿不完整的成本集冒充
    完整前沿。
    """
    report: Dict[str, object] = {
        "schema": "smelt-isr/pareto-frontier/v1",
        "available": False,
        "metric": metric,
        "higher_is_better": bool(higher_is_better),
        "cost_basis": None,
        "n_cells": 0,
        "points": [],
        "frontier_cells": [],
        "dominated_cells": [],
        "hypervolume": None,
        "reference_point": None,
        "note": None,
    }
    if metric not in COMPARISON_METRIC_KEYS:
        report["note"] = f"未知判定指标: {metric}"
        return report

    performance_values: List[float] = []
    cost_values: List[float] = []
    cell_labels: List[str] = []
    performance_cis: List[Optional[Dict[str, object]]] = []
    for aggregate in aggregates:
        if not isinstance(aggregate, dict):
            continue
        performance = _finite_float(aggregate.get(f"{metric}_mean"))
        if performance is None:
            continue
        costs = _as_dict(aggregate.get("costs"))
        cost_entry = _as_dict(costs.get("flops_per_forward"))
        cost = _finite_float(cost_entry.get("mean"))
        performance_values.append(performance)
        cost_values.append(cost if cost is not None else float("nan"))
        cell_labels.append(str(aggregate.get("label")))
        ci = _as_dict(aggregate.get("ci95")).get(metric)
        performance_cis.append(
            {
                "low": _finite_float(ci.get("low")),
                "high": _finite_float(ci.get("high")),
            }
            if isinstance(ci, dict)
            else None
        )

    if not performance_values:
        report["note"] = "没有可用的判定指标均值，无法做帕累托分析"
        return report

    cost_basis = "flops_per_forward"
    if any(math.isnan(value) for value in cost_values):
        for candidate in _PARETO_COST_BASIS[1:]:
            fallback: List[float] = []
            for aggregate in aggregates:
                if not isinstance(aggregate, dict):
                    continue
                performance = _finite_float(aggregate.get(f"{metric}_mean"))
                if performance is None:
                    continue
                entry = _as_dict(_as_dict(aggregate.get("costs")).get(candidate))
                value = _finite_float(entry.get("mean"))
                fallback.append(value if value is not None else float("nan"))
            if fallback and not any(math.isnan(value) for value in fallback):
                cost_basis = candidate
                cost_values = fallback
                break
        else:
            report["note"] = (
                "没有一种成本字段在全部实验单元上都有测量，不完整的成本集无法构成帕累托前沿"
            )
            return report

    if len(performance_values) < 2:
        report["available"] = True
        report["cost_basis"] = cost_basis
        report["n_cells"] = 1
        report["points"] = [
            {
                "cell": cell_labels[0],
                "performance": performance_values[0],
                "cost": cost_values[0],
                "on_frontier": True,
                "dominated_by": None,
                "performance_ci95": performance_cis[0],
            }
        ]
        report["frontier_cells"] = list(cell_labels)
        report["note"] = "只有一个实验单元有完整测量：它平凡地位于前沿上，没有可比较的权衡"
        return report

    # 方向统一为「越小越好」后再做支配判定；higher_is_better
    # 指标取相反数，报告字段保留原值。
    oriented_performance = [-value if higher_is_better else value for value in performance_values]
    frontier_indices = _pareto_frontier(
        oriented_performance,
        cost_values,
        minimize_performance=True,
        minimize_cost=True,
    )
    frontier_set = set(frontier_indices)

    # 超体积参考点取观测到的最差性能与最大成本：HV 度量的是
    # 前沿相对「最差点」覆盖的权衡面积，只用于同指标同成本口径
    # 内的横向比较，不跨实验比较。
    reference_performance = max(oriented_performance)
    reference_cost = max(cost_values)
    hypervolume = _hypervolume(
        [oriented_performance[index] for index in frontier_indices],
        [cost_values[index] for index in frontier_indices],
        ref_performance=reference_performance,
        ref_cost=reference_cost,
    )

    points: List[Dict[str, object]] = []
    for index, label in enumerate(cell_labels):
        dominated_by = None
        if index not in frontier_set:
            for front_index in frontier_indices:
                if (
                    oriented_performance[front_index] <= oriented_performance[index]
                    and cost_values[front_index] <= cost_values[index]
                ):
                    dominated_by = cell_labels[front_index]
                    break
        points.append(
            {
                "cell": label,
                "performance": performance_values[index],
                "cost": cost_values[index],
                "on_frontier": index in frontier_set,
                "dominated_by": dominated_by,
                "performance_ci95": performance_cis[index],
            }
        )

    note = (
        "帕累托前沿只描述「判定指标 × 成本」的权衡，不构成统计"
        "显著性证据；被支配方案（[pareto-dominated]）要么给出明确"
        "权衡理由，要么不应作为推荐方案"
    )
    if cost_basis == "latency_ms_per_forward":
        note += "；成本基准是推理计时，受硬件影响，仅在同一环境内可比"
    report.update(
        {
            "available": True,
            "cost_basis": cost_basis,
            "n_cells": len(points),
            "points": points,
            "frontier_cells": [cell_labels[index] for index in frontier_indices],
            "dominated_cells": [point["cell"] for point in points if not point["on_frontier"]],
            "hypervolume": hypervolume,
            "reference_point": {
                "performance_worst": performance_values[
                    oriented_performance.index(reference_performance)
                ],
                "cost_max": reference_cost,
                "note": "HV 参考点=最差观测性能×最大观测成本（原指标方向）",
            },
            "note": note,
        }
    )
    return report


# 层级化多重比较的层级定义：主假设层（预注册主指标上的对比，
# Holm，α=0.05）、次要假设层（登记了假设但未预注册方向的对比
# 与全因子消融效应，Holm，α=0.025）、探索层（其余对比，BH-FDR，
# q=0.10）。层级在分析前由「预注册/假设登记」决定，不由 p 值
# 大小决定，避免把不利的对比降级到宽松层。
_HIERARCHICAL_LAYER_ALPHAS: Dict[str, float] = {
    "primary": 0.05,
    "secondary": 0.025,
    "exploratory": 0.10,
}


def _effect_confounded(effect: Dict[str, object]) -> bool:
    """全因子效应是否已被标记为不可归因（混杂）。

    ``annotate_factorial_confounds``（part_036）不写 ``confounded``：
    受控变量违规时只把 ``claim`` 降级为 ``"confounded"``，消融
    单元结构混杂时置 ``structural_confounded``。只看 ``confounded``
    会把这些效应原样送进多重校正层级。

    判定口径与组件裁决的 ``_COMPONENT_BLOCKING_CLAIMS``（part_029）
    同一：claim 落在该集合里（confounded、balance/compute/capacity/
    attrition/randomness 混杂、unverified_controls）的效应同样
    不能归因到声明因子，不作为确证性假设进入任何校正层级。
    """
    claim = effect.get("claim")
    return bool(
        effect.get("confounded")
        or effect.get("structural_confounded")
        or (isinstance(claim, str) and claim in _COMPONENT_BLOCKING_CLAIMS)
    )


def _hierarchical_contrast_identity(
    contrast: Dict[str, object],
    metric: str,
) -> Optional[Tuple[object, ...]]:
    """层级多重比较的去重身份：cells/无序臂对 + 因子/design/effect_name。

    ``factor_contrasts`` 对同时改变多个因子的混杂条目只写 ``cells`` 与
    ``differing_factors``（没有 ``baseline`` / ``variant`` / ``factor``）；
    若只按 ``(str(baseline), str(variant), str(factor))`` 去重，所有混杂
    条目都会落到 ``(("None", "None"), "None")`` 而被合并成一条，且标签
    显示为 ``None→None``。这里优先用 cells 作为身份（并保持无序臂对
    用于跨家族去重），混杂条目用 ``differing_factors`` 归一因子，同时
    包含 design/effect_name 与指标，避免不同对比互相吞并。
    """
    cells = contrast.get("cells")
    pair: Optional[Tuple[str, str]] = None
    if isinstance(cells, (list, tuple)) and len(cells) == 2:
        pair = tuple(sorted((str(cells[0]), str(cells[1]))))
    else:
        arm_labels = [
            str(value)
            for value in (contrast.get("baseline"), contrast.get("variant"))
            if value is not None
        ]
        if len(arm_labels) == 2:
            pair = tuple(sorted(arm_labels))
    factor = contrast.get("factor")
    if contrast.get("confounded"):
        differing = contrast.get("differing_factors")
        if isinstance(differing, (list, tuple)) and differing:
            factor = "+".join(sorted(str(item) for item in differing))
    design = contrast.get("design")
    effect_name = contrast.get("effect_name")
    if pair is None and factor is None and design is None and effect_name is None:
        return None
    return (
        pair,
        str(factor) if factor is not None else None,
        str(design) if design is not None else None,
        str(effect_name) if effect_name is not None else None,
        str(metric),
    )


def _hierarchical_contrast_label(contrast: Dict[str, object]) -> str:
    """对比展示标签；混杂条目缺少 baseline/variant 时回退到 cells。"""
    baseline = contrast.get("baseline")
    variant = contrast.get("variant")
    cells = contrast.get("cells")
    if isinstance(cells, (list, tuple)):
        if baseline is None and len(cells) >= 1:
            baseline = cells[0]
        if variant is None and len(cells) >= 2:
            variant = cells[-1]
    return f"{baseline}→{variant}"


def _hierarchical_multiplicity_report(
    contrasts: Sequence[Dict[str, object]],
    reference: Sequence[Dict[str, object]],
    *,
    alignment: Optional[Dict[str, object]] = None,
    registry: Optional[Dict[str, object]] = None,
    factorial: Optional[Dict[str, object]] = None,
    aggregates: Sequence[Dict[str, object]] = (),
    metric: str,
) -> Dict[str, object]:
    """主/次/探索三层级的多重比较控制（层级化 FWER/FDR）。

    现有 Holm/BH 校正在单一指标家族内进行；当分析同时覆盖
    预注册主假设、次要假设与探索性对比时，把它们放进同一个
    家族会惩罚主假设（过保守），不加区分又会鼓励 p-hacking。
    这里按**分析前可知**的信息把对比分层：

    - ``primary``：出现在预注册对齐核对（--primary-metric /
      --hypothesis-direction / --hypothesis-min-effect）中的
      对比；Holm，α=0.05；
    - ``secondary``：未预注册方向、但变体实验单元在训练前登记
      了科学假设（--hypothesis）的对比，以及全因子消融的
      主效应/交互；Holm，α=0.025；
    - ``exploratory``：其余对比（无假设登记的排列组合、事后
      追加的对比）；BH-FDR，q=0.10，只作假设生成，不得作为
      确证性结论。

    混杂（confounded）对比的 p 值不检验任何东西，不进入任何
    层级，单独列出。同一对比可能同时出现在单因子与基线直接
    对比里（方向相反）；按无序对比双方去重，保留先出现的身份。

    ``alignment`` / ``registry`` / ``factorial`` 缺省为 None 时
    退化为「全部进探索层」，并显式提示缺少预注册信息，不虚报
    层级判定。
    """
    report: Dict[str, object] = {
        "schema": "smelt-isr/hierarchical-multiplicity/v1",
        "available": True,
        "metric": metric,
        "layers": {
            name: {
                "alpha": alpha,
                "method": ("holm" if name in ("primary", "secondary") else "bh_fdr"),
                "family_size": 0,
                "entries": [],
                "n_significant": 0,
            }
            for name, alpha in _HIERARCHICAL_LAYER_ALPHAS.items()
        },
        "excluded": [],
        "assignments": [],
        "advisories": [],
    }
    advisory_list = report["advisories"]  # type: ignore[union-attr]
    layers: Dict[str, Dict[str, object]] = report["layers"]  # type: ignore[assignment]

    # 预注册对比身份（对齐核对里出现过的 baseline/variant 对）。
    preregistered: set = set()
    if isinstance(alignment, dict):
        for check in alignment.get("checks") or []:
            if not isinstance(check, dict):
                continue
            preregistered.add(
                (
                    str(check.get("baseline")),
                    str(check.get("variant")),
                )
            )

    # 登记了假设的实验单元模式：contrast 的 variant 是单元标签
    # （如 "mode=A, k1=2"），通过聚合单元的 keys['mode'] 映射回
    # 模式名，再核对假设登记。缺聚合信息时跳过（不误判）。
    label_modes: Dict[str, object] = {}
    for aggregate in aggregates:
        if not isinstance(aggregate, dict):
            continue
        keys = _as_dict(aggregate.get("keys"))
        if "mode" in keys:
            label_modes[str(aggregate.get("label"))] = keys.get("mode")
    hypothesized_modes: set = set()
    if isinstance(registry, dict):
        for cell in registry.get("cells") or []:
            if not isinstance(cell, dict):
                continue
            if cell.get("hypotheses"):
                hypothesized_modes.add(str(cell.get("mode")))

    def _contrast_layer(contrast: Dict[str, object]) -> Optional[str]:
        if contrast.get("confounded"):
            return None
        identity = (
            str(contrast.get("baseline")),
            str(contrast.get("variant")),
        )
        if identity in preregistered:
            return "primary"
        variant_label = str(contrast.get("variant"))
        variant_mode = label_modes.get(variant_label)
        if variant_mode is not None and str(variant_mode) in hypothesized_modes:
            return "secondary"
        if contrast.get("factor") is not None and contrast.get("design") is not None:
            # 全因子消融的主效应/交互由套件设计预注册。
            return "secondary"
        return "exploratory"

    seen: set = set()
    for family_name, family_contrasts in (
        ("single_factor", contrasts),
        ("baseline", reference),
    ):
        for contrast in family_contrasts:
            if not isinstance(contrast, dict):
                continue
            key = _hierarchical_contrast_identity(contrast, metric)
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            label = _hierarchical_contrast_label(contrast)
            layer = _contrast_layer(contrast)
            if layer is None:
                report["excluded"].append(  # type: ignore[union-attr]
                    {
                        "label": label,
                        "family": family_name,
                        "reason": "confounded_unattributable",
                        "note": "混杂对比的 p 值不可归因，不参与任何层级的多重校正",
                    }
                )
                continue
            # 显著性基准与 part_028 主校正同口径（inference_p_value）：
            # 零方差等退化样本下参数 p 为空、判定退回符号翻转 p；
            # 这里若只读参数 p_value，会把这个对比悄悄移出家族。
            p_value = _finite_probability(inference_p_value(contrast)[0])
            entry: Dict[str, object] = {
                "label": label,
                "family": family_name,
                "layer": layer,
                "p_value": p_value,
                "adjusted_p": None,
                "significant": False,
            }
            layers[layer]["entries"].append(entry)  # type: ignore[union-attr]
            report["assignments"].append(  # type: ignore[union-attr]
                {"label": label, "family": family_name, "layer": layer}
            )

    # 全因子消融效应单独入次要假设层（它们没有 baseline/variant
    # 身份，用 design + effect_name）。
    if isinstance(factorial, dict):
        for effect in factorial.get("effects") or []:
            if not isinstance(effect, dict):
                continue
            if _effect_confounded(effect):
                report["excluded"].append(  # type: ignore[union-attr]
                    {
                        "label": (f"{effect.get('design')}/{effect.get('effect_name')}"),
                        "family": "factorial",
                        "reason": "confounded_unattributable",
                        # 落盘降级后的 claim，读报告的人能看到
                        # 是哪一类不可归因（结构/平衡/计算量/…）。
                        "claim": effect.get("claim"),
                        "note": "混杂或受控变量未验证的全因子效应不参与多重校正",
                    }
                )
                continue
            # 与 part_028 主校正同口径：退化样本下参数检验没有定义时
            # 退回配对符号翻转 p，不能让这里读到一个空的 p_value 而
            # 静默把效应从层级里丢掉。
            p_value = _finite_probability(inference_p_value(effect)[0])
            layers["secondary"]["entries"].append(  # type: ignore[union-attr]
                {
                    "label": (f"{effect.get('design')}/{effect.get('effect_name')}"),
                    "family": "factorial",
                    "layer": "secondary",
                    "p_value": p_value,
                    "adjusted_p": None,
                    "significant": False,
                }
            )
            report["assignments"].append(  # type: ignore[union-attr]
                {
                    "label": (f"{effect.get('design')}/{effect.get('effect_name')}"),
                    "family": "factorial",
                    "layer": "secondary",
                }
            )

    # 逐层做校正并回填 adjusted_p / significant。每层用自己的
    # alpha 与方法；层内家族规模只计入本层成员。
    for name, layer_report in layers.items():
        entries = layer_report["entries"]  # type: ignore[union-attr]
        alpha = float(layer_report["alpha"])  # type: ignore[arg-type]
        p_values: List[Optional[float]] = [entry.get("p_value") for entry in entries]
        if name == "exploratory":
            adjusted = _benjamini_hochberg(p_values)
        else:
            adjusted = _holm_bonferroni(p_values)
        layer_report["family_size"] = sum(  # type: ignore[union-attr]
            1 for value in p_values if value is not None
        )
        significant_count = 0
        for entry, adjusted_p in zip(entries, adjusted):
            entry["adjusted_p"] = adjusted_p
            entry["significant"] = bool(adjusted_p is not None and adjusted_p <= alpha)
            if entry["significant"]:
                significant_count += 1
        layer_report["n_significant"] = significant_count  # type: ignore[union-attr]

    if not preregistered:
        advisory_list.append(
            "没有运行预注册主指标/方向（--primary-metric / "
            "--hypothesis-direction）：主假设层为空，全部对比都"
            "降级到次级/探索层；确证性结论只能来自训练前预注册"
        )
    n_exploratory = int(layers["exploratory"]["family_size"])  # type: ignore[arg-type]
    if n_exploratory:
        advisory_list.append(
            f"探索层有 {n_exploratory} 个对比按 BH-FDR q=0.10 校正："
            "该层结论只作假设生成，不能写入确证性结论"
        )
    return report


def build_result_analysis_extensions(
    rows: List[Dict[str, object]],
    aggregates: List[Dict[str, object]],
    contrasts: List[Dict[str, object]],
    reference: List[Dict[str, object]],
    metric: str,
    group_keys: List[str],
    hypothesis_alignment: Optional[Dict[str, object]] = None,
    hypothesis_registry: Optional[Dict[str, object]] = None,
    factorial_effects: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """把结果分析层面的稳健性诊断合成为一个可落盘的扩展块。

    扩展块内容：

    - ``cross_metric``：单因子对比与直接基线对比的跨指标一致性
      与族级综合秩效应量（见 ``_cross_metric_effect_profile``）；
    - ``result_verdicts``：每个对比的机器可读裁决与下一步建议
      （见 ``_result_verdict``）；
    - ``cost_efficiency``：精度增益与效率代价的联合判定
      （见 ``_cost_efficiency_assessment``）；
    - ``routing_specialization_fdr``：路由专家分离的 BH-FDR 与
      跨种子一致性（见 ``_routing_specialization_fdr``）；
    - ``extrapolation_risk``：评估集未见标签占比带来的外推风险
      （见 ``_extrapolation_risk_report``）；
    - ``pareto_frontier``：判定指标 × 成本平面上的帕累托前沿与
      超体积（见 ``_pareto_frontier_report``）；
    - ``hierarchical_multiplicity``：主/次/探索三层级的多重比较
      控制（见 ``_hierarchical_multiplicity_report``）。

    这些字段全部是**追加**的：既有键名与含义不变，老的下游脚本
    仍然可用。
    """
    higher_is_better = metric_higher_is_better(metric)
    reference = _cross_metric_consistency_analysis(reference, metric, aggregates)

    verdict_entries: List[Dict[str, object]] = []
    cost_entries: List[Dict[str, object]] = []
    verdict_counts: Dict[str, int] = {}
    action_counts: Dict[str, int] = {}
    for family, family_contrasts in (
        ("single_factor", contrasts),
        ("baseline", reference),
    ):
        for contrast in family_contrasts:
            if not isinstance(contrast, dict):
                continue
            verdict = _result_verdict(contrast)
            contrast["result_verdict"] = verdict
            cost = _cost_efficiency_assessment(contrast, higher_is_better=higher_is_better)
            contrast["cost_efficiency"] = cost
            # 混杂配对只带 cells（没有 baseline/variant）：裁决与效率
            # 条目的两臂退回实验单元标签，否则「[verdict] /
            # [cost-efficiency]」与 Markdown 的裁决标题把混杂
            # 配对印成 None→None，读报告的人不知道是哪两个单元。
            arm_baseline, arm_variant = _contrast_arm_labels(contrast)
            label = f"{arm_baseline}→{arm_variant}"
            entry = {
                "family": family,
                "baseline": arm_baseline,
                "variant": arm_variant,
                "label": label,
                "verdict": verdict.get("verdict"),
                "action": verdict.get("action"),
                "reasons": verdict.get("reasons"),
                "significant": verdict.get("significant"),
                "equivalent": verdict.get("equivalent"),
                "cross_metric_divergent": bool(contrast.get("cross_metric_divergent")),
                "cost_inefficient": bool(cost.get("cost_inefficient")),
            }
            verdict_entries.append(entry)
            key = str(verdict.get("verdict"))
            verdict_counts[key] = verdict_counts.get(key, 0) + 1
            action = str(verdict.get("action"))
            action_counts[action] = action_counts.get(action, 0) + 1
            cost_entries.append(
                {
                    "family": family,
                    "baseline": arm_baseline,
                    "variant": arm_variant,
                    "label": label,
                    "available": bool(cost.get("available")),
                    "basis": cost.get("basis"),
                    "cost_ratio": cost.get("cost_ratio"),
                    "relative_gain": cost.get("relative_gain"),
                    "gain_per_cost": cost.get("gain_per_cost"),
                    "gain_per_cost_ci95": cost.get("gain_per_cost_ci95"),
                    "cost_inefficient": bool(cost.get("cost_inefficient")),
                    "cost_unproven": bool(cost.get("cost_unproven")),
                    "marker": cost.get("marker"),
                    "reason": cost.get("reason"),
                }
            )

    routing_fdr = _routing_specialization_fdr(rows, group_keys)
    extrapolation = _extrapolation_risk_report(rows)
    pareto_report = _pareto_frontier_report(aggregates, metric, higher_is_better)
    hierarchy_report = _hierarchical_multiplicity_report(
        contrasts,
        reference,
        alignment=hypothesis_alignment,
        registry=hypothesis_registry,
        factorial=factorial_effects,
        aggregates=aggregates,
        metric=metric,
    )
    return {
        "schema": "smelt-isr/result-analysis-extensions/v1",
        "metric": metric,
        "fingerprints": _result_fingerprints(rows),
        "cross_metric": {
            "n_contrasts": len(contrasts),
            "n_divergent": sum(
                1
                for contrast in contrasts
                if isinstance(contrast, dict) and contrast.get("cross_metric_divergent")
            ),
        },
        "result_verdicts": {
            "entries": verdict_entries,
            "verdict_counts": verdict_counts,
            "action_counts": action_counts,
        },
        "cost_efficiency": cost_entries,
        "routing_specialization_fdr": routing_fdr,
        "extrapolation_risk": extrapolation,
        "pareto_frontier": pareto_report,
        "hierarchical_multiplicity": hierarchy_report,
    }


def _bayesian_analysis_summary(
    entries: List[Dict[str, object]],
    prior_scale: float,
) -> Dict[str, object]:
    """汇总贝叶斯补充分析条目，供展示与 --compare-report 落盘。"""
    available_entries = [entry for entry in entries if entry.get("available")]
    unavailable_entries = [
        {
            "baseline": entry.get("baseline"),
            "variant": entry.get("variant"),
            "reason": entry.get("reason"),
        }
        for entry in entries
        if not entry.get("available")
    ]
    advisories: List[str] = []
    for entry in unavailable_entries:
        advisories.append(
            f"{entry.get('baseline')}→{entry.get('variant')}: "
            f"贝叶斯补充分析不可用（{entry.get('reason')}）"
        )
    summary = {
        "schema": "smelt-isr/bayesian-supplement/v1",
        "enabled": True,
        "prior": {
            "family": "cauchy",
            "scale": float(prior_scale),
        },
        "n_contrasts": len(entries),
        "n_available": len(available_entries),
        "entries": entries,
        "unavailable": unavailable_entries,
        "advisories": advisories,
        "note": (
            "贝叶斯因子是证据强度的补充度量，不替代 Holm 校正后的"
            "显著性判定，也不改变 TOST 等价性结论；证据分级按 "
            "|ln BF10|（≥1.1 实质、≥2.3 强、≥4.6 决定性，负值表示"
            "支持零假设）。posterior_prob_superior 是 "
            "P(δ>0|D)，δ = 变体 − 基线；对「越低越好」的指标，"
            "δ>0 对应变体更差。先验尺度是分析者选择，换尺度会"
            "改变 BF 数值，报告必须随结果一起声明先验。"
        ),
    }
    if available_entries:
        categories: Dict[str, int] = {}
        for entry in available_entries:
            category = str(entry.get("evidence_category"))
            categories[category] = categories.get(category, 0) + 1
        summary["evidence_category_counts"] = dict(sorted(categories.items()))
    return summary


def _window_size_sensitivity_analysis(
    per_seed_differences: Dict[int, List[float]],
) -> Dict[str, object]:
    """评估集规模敏感性：固定窗口集合下换用不同规模的窗口子集。

    固定评估窗口的长度在训练期就定好了，分析期无法重算更短/
    更长的窗口；能做且有意义的是**换用不同规模的窗口子集**，
    观察配对效应估计随评估集规模变化的漂移。它回答的是
    「结论是不是靠某一批评估窗口撑起来的」以及「扩大评估集
    能把区间收窄多少」，不能回答「窗口长度本身变了会怎样」
    （后者需要按不同 seq_len 重新评估）。

    漂移与噪声比较：完整窗口集的逐种子窗口均值差给出效应
    点估计；窗口层噪声用「合并后的窗口均值标准误」衡量
    （每个种子内窗口差值的样本标准差 / √窗口数，再对种子
    取均方根）。漂移超过该噪声尺度才算「对评估集规模敏感」，
    否则只是评估集抽样噪声，不能读成结论不稳。

    方向稳定性单独判定：任一子集的均值差与完整集反号时，
    结论的方向依赖于具体用了哪批窗口，必须显式披露。
    """
    cleaned = _clean_window_differences(per_seed_differences)
    usable = {seed: values for seed, values in cleaned.items() if len(values) >= 4}
    if len(usable) < 2:
        return {
            "available": False,
            "reason": "insufficient_seeds_or_windows",
            "n_seeds": len(usable),
            "n_windows": (len(next(iter(usable.values()))) if usable else 0),
            "note": (
                "评估集规模敏感性至少需要 2 个种子且每个种子至少 "
                "4 个评估窗口；不足时不伪造敏感性结论"
            ),
        }

    seed_order = sorted(usable)
    window_counts = {len(usable[seed]) for seed in seed_order}
    if len(window_counts) != 1:
        return {
            "available": False,
            "reason": "unbalanced_window_counts",
            "n_seeds": len(seed_order),
            "window_counts": sorted(window_counts),
            "note": (
                "固定评估窗口在各运行间应逐位相同；窗口数不一致"
                "时不能用同一组窗口下标做子集敏感性分析"
            ),
        }

    window_count = window_counts.pop()
    seed_means = {seed: float(_mean(usable[seed])) for seed in seed_order}
    full_mean = float(_mean(list(seed_means.values())))
    if full_mean is None or not math.isfinite(full_mean):
        return {
            "available": False,
            "reason": "invalid_mean_difference",
            "note": "窗口差值均值不是有限数，无法做敏感性分析",
        }

    # 窗口层噪声：每个种子内窗口差值的标准误，再对种子取
    # 均方根（种子间差异由 seed_means 单独承担）。
    window_variances: List[float] = []
    for seed in seed_order:
        values = usable[seed]
        std = _sample_std(values)
        if std is None:
            continue
        variance = (std * std) / float(max(len(values), 1))
        if math.isfinite(variance):
            window_variances.append(variance)
    window_level_se = (
        math.sqrt(sum(window_variances) / len(window_variances)) if window_variances else None
    )
    window_level_variance = (
        window_level_se * window_level_se if window_level_se is not None else None
    )

    def _subset_mean(seed: int, start: int, stop: int) -> Optional[float]:
        values = usable[seed][start:stop]
        if not values:
            return None
        return _mean(values)

    subsets: List[Dict[str, object]] = []
    for fraction, anchors in (
        (0.8, ("head", "tail", "middle")),
        (0.5, ("head", "tail")),
    ):
        size = max(2, int(round(fraction * window_count)))
        if size >= window_count:
            continue
        for anchor in anchors:
            if anchor == "head":
                start, stop = 0, size
            elif anchor == "tail":
                start, stop = window_count - size, window_count
            else:
                start = (window_count - size) // 2
                stop = start + size
            subset_means = {seed: _subset_mean(seed, start, stop) for seed in seed_order}
            usable_means = [value for value in subset_means.values() if value is not None]
            if not usable_means:
                continue
            subset_mean = float(_mean(usable_means))
            drift = subset_mean - full_mean
            direction_same = bool(
                (subset_mean > 0.0 and full_mean > 0.0)
                or (subset_mean < 0.0 and full_mean < 0.0)
                or (subset_mean == 0.0 and full_mean == 0.0)
            )
            subset_se = None
            subset_significant = None
            if window_level_variance is not None:
                # window_level_variance 是「完整 n 窗口均值」的
                # 方差（σ²/n），子集(size)均值方差是 σ²/size =
                # window_level_variance·n/size；直接再除 size 会
                # 把子集标准误低估 √n 倍，伪报子集显著性翻转。
                subset_se = math.sqrt(
                    window_level_variance * float(window_count) / float(max(size, 1))
                )
                if subset_se > 0.0:
                    subset_significant = bool(abs(subset_mean) > 1.959963984540054 * subset_se)
            full_significant = None
            if window_level_se is not None and window_level_se > 0.0:
                full_significant = bool(abs(full_mean) > 1.959963984540054 * window_level_se)
            significance_same = None
            if subset_significant is not None and full_significant is not None:
                significance_same = bool(subset_significant == full_significant)
            relative_drift = None
            if abs(full_mean) > 1e-12:
                relative_drift = abs(drift) / abs(full_mean)
            subsets.append(
                {
                    "subset": f"{anchor}_{int(round(fraction * 100))}pct",
                    "fraction": float(fraction),
                    "anchor": anchor,
                    "n_windows": size,
                    "mean_diff": subset_mean,
                    "drift": drift,
                    "relative_drift": relative_drift,
                    "direction_same_as_full": direction_same,
                    "subset_se": subset_se,
                    "subset_significant": subset_significant,
                    "significance_same_as_full": significance_same,
                }
            )

    drifts = [
        abs(float(entry["drift"]))
        for entry in subsets
        if _finite_float(entry.get("drift")) is not None
    ]
    max_abs_drift = max(drifts) if drifts else None
    direction_flipped = [
        str(entry["subset"]) for entry in subsets if not entry.get("direction_same_as_full")
    ]
    significance_flipped = [
        str(entry["subset"]) for entry in subsets if entry.get("significance_same_as_full") is False
    ]
    exceeds_noise = None
    material_drift = None
    if max_abs_drift is not None and window_level_se is not None:
        # 阈值取两者的较大者：漂移要同时超过普通抽样波动的 2 倍
        # 标准误**并且**相对效应本身不可忽略，才算「结论随评估集
        # 规模改变」。只看标准误会把正常抽样波动误判成不稳定；
        # 只看相对量会把与效应无关的小噪声判成敏感。
        exceeds_noise = bool(max_abs_drift > 2.0 * window_level_se)
    if max_abs_drift is not None and abs(full_mean) > 1e-12:
        material_drift = bool(max_abs_drift > 0.2 * abs(full_mean))
    if direction_flipped or significance_flipped:
        verdict = "sensitive"
    elif exceeds_noise and material_drift:
        verdict = "sensitive"
    else:
        verdict = "stable"
    return {
        "available": True,
        "verdict": verdict,
        "method": "window_subset_resampling",
        "n_seeds": len(seed_order),
        "n_windows": window_count,
        "full_mean_diff": full_mean,
        "seed_mean_differences": {str(seed): seed_means[seed] for seed in seed_order},
        "window_level_se": window_level_se,
        "max_abs_drift": max_abs_drift,
        "drift_exceeds_window_noise": exceeds_noise,
        "drift_material_relative_to_effect": material_drift,
        "direction_flipped_subsets": direction_flipped,
        "significance_flipped_subsets": significance_flipped,
        "subsets": subsets,
        "note": (
            "评估集规模敏感性：固定窗口长度下改用不同规模的窗口"
            "子集重算配对效应。方向翻转、显著性翻转，或漂移同时"
            "超过窗口层噪声的 2 倍标准误与效应量的 20% 时，"
            "结论对评估集敏感，应扩大评估集而不是只加种子；"
            "它不等价于窗口长度敏感性（后者需要按不同 seq_len "
            "重新评估）"
        ),
    }


def _cross_metric_effect_profile(
    cell_a: Dict[str, object],
    cell_b: Dict[str, object],
    metrics: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """同一对比在多个预注册指标上的效应剖面。

    单因子对比只在**一个**判定指标上做检验，因此「换指标看
    结论是否翻转」无法从对比记录本身读出。这里对两个实验单元
    在所有可用的最终评估点指标上重算效应，方向统一折算成
    「变体相对基线是改善还是变差」，并给出：

    - 每个指标的 Δ、相对变化、秩效应量（Cliff's δ，按改善
      方向折算）、p 值与显著性；
    - 按**同源指标族**（互相高度相关、不能当作独立证据的
      指标归为一族）聚合后的族级方向与族级秩效应量中位数；
    - 跨族综合秩效应量（族级中位数的中位数与 IQR），避免
      只挑一个「最好看」的指标下结论。

    指标族划分是分析口径的一部分，必须随结果一起落盘：把
    val_loss / val_ppl / val_bits_per_byte 这类互为单调变换
    的指标当作三份独立证据，会人为放大「一致性」。
    """
    if metrics is None:
        metrics = tuple(name for _family, names in _CROSS_METRIC_FAMILIES for name in names)
    samples_a = _as_dict(cell_a.get("samples"))
    samples_b = _as_dict(cell_b.get("samples"))
    family_of = {name: family for family, names in _CROSS_METRIC_FAMILIES for name in names}

    entries: List[Dict[str, object]] = []
    for metric in metrics:
        raw_a = samples_a.get(metric)
        raw_b = samples_b.get(metric)
        if not isinstance(raw_a, list) or not isinstance(raw_b, list):
            continue
        if not raw_a or not raw_b:
            continue
        collapsed_a = _collapse_seed_samples(raw_a)
        collapsed_b = _collapse_seed_samples(raw_b)
        values_a = [float(sample["value"]) for sample in collapsed_a]
        values_b = [float(sample["value"]) for sample in collapsed_b]
        if not values_a or not values_b:
            continue
        mean_a = _mean(values_a)
        mean_b = _mean(values_b)
        if mean_a is None or mean_b is None:
            continue
        delta = mean_b - mean_a
        if not math.isfinite(delta):
            continue
        higher_is_better = metric_higher_is_better(metric)
        improvement = delta if higher_is_better else -delta
        if improvement > 0.0:
            direction = "improves"
        elif improvement < 0.0:
            direction = "degrades"
        else:
            direction = "tie"
        relative_delta = delta / abs(mean_a) if abs(mean_a) > 1e-12 else None
        cliffs = _cliffs_delta(values_a, values_b)
        # Cliff's δ 以「基线 - 变体」为符号：正值表示基线更大。
        # 折算成「变体是否更好」：越低越好的指标取原值，越高越
        # 好的指标取相反数。
        improvement_cliffs = (
            cliffs if not higher_is_better else (None if cliffs is None else -cliffs)
        )
        test = _contrast_test(list(raw_a), list(raw_b))
        p_value = _finite_float(test.get("p_value"))
        hedges = _compute_cohens_d(values_a, values_b, apply_correction=True)
        improvement_hedges = (
            hedges if not higher_is_better else (None if hedges is None else -hedges)
        )
        entries.append(
            {
                "metric": metric,
                "family": family_of.get(metric, "other"),
                "higher_is_better": bool(higher_is_better),
                "n_baseline": len(values_a),
                "n_variant": len(values_b),
                "mean_baseline": mean_a,
                "mean_variant": mean_b,
                "delta": delta,
                "relative_delta": relative_delta,
                "improvement": improvement,
                "improvement_direction": direction,
                "cliffs_delta": cliffs,
                "improvement_cliffs_delta": improvement_cliffs,
                "hedges_g": hedges,
                "improvement_hedges_g": improvement_hedges,
                "test": test.get("test"),
                "p_value": p_value,
                "significant": bool(p_value is not None and p_value <= _SIGNIFICANCE_LEVEL),
            }
        )

    families: List[Dict[str, object]] = []
    for family, names in _CROSS_METRIC_FAMILIES:
        family_entries = [entry for entry in entries if entry["family"] == family]
        if not family_entries:
            continue
        cliffs_values = [
            float(entry["improvement_cliffs_delta"])
            for entry in family_entries
            if _finite_float(entry.get("improvement_cliffs_delta")) is not None
        ]
        family_cliffs = float(_median(cliffs_values)) if cliffs_values else None
        significant_entries = [entry for entry in family_entries if entry.get("significant")]
        significant_directions = {
            str(entry["improvement_direction"]) for entry in significant_entries
        }
        if "improves" in significant_directions and ("degrades" in significant_directions):
            family_direction = "mixed"
        elif significant_directions == {"improves"}:
            family_direction = "improves"
        elif significant_directions == {"degrades"}:
            family_direction = "degrades"
        elif significant_directions == {"tie"}:
            family_direction = "tie"
        elif significant_entries:
            family_direction = "undetermined"
        elif family_cliffs is not None:
            if family_cliffs > 0.0:
                family_direction = "improves"
            elif family_cliffs < 0.0:
                family_direction = "degrades"
            else:
                family_direction = "tie"
        else:
            family_direction = "undetermined"
        families.append(
            {
                "family": family,
                "metrics": [str(entry["metric"]) for entry in family_entries],
                "n_metrics": len(family_entries),
                "median_improvement_cliffs_delta": family_cliffs,
                "improvement_direction": family_direction,
                "significant_metrics": [str(entry["metric"]) for entry in significant_entries],
                "n_significant": len(significant_entries),
            }
        )

    return {
        "schema": "smelt-isr/cross-metric-profile/v1",
        "available": bool(entries),
        "n_metrics": len(entries),
        "metrics": entries,
        "families": families,
        "metric_families": {family: list(names) for family, names in _CROSS_METRIC_FAMILIES},
        "note": (
            "所有指标都在**最终评估点**上计算（不含共同步数/等"
            "计算量等派生口径）；方向统一折算成「变体相对基线是"
            "改善还是变差」。同源指标族内的指标互相高度相关，"
            "跨族汇总才近似独立证据"
        ),
    }


def _cross_metric_consistency_report(
    profile: Dict[str, object],
) -> Dict[str, object]:
    """把跨指标效应剖面合成一致性与综合秩效应量判定。"""
    entries = profile.get("metrics")
    families = profile.get("families")
    if not isinstance(entries, list) or not isinstance(families, list):
        entries = []
        families = []

    metric_directions: Dict[str, str] = {}
    significant_metrics: List[str] = []
    improving_metrics: List[str] = []
    degrading_metrics: List[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        metric = str(entry.get("metric"))
        direction = str(entry.get("improvement_direction"))
        metric_directions[metric] = direction
        if entry.get("significant"):
            significant_metrics.append(metric)
            if direction == "improves":
                improving_metrics.append(metric)
            elif direction == "degrades":
                degrading_metrics.append(metric)

    family_directions: Dict[str, str] = {}
    for family in families:
        if not isinstance(family, dict):
            continue
        family_directions[str(family.get("family"))] = str(family.get("improvement_direction"))
    # 有显著证据的族：族内至少一个指标的检验显著。没有显著条目
    # 的族，其 improvement_direction 只是族内 Cliff's δ 中位数的符号
    # （描述性点估计），不是「证据」。
    evidenced_families = {
        str(entry.get("family"))
        for entry in entries
        if isinstance(entry, dict) and entry.get("significant")
    }

    # 分歧只看「有显著证据」的族：没有显著证据的族方向只是噪声，
    # 拿它判定分歧会把正常的无效应指标误报成结论冲突。
    informative = {
        name: direction
        for name, direction in family_directions.items()
        if name in evidenced_families and direction in ("improves", "degrades", "mixed")
    }
    divergent = bool(
        "mixed" in informative.values()
        or ("improves" in informative.values() and "degrades" in informative.values())
    )
    divergent_families = [name for name, direction in informative.items() if direction == "mixed"]
    if divergent and not divergent_families:
        divergent_families = sorted(informative)

    family_cliffs = [
        float(family["median_improvement_cliffs_delta"])
        for family in families
        if isinstance(family, dict)
        and _finite_float(family.get("median_improvement_cliffs_delta")) is not None
    ]
    composite = float(_median(family_cliffs)) if family_cliffs else None
    iqr = None
    if len(family_cliffs) >= 2:
        ordered = sorted(family_cliffs)
        # 族级 Cliff's δ 中位数的真实四分位差（Q3−Q1，线性插值，
        # numpy 默认口径，纯 Python 实现）。旧实现在奇数个族时取
        # low=high=中间序统计量，IQR 恒为 0；偶数个族时取的是中间
        # 两个的中点间隙，也不是 IQR。
        lower = _percentile(ordered, 0.25)
        upper = _percentile(ordered, 0.75)
        if lower is not None and upper is not None:
            spread = upper - lower
            iqr = spread if math.isfinite(spread) else None

    return {
        "available": bool(entries),
        "cross_metric_consistent": bool(entries) and not divergent,
        "cross_metric_divergent": divergent,
        "significant_metrics": significant_metrics,
        "improving_metrics": improving_metrics,
        "degrading_metrics": degrading_metrics,
        "metric_directions": metric_directions,
        "family_directions": family_directions,
        "divergent_families": divergent_families,
        "composite_cliffs_delta": composite,
        "composite_cliffs_delta_iqr": iqr,
        "composite_n_families": len(family_cliffs),
        "marker": "[metric-divergence]" if divergent else None,
        "note": (
            "跨指标一致性：方向统一折算为「变体相对基线是改善还是"
            "变差」，只在有显著证据的同源指标族之间判定分歧。"
            "综合秩效应量是族级 Cliff's δ 的中位数（中位数与其"
            "IQR），正号表示变体整体更优；它用于防止只挑单个指标"
            "下结论，不替代 Holm 校正后的显著性判定"
        ),
    }


def _result_verdict(
    contrast: Dict[str, object],
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> Dict[str, object]:
    """把一个对比的既有判定合成为机器可读的裁决与下一步建议。

    判定树（按优先级）：

    1. 混杂对比（同时改了多个因子）→ ``confounded``：先统一协议
       再重跑，任何统计量都不能归因；
    2. 显著但脆弱（删掉少量种子即失效；含差值方向混合但删除
       少量种子即失效的对比）→ ``inconclusive_fragile``；
    3. 显著但删除种子的脆弱性不可评估（如剩余种子不足最小观测数、
       删除子集退化为零方差）→ ``significant_fragility_not_evaluable``：
       不能把「未检出脆弱性」读成稳健显著；
    4. 显著但缺失/失败运行的极端赋值可改变方向 →
       ``inconclusive_attrition``；
    5. 显著但精确符号翻转检验未达显著（``randomization_significant``
       为 False 且设计上仍有达到显著的可能）→
       ``significant_assumption_dependent``：显著性依赖配对差值对称性
       假设，与 ``_card_verdict`` 同口径；
    6. 显著且方向与假设相反（``verdict=regression``）→
       ``significant_opposite_direction``：该对比反驳而非支持假设；
    7. 显著但 TOST 判定落在预注册等价界内 →
       ``significant_but_equivalent``：统计显著不等于有实际意义；
    8. 显著但功效低于目标 → ``significant_underpowered``；
    9. 显著且稳健 → ``significant``；
    10. TOST 通过 → ``equivalent``（支持无实质差异）；
    11. 不显著且点估计已越出等价界 → ``reject_equivalence``
       （确有差异，不能读成「无差异」）；
    12. 不显著且卡在精度 → ``inconclusive_precision``（加种子，
       不要事后放宽等价界）；
    13. 不显著且功效不足 → ``underpowered``；
    14. 其余 → ``not_significant``。

    显著分支中方向/等价性/分布假设/脆弱性可评估性与 ``_card_verdict``
    对齐：方向相反、落在等价界内、符号翻转检验不显著、或脆弱性不可
    评估的结论都不能落回笼统的 ``significant``；它们均排在
    ``significant_underpowered`` 之前，因为方向、等价性与假设依赖
    直接决定主张是否成立，不能再被「功效不足」弱化。

    ``recommended_action`` 给出可执行的下一步：``add_seeds`` /
    ``expand_eval_set`` / ``add_seeds_and_expand_eval_set`` /
    ``complete_runs`` / ``fix_protocol`` / ``none``。方差分解显示
    不确定性主要来自评估窗口时，优先建议扩大评估集而不是加种子。
    """
    reasons: List[str] = []
    action = "none"

    if contrast.get("confounded"):
        return {
            "verdict": "confounded",
            "action": "fix_protocol",
            "reasons": ["同时改变了多个因子，统计显著也不能归因到待验证模块"],
            "significant": bool(contrast.get("significant")),
            "equivalent": bool(contrast.get("equivalent")),
            "note": ("混杂对比必须先统一协议重跑；本裁决不解读统计量"),
        }

    significant = bool(contrast.get("significant"))
    equivalent = bool(contrast.get("equivalent"))
    fragility = _as_dict(contrast.get("fragility"))
    attrition = _as_dict(contrast.get("attrition_bounds"))
    power_at_effect = _finite_float(contrast.get("power_at_effect"))
    blocker = contrast.get("equivalence_blocker")

    if significant:
        verdict = "significant"
        fragility_verdict = str(fragility.get("verdict") or "")
        attrition_verdict = str(attrition.get("verdict") or "")
        # 差值方向混合（direction_mixed）的判定优先级高于 fragile：
        # 其中删除少量种子即失去显著性的对比同样脆弱，裁决必须
        # 降级，不能只因为标签是 direction_mixed 就当作稳健。
        mixed_direction = fragility_verdict == "direction_mixed"
        if fragility_verdict == "fragile" or (
            mixed_direction and fragility.get("fragile_by_deletion")
        ):
            verdict = "inconclusive_fragile"
            action = "add_seeds"
            reasons.append("删除少量随机种子后显著性即消失：结论依赖个别种子")
        elif fragility_verdict == "not_evaluable":
            # 脆弱性不可评估（剩余种子不足或删除子集零方差）时，
            # 不能把「未检出脆弱性」读成稳健显著，也不能让 result
            # 落回 significant / 让结论卡落回 supported。
            verdict = "significant_fragility_not_evaluable"
            action = "add_seeds"
            reasons.append(
                "Holm 校正后显著，但删除种子的脆弱性不可评估"
                "（剩余种子不足或删除子集退化为零方差）：不能把"
                "未检出脆弱性读成稳健显著"
            )
        elif attrition_verdict in ("crosses_zero", "unbounded") or (
            attrition.get("sign_robust") is False
        ):
            verdict = "inconclusive_attrition"
            action = "complete_runs"
            reasons.append(
                "缺失/失败运行的极端赋值可改变效应方向：显著结论可能由「哪些运行留下了」驱动"
            )
        elif (
            contrast.get("significant_robust_possible", True) is not False
            and contrast.get("randomization_significant") is False
        ):
            # 与 _card_verdict 同口径：t 检验显著但精确符号翻转
            # 检验未达显著，结论依赖配对差值分布对称性假设。
            verdict = "significant_assumption_dependent"
            reasons.append(
                "Holm 校正后显著，但精确符号翻转检验未达显著："
                "显著性依赖配对差值关于 0 对称的分布假设，"
                "不能当作稳健显著证据"
            )
        elif str(contrast.get("verdict") or "") == "regression":
            # 显著但方向与假设相反：t 检验显著不等于支持假设。
            # 与 _card_verdict 的 significant_opposite_direction 对齐；
            # 放在 underpowered 之前：方向相反的结论首先应被标成
            # 反方向证据，而不是用「功效不足」弱化其方向含义。
            verdict = "significant_opposite_direction"
            reasons.append(
                "Holm 校正后显著但效应方向与假设相反"
                "（verdict=regression，变体更差）：该对比反驳而"
                "非支持所检验的假设，不能作为方法有效的证据"
            )
        elif equivalent:
            # 显著但落在预注册等价界内：统计上非零不等于有实际
            # 意义（与 _card_verdict 的 significant_but_equivalent
            # 对齐）。同样放在 underpowered 之前：等价性判定已直接
            # 否定「有实质改善」的主张，不应再按「功效不足」解读。
            verdict = "significant_but_equivalent"
            reasons.append(
                "Holm 校正后显著，但 TOST 判定效应落在预注册等价界内："
                "统计显著不等于有实际意义，不能作为支持证据"
            )
        elif power_at_effect is not None and power_at_effect < _TARGET_POWER:
            verdict = "significant_underpowered"
            action = "add_seeds"
            reasons.append(
                f"当前功效 {power_at_effect:.0%} 低于 "
                f"{_TARGET_POWER:.0%} 目标：结论方向可用，强度不足"
            )
        else:
            reasons.append("Holm 校正后显著，且未触发脆弱性/缺失/低功效标记")
        if mixed_direction:
            reasons.append(
                f"配对差值方向不一致（{_direction_mix_text(fragility)}）："
                "均值显著可能由少数大幅差值驱动，结论不稳健"
            )
    elif equivalent:
        verdict = "equivalent"
        reasons.append("TOST 通过：支持两臂无实质差异")
    else:
        if blocker == "effect_exceeds_margin":
            verdict = "reject_equivalence"
            reasons.append(
                "点估计已超出等价界：不显著不是「无差异」，而是确有差异，增加种子只会让这一点更确定"
            )
        elif blocker == "insufficient_precision":
            verdict = "inconclusive_precision"
            action = "add_seeds"
            reasons.append(
                "点估计落在等价界内但精度不足：TOST 未通过不能读成"
                "两者不同，应增加种子而不是事后放宽等价界"
            )
        elif power_at_effect is not None and power_at_effect < 0.5:
            verdict = "underpowered"
            action = "add_seeds"
            reasons.append(
                f"观测效应的功效仅 {power_at_effect:.0%}：本轮没有能力区分「无效应」与「未检出」"
            )
        else:
            verdict = "not_significant"
            reasons.append("未检出显著差异，且等价性与功效均未给出额外判定")

    window_paired = _as_dict(contrast.get("window_paired"))
    components = _as_dict(window_paired.get("variance_components"))
    dominant = components.get("dominant_source")
    if dominant == "evaluation_windows":
        reasons.append("方差分解显示不确定性主要来自评估窗口：扩大评估集比加种子更经济")
        action = "expand_eval_set"
    elif dominant in ("seed_window_interaction", "mixed"):
        reasons.append(
            "方差分解显示种子×窗口交互或混合来源占主导：需要同时增加独立种子并扩大评估集"
        )
        action = "add_seeds_and_expand_eval_set"

    return {
        "verdict": verdict,
        "action": action,
        "reasons": reasons,
        "significant": significant,
        "equivalent": equivalent,
        "power_at_effect": power_at_effect,
        "fragility_verdict": fragility.get("verdict"),
        "attrition_verdict": attrition.get("verdict"),
        "equivalence_blocker": blocker,
        "dominant_uncertainty_source": dominant,
        "alpha": float(alpha),
        "note": (
            "裁决由既有判定字段机械合成，不替代人工审阅；"
            "recommended_action 只提示性价比最高的下一步"
        ),
    }


def _cost_efficiency_assessment(
    contrast: Dict[str, object],
    higher_is_better: bool = False,
) -> Dict[str, object]:
    """精度增益与效率代价的联合判定（gain per cost）。

    只报「涨点 + 效率倍率」不足以支持选型：涨点幅度要与**额外**
    代价成比例才划算。这里用相对增益除以额外成本倍率
    （``cost_ratio − 1``）得到 ``gain_per_cost``：>1 表示相对增益
    以 1:1 以上的比例赚回多花的那部分成本，≤1 表示代价没有赚回。
    区间用效应区间与成本倍率区间给出保守口径（增益取最不利端、
    成本取最有利端）。

    成本倍率 ≥1.5× 时：

    - 区间整体 ≤1 → ``cost_inefficient``（额外代价明确没赚回）；
    - 区间跨过 1 → ``cost_unproven``（无法证明代价被赚回）。

    变体不比基线贵时不存在取舍，判定为 ``no_extra_cost``。
    """
    cost = _as_dict(contrast.get("cost"))
    ratios = _as_dict(cost.get("ratios"))
    uncertainty = _as_dict(cost.get("uncertainty"))
    if not ratios:
        return {
            "available": False,
            "reason": "no_cost_measurement",
            "note": "缺少效率测量，无法做精度/效率联合判定",
        }

    basis = None
    for field in ("flops_per_forward", "n_params"):
        if field in ratios:
            basis = field
            break
    if basis is None:
        basis = sorted(ratios)[0] if ratios else None
    if basis is None:
        return {
            "available": False,
            "reason": "no_cost_measurement",
            "note": "缺少效率测量，无法做精度/效率联合判定",
        }
    cost_ratio = _finite_float(ratios.get(basis))
    if cost_ratio is None or cost_ratio <= 0.0:
        return {
            "available": False,
            "reason": "invalid_cost_ratio",
            "basis": basis,
            "note": "成本倍率不可用，无法做精度/效率联合判定",
        }

    mean_baseline = _finite_float(contrast.get("mean_baseline"))
    mean_variant = _finite_float(contrast.get("mean_variant"))
    delta = _finite_float(contrast.get("delta"))
    if mean_baseline is None or mean_variant is None or delta is None:
        return {
            "available": False,
            "reason": "missing_effect_estimate",
            "basis": basis,
            "note": "缺少效应估计，无法做精度/效率联合判定",
        }
    if abs(mean_baseline) <= 1e-12:
        return {
            "available": False,
            "reason": "degenerate_baseline_mean",
            "basis": basis,
            "note": "基线均值为 0，相对增益无定义",
        }

    relative_gain = (mean_variant - mean_baseline) / abs(mean_baseline)
    if not higher_is_better:
        relative_gain = -relative_gain
    extra_cost_ratio = cost_ratio - 1.0
    if extra_cost_ratio <= 0.0:
        # 变体不比基线贵：没有额外代价，也就没有效率取舍。
        return {
            "available": True,
            "basis": basis,
            "cost_ratio": cost_ratio,
            "material_cost": False,
            "extra_cost_ratio": 0.0,
            "relative_gain": relative_gain,
            "gain_per_cost": None,
            "gain_per_cost_ci95": None,
            "ci_crosses_one": False,
            "cost_inefficient": False,
            "cost_unproven": False,
            "marker": None,
            "reason": (f"成本倍率 {cost_ratio:.2f}× ≤1：变体没有额外成本，不存在效率取舍"),
            "note": (
                "gain_per_cost = 相对增益 / 额外成本倍率（cost_ratio − 1）；>1 表示额外代价被赚回"
            ),
        }
    gain_per_cost = relative_gain / extra_cost_ratio

    ci_low = _finite_float(contrast.get("ci95_low"))
    ci_high = _finite_float(contrast.get("ci95_high"))
    if ci_low is None or ci_high is None:
        delta_ci = _as_dict(contrast.get("delta_ci95"))
        ci_low = _finite_float(delta_ci.get("low"))
        ci_high = _finite_float(delta_ci.get("high"))
    if ci_low is None or ci_high is None:
        # 对比载荷里常规只有 delta/se/df：效应区间按同一个 t 分布
        # 还原（与显著性判定同一个 t 临界值），不另造口径。
        se = _finite_float(contrast.get("se"))
        df = _finite_float(contrast.get("df"))
        critical = _t_critical(df) if df is not None else None
        if se is not None and critical is not None:
            ci_low = delta - critical * se
            ci_high = delta + critical * se
    detail = _as_dict(uncertainty.get(basis))
    ratio_ci = detail.get("ratio_ci95")
    ratio_low = None
    ratio_high = None
    if isinstance(ratio_ci, (list, tuple)) and len(ratio_ci) == 2:
        ratio_low = _finite_float(ratio_ci[0])
        ratio_high = _finite_float(ratio_ci[1])
    # 区间要与点估计同一口径：分母是**额外**成本倍率，不是总倍率。
    extra_low = None
    extra_high = None
    if ratio_low is not None:
        extra_low = max(ratio_low - 1.0, 0.0)
    if ratio_high is not None:
        extra_high = max(ratio_high - 1.0, 0.0)

    gain_low = None
    gain_high = None
    if ci_low is not None and ci_high is not None:
        # 区间端点是**差值**（variant − baseline），换算成相对基线
        # 的相对增益；越低越好的指标取反后区间要重新排序。
        raw_low = ci_low / abs(mean_baseline)
        raw_high = ci_high / abs(mean_baseline)
        if not higher_is_better:
            raw_low, raw_high = -raw_low, -raw_high
        gain_low = min(raw_low, raw_high)
        gain_high = max(raw_low, raw_high)

    interval_low = None
    interval_high = None
    if gain_low is not None and extra_high is not None and extra_high > 0:
        interval_low = gain_low / extra_high
    if gain_high is not None and extra_low is not None and extra_low > 0:
        interval_high = gain_high / extra_low

    material = bool(cost_ratio >= _COST_RATIO_MATERIAL)
    crosses_one = None
    below_one = None
    if interval_low is not None and interval_high is not None:
        crosses_one = bool(interval_low < 1.0 < interval_high)
        below_one = bool(interval_high <= 1.0)
    elif interval_low is not None:
        # 成本区间下端 ≤1：变体可能根本不更贵，效率取舍无法判定
        # 为「不划算」，只能记为「没有被证明」。
        crosses_one = bool(interval_low < 1.0)
        below_one = False
    cost_inefficient = bool(material and below_one)
    cost_unproven = bool(material and crosses_one)
    if cost_inefficient:
        reason = (
            f"成本倍率 {cost_ratio:.2f}×（≥1.5×）且增益/额外成本区间"
            "整体不超过 1：额外代价没有被赚回"
        )
    elif cost_unproven:
        reason = (
            f"成本倍率 {cost_ratio:.2f}×（≥1.5×）且增益/额外成本区间"
            "跨过 1：额外代价没有被证明换来成比例的收益"
        )
    elif material:
        reason = (
            f"成本倍率 {cost_ratio:.2f}×（≥1.5×），但增益/额外成本区间仍在 1 以上：代价与收益成比例"
        )
    else:
        reason = f"成本倍率 {cost_ratio:.2f}× 未达 1.5× 门槛：效率代价相对收益不构成取舍问题"
    marker = None
    if cost_inefficient:
        marker = "[cost-inefficient]"
    elif cost_unproven:
        marker = "[cost-unproven]"
    return {
        "available": True,
        "basis": basis,
        "cost_ratio": cost_ratio,
        "material_cost": material,
        "extra_cost_ratio": extra_cost_ratio,
        "relative_gain": relative_gain,
        "gain_per_cost": gain_per_cost,
        "gain_per_cost_ci95": (
            [interval_low, interval_high]
            if interval_low is not None and interval_high is not None
            else None
        ),
        "ci_crosses_one": crosses_one,
        "ci_below_one": below_one,
        "cost_inefficient": cost_inefficient,
        "cost_unproven": cost_unproven,
        "marker": marker,
        "reason": reason,
        "note": (
            "gain_per_cost = 相对增益 / 额外成本倍率（cost_ratio − 1）；"
            ">1 表示额外代价被赚回。区间用最不利增益与最有利成本"
            "组合，属保守口径。该判定只描述精度与效率的取舍，"
            "不参与显著性判定"
        ),
    }


def _benjamini_hochberg_fdr(
    p_values: List[float], alpha: float = 0.05
) -> Tuple[List[float], List[bool]]:
    """Benjamini-Hochberg FDR correction.

    Returns (adjusted_p_values, rejected_hypotheses).
    """
    import numpy as np

    p = np.array(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return [], []
    # Sort p-values and track original indices
    sorted_indices = np.argsort(p)
    sorted_p = p[sorted_indices]
    # BH step-up procedure
    ranks = np.arange(1, n + 1, dtype=float)
    thresholds = alpha * ranks / n
    # Find largest k where p_(k) <= alpha * k / n
    rejected_sorted = sorted_p <= thresholds
    # Find the largest k that is rejected
    k_max = 0
    for i in range(n):
        if rejected_sorted[i]:
            k_max = i + 1  # 1-indexed

    # Compute adjusted p-values
    adjusted = np.empty(n)
    for i in range(n):
        # adj_p_i = min_{j >= i} (n * p_(j) / j), then cap at 1。
        # 该逐元素取 min 已含 step-up 单调化；单调性定义在排序
        # 秩上，映射回原顺序后不能再按原索引顺序做 accumulate
        # （那会把无关假设的校正 p 值错误地串改，如 p=[0.5, 0.01]
        # 会被改成 [0.02, 0.02]）。
        min_ratio = np.min(p[sorted_indices[i:]] * n / (np.arange(i, n) + 1))
        adjusted[sorted_indices[i]] = min(min_ratio, 1.0)

    adjusted = np.minimum(adjusted, 1.0)

    # Map back to original order
    rejected = np.zeros(n, dtype=bool)
    if k_max > 0:
        rejected[sorted_indices[:k_max]] = True

    # 转成原生 float/bool：numpy 标量（尤其 np.bool_）不能被标准
    # json.dumps 序列化，调用方会把它原样写进报告。
    return [float(value) for value in adjusted], [bool(value) for value in rejected]


def _compute_cohens_d(group1, group2, apply_correction=False):
    """Cohen's d 效应量，可选 Hedges' g 小样本偏倚校正。

    ``apply_correction=False`` 返回原始 Cohen's d = (M1-M2)/pooled_SD；
    ``apply_correction=True`` 在 Cohen's d 基础上乘以校正因子
    J = 1 − 3/(4·df − 1)（df = n1+n2−2），即 Hedges' g。
    共享命名空间里的唯一实现：``cohens_d`` / ``hedges_g`` 以及
    需要效应量的报告层都从这里取值，避免各 part 各写一份后
    逐渐漂移。样本量不足时返回 0.0；合并标准差退化时区分均值
    是否相同——相同返回 0.0（无效应），不同返回带方向的大有限
    值（无噪声分离，sign * 1e6），避免把确定性差异误报为零效应。
    """
    import numpy as np

    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    mean_diff = np.mean(group1) - np.mean(group2)
    if pooled_std < 1e-12:
        if abs(mean_diff) < 1e-12:
            return 0.0
        # 无噪声分离：均值确定不同但组内方差为零，
        # 返回带方向的大有限值而非 inf，避免下游代码溢出。
        return float(np.sign(mean_diff) * 1e6)
    d = mean_diff / pooled_std
    if apply_correction:
        # Hedges' g correction for small sample bias
        correction = 1 - 3 / (4 * (n1 + n2) - 9)
        return d * correction
    return d


def _t_test_summary(
    result: Dict[str, object],
    expected_test: str,
) -> Tuple[float, float]:
    """把内部 t 检验结果压成对外的 (t_stat, p_value) 二元组。

    内部实现返回带诊断字段的字典；对外接口只暴露两个数。检验不可用
    （样本量不足、数值退化等）时统一退化为 (0.0, 1.0)，即「没有证据」。
    """
    if result.get("test") != expected_test:
        return 0.0, 1.0
    t_stat = result.get("t")
    p_value = result.get("p_value")
    return (
        float(t_stat) if t_stat is not None else 0.0,
        float(p_value) if p_value is not None else 1.0,
    )


def welch_t_test(
    values_a: List[float],
    values_b: List[float],
) -> Tuple[float, float]:
    """Welch t-test returning (t_stat, p_value)."""
    return _t_test_summary(
        _welch_t_test(values_a, values_b),
        "welch_t",
    )


def cohens_d(group1: List[float], group2: List[float]) -> float:
    """Cohen's d effect size (raw standardized mean difference, no bias correction)."""
    return _compute_cohens_d(group1, group2)


def hedges_g(group1: List[float], group2: List[float]) -> float:
    """Hedges' g effect size (Cohen's d with small-sample bias correction)."""
    return _compute_cohens_d(group1, group2, apply_correction=True)


def paired_t_test(
    differences: List[float],
) -> Tuple[float, float]:
    """Paired t-test returning (t_stat, p_value)."""
    return _t_test_summary(
        _paired_t_test(differences),
        "paired_t",
    )


# ============================================================
# Hierarchical FWER control for multi-level hypothesis testing
# ============================================================

# ``_holm_bonferroni`` / ``_holm_rank_thresholds`` / ``_benjamini_hochberg``
# 的权威实现在 part_026_equivalence（None p 原样保留、阈值按原始位置
# 回填，全部调用方与 self-test 都依赖该语义）。这里不再重复定义：
# exec 组合时后定义的 part_026 版本会静默覆盖本文件的副本；旧副本
# 对无效 p 没有防护（None/NaN/越界值直接参与排序与缩放）。

_HIERARCHY_LEVELS = ("main", "secondary", "exploratory")

# hierarchy 声明里的名称可按这些 contrast 字段匹配；显式
# hierarchy_level 优先，这些字段只在未显式声明层级时用于归类。
_HIERARCHY_IDENTIFIER_KEYS = (
    "metric",
    "label",
    "name",
    "effect_name",
    "factor",
    "delayed_mode",
)


def _hierarchy_identifiers(contrast: Dict[str, object]) -> List[str]:
    """列出可用于匹配 hierarchy 声明名称的 contrast 标识。"""
    identifiers: List[str] = []
    for key in _HIERARCHY_IDENTIFIER_KEYS:
        value = contrast.get(key)
        if isinstance(value, str) and value and value not in identifiers:
            identifiers.append(value)
    baseline = contrast.get("baseline")
    variant = contrast.get("variant")
    if baseline is not None and variant is not None:
        for separator in ("→", "->"):
            label = f"{baseline}{separator}{variant}"
            if label not in identifiers:
                identifiers.append(label)
    return identifiers


def _hierarchical_fwer(
    contrasts: List[Dict[str, object]],
    hierarchy: Dict[str, List[str]],
    alpha_main: float = 0.05,
    alpha_secondary: float = 0.025,
    alpha_exploratory: float = 0.10,
) -> Dict[str, object]:
    """三层级 FWER 校正：主/次/探索假设分层校正。

    实现 ANALYSIS_IMPROVEMENTS.md §4.3 三级别 FWER 控制：

    1. **主假设层**：预注册的 RQ1 主指标，α = alpha_main（默认 0.05）
       - 仅对 RQ1 主指标的对比进行 Holm 校正
    2. **次要假设层**：RQ2-RQ4 + 消融主效应，α = alpha_secondary（默认 0.025）
       - 对次要指标与消融主效应做 Holm 校正
    3. **探索层**：所有其他指标/交互/亚组，α = alpha_exploratory（默认 0.10）
       - 对探索性指标做 BH-FDR 校正

    参数:
        contrasts: 对比记录列表，每条必须包含
            - ``metric``：指标名称
            - ``p_value``：原始 p 值
            - ``hierarchy_level``（可选）：'main'/'secondary'/'exploratory'；
              显式给出时优先使用
        hierarchy: 组织对比的层级结构，例如：
            {
                "main": ["RQ1_val_loss", "RQ1_macro_f1"],
                "secondary": ["RQ2_val_loss", "RQ3_routing", "delayed_merge_main"],
                "exploratory": ["RQ4_exploratory", "interaction_A_B"],
            }
            未显式给出 ``hierarchy_level`` 的 contrast 按
            metric/label/name/effect_name/factor/delayed_mode 或
            ``baseline→variant`` 与各层声明的名称匹配；未命中任何
            层级（或显式给了未知层级值）时归入探索层。
        alpha_main: 主假设层显著性水平
        alpha_secondary: 次要假设层显著性水平
        alpha_exploratory: 探索层显著性水平

    返回:
        - ``adjusted_p_values``: 所有对比的校正后 p 值
        - ``significant``: 每条对比的显著性判定
        - ``hierarchy_level``: 每条对比所属的层级
        - ``hierarchy_alpha``: 每条对比适用的 alpha 阈值
        - ``holm_adjusted``: Holm 校正后的 p 值（主/次层）
        - ``fdr_adjusted``: BH-FDR 校正后的 q 值（探索层）
    """
    n = len(contrasts)
    if n == 0:
        return {
            "available": False,
            "reason": "no_contrasts",
            "adjusted_p_values": [],
            "significant": [],
            "hierarchy_level": [],
            "hierarchy_alpha": [],
            "holm_adjusted": [],
            "fdr_adjusted": [],
        }

    # 分类对比到各层级
    main_contrasts = []  # (index, contrast)
    secondary_contrasts = []
    exploratory_contrasts = []
    declared_names: Dict[str, List[str]] = {level: [] for level in _HIERARCHY_LEVELS}
    if isinstance(hierarchy, dict):
        for level in _HIERARCHY_LEVELS:
            entries = hierarchy.get(level)
            if isinstance(entries, (list, tuple, set, frozenset)):
                declared_names[level] = [str(entry) for entry in entries]

    for i, c in enumerate(contrasts):
        if not isinstance(c, dict):
            exploratory_contrasts.append((i, {}))
            continue
        explicit_level = c.get("hierarchy_level")
        if explicit_level in _HIERARCHY_LEVELS:
            level = str(explicit_level)
        elif explicit_level is not None:
            # 显式给出的层级值未知：保持既有口径，归入探索层，
            # 不再用 hierarchy 声明覆盖显式声明。
            level = "exploratory"
        else:
            identifiers = set(_hierarchy_identifiers(c))
            level = "exploratory"
            for candidate in _HIERARCHY_LEVELS:
                if identifiers & set(declared_names[candidate]):
                    level = candidate
                    break
        if level == "main":
            main_contrasts.append((i, c))
        elif level == "secondary":
            secondary_contrasts.append((i, c))
        else:
            exploratory_contrasts.append((i, c))

    # 初始化输出数组
    adjusted_p_values = [None] * n
    significant = [False] * n
    hierarchy_level = [None] * n
    hierarchy_alpha = [None] * n
    holm_adjusted = [None] * n
    fdr_adjusted = [None] * n

    # 先为全部已分类对比写入层级与阈值（包括 p 值损坏/缺失的条目）：
    # 报告读到的层级身份不应取决于该条 p 是否可校正；可校正条目再
    # 覆盖 adjusted_p_values/significant。
    for level, layer_entries, layer_alpha in (
        ("main", main_contrasts, alpha_main),
        ("secondary", secondary_contrasts, alpha_secondary),
        ("exploratory", exploratory_contrasts, alpha_exploratory),
    ):
        for idx, _c in layer_entries:
            hierarchy_level[idx] = level
            hierarchy_alpha[idx] = layer_alpha

    # 1. 主假设层：Holm 校正，α = alpha_main
    # 过滤 p_value=None 的对比后必须同步按过滤后的下标回填；
    # 否则校正 p 会错位（p=None 的对比拿到别的对比的校正 p，
    # 甚至被误判显著）。
    main_valid = [
        (idx, p_value)
        for idx, c in main_contrasts
        if isinstance(c, dict)
        and (p_value := _finite_probability(c.get("p_value"))) is not None
    ]
    if main_valid:
        holm_main = _holm_bonferroni([p_value for _, p_value in main_valid])
        for k, (idx, _p_value) in enumerate(main_valid):
            holm_adjusted[idx] = holm_main[k]
            adjusted_p_values[idx] = holm_main[k]
            # part_026 的 Holm 对损坏/越界 p 原样返回 None：
            # 不能拿 None 与 alpha 比较（TypeError），按不显著处理。
            significant[idx] = bool(
                holm_main[k] is not None and holm_main[k] <= alpha_main
            )

    # 2. 次要假设层：Holm 校正，α = alpha_secondary
    secondary_valid = [
        (idx, p_value)
        for idx, c in secondary_contrasts
        if isinstance(c, dict)
        and (p_value := _finite_probability(c.get("p_value"))) is not None
    ]
    if secondary_valid:
        holm_secondary = _holm_bonferroni([p_value for _, p_value in secondary_valid])
        for k, (idx, _p_value) in enumerate(secondary_valid):
            holm_adjusted[idx] = holm_secondary[k]
            adjusted_p_values[idx] = holm_secondary[k]
            significant[idx] = bool(
                holm_secondary[k] is not None and holm_secondary[k] <= alpha_secondary
            )

    # 3. 探索层：BH-FDR 校正，α = alpha_exploratory
    # 与主/次层同口径，先经 _finite_probability 过滤 NaN/字符串/越界 p，
    # 否则 numpy BH 会把 NaN 原样写进 adjusted_p_values（严格 JSON
    # 失败），字符串还会直接抛 ValueError。
    exploratory_valid = [
        (idx, p_value)
        for idx, c in exploratory_contrasts
        if isinstance(c, dict)
        and (p_value := _finite_probability(c.get("p_value"))) is not None
    ]
    if exploratory_valid:
        fdr_qvalues, _ = _benjamini_hochberg_fdr(
            [p_value for _, p_value in exploratory_valid]
        )
        for k, (idx, _p_value) in enumerate(exploratory_valid):
            fdr_adjusted[idx] = fdr_qvalues[k]
            adjusted_p_values[idx] = fdr_qvalues[k]
            # 统一返回原生 bool，保证报告可被标准 json.dumps 序列化。
            significant[idx] = bool(fdr_qvalues[k] <= alpha_exploratory)

    return {
        "available": True,
        "n_comparisons": n,
        "adjusted_p_values": adjusted_p_values,
        "significant": significant,
        "hierarchy_level": hierarchy_level,
        "hierarchy_alpha": hierarchy_alpha,
        "holm_adjusted": holm_adjusted,
        "fdr_adjusted": fdr_adjusted,
    }


__all__ = [
    # ensure these are exported
    "meta_analyze",
    "_holm_bonferroni",
    "_benjamini_hochberg_fdr",
    "_holm_rank_thresholds",
    "_hierarchical_fwer",
]
