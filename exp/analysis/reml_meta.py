r"""REML（约束极大似然）随机效应元分析。

``exp/part_050_meta.py`` 的 DerSimonian-Laird（DL）是矩估计：一步
算出 τ²，套件数少（k<5）时不稳定。文档（``docs/design_preparation.md``
与 ``docs/cli_reference.md``）一直承诺「DL 或 REML」，但 REML 此前
没有实现——本模块兑现该承诺：

- REML 通过迭代最大化**约束**对数似然估计 τ²，对小样本更稳健，
  通常给出比 DL 更小（更保守）的 τ² 与更宽的置信区间；
- 定位是 **敏感性并列估计**：headline 的随机效应汇总仍是预注册
  声明的 DL 口径（``exp/part_050_meta``），REML 作为
  ``reml_sensitivity`` 块并列报告，不改变既有字段（只增不改）。

方法（Viechtbauer 2005）：

    ℓ_R(τ²) = −½[ Σ ln(v_i+τ²) + ln(Σ w_i) + Σ w_i (y_i−θ̂)² ]，
    w_i = 1/(v_i+τ²)，θ̂ = Σ w_i y_i / Σ w_i，

其得分函数有闭式（P = V⁻¹ − V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹，非幂等，y'P²y
的权重是 w_i²）：

    S(τ²) = ½[ y'P²y − tr(P) ] = ½[ Σ w_i² (y_i−θ̂)² − (Σ w_i − Σ w_i²/Σ w_i) ]

S 单调递减（一元方差分量的 REML 似然 practically 单峰）：S(0) ≤ 0
时 τ̂² = 0（数据同质）；否则二分求根。全程无随机数。
"""

from collections.abc import Sequence
import math
from typing import Any

from exp.analysis._coerce import as_finite_float
from exp.part_050_meta import (
    _META_Z_975,
    _meta_chi_square_sf,
    _meta_student_t_sf,
    _meta_t_critical_975,
    _meta_t_critical,
)

REML_META_SCHEMA = "smelt-isr/meta-analysis-reml/v1"

#: REML 至少需要 2 个套件：k=1 时 tr(P)=0，得分恒为 ½y'Py，无定义。
REML_MIN_STUDIES = 2

_BISECTION_ITERATIONS = 200
_TAU_EXPANSION_STEPS = 200


def _reml_score(
    effects: Sequence[float],
    variances: Sequence[float],
    tau_squared: float,
) -> float:
    """REML 对数似然在 τ² 处的得分 S(τ²)（见模块 docstring）。

    注意 (y−θ̂)² 项的权重是 w_i**2 而不是 w_i：REML 得分的矩阵形式
    是 S = ½[y'P²y − tr(P)]（P = V⁻¹ − V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹），P 不
    是幂等矩阵，y'P²y = Σ w_i² (y_i−θ̂)²。等方差设计下该得分给出的
    τ̂² 与 DL 矩估计解析相等（可用作正确性校验）。
    """
    weights = [1.0 / (v + tau_squared) for v in variances]
    total_weight = math.fsum(weights)
    if total_weight <= 0.0 or not math.isfinite(total_weight):
        raise ValueError("套件方差过大：逆方差权重之和不可用")
    theta = math.fsum(w * y for w, y in zip(weights, effects, strict=True)) / total_weight
    weighted_ss = math.fsum(w * w * (y - theta) ** 2 for w, y in zip(weights, effects, strict=True))
    squared_weight_sum = math.fsum(w * w for w in weights)
    trace_p = total_weight - squared_weight_sum / total_weight
    return 0.5 * (weighted_ss - trace_p)


def _validate_effects_variances(
    effects: Sequence[float],
    variances: Sequence[float],
) -> tuple[list[float], list[float]]:
    """校验效应/方差为有限数且方差为正（返回干净的列表）。"""
    clean_effects: list[float] = []
    clean_variances: list[float] = []
    for index, (item_y, item_v) in enumerate(zip(effects, variances, strict=True)):
        y = as_finite_float(item_y)
        v = as_finite_float(item_v)
        if y is None or v is None:
            raise ValueError(f"第 {index + 1} 个套件的效应/方差不是有限数")
        if v <= 0.0:
            raise ValueError(
                f"第 {index + 1} 个套件的方差必须为正（收到 {v}）；"
                "没有标准误的估计无法参与逆方差加权"
            )
        clean_effects.append(y)
        clean_variances.append(v)
    return clean_effects, clean_variances


def reml_tau_squared(effects: Sequence[float], variances: Sequence[float]) -> float:
    """REML 估计的 τ²（套件间真效应方差）。

    S(0) ≤ 0 → 返回 0.0（数据同质，无套件间异质性证据）；否则在
    扩展上界内二分求 S 的根。返回值非负有限。
    """
    clean_effects, clean_variances = _validate_effects_variances(effects, variances)
    k = len(clean_effects)
    if k < REML_MIN_STUDIES:
        raise ValueError(f"REML 至少需要 {REML_MIN_STUDIES} 个套件（收到 {k}）")
    if _reml_score(clean_effects, clean_variances, 0.0) <= 0.0:
        return 0.0
    spread = max(clean_effects) - min(clean_effects)
    high = max(1.0, spread * spread, *clean_variances)
    for _ in range(_TAU_EXPANSION_STEPS):
        if _reml_score(clean_effects, clean_variances, high) < 0.0:
            break
        high *= 2.0
    else:
        raise ValueError("REML 得分在上界内未变号：输入数值范围异常")
    low = 0.0
    for _ in range(_BISECTION_ITERATIONS):
        middle = 0.5 * (low + high)
        if middle <= low or middle >= high:
            break
        if _reml_score(clean_effects, clean_variances, middle) > 0.0:
            low = middle
        else:
            high = middle
    tau_squared = 0.5 * (low + high)
    return max(0.0, tau_squared)


def meta_analyze_reml(
    effects: Sequence[float],
    variances: Sequence[float],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """REML 随机效应元分析（与 ``part_050_meta.meta_analyze`` 同结构）。

    字段口径与 DL 版本一致：``fixed``（共同真效应逆方差加权）、
    ``random_reml``（REML 汇总，t 分布置信区间，df = k−1）、
    ``heterogeneity``（Q/I²/H² 与估计器无关；τ² 为 REML 估计，
    并保留 ``tau_squared_dl`` 对照）、``prediction_interval``
    （Higgins 预测区间，用 REML τ²）。套件数 < 2、方差 ≤ 0、
    效应非有限时抛 ``ValueError``。
    """
    clean_effects, clean_variances = _validate_effects_variances(effects, variances)
    k = len(clean_effects)
    if k < REML_MIN_STUDIES:
        raise ValueError(f"REML 元分析需要 ≥ {REML_MIN_STUDIES} 个有限且方差为正的套件（收到 {k}）")
    clean_labels = (
        [str(label) for label in labels]
        if labels is not None
        else [f"study_{index}" for index in range(k)]
    )
    if len(clean_labels) != k:
        raise ValueError(f"labels 长度与 effects 不一致: {len(clean_labels)} vs {k}")

    # 固定效应与异质性统计量（Q/I²/H²）与估计器无关，直接计算。
    weights_fixed = [1.0 / v for v in clean_variances]
    total_weight_fixed = math.fsum(weights_fixed)
    if total_weight_fixed <= 0.0 or not math.isfinite(total_weight_fixed):
        raise ValueError("套件方差过大：逆方差权重之和不可用")
    theta_fixed = (
        math.fsum(w * y for w, y in zip(weights_fixed, clean_effects, strict=True))
        / total_weight_fixed
    )
    se_fixed = math.sqrt(1.0 / total_weight_fixed)
    q_value = math.fsum(
        w * (y - theta_fixed) ** 2 for w, y in zip(weights_fixed, clean_effects, strict=True)
    )
    df = k - 1
    q_p_value = _meta_chi_square_sf(q_value, df)
    i_squared = max(0.0, (q_value - df) / q_value) if q_value > 0 else 0.0
    h_squared = q_value / df if df > 0 else float("inf")

    tau_squared = reml_tau_squared(clean_effects, clean_variances)
    weights_random = [1.0 / (v + tau_squared) for v in clean_variances]
    total_weight_random = math.fsum(weights_random)
    theta_random = (
        math.fsum(w * y for w, y in zip(weights_random, clean_effects, strict=True))
        / total_weight_random
    )
    se_random = math.sqrt(1.0 / total_weight_random)
    # 双侧 95% 区间用 t_{0.975,k-1}（与 prediction_interval.method 声明
    # 一致）；_meta_t_critical(df, 0.05) 是 t_{0.95}，实际只有 90% 覆盖。
    t_critical = _meta_t_critical_975(df)
    t_random = theta_random / se_random if se_random > 0 else None
    pooled_p = (
        2.0 * _meta_student_t_sf(abs(t_random), df) if t_random is not None and df >= 1 else None
    )
    prediction_half_width = (
        t_critical * math.sqrt(se_random**2 + tau_squared) if t_critical is not None else 0.0
    )
    return {
        "schema": REML_META_SCHEMA,
        "method": "REML random effects",
        "k": k,
        "labels": clean_labels,
        "effects": clean_effects,
        "variances": clean_variances,
        "fixed": {
            "estimate": theta_fixed,
            "se": se_fixed,
            "ci95_low": theta_fixed - _META_Z_975 * se_fixed,
            "ci95_high": theta_fixed + _META_Z_975 * se_fixed,
        },
        "random_reml": {
            "estimate": theta_random,
            "se": se_random,
            "ci95_low": theta_random
            - (t_critical if t_critical is not None else _META_Z_975) * se_random,
            "ci95_high": theta_random
            + (t_critical if t_critical is not None else _META_Z_975) * se_random,
            "t": t_random,
            "p_value_two_sided": pooled_p,
            "tau_squared": tau_squared,
            "tau": math.sqrt(tau_squared),
        },
        "heterogeneity": {
            "q": q_value,
            "df": df,
            "p_value": q_p_value,
            "i_squared": i_squared,
            "h_squared": h_squared,
            "tau_squared": tau_squared,
        },
        "prediction_interval": {
            "low": theta_random - prediction_half_width,
            "high": theta_random + prediction_half_width,
            "method": "theta_hat +/- t_{0.975,k-1} * sqrt(max(se^2 + tau^2, 0.0))",
            "t_critical": t_critical,
        },
        "note": (
            "REML 迭代最大化约束似然估计 τ²；小 k 时通常比 DL 更保守"
            "（τ² 更小、区间更宽）。与 DL 并列作敏感性对照，headline "
            "口径以预注册声明的估计器为准。汇总不修复系统性偏差。"
        ),
    }
