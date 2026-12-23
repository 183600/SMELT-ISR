"""统计功效与样本量规划。

在对比实验与消融中，「不显著」常被误读为「无差异」，实则
可能是功效不足（种子太少、种子间方差太大）。本模块复用
``exp/part_025_statistics`` 的权威统计口径（`_seeds_to_detect`、
`_minimum_detectable_effect`、`_SIGNIFICANCE_LEVEL`、`_TARGET_POWER`），
给出可操作的样本量规划与预注册功效承诺核对：

- ``seeds_required``：在给定效应量与种子间标准差下，达到目标
  功效所需的种子数（配对 / Welch 两种设计）。
- ``seeds_gap``：当前实际种子数与所需种子数的差额，供补跑建议。
- ``mde_at_current_seeds``：当前种子数下能检出的最小效应量（MDE）；
  观测效应小于 MDE 时，「不显著」是功效不足的预期结果。
- ``preregistration_power_audit``：核对预注册声明的功效目标与实际
  种子数是否一致，不一致时标记为「功效承诺未兑现」。

全部为纯函数，不读写文件，可直接作用于 ``compare_runs`` /
``factorial_effects`` 的输出与 ``pseudoreplication_detection`` 的
有效独立重复数。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from exp._helpers import _finite_float, _mean, _sample_std
from exp.part_022_comparison_protocol import (
    _MIN_SEEDS_FOR_STATS,
    _SIGNIFICANCE_LEVEL,
    _TARGET_POWER,
)
from exp.part_025_statistics import _minimum_detectable_effect, _seeds_to_detect
from exp.part_026_equivalence import _t_critical


def paired_seeds_required(
    effect: float,
    seed_sd: float,
    target_power: float = _TARGET_POWER,
    alpha: float = _SIGNIFICANCE_LEVEL,
    max_seeds: int = 128,
) -> Optional[int]:
    """配对设计下检出给定效应量所需的种子数（同一种子上的基线→变体）。

    se = sd / √n，df = n - 1。适用于同一随机种子下两臂配对比较
    （如 local_base vs A、B vs B_early 的配对消融）。

    返回 None 当效应为 0、sd 为 0 或超出最大种子数上限时。
    """
    return _seeds_to_detect(
        effect=effect,
        sd=seed_sd,
        target_power=target_power,
        alpha=alpha,
        max_seeds=max_seeds,
        design="paired",
    )


def welch_seeds_required(
    effect: float,
    seed_sd: float,
    target_power: float = _TARGET_POWER,
    alpha: float = _SIGNIFICANCE_LEVEL,
    max_seeds: int = 128,
) -> Optional[int]:
    """Welch 独立样本设计下检出给定效应量所需的种子数（每臂各 n 个种子）。

    se = sd · √(2/n)，df ≈ 2(n - 1)。适用于两臂使用不同种子集的
    情形（如 cross-scale 或 cross-dataset 对比）。配对公式会低估
    所需种子数，不能套用于此设计。
    """
    return _seeds_to_detect(
        effect=effect,
        sd=seed_sd,
        target_power=target_power,
        alpha=alpha,
        max_seeds=max_seeds,
        design="welch",
    )


def mde_at_seeds(
    seed_sd: float,
    n_seeds: int,
    alpha: float = _SIGNIFICANCE_LEVEL,
    target_power: float = _TARGET_POWER,
    design: str = "paired",
) -> Optional[float]:
    """当前种子数下能检出的最小效应量（MDE，配对或 Welch）。

    配对：se = sd / √n，df = n - 1；Welch：se = sd·√(2/n)，df ≈ 2(n - 1)。
    若观测到的效应绝对值小于 MDE，「不显著」不能解读为「无差异」，
    只能解读为「当前规模下无法判定」。
    """
    if n_seeds < 2 or seed_sd is None or seed_sd <= 0.0:
        return None
    try:
        sd_value = float(seed_sd)
        n_value = int(n_seeds)
    except (TypeError, ValueError, OverflowError):
        return None
    if not sd_value > 0.0 or n_value < 2:
        return None

    if design == "paired":
        se = sd_value / (n_value**0.5)
        df = float(n_value - 1)
    elif design == "welch":
        se = sd_value * (2.0 / n_value) ** 0.5
        df = float(2 * (n_value - 1))
    else:
        return None

    return _minimum_detectable_effect(
        se=se,
        df=df,
        target_power=target_power,
        alpha=alpha,
    )


def _seed_sd_from_values(values: List[Optional[float]]) -> Optional[float]:
    """从一组同条件下的种子指标值计算样本标准差；不足 2 个返回 None。"""
    clean = [v for v in values if v is not None]
    if len(clean) < 2:
        return None
    return _sample_std(clean)


def power_plan_for_contrast(
    baseline_values: List[Optional[float]],
    variant_values: List[Optional[float]],
    observed_effect: Optional[float] = None,
    target_power: float = _TARGET_POWER,
    alpha: float = _SIGNIFICANCE_LEVEL,
    max_seeds: int = 128,
    design: str = "paired",
) -> Dict[str, object]:
    """为单个对比给出完整的功效规划报告。

    参数:
        baseline_values: 基线臂各种子上的指标值（缺失为 None）。
        variant_values: 变体臂各种子上的指标值（缺失为 None）。
        observed_effect: 已观测效应量（基线 - 变体，按指标方向）；
          未给出时按两臂均值差估算。
        target_power: 目标功效（默认 _TARGET_POWER）。
        alpha: 显著性水平（默认 _SIGNIFICANCE_LEVEL）。
        max_seeds: 种子数上限。
        design: "paired"（同一种子配对）或 "welch"（独立种子）。

    返回:
        包含观测效应、种子间标准差、所需种子数、当前种子数、
        差额、MDE、是否达标等字段的字典。
    """
    b_clean = [v for v in baseline_values if v is not None]
    v_clean = [v for v in variant_values if v is not None]

    n_baseline = len(b_clean)
    n_variant = len(v_clean)
    n_common = min(n_baseline, n_variant)

    # 观测效应：若未给出，按两臂均值差估算（配对口径下更应逐种子差，
    # 但此处只拿到聚合值时退化为均值差；调用方应尽量传入 observed_effect）。
    if observed_effect is None and b_clean and v_clean:
        observed_effect = _mean(b_clean) - _mean(v_clean)
    observed_effect = _finite_float(observed_effect)

    # 种子间标准差：配对设计用差分的标准差（更保守）；Welch 用两臂
    # 合并后的标准差。此处只取基线臂的种子间标准差作为保守估计，
    # 避免把变体臂的方差混入导致所需种子数低估。
    seed_sd = _seed_sd_from_values(b_clean) if design == "paired" else None
    if seed_sd is None and design == "welch":
        all_values = b_clean + v_clean
        seed_sd = _seed_sd_from_values(all_values)

    seeds_required: Optional[int] = None
    seeds_gap: Optional[int] = None
    meets_target = None
    mde: Optional[float] = None

    if observed_effect is not None and seed_sd is not None and seed_sd > 0.0:
        abs_effect = abs(observed_effect)
        if abs_effect > 0.0:
            if design == "paired":
                seeds_required = paired_seeds_required(
                    effect=observed_effect,
                    seed_sd=seed_sd,
                    target_power=target_power,
                    alpha=alpha,
                    max_seeds=max_seeds,
                )
            else:
                seeds_required = welch_seeds_required(
                    effect=observed_effect,
                    seed_sd=seed_sd,
                    target_power=target_power,
                    alpha=alpha,
                    max_seeds=max_seeds,
                )
            if seeds_required is not None:
                seeds_gap = seeds_required - n_common
                meets_target = n_common >= seeds_required

    # 当前种子数下的 MDE：无法检出的效应下限，供「不显著」的解读。
    if seed_sd is not None and seed_sd > 0.0 and n_common >= 2:
        mde = mde_at_seeds(
            seed_sd=seed_sd,
            n_seeds=n_common,
            alpha=alpha,
            target_power=target_power,
            design=design,
        )

    advisories: List[str] = []
    if seeds_required is not None and seeds_gap is not None:
        if seeds_gap > 0:
            advisories.append(
                f"功效不足：当前 {n_common} 个共同种子，检出效应 {observed_effect:.4g}"
                f" 至目标功效 {target_power} 尚需约 {seeds_gap} 个额外种子"
                f"（共需 {seeds_required} 个）。「不显著」不可解读为无差异。"
            )
        elif meets_target:
            advisories.append(
                f"功效达标：{n_common} 个共同种子已满足检出效应 {observed_effect:.4g}"
                f" 至目标功效 {target_power} 所需的 {seeds_required} 个种子。"
            )
    if mde is not None and observed_effect is not None and abs(observed_effect) < abs(mde):
        advisories.append(
            f"观测效应 {observed_effect:.4g} 小于当前种子数下的 MDE"
            f" {mde:.4g}：不显著结果与功效不足一致，不能据此声称无差异。"
        )

    return {
        "design": design,
        "metric_effect": observed_effect,
        "seed_sd": seed_sd,
        "n_baseline_seeds": n_baseline,
        "n_variant_seeds": n_variant,
        "n_common_seeds": n_common,
        "seeds_required": seeds_required,
        "seeds_gap": seeds_gap,
        "meets_power_target": meets_target,
        "target_power": target_power,
        "alpha": alpha,
        "mde_at_current_seeds": mde,
        "max_seeds": max_seeds,
        "advisories": advisories,
    }


def preregistration_power_audit(
    declared_power: Optional[float],
    declared_min_effect: Optional[float],
    declared_seeds: Optional[int],
    actual_seeds: int,
    observed_effect: Optional[float] = None,
    seed_sd: Optional[float] = None,
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> Dict[str, object]:
    """核对预注册的功效承诺与实际执行是否一致。

    预注册通常声明：在效应 ≥ min_effect、种子数 = declared_seeds 时，
    达到 declared_power 的功效。实际若种子更少、或观测效应更小，
    则功效承诺未兑现，「不显著」结果不可作为支持证据。

    返回:
        包含承诺是否兑现、实际可达功效、建议补跑种子数等字段。
    """
    target_power = float(declared_power) if declared_power is not None else _TARGET_POWER
    min_effect = _finite_float(declared_min_effect)
    effective_alpha = _finite_float(alpha)

    audited_power = target_power
    required_seeds: Optional[int] = None
    seeds_gap: Optional[int] = None
    promise_kept = None
    reason: Optional[str] = None

    if declared_seeds is not None:
        try:
            declared_seeds = int(declared_seeds)
        except (TypeError, ValueError):
            declared_seeds = None

    if min_effect is not None and seed_sd is not None and seed_sd > 0.0:
        if abs(min_effect) > 0.0:
            # 所需种子数只取决于声明的 min_effect / seed_sd / 目标功效，
            # 与实际跑了多少个种子无关。此前只在实际种子数 >= 2 时
            # 才计算，0 或 1 个种子时反而返回「未知」（promise_kept
            # 与 reason 均为空）——而这正是功效承诺必然未兑现的情形。
            required_seeds = paired_seeds_required(
                effect=min_effect,
                seed_sd=seed_sd,
                target_power=target_power,
                alpha=effective_alpha or _SIGNIFICANCE_LEVEL,
                max_seeds=128,
            )
            if required_seeds is not None:
                seeds_gap = required_seeds - actual_seeds
                if actual_seeds >= required_seeds:
                    promise_kept = True
                    reason = (
                        f"实际种子数 {actual_seeds} ≥ 预注册所需 {required_seeds}，"
                        f"功效承诺（目标 {target_power}，最小效应 {min_effect}）已兑现。"
                    )
                else:
                    promise_kept = False
                    reason = (
                        f"实际种子数 {actual_seeds} < 预注册所需 {required_seeds}，"
                        f"尚缺 {seeds_gap} 个种子；功效承诺未兑现，「不显著」"
                        "结果不可作为支持证据。"
                    )
    elif min_effect is None:
        reason = "预注册未声明最小效应（min_effect），无法核对功效承诺。"
    elif seed_sd is None or seed_sd <= 0.0:
        reason = "无法估计种子间标准差（种子数 < 2 或方差为 0），无法核对功效承诺。"

    if (
        observed_effect is not None
        and min_effect is not None
        and abs(observed_effect) < abs(min_effect)
    ):
        reason = (
            (reason + " " if reason else "")
            + f"观测效应 {observed_effect:.4g} 小于预注册最小效应 {min_effect}："
            "即使统计显著，效应也低于预先声明的实质意义阈值。"
        )

    return {
        "declared_power": target_power,
        "declared_min_effect": min_effect,
        "declared_seeds": declared_seeds,
        "actual_seeds": actual_seeds,
        "required_seeds": required_seeds,
        "seeds_gap": seeds_gap,
        "promise_kept": promise_kept,
        "reason": reason,
        "observed_effect": observed_effect,
        "seed_sd": seed_sd,
    }


def effective_seeds_from_pr(
    pr_report: Dict[str, object],
) -> Optional[int]:
    """从 pseudoreplication 检测报告中取有效独立重复数作为功效计算的种子数。

    若存在伪重复，应使用 ``effective_independent_repeats`` 而非原始种子数，
    避免高估功效。
    """
    value = pr_report.get("effective_independent_repeats")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
