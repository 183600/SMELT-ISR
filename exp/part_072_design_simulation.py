from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple


# 设计阶段蒙特卡洛验证（design simulation）。
#
# 解析功效公式（preregistration_power_plan）做了一次保守近似：
# 1) 可用种子数按 floor(planned × (1 − attrition)) 折算，把随机
#    脱落当成确定性损失；2) 多重校正只用 Holm/Bonferroni 的
#    首步阈值 alpha/m，没有模拟 step-down 的完整通过规则；
# 3) 公式本身也可能有实现错误，而解析值永远不会与自己交叉
#    验证。本模块用同一个声明先验（配对差值标准差、最小效应、
#    脱落率、家族规模）直接模拟伪实验，在冻结设计前回答：
#    - 全部无效时，Holm 家族错误率（FWER）是否真的被控制在
#      alpha 以内；
#    - 最小效应下，经验功效与解析功效是否一致（若明显更低，
#      说明解析口径或输入声明有错，不能按解析值开跑）；
#    - 当前精度在 80% 功效下能检出的经验 MDE 是多大。
#
# 模拟模型与解析公式同口径：每个家族成员的检验统计量在
# 「配对差值 ~ Normal(效应, sd_contrast²)」下精确服从非中心
# t（df = 可用配对数 − 1，非中心参数 = √U·效应/sd_contrast），
# 因此直接抽样非中心 t 与逐个抽配对差值再做 t 检验在数学上
# 等价，但对大种子数是 O(1) 开销。脱落按 Binomial(planned,
# 1 − attrition) 建模并全家共享同一次抽样——一次真实运行
# 失败会同时从所有对比里扣掉该种子，这个相关性正是解析
# floor 口径丢掉的部分。
#
# 模拟是设计核验工具，不是功效的替代口径：adequate 仍由解析
# 公式与 design_power_gate_error 判定；模拟不一致时写入警告，
# 供研究者在冻结前调查，而不是静默采用更乐观的一方。

_DESIGN_SIMULATION_SCHEMA = "smelt-isr/design-simulation/v1"

# 直接抽样的种子数上限：超过该值时模拟按 1_000_000 封顶后再
# 折算，与解析公式的饱和上限一致（更大的种子数下功效已饱和，
# 模拟只会浪费预算）。
_DESIGN_SIMULATION_MAX_PLANNED_SEEDS = 1_000_000

# n 较大时 Binomial 用正态近似抽样（保留 0.5 连续性修正并
# 截断到 [0, n]）；n ≤ 该阈值时逐个 Bernoulli 求和（精确）。
_DESIGN_SIM_BINOMIAL_EXACT_N = 128

# n_simulations 的合法区间：太小估计不出可判读的功效，
# 太大只增加运行时间；超出时封顶并告警，而不是拒绝。
_DESIGN_SIMULATION_MIN_RUNS = 100
_DESIGN_SIMULATION_MAX_RUNS = 200_000

# 经验 MDE 二分：每步用较少的模拟数（功效曲线在目标附近
# 平缓，400 次的 MC 误差 ≈ 0.02 已足够定位量级），迭代次数
# 给出约 2^-18 的相对分辨率。
_DESIGN_SIMULATION_MDE_RUNS = 400
_DESIGN_SIMULATION_MDE_ITERATIONS = 18

# 经验/解析一致性容差：MC 误差在 2000 次模拟下约 ±0.02，
# 0.05 的容差约为 2.5σ；经验功效低于解析值超过容差说明
# 解析口径或输入声明有问题，必须先调查再冻结。
_DESIGN_SIMULATION_CONSISTENCY_TOLERANCE = 0.05

# 零假设 FWER 检查的 MC 噪声余量：Holm 在独立检验下精确
# 控制 FWER ≤ alpha，超出 alpha + 3σ（单侧 ≈ 0.0013）视为
# 「设计口径与实际分析流程不一致」的强信号。
_FWER_SIGMA_MULTIPLIER = 3.0


def _holm_rejections(
    p_values: List[Optional[float]],
    alpha: float,
) -> List[bool]:
    """Holm step-down：按 p 从小到大与 alpha/(m−k) 比较后拒绝。

    p 值无法计算（None）的成员按 +∞ 排序：永远不被拒绝，其余
    成员继续按完整家族规模 m 的阈值做 step-down（对可检验成员
    略保守）。模拟里 p 不可计算只发生在自由度不足等退化情形，
    与真实分析中「检验不可算即不算显著」一致。
    """
    m = len(p_values)
    rejected = [False] * m
    if m <= 0:
        return rejected
    order = sorted(
        range(m),
        key=lambda index: (
            math.inf
            if p_values[index] is None
            else float(p_values[index])  # type: ignore[arg-type]
        ),
    )
    step = 0
    for index in order:
        p_value = p_values[index]
        if p_value is None:
            break
        if p_value <= alpha / (m - step):
            rejected[index] = True
            step += 1
        else:
            break
    return rejected


def _design_simulation_binomial(
    rng: random.Random,
    n: int,
    p_usable: float,
) -> int:
    """抽样可用配对数 U ~ Binomial(n, 1 − attrition)。

    n 较大时用带连续性修正的正态近似（每次抽样的期望误差
    远小于功效估计的 MC 误差）；n 小时逐个 Bernoulli 精确求和。
    """
    if n <= 0:
        return 0
    if p_usable <= 0.0:
        return 0
    if p_usable >= 1.0:
        return n
    if n <= _DESIGN_SIM_BINOMIAL_EXACT_N:
        return sum(1 for _ in range(n) if rng.random() < p_usable)
    mean = n * p_usable
    sd = math.sqrt(n * p_usable * (1.0 - p_usable))
    draw = rng.gauss(mean, sd) + 0.5
    return int(min(max(math.floor(draw), 0), n))


def _design_simulation_t_pvalue(
    rng: random.Random,
    effect: float,
    sd: float,
    usable: int,
) -> Optional[float]:
    """在声明模型下抽一个两格配对 t 检验的双侧 p 值。

    配对差值 ~ Normal(effect, sd²) 时，
    t = mean/(s/√U) 精确服从非中心 t(df=U−1, ncp=√U·effect/sd)，
    因此 t = (Z + ncp)/sqrt(χ²_df/df)。sd 无效时与解析公式一致
    地取大值（检验几乎无功效），sd=0 是确定性测量的退化情形：
    效应非零则必然显著，效应为零则 p 值无定义、按不显著处理。
    """
    if usable < 2:
        return None
    df = float(usable - 1)
    if not (sd > 0.0) or not math.isfinite(sd):
        if effect != 0.0 and math.isfinite(effect):
            return 0.0
        return 1.0
    chi_square = 2.0 * rng.gammavariate(df / 2.0, 1.0)
    w = chi_square / df
    if not (w > 0.0) or not math.isfinite(w):
        w = 1e-300
    ncp = math.sqrt(float(usable)) * effect / sd
    t_value = (rng.gauss(0.0, 1.0) + ncp) / math.sqrt(w)
    return _two_sided_t_p_value(t_value, df)


def _design_simulation_replicate(
    rng: random.Random,
    effects: List[float],
    sd: float,
    n_planned: int,
    p_usable: float,
    alpha: float,
) -> List[bool]:
    """模拟一次伪实验：抽可用配对数 → 全家族 t 检验 → Holm 判定。

    可用配对数全家共享一次抽样：一次真实运行失败会同时从
    所有对比中扣掉该种子，家族成员的检验结果因此相关，与
    真实分析的耦合结构一致。
    """
    usable = _design_simulation_binomial(rng, n_planned, p_usable)
    if usable < 2:
        return [False] * len(effects)
    p_values = [
        _design_simulation_t_pvalue(rng, effect, sd, usable)
        for effect in effects
    ]
    return _holm_rejections(p_values, alpha)


def _design_simulation_power(
    rng: random.Random,
    effects: List[float],
    sd: float,
    n_planned: int,
    p_usable: float,
    alpha: float,
    n_simulations: int,
) -> Tuple[float, float]:
    """在给定真实效应向量下估计家族成员的经验拒绝率。

    返回（目标成员——effects[0]——的拒绝率，任何成员被拒绝的
    比例）。单效应场景只有 effects[0] 非零，两者分别对应
    「该对比的功效」与「家族层面至少一项显著的比例」。
    """
    if n_simulations <= 0 or not effects:
        return (0.0, 0.0)
    target_hits = 0
    any_hits = 0
    for _ in range(n_simulations):
        rejected = _design_simulation_replicate(
            rng, effects, sd, n_planned, p_usable, alpha
        )
        if rejected[0]:
            target_hits += 1
        if any(rejected):
            any_hits += 1
    return (
        target_hits / n_simulations,
        any_hits / n_simulations,
    )


def _design_simulation_empirical_mde(
    rng: random.Random,
    sd: float,
    n_planned: int,
    p_usable: float,
    alpha: float,
    target_power: float,
    family_size: int,
    hint: Optional[float],
) -> Tuple[Optional[float], bool]:
    """二分搜索「单效应场景下经验功效达到 target 的最小效应」。

    hint 来自解析 MDE，用于确定初始上界；解析 MDE 不可用或
    上界处经验功效仍不足时返回 (None, True) 表示在该设计的
    可模拟范围内不可达，而不是编一个数。
    """
    if family_size <= 0 or sd <= 0.0 or not math.isfinite(sd):
        return (None, False)
    upper = 0.0
    for candidate in (
        hint if hint is not None and hint > 0.0 else 0.0,
        sd / math.sqrt(max(family_size, 1.0)),
    ):
        upper = max(upper, candidate)
    upper *= 2.0
    if upper <= 0.0:
        upper = 1.0
    effects = [upper] + [0.0] * (family_size - 1)
    power_at_upper, _ = _design_simulation_power(
        rng,
        effects,
        sd,
        n_planned,
        p_usable,
        alpha,
        _DESIGN_SIMULATION_MDE_RUNS,
    )
    if power_at_upper < target_power:
        return (None, True)
    lower = 0.0
    for _ in range(_DESIGN_SIMULATION_MDE_ITERATIONS):
        middle = 0.5 * (lower + upper)
        effects = [middle] + [0.0] * (family_size - 1)
        power_at_middle, _ = _design_simulation_power(
            rng,
            effects,
            sd,
            n_planned,
            p_usable,
            alpha,
            _DESIGN_SIMULATION_MDE_RUNS,
        )
        if power_at_middle >= target_power:
            upper = middle
        else:
            lower = middle
    return (upper, False)


def run_design_simulation(
    power: Optional[Dict[str, object]],
    min_effect: object,
    n_seeds: object,
    comparisons_count: object,
    contrast_types: Optional[List[str]] = None,
    *,
    n_simulations: int = 2000,
    rng_seed: int = 0,
) -> Dict[str, object]:
    """
    设计阶段蒙特卡洛验证：在冻结前用声明先验模拟完整决策流程。

    输入与解析功效分析（preregistration_power_plan）同一套：
    ``power`` 里的 expected_seed_sd_relative / alpha /
    target_power / expected_attrition_rate，外加最小效应、计划
    种子数与（计划实际展开的）家族规模、对比类型。每个对比
    类型按自己的方差乘数（_CONTRAST_VARIANCE_FACTORS）独立
    模拟三个场景：

    - ``null``：全部家族成员真实效应为零，估计经验 FWER
      （Holm 家族层面至少一项显著的比例），应 ≤ alpha；
    - ``single_effect``：只有目标成员达到最小效应，其余为零
      （最保守的功效场景），与解析 achieved_power 对比；
    - ``all_effects``：全部成员都达到最小效应（最乐观场景），
      给出家族层面功效的上界参考。

    模拟对大种子数使用与解析公式一致的 1_000_000 封顶；
    n_simulations 超出 [100, 200000] 时封顶并告警。所有输出
    JSON 安全；任何输入损坏都返回 available=False 的记录而不
    抛异常——模拟是设计核验工具，不能反过来阻塞设计流程。
    """
    try:
        simulations_requested = int(n_simulations)
    except (TypeError, ValueError, OverflowError):
        simulations_requested = 0
    simulations_effective = simulations_requested
    if simulations_effective > _DESIGN_SIMULATION_MAX_RUNS:
        simulations_effective = _DESIGN_SIMULATION_MAX_RUNS
    elif simulations_effective < _DESIGN_SIMULATION_MIN_RUNS:
        simulations_effective = 0

    def _unavailable(message: str) -> Dict[str, object]:
        return {
            "schema": _DESIGN_SIMULATION_SCHEMA,
            "available": False,
            "error": message,
            "n_simulations_requested": (
                simulations_requested
                if simulations_requested > 0
                else None
            ),
        }

    if not isinstance(power, dict):
        return _unavailable("缺少预注册 power 块：没有可模拟的先验输入")
    if simulations_effective <= 0:
        return _unavailable(
            f"n_simulations 必须在 "
            f"[{_DESIGN_SIMULATION_MIN_RUNS}, "
            f"{_DESIGN_SIMULATION_MAX_RUNS}] 内（收到 "
            f"{simulations_requested}）"
        )
    try:
        seed_value = int(rng_seed)
    except (TypeError, ValueError, OverflowError):
        seed_value = 0

    raw_sd = _finite_float(power.get("expected_seed_sd_relative"))
    sd = raw_sd if raw_sd is not None and raw_sd >= 0.0 else 1.0e300
    target = _finite_float(power.get("target_power", _TARGET_POWER))
    if target is None or not (0.0 < target < 1.0):
        target = _TARGET_POWER
    alpha = _finite_float(power.get("alpha", _SIGNIFICANCE_LEVEL))
    if alpha is None or not (0.0 < alpha < 0.5):
        alpha = _SIGNIFICANCE_LEVEL
    raw_attrition = power.get("expected_attrition_rate", 0.0)
    try:
        attrition = float(raw_attrition)
    except (TypeError, ValueError, OverflowError):
        attrition = 0.0
    if (
        not math.isfinite(attrition)
        or attrition < 0.0
        or attrition >= 1.0
    ):
        attrition = 0.0
    min_effect_value = _finite_float(min_effect)
    if min_effect_value is None or min_effect_value < 0.0:
        min_effect_value = 0.0
    try:
        planned_seeds = int(n_seeds)
    except (TypeError, ValueError, OverflowError):
        planned_seeds = 0
    simulated_seeds = max(
        1, min(planned_seeds, _DESIGN_SIMULATION_MAX_PLANNED_SEEDS)
    )
    try:
        family_size = max(1, int(comparisons_count))
    except (TypeError, ValueError, OverflowError):
        family_size = 1
    if family_size > 5000:
        return _unavailable(
            f"family_size={family_size} 超出可模拟范围（>5000）；"
            "如此大的检验家族应重新审视研究设计"
        )
    if contrast_types is None:
        raw_contrasts = power.get("planned_contrasts", ["pairwise"])
    else:
        raw_contrasts = contrast_types
    try:
        contrasts = _normalize_contrast_types(raw_contrasts)
    except ValueError:
        contrasts = ["pairwise"]
    if not contrasts:
        contrasts = ["pairwise"]

    # 解析参照值：与设计计划写入的 power 记录同口径（家族/
    # 对比类型已对齐），经验功效直接与它比较。
    analytic_reference: Optional[Dict[str, object]] = None
    analytic_power: Dict[str, Optional[float]] = {}
    analytic_mde: Dict[str, Optional[float]] = {}
    try:
        analytic_reference = preregistration_power_plan(
            dict(power),
            min_effect_value,
            simulated_seeds,
            family_size,
            contrast_types=list(contrasts),
        )
        for contrast in contrasts:
            entry = _as_dict(
                (analytic_reference.get("contrast_power") or {}).get(
                    contrast
                )
            )
            analytic_power[contrast] = _finite_float(
                entry.get("achieved_power_at_min_effect")
            )
            analytic_mde[contrast] = _finite_float(
                entry.get("minimum_detectable_effect_relative")
            )
    except (KeyError, TypeError, ValueError, OverflowError):
        analytic_reference = None

    p_usable = 1.0 - attrition
    rng = random.Random(seed_value)
    fwer_se = math.sqrt(
        alpha * (1.0 - alpha) / simulations_effective
    )
    fwer_bound = alpha + _FWER_SIGMA_MULTIPLIER * fwer_se

    contrast_simulation: Dict[str, Dict[str, object]] = {}
    warnings: List[str] = []
    overall_consistent = True
    binding_contrast: Optional[str] = None
    binding_power: Optional[float] = None
    for contrast in contrasts:
        factor = float(_CONTRAST_VARIANCE_FACTORS.get(contrast, 1.0))
        sd_contrast = sd * math.sqrt(factor)
        null_effects = [0.0] * family_size
        null_power, null_any = _design_simulation_power(
            rng,
            null_effects,
            sd_contrast,
            simulated_seeds,
            p_usable,
            alpha,
            simulations_effective,
        )
        single_effects = [min_effect_value] + [0.0] * (family_size - 1)
        single_power, _ = _design_simulation_power(
            rng,
            single_effects,
            sd_contrast,
            simulated_seeds,
            p_usable,
            alpha,
            simulations_effective,
        )
        all_effects = [min_effect_value] * family_size
        _, all_any = _design_simulation_power(
            rng,
            all_effects,
            sd_contrast,
            simulated_seeds,
            p_usable,
            alpha,
            simulations_effective,
        )
        empirical_mde, mde_unbounded = _design_simulation_empirical_mde(
            rng,
            sd_contrast,
            simulated_seeds,
            p_usable,
            alpha,
            target,
            family_size,
            analytic_mde.get(contrast),
        )
        entry_warnings: List[str] = []
        analytic = analytic_power.get(contrast)
        delta = (
            single_power - analytic
            if analytic is not None
            else None
        )
        consistent = True
        if analytic is not None and delta is not None:
            if delta < -_DESIGN_SIMULATION_CONSISTENCY_TOLERANCE:
                consistent = False
                entry_warnings.append(
                    f"经验功效 {single_power:.3f} 低于解析功效 "
                    f"{analytic:.3f}（Δ={delta:+.3f}）：解析口径或"
                    "先验声明可能高估了该设计，冻结前必须先调查"
                )
            elif delta > _DESIGN_SIMULATION_CONSISTENCY_TOLERANCE:
                entry_warnings.append(
                    f"经验功效 {single_power:.3f} 高于解析功效 "
                    f"{analytic:.3f}（Δ={delta:+.3f}）：随机脱落与 "
                    "Holm step-down 使模拟略乐观，解析值仍是判定"
                    "口径，不能按模拟值缩水种子数"
                )
        if null_power > fwer_bound:
            consistent = False
            entry_warnings.append(
                f"零假设经验 FWER {null_power:.3f} 超出 alpha="
                f"{alpha:g} 的 MC 上界 {fwer_bound:.3f}：设计与"
                "实际分析流程的多重校正口径不一致，冻结前必须"
                "先调查"
            )
        if not consistent:
            overall_consistent = False
        contrast_simulation[contrast] = {
            "variance_factor": factor,
            "expected_seed_sd_relative": sd_contrast,
            "null_fwer_empirical": null_power,
            "null_any_rejection_rate": null_any,
            "fwer_bound_empirical": fwer_bound,
            "power_single_effect_empirical": single_power,
            "family_any_rejection_single_effect": None,
            "power_all_effects_empirical": all_any,
            "analytic_power_at_min_effect": analytic,
            "power_delta_vs_analytic": delta,
            "empirical_mde_relative": empirical_mde,
            "empirical_mde_unbounded": mde_unbounded,
            "consistent": consistent,
            "warnings": entry_warnings,
        }
        if binding_power is None or single_power < binding_power:
            binding_power = single_power
            binding_contrast = contrast

    if simulations_effective != simulations_requested:
        warnings.append(
            f"n_simulations={simulations_requested} 超出 "
            f"[{_DESIGN_SIMULATION_MIN_RUNS}, "
            f"{_DESIGN_SIMULATION_MAX_RUNS}]，已按 "
            f"{simulations_effective} 执行"
        )

    result: Dict[str, object] = {
        "schema": _DESIGN_SIMULATION_SCHEMA,
        "available": True,
        "n_simulations": simulations_effective,
        "rng_seed": seed_value,
        "family_size": family_size,
        "planned_seeds_declared": planned_seeds,
        "planned_seeds_simulated": simulated_seeds,
        "expected_attrition_rate": attrition,
        "min_effect_relative": min_effect_value,
        "alpha": alpha,
        "target_power": target,
        "planned_contrasts": list(contrasts),
        "binding_contrast": binding_contrast,
        "binding_power_single_effect_empirical": binding_power,
        "null_fwer_bound": fwer_bound,
        "contrast_simulation": contrast_simulation,
        "simulation_consistent": overall_consistent,
        "warnings": warnings,
        "note": (
            "模拟在声明的正态配对差值模型下抽样非中心 t 并执行"
            "完整 Holm step-down 与随机脱落（Binomial），用于"
            "交叉验证解析功效口径；模拟一致性不是启动门槛，"
            "adequate 仍由解析功效与 design_power_gate_error "
            "判定。模拟不覆盖非正态结果分布与跨运行共享漂移，"
            "这些仍由分析阶段诊断（偏度/峰度、Wilcoxon、顺序"
            "漂移）负责。"
        ),
    }
    return _json_safe(result)


def print_design_simulation_summary(
    simulation: Optional[Dict[str, object]],
) -> None:
    """打印设计模拟摘要（--plan-design 与套件启动前可见）。"""
    if not isinstance(simulation, dict):
        return

    def _ratio(value: object, digits: str) -> str:
        number = _finite_float(value)
        return f"{number:{digits}}" if number is not None else "NA"

    if not simulation.get("available"):
        error = simulation.get("error")
        if error:
            print(f"[design][simulate][warn] 未执行：{error}")
        return
    attrition = _finite_float(
        simulation.get("expected_attrition_rate")
    )
    print(
        "[design][simulate] 蒙特卡洛验证："
        f"{simulation.get('n_simulations')} 次模拟"
        f"（seed={simulation.get('rng_seed')}，"
        f"家族={simulation.get('family_size')}，"
        "脱落率="
        + (f"{attrition:g}" if attrition is not None else "NA")
        + "）"
    )
    contrast_simulation = simulation.get("contrast_simulation")
    if isinstance(contrast_simulation, dict):
        for contrast, entry in contrast_simulation.items():
            if not isinstance(entry, dict):
                continue
            mde = entry.get("empirical_mde_relative")
            mde_text = (
                "不可达"
                if entry.get("empirical_mde_unbounded")
                else _ratio(mde, ".4f")
            )
            print(
                f"  {contrast}: 经验功效(单效应)="
                + _ratio(
                    entry.get("power_single_effect_empirical"), ".3f"
                )
                + "（解析 "
                + _ratio(
                    entry.get("analytic_power_at_min_effect"), ".3f"
                )
                + "），零假设FWER="
                + _ratio(entry.get("null_fwer_empirical"), ".3f")
                + "（界 "
                + _ratio(entry.get("fwer_bound_empirical"), ".3f")
                + "），经验MDE="
                + mde_text
            )
    if not simulation.get("simulation_consistent"):
        for warning in list(simulation.get("warnings") or []):
            print(f"[design][simulate][warn] {warning}")
        nested = simulation.get("contrast_simulation")
        if isinstance(nested, dict):
            for entry in nested.values():
                if not isinstance(entry, dict):
                    continue
                for warning in list(entry.get("warnings") or []):
                    print(f"[design][simulate][warn] {warning}")
