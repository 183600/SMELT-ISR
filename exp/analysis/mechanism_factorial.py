"""机制对照的因子效应与保守判定（延迟合并归因的统计层）。

已有的机制对照报告（``exp/part_029_ablation.py`` 的
``mechanism_control_report``）对每个延迟合并方案 M 与其单因素
机制对照 C（``local_base_k2`` / ``B_early``）逐档做配对比较，
并把各档结果汇成一个 status。这条链路有两个方法学缺口：

1. **没有机制自身的主效应与交互。** 逐档比较回答的是「在这一档
   均衡强度下，机制有没有用」，但没有回答「跨均衡档平均起来，
   机制本身有多大效应」以及「机制效应是否依赖均衡开关」。后者
   正是 2×2 设计能提供、逐档对比提供不了的信息：一个方案可能
   只在开启均衡损失时有效。把两档对比当成「机制有效」会把
   条件性结论包装成普遍结论。本模块用与全因子消融相同的配对
   线性组合口径（M/C × balance off/on）估计机制主效应、两个
   简单效应与交互，家族内做 Holm 校正，并给出 TOST 等价判定。

2. **status 判定过宽。** 原判定只要「有任意一档校正后显著且
   方向改善」就记 ``supported``，另一档不显著或被等价界吞掉都
   不影响结论；统计显著但落在预注册等价界内的对比同样被当成
   支持证据。统计显著 ≠ 实质改善，「一档显著」≠「机制普遍
   有效」。本模块的 ``mechanism_evidence_verdict`` 给出保守
   判定：所有可检验档位都支持才叫 ``supported``；方向不一致、
   有档位落在等价界内、或有档位种子不足时降级为 ``partial``；
   全部落在等价界内时是 ``not_supported``。

口径声明：

- 机制主效应与逐档对比是**两个不同的推断**：逐档对比是预先
  指定的关键单因素对比，机制主效应是跨档平均；两者都进入报告，
  但判定以逐档对比为准（预注册口径优先），主效应/交互作为补充
  证据与告警来源；
- 机制因子家族单独成族做 Holm 校正，不与全因子（多因素）家族或
  单因素对比家族混在一起；
- 本模块不产生新的 p 值家族之外的校正，也不改变其它模块已有的
  判定；它只提供机制对照自己的因子效应与保守 verdict。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from exp._helpers import _finite_float, _format_factor_value, _mean, _stable_factor_key
from exp.part_026_equivalence import _attach_power_equivalence
from exp.part_027_aggregation import metric_higher_is_better
from exp.part_028_contrasts import (
    _apply_multiple_comparison_correction,
    _paired_linear_effect,
)

MECHANISM_FACTORIAL_SCHEMA = "smelt-isr/mechanism-factorial/v1"

# 配对 t 检验的最小观测数口径，与主统计管线一致。
_MIN_SEEDS_FOR_STATS = 3
_ALPHA = 0.05

# 机制 2×2 的四个单元别名：C=机制对照，M=延迟合并方案，
# off/on=均衡损失关闭/开启档。
_REQUIRED_ALIASES: tuple[str, ...] = ("C_off", "C_on", "M_off", "M_on")

# 效应定义：名称、说明、类型、线性组合系数。
_EFFECT_SPECS: tuple[tuple[str, str, str, dict[str, float]], ...] = (
    (
        "mechanism_main",
        "机制主效应（跨均衡档平均）",
        "main",
        {"C_off": -0.5, "C_on": -0.5, "M_off": 0.5, "M_on": 0.5},
    ),
    (
        "mechanism_at_balance_off",
        "机制简单效应（均衡关闭档）",
        "simple",
        {"C_off": -1.0, "M_off": 1.0},
    ),
    (
        "mechanism_at_balance_on",
        "机制简单效应（均衡开启档）",
        "simple",
        {"C_on": -1.0, "M_on": 1.0},
    ),
    (
        "mechanism_balance_interaction",
        "机制 × 均衡开关交互",
        "interaction",
        {"C_off": 1.0, "C_on": -1.0, "M_off": -1.0, "M_on": 1.0},
    ),
)

# 每条效应的对照侧单元：TOST 的相对等价界以对照侧均值为尺度。
_REFERENCE_ALIASES: dict[str, tuple[str, ...]] = {
    "mechanism_main": ("C_off", "C_on"),
    "mechanism_at_balance_off": ("C_off",),
    "mechanism_at_balance_on": ("C_on",),
    "mechanism_balance_interaction": ("C_off", "C_on", "M_off", "M_on"),
}

# 每条效应的处理侧单元：报告里用来展示「机制侧」的均值。
_TREATMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "mechanism_main": ("M_off", "M_on"),
    "mechanism_at_balance_off": ("M_off",),
    "mechanism_at_balance_on": ("M_on",),
    "mechanism_balance_interaction": ("M_off", "M_on"),
}

# 保守判定的 status 词表（与 ``mechanism_control_report`` 保持
# 同一套词，报告展示层与组件级判定都按这套词解释）。
_SUPPORTED = "supported"
_CONTRADICTED = "contradicted"
_PARTIAL = "partial"
_NOT_SUPPORTED = "not_supported"
_INSUFFICIENT_SEEDS = "insufficient_seeds"


def _cell_mean(
    cell: Mapping[str, object],
    metric: str,
) -> float | None:
    """取单元在某指标上的均值；不可用时返回 None。"""
    value = _finite_float(cell.get(f"{metric}_mean"))
    return None if value is None else float(value)


def _mean_of_cells(
    cells: Mapping[str, Mapping[str, object]],
    aliases: Sequence[str],
    metric: str,
) -> float | None:
    """取若干单元均值的平均（用于等价界尺度）。"""
    values = [
        mean
        for alias in aliases
        if (mean := _cell_mean(cells[alias], metric)) is not None
    ]
    if not values:
        return None
    result = _mean(values)
    return None if result is None else float(result)


def _effect_direction(
    kind: str,
    value: float,
    higher_is_better: bool,
) -> str:
    """按效应类型把点估计翻译成方向词。"""
    if kind == "interaction":
        return (
            "positive"
            if value > 0.0
            else "negative"
            if value < 0.0
            else "zero"
        )
    improvement = value if higher_is_better else -value
    return (
        "improvement"
        if improvement > 0.0
        else "regression"
        if improvement < 0.0
        else "tie"
    )


def _build_effect_record(
    spec: tuple[str, str, str, dict[str, float]],
    cells: Mapping[str, Mapping[str, object]],
    metric: str,
    higher_is_better: bool,
    equivalence_margin: float | None,
) -> dict[str, object] | None:
    """估计单条机制效应并组装报告记录；涉格不全时返回 None。"""
    name, description, kind, coefficients = spec
    subset = {
        alias: dict(cells[alias])
        for alias in coefficients
        if isinstance(cells.get(alias), Mapping)
    }
    if len(subset) != len(coefficients):
        return None
    result = _paired_linear_effect(subset, coefficients, metric)
    effect_value = result.get("effect")
    record: dict[str, object] = {
        "effect_name": name,
        "description": description,
        "kind": kind,
        "coefficients": dict(coefficients),
        "cells": {
            alias: subset[alias].get("label") for alias in coefficients
        },
        "mean_effect": effect_value,
        "delta": effect_value,
        "paired_differences": result.get("paired_differences"),
        "paired_seeds": result.get("paired_seeds"),
        "n_pairs": result.get("n_pairs", 0),
        "se": result.get("se"),
        "df": result.get("df"),
        "t": result.get("t"),
        "p_value": result.get("p_value"),
        "test": result.get("test"),
        "randomization_p_value": result.get("randomization_p_value"),
        "randomization_method": result.get("randomization_method"),
        "leave_one_out_sign_stable": result.get(
            "leave_one_out_sign_stable"
        ),
        "aligned_seeds": bool(result.get("aligned_seeds", True)),
        "complete_seed_records": bool(
            result.get("complete_seed_records", True)
        ),
        "duplicate_seeds": result.get("duplicate_seeds", []),
    }
    reference_mean = _mean_of_cells(
        subset,
        _REFERENCE_ALIASES.get(name, ()),
        metric,
    )
    treatment_mean = _mean_of_cells(
        subset,
        _TREATMENT_ALIASES.get(name, ()),
        metric,
    )
    record["mean_baseline"] = reference_mean
    record["mean_variant"] = treatment_mean

    finite_effect = _finite_float(effect_value)
    if finite_effect is None:
        # 点估计都拿不到（缺指标/无共同种子/数值溢出）：效应从未
        # 进入检验，方向与显著性都未知，claim 标记为不可估计。
        record["direction"] = "unknown"
        record["significant"] = False
        record["claim"] = "not_estimable"
        return record
    value = float(finite_effect)
    record["direction"] = _effect_direction(
        kind, value, higher_is_better
    )
    p_value = _finite_float(result.get("p_value"))
    record["significant"] = bool(p_value is not None and p_value <= _ALPHA)
    record["claim"] = "not_significant"

    if reference_mean is not None:
        _attach_power_equivalence(
            record,
            value,
            result,
            equivalence_margin,
        )
    return record


def _finalize_effect_claims(
    effects: list[dict[str, object]],
    advisories: list[str],
    min_seeds: int,
) -> None:
    """家族校正后回填 claim 与口径告警（就地修改）。"""
    for record in effects:
        if record.get("claim") == "not_estimable":
            # 从未估出点效应：不能降级成 not_significant（那是
            # 「检验了但不显著」，这里是「根本没检验」）。
            continue
        if not record.get("significant"):
            record["claim"] = "not_significant"
        elif record.get("kind") == "interaction":
            record["claim"] = "interaction_detected"
        elif record.get("direction") == "improvement":
            record["claim"] = "supports_mechanism"
        elif record.get("direction") == "regression":
            record["claim"] = "harms_mechanism"
        if (
            record.get("significant")
            and record.get("equivalent")
            and record.get("kind") != "interaction"
        ):
            record["claim"] = "not_practically_significant"
        n_pairs = record.get("n_pairs", 0)
        if not isinstance(n_pairs, int) or isinstance(n_pairs, bool):
            n_pairs = 0
        if n_pairs < min_seeds:
            advisories.append(
                f"{record.get('description')}只有 {n_pairs} 对共同种子"
                f"（< {min_seeds}）：统计功效不足，不能据此声称"
                "机制效应显著"
            )
        if not record.get("aligned_seeds", True):
            advisories.append(
                f"{record.get('description')}的种子集合不完全对齐："
                "只在共同种子上估计，结论只覆盖该子集"
            )


def mechanism_factorial_effects(
    cells: Mapping[str, Mapping[str, object]],
    metric: str,
    equivalence_margin: float | None = None,
    min_seeds: int = _MIN_SEEDS_FOR_STATS,
) -> dict[str, object]:
    """估计机制对照自身的 2×2 因子效应。

    ``cells`` 必须包含四个单元别名：``C_off`` / ``C_on``（机制
    对照在均衡关闭/开启档）与 ``M_off`` / ``M_on``（延迟合并方案
    在同样两档）。每个单元是 ``aggregate_runs`` 产出的实验单元
    记录（含逐种子样本）。

    返回：

    - ``applicable``：四格齐全才为 True；
    - ``effects``：机制主效应、两个简单效应与交互，每条带配对
      t 检验、家族校正后的显著性、TOST 等价判定与方向；
    - ``main_effect`` / ``interaction`` / ``simple_effects``：便于
      报告层直接取用的快捷字段；
    - ``advisories``：缺格、种子不足、种子未对齐等必须点名的
      口径限制。

    缺格时不伪造效应：只给点估计与「不可检验」的说明。
    """
    advisories: list[str] = []
    report: dict[str, object] = {
        "schema": MECHANISM_FACTORIAL_SCHEMA,
        "metric": metric,
        "applicable": False,
        "effects": [],
        "advisories": advisories,
    }
    missing = [
        alias
        for alias in _REQUIRED_ALIASES
        if not isinstance(cells.get(alias), Mapping)
    ]
    if missing:
        advisories.append(
            "机制 2×2 设计缺格（"
            + ", ".join(missing)
            + "）：无法估计机制主效应与交互，"
            "逐档单因素对比仍是唯一可用的机制证据"
        )
        return report
    report["applicable"] = True

    higher_is_better = metric_higher_is_better(metric)
    effects: list[dict[str, object]] = []
    for spec in _EFFECT_SPECS:
        record = _build_effect_record(
            spec,
            cells,
            metric,
            higher_is_better,
            equivalence_margin,
        )
        if record is None:
            continue
        effects.append(record)

    # 机制因子家族单独成族做校正：主效应、两个简单效应与交互
    # 共享同一个 Holm 阈值，TOST 等价主张同口径校正。
    _apply_multiple_comparison_correction(effects)
    _finalize_effect_claims(effects, advisories, min_seeds)

    report["effects"] = effects
    report["main_effect"] = next(
        (
            record
            for record in effects
            if record.get("effect_name") == "mechanism_main"
        ),
        None,
    )
    report["interaction"] = next(
        (
            record
            for record in effects
            if record.get("effect_name")
            == "mechanism_balance_interaction"
        ),
        None,
    )
    report["simple_effects"] = [
        record
        for record in effects
        if record.get("kind") == "simple"
    ]
    return report


def mechanism_factorial_designs(
    comparable_pairs: Sequence[
        tuple[Mapping[str, object], Mapping[str, object]]
    ],
    group_keys: Sequence[str],
    metric: str,
    equivalence_margin: float | None = None,
    min_seeds: int = _MIN_SEEDS_FOR_STATS,
) -> dict[str, object]:
    """从可比单元对组装机制 2×2 设计并估计效应。

    ``comparable_pairs`` 是「延迟合并单元 / 机制对照单元」的可比
    单元对（两臂除 mode 外逐项相同）。本函数按「除 mode 与
    balance_coef 之外的分组键」把单元对归到同一上下文，再在每个
    上下文里取均衡关闭/开启两档，组成 2×2 设计。

    返回 ``applicable`` / ``designs`` / ``main_effect`` /
    ``interaction`` / ``advisories``。缺档时只报缺口，不估计效应。
    """
    context_keys = [
        key
        for key in group_keys
        if key not in ("mode", "balance_coef")
    ]
    advisories: list[str] = []
    designs: list[dict[str, object]] = []
    report: dict[str, object] = {
        "applicable": False,
        "designs": designs,
        "advisories": advisories,
    }
    if "balance_coef" not in group_keys:
        advisories.append(
            "balance_coef 不是分组因子：无法区分均衡关闭/开启档，"
            "不能估计机制主效应与交互"
        )
        return report

    designs_by_context: dict[
        tuple[object, ...],
        dict[str, tuple[Mapping[str, object], Mapping[str, object]]],
    ] = {}
    positive_balances_by_context: dict[
        tuple[object, ...],
        dict[object, float],
    ] = {}
    for delayed_cell, control_cell in comparable_pairs:
        cell_keys = delayed_cell.get("keys")
        if not isinstance(cell_keys, Mapping):
            continue
        balance = _finite_float(cell_keys.get("balance_coef"))
        if balance is None:
            continue
        level = "off" if float(balance) == 0.0 else "on"
        context = tuple(cell_keys.get(key) for key in context_keys)
        levels = designs_by_context.setdefault(context, {})
        levels[level] = (delayed_cell, control_cell)
        if float(balance) > 0.0:
            positive = positive_balances_by_context.setdefault(
                context, {}
            )
            positive[_stable_factor_key(balance)] = float(balance)

    for context, levels in designs_by_context.items():
        # 「开启臂」必须只有一个明确的均衡强度。若同一上下文里
        # 同时出现多个正 balance_coef 取值，它们都会被折叠成
        # "on" 档并用最后出现的单元对静默覆盖前面的值，主效应
        # 会混入均衡强度差异。这里宁可不估计，也不输出口径
        # 错误的数字（与全因子消融的 confounded_designs 同一口径）。
        positive_balances = positive_balances_by_context.get(context, {})
        if len(positive_balances) > 1:
            advisories.append(
                "机制对照上下文 "
                + (
                    ", ".join(
                        f"{key}={_format_factor_value(value)}"
                        for key, value in zip(
                            context_keys, context, strict=False
                        )
                    )
                    or "(无额外上下文)"
                )
                + " 出现多个正 balance_coef 取值（"
                + ", ".join(
                    format(value, "g")
                    for value in sorted(positive_balances.values())
                )
                + "）：不能把它们折叠成同一个开启臂，"
                "未估计该上下文的机制主效应/交互；"
                "请统一均衡强度后重跑"
            )
            continue
        missing_levels = [
            level for level in ("off", "on") if level not in levels
        ]
        if missing_levels:
            advisories.append(
                "机制对照缺少 "
                + ", ".join(missing_levels)
                + " 档：无法估计该上下文的机制主效应与交互"
            )
            continue
        off_pair = levels["off"]
        on_pair = levels["on"]
        cells = {
            "C_off": off_pair[1],
            "C_on": on_pair[1],
            "M_off": off_pair[0],
            "M_on": on_pair[0],
        }
        effects = mechanism_factorial_effects(
            cells,
            metric,
            equivalence_margin=equivalence_margin,
            min_seeds=min_seeds,
        )
        designs.append({
            "context": dict(zip(context_keys, context, strict=False)),
            "report": effects,
        })
        effect_advisories = effects.get("advisories")
        if isinstance(effect_advisories, list):
            advisories.extend(str(advisory) for advisory in effect_advisories)

    report["applicable"] = bool(designs)
    if designs:
        first = designs[0].get("report")
        if isinstance(first, Mapping):
            report["main_effect"] = first.get("main_effect")
            report["interaction"] = first.get("interaction")
    return report


def _classify_contrast_level(
    contrast: Mapping[str, object],
    min_seeds: int,
) -> dict[str, object]:
    """把单条逐档对比归入支持/变差/等价/无效等档位分类。"""
    n_pairs = contrast.get("n_pairs", 0)
    if not isinstance(n_pairs, int) or isinstance(n_pairs, bool):
        n_pairs = 0
    delayed_better = contrast.get("delayed_better")
    significant = bool(contrast.get("significant"))
    equivalent = bool(contrast.get("equivalent"))
    if n_pairs < min_seeds:
        classification = "insufficient_seeds"
    elif equivalent:
        classification = "equivalent"
    elif significant and delayed_better is True:
        classification = "supports"
    elif significant and delayed_better is False:
        classification = "harms"
    elif significant:
        classification = "direction_unknown"
    else:
        classification = "null"
    return {
        "cell": contrast.get("variant"),
        "baseline_cell": contrast.get("baseline"),
        "n_pairs": n_pairs,
        "delta_delayed_minus_control": contrast.get(
            "delta_delayed_minus_control"
        ),
        "p_value_holm": contrast.get("p_value_holm"),
        "significant": significant,
        "equivalent": equivalent,
        "delayed_better": delayed_better,
        "classification": classification,
    }


def _count_level_classifications(
    levels: Sequence[Mapping[str, object]],
) -> dict[str, int]:
    """按档位分类汇总计数（种子不足档不计入可检验数）。"""
    counts = {
        "n_levels": len(levels),
        "n_testable": 0,
        "n_supports": 0,
        "n_harms": 0,
        "n_equivalent": 0,
        "n_null": 0,
        "n_direction_unknown": 0,
        "n_insufficient_seeds": 0,
    }
    for level in levels:
        classification = str(level.get("classification"))
        if classification == "insufficient_seeds":
            counts["n_insufficient_seeds"] += 1
            continue
        counts["n_testable"] += 1
        if classification == "supports":
            counts["n_supports"] += 1
        elif classification == "harms":
            counts["n_harms"] += 1
        elif classification == "equivalent":
            counts["n_equivalent"] += 1
        elif classification == "null":
            counts["n_null"] += 1
        else:
            counts["n_direction_unknown"] += 1
    return counts


def _verdict_support_side(
    counts: Mapping[str, int],
    prefix: str,
    min_seeds: int,
) -> tuple[str, str] | None:
    """按支持/变差证据给判定；无方向证据时返回 None 交给等价侧。"""
    if counts["n_testable"] == 0:
        return (
            _INSUFFICIENT_SEEDS,
            prefix + f"的共同种子都不足 {min_seeds}：做不了配对检验",
        )
    if counts["n_harms"] > 0 and counts["n_supports"] == 0:
        return (
            _CONTRADICTED,
            prefix + "校正后显著更差：延迟合并机制本身没有带来收益",
        )
    if counts["n_supports"] > 0 and counts["n_harms"] > 0:
        return (
            _PARTIAL,
            prefix
            + "在不同档位上方向不一致：不能宣称延迟合并机制"
            "在所有设置下有用",
        )
    if counts["n_supports"] == counts["n_testable"]:
        untestable = counts["n_insufficient_seeds"] > 0
        return (
            _PARTIAL if untestable else _SUPPORTED,
            (
                prefix
                + "的可检验档位全部支持，但另有 "
                + f"{counts['n_insufficient_seeds']} 个档位共同种子"
                "不足：补齐种子前不能宣称机制在所有设置下有用"
            )
            if untestable
            else (prefix + "的各档单因素对比校正后显著且方向改善"),
        )
    if counts["n_supports"] > 0:
        reason = (
            prefix
            + f"只有 {counts['n_supports']}/{counts['n_testable']} 个"
            "可检验档位支持：其余档位未达校正后显著，"
            "不能宣称机制在所有设置下有用"
        )
        if counts["n_insufficient_seeds"] > 0:
            reason += (
                f"（另有 {counts['n_insufficient_seeds']} 个档位共同种子不足）"
            )
        return _PARTIAL, reason
    return None


def _verdict_equivalence_side(
    counts: Mapping[str, int],
    prefix: str,
) -> tuple[str, str]:
    """没有方向证据时按等价界覆盖度给保守的 not_supported 判定。"""
    if counts["n_equivalent"] == counts["n_testable"]:
        return (
            _NOT_SUPPORTED,
            prefix
            + "的效应全部落在预注册等价界内：统计上非零不等于"
            "有实质改善，不能宣称延迟合并机制有用",
        )
    if counts["n_equivalent"] > 0:
        return (
            _NOT_SUPPORTED,
            prefix
            + f"有 {counts['n_equivalent']} 个档位的效应落在"
            "预注册等价界内，其余档位也没有支持证据："
            "不能宣称延迟合并机制有用",
        )
    return (
        _NOT_SUPPORTED,
        prefix + "没有支持证据（未达校正后显著）",
    )


def mechanism_evidence_verdict(
    contrasts: Sequence[Mapping[str, object]],
    delayed_mode: str,
    control_mode: str,
    min_seeds: int = _MIN_SEEDS_FOR_STATS,
) -> dict[str, object]:
    """按档位一致性 + 实质等价给出机制对照的保守判定。

    每条 ``contrast`` 是逐档单因素对比的记录，需要带有：

    - ``delayed_better``：延迟合并方案相对机制对照是否更好；
    - ``significant``：家族校正后是否显著；
    - ``equivalent``：TOST 家族校正后是否落在预注册等价界内；
    - ``n_pairs``：配对检验的共同种子数。

    判定规则：

    - 没有可检验档位（共同种子都不足）→ ``insufficient_seeds``；
    - 有档位显著变差且没有档位支持 → ``contradicted``；
    - 有档位支持但也有档位变差 → ``partial``（方向不一致）；
    - 所有可检验档位都支持 → ``supported``；
    - 只有部分档位支持（其余不显著）→ ``partial``（不能宣称
      机制在所有设置下有用）；
    - 全部档位落在等价界内 → ``not_supported``（统计显著也
      不等于有实质改善）；
    - 其余情况 → ``not_supported``。

    返回 ``status`` / ``reason`` / ``counts`` / ``levels``。
    """
    levels = [
        _classify_contrast_level(contrast, min_seeds)
        for contrast in contrasts
    ]
    counts = _count_level_classifications(levels)
    prefix = (
        f"{delayed_mode} 相对机制对照 {control_mode} 的单因素对比"
    )
    outcome = _verdict_support_side(counts, prefix, min_seeds)
    if outcome is None:
        outcome = _verdict_equivalence_side(counts, prefix)
    status, reason = outcome
    return {
        "status": status,
        "reason": reason,
        "counts": counts,
        "levels": levels,
    }


def format_mechanism_factorial_summary(
    report: Mapping[str, object],
) -> str:
    """把机制因子效应报告格式化成可打印的文本。"""
    if not isinstance(report, Mapping):
        return ""
    lines: list[str] = []
    designs = report.get("designs")
    if isinstance(designs, list):
        for design in designs:
            if not isinstance(design, Mapping):
                continue
            context = design.get("context")
            label = "、".join(
                f"{key}={value}" for key, value in dict(context).items()
            ) if isinstance(context, Mapping) else ""
            sub_report = design.get("report")
            body = format_mechanism_factorial_summary(
                sub_report if isinstance(sub_report, Mapping) else {}
            )
            if label:
                lines.append(f"  [{label}]")
            lines.append(body)
    else:
        effects = report.get("effects")
        if not isinstance(effects, list) or not effects:
            lines.append("  无可用机制效应（缺格或缺共同种子）")
        else:
            for effect in effects:
                if not isinstance(effect, Mapping):
                    continue
                delta = _finite_float(effect.get("mean_effect"))
                delta_text = "n/a" if delta is None else f"{delta:+.6f}"
                p_value = _finite_float(effect.get("p_value_holm"))
                p_text = "n/a" if p_value is None else f"{p_value:.3g}"
                direction = str(effect.get("direction") or "unknown")
                lines.append(
                    f"  {effect.get('description')}: Δ={delta_text}，"
                    f"Holm p={p_text}，方向={direction}，"
                    f"n={effect.get('n_pairs')}，"
                    f"claim={effect.get('claim')}"
                )
    advisories = report.get("advisories")
    if isinstance(advisories, list):
        lines.extend(f"  [warn] {advisory}" for advisory in advisories)
    return "\n".join(line for line in lines if line)
