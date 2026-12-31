from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CARD_SCHEMA = "smelt-isr/conclusion-card/v1"
_INDEX_NAME = "index.json"
_MAX_SLUG_LENGTH = 96


def _card_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))
    slug = slug.strip("_") or "contrast"
    return slug[:_MAX_SLUG_LENGTH]


def _card_rq_map(analysis: Dict[str, object]) -> Dict[str, List[str]]:
    """mode → 研究问题标签列表（来自各运行登记的 --rq）。"""
    registry = analysis.get("hypothesis_registry")
    mapping: Dict[str, List[str]] = {}
    if not isinstance(registry, dict):
        return mapping
    cells = registry.get("cells")
    if not isinstance(cells, list):
        return mapping
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        mode = cell.get("mode")
        questions = cell.get("research_questions")
        if mode is None or not isinstance(questions, list):
            continue
        labels = [str(question) for question in questions if str(question).strip()]
        if labels:
            mapping[str(mode)] = labels
    return mapping


def _card_verdict(
    contrast: Dict[str, object],
) -> Tuple[str, str, List[str]]:
    """
    由既有判定字段合成结论卡片的机器可读裁决。

    输入全部来自 ``--compare`` 已经算好的 Holm 显著性、TOST
    等价性、脆弱性、效率与符号翻转字段；这里不做任何新的统计
    计算，只按固定决策树组合，保证卡片可以被机器复核。
    """
    caveats: List[str] = []
    significant = bool(contrast.get("significant"))
    equivalent = bool(contrast.get("equivalent"))
    fragility = contrast.get("fragility")
    fragility_verdict = (
        str(fragility.get("verdict"))
        if isinstance(fragility, dict) and fragility.get("verdict")
        else None
    )
    # 删除少量种子即失去显著性（fragile_by_deletion）与差值方向
    # 是否一致无关：direction_mixed 且脆弱的对比 verdict 不是
    # "fragile"，只看 verdict 会把它当成「未见脆弱性」的
    # supported 卡片。
    deletion_fragile = bool(isinstance(fragility, dict) and fragility.get("fragile_by_deletion"))
    cost_verdict = contrast.get("cost_verdict")
    if contrast.get("differential_missingness"):
        caveats.append("两臂缺失运行数不同：完整案例分析建立在不同运行子集上")
    power_value = _finite_float(contrast.get("power_at_effect"))
    if power_value is not None and power_value < 0.5:
        caveats.append(
            f"观测效应量自身的功效仅 {_format_finite(power_value, '.0%')}，结论对种子波动敏感"
        )
    attrition = contrast.get("attrition_bounds")
    attrition_dict = attrition if isinstance(attrition, dict) else {}
    attrition_verdict = str(attrition_dict.get("verdict") or "")
    # 与 _result_verdict 同口径：缺失/失败运行的极端赋值能把效应推到反向
    # （crosses_zero / unbounded）或符号不再稳健（sign_robust=False）时，
    # 显著结论依赖「哪些运行留下了」，不能给 supported。
    attrition_unstable = attrition_verdict in ("crosses_zero", "unbounded") or (
        attrition_dict.get("sign_robust") is False
    )
    if significant:
        if fragility_verdict == "fragile" or deletion_fragile:
            # 删除种子后显著性消失：verdict 为 fragile，或 verdict 为
            # direction_mixed 但 fragile_by_deletion 为真（两者都
            # 说明结论依赖个别种子）。
            caveat_text = (
                "删除少量种子后显著性消失（fragility=fragile）"
                if fragility_verdict == "fragile"
                else "删除少量种子后显著性消失（方向混合且脆弱：fragile_by_deletion）"
            )
            caveats.append(caveat_text)
            return (
                "significant_but_fragile",
                "统计显著但结论脆弱：显著性依赖个别随机种子，"
                "增加独立种子或调查异常运行前不得作为确证结论",
                caveats,
            )
        if fragility_verdict == "not_evaluable":
            # 脆弱性不可评估（剩余种子不足或删除子集零方差）时，
            # 「未检出脆弱性」不等于稳健显著，不能给 supported。
            caveats.append(
                "删除种子脆弱性不可评估（剩余种子不足或删除子集退化为零方差）："
                "无法确认显著性是否依赖个别种子"
            )
            return (
                "significant_fragility_not_evaluable",
                "统计显著但脆弱性不可评估：不能确认结论是否依赖个别种子，"
                "不得作为稳健显著或支持证据",
                caveats,
            )
        if attrition_unstable:
            caveats.append(_card_attrition_caveat(attrition_dict))
            return (
                "inconclusive_attrition",
                "显著但缺失/失败运行的极端赋值可改变效应方向：不能作为稳健支持证据，"
                "应先补齐缺失/失败运行（complete_runs）",
                caveats,
            )
        robust_possible = contrast.get("significant_robust_possible", True)
        randomization_significant = contrast.get("randomization_significant")
        if robust_possible is not False and randomization_significant is False:
            caveats.append("精确符号翻转检验未达显著：显著性依赖配对差值对称性假设")
            return (
                "significant_assumption_dependent",
                "统计显著但依赖分布假设：t 检验显著而符号翻转"
                "不显著，结论应与逐种子差值分布一起解读",
                caveats,
            )
        # 显著 ≠ 支持假设：方向与假设相反（verdict=regression）的
        # 对比反驳而非支持所检验的假设；TOST 判定落在预注册等价界
        # 内的显著效应没有预注册意义上的实际效应。此前两者都被
        # 写成 supported（「可作为支持证据」）。
        if contrast.get("verdict") == "regression":
            caveats.append("效应方向与假设相反（verdict=regression）")
            if cost_verdict == "dominated_regression":
                caveats.append("变体效率低于基线（cost_verdict=dominated_regression）")
                return (
                    "dominated",
                    "效果更差且效率更低：被基线帕累托支配",
                    caveats,
                )
            return (
                "significant_opposite_direction",
                "统计显著但方向与假设相反：该对比反驳而非支持所检验的假设",
                caveats,
            )
        if contrast.get("equivalent"):
            caveats.append("TOST 判定效应落在预注册等价界内")
            return (
                "significant_but_equivalent",
                "统计显著但效应落在预注册等价界内：不具有预注册意义上的"
                "实际效应，不能作为支持证据",
                caveats,
            )
        # 与 _result_verdict 的 significant_underpowered 同口径：观测效应量
        # 自身功效低于目标时，显著只能说明方向可用、强度不足，不能写成
        # 「显著且未见冲突标记：可作为支持证据」。
        if power_value is not None and power_value < _TARGET_POWER:
            caveats.append(
                f"观测效应量自身的功效 {_format_finite(power_value, '.0%')} 低于 "
                f"{_format_finite(_TARGET_POWER, '.0%')} 目标：结论方向可用，强度不足"
            )
            if cost_verdict == "gain_with_cost":
                caveats.append("变体效率低于基线（cost_verdict=gain_with_cost）")
            return (
                "significant_underpowered",
                "统计显著但功效低于目标：结论方向可用但强度不足，"
                "增加独立种子前不得作为确证支持证据",
                caveats,
            )
        code = "supported"
        text = "显著且未见脆弱性/假设冲突标记：可作为支持证据（仍受种子数与预注册口径约束）"
        if cost_verdict == "gain_with_cost":
            code = "supported_with_cost_penalty"
            text = "统计显著但效率更低：收益需与计算/时延成本一起权衡"
            caveats.append("变体效率低于基线（cost_verdict=gain_with_cost）")
        elif cost_verdict == "dominated_regression":
            code = "dominated"
            text = "效果更差且效率更低：被基线帕累托支配"
        return code, text, caveats
    if equivalent:
        return (
            "equivalent",
            "TOST 等价性通过（Holm 校正后）：支持「无实质差异」"
            "而非「未发现差异」；该主张仍以预注册等价界为条件",
            caveats,
        )
    blocker = contrast.get("equivalence_blocker")
    if blocker == "effect_exceeds_margin":
        return (
            "inconclusive_effect_exceeds_margin",
            "不显著且点估计已超出等价界：这不是种子不够，"
            "增加种子只会让「不等价」更确定；应报告效应方向并复核设计",
            caveats,
        )
    mde = contrast.get("mde_80")
    mde_text = (
        f"80% 功效 MDE={_format_finite(mde)}" if isinstance(mde, (int, float)) else "MDE 不可估"
    )
    return (
        "inconclusive_low_power",
        f"不显著且不等价：当前种子数不足以判定（{mde_text}）；"
        "「不显著」不能读成「等价」或「无差异」",
        caveats,
    )


def _card_attrition_caveat(attrition: Dict[str, object]) -> str:
    """把缺失/失败运行界（attrition_bounds）写成可复核的 caveat。"""
    parts: List[str] = []
    verdict = attrition.get("verdict")
    if verdict:
        parts.append(f"attrition_bounds={verdict}")
    missing = attrition.get("missing_runs")
    if isinstance(missing, (int, float)) and not isinstance(missing, bool):
        parts.append(f"缺失/失败运行 {int(missing)} 个")
    effect_min = _finite_float(attrition.get("effect_min"))
    effect_max = _finite_float(attrition.get("effect_max"))
    if effect_min is not None and effect_max is not None:
        parts.append(
            f"效应界 [{_format_finite(effect_min)}, {_format_finite(effect_max)}]"
        )
    if attrition.get("sign_robust") is False:
        parts.append("sign_robust=False")
    detail = "，".join(parts)
    return (
        "缺失/失败运行的极端赋值可改变效应方向"
        + (f"（{detail}）" if detail else "")
        + "：显著结论可能由「哪些运行留下了」驱动"
    )


def conclusion_card_payload(
    analysis: Dict[str, object],
    contrast: Dict[str, object],
    family: str,
    rq_map: Optional[Dict[str, List[str]]] = None,
    family_overlap: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """把单个对比与汇总分析组装成机器可读的结论卡片。

    ``family_overlap`` 非空时表示该对比同时出现在单因子与基线直接
    两个家族（同一检验只生成一张卡片）：写入卡片并在对比身份里
    标记 ``family_overlap_shared=True``，避免读者把并集家族校正后的
    唯一检验误读成独立证据。
    """
    rq_map = rq_map or {}
    baseline = str(contrast.get("baseline"))
    variant = str(contrast.get("variant"))
    # 对比两端的 mode 用于挂研究问题标签。实验单元标签在多因子
    # 对比下形如 "mode=A, balance_coef=0.02"：按第一个 "=" 切分得到
    # 的是最后一个因子，而不是模式名。优先取聚合记录的 keys["mode"]；
    # 没有对应聚合记录时再解析标签里的 mode= 片段。
    mode_by_label: Dict[str, object] = {}
    aggregates = analysis.get("aggregates")
    if isinstance(aggregates, list):
        for aggregate in aggregates:
            if not isinstance(aggregate, dict):
                continue
            keys = aggregate.get("keys")
            label = aggregate.get("label")
            if isinstance(keys, dict) and keys.get("mode") is not None and isinstance(label, str):
                mode_by_label[label] = keys["mode"]

    def _card_mode(label: str) -> str:
        if label in mode_by_label:
            return str(mode_by_label[label])
        for part in label.split(", "):
            if part.startswith("mode="):
                return part.split("=", 1)[1]
        return label.split("=", 1)[-1] if "=" in label else label

    variant_mode = _card_mode(variant)
    baseline_mode = _card_mode(baseline)
    rq_labels: List[str] = []
    for mode in (variant_mode, baseline_mode):
        rq_labels.extend(rq_map.get(mode, []))
    verdict_code, verdict_text, caveats = _card_verdict(contrast)
    interval = {
        key: contrast.get(key)
        for key in (
            "ci95_low",
            "ci95_high",
            "ci_family_adjusted_low",
            "ci_family_adjusted_high",
        )
        if contrast.get(key) is not None
    }
    fragility = contrast.get("fragility")
    attrition = contrast.get("attrition_bounds")
    attrition_summary = None
    if isinstance(attrition, dict):
        attrition_summary = {
            key: attrition.get(key)
            for key in (
                "verdict",
                "missing_runs",
                "effect_min",
                "effect_max",
                "zero_within_bounds",
                "sign_robust",
            )
            if attrition.get(key) is not None
        } or None
    card: Dict[str, object] = {
        "schema": CARD_SCHEMA,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "study": {
            "metric": analysis.get("metric"),
            "equivalence_margin": analysis.get("equivalence_margin"),
            "n_runs": analysis.get("n_runs"),
        },
        "rq": sorted(set(rq_labels)) or None,
        "contrast": {
            "family": family,
            "baseline": baseline,
            "variant": variant,
            "factor": contrast.get("factor"),
            "baseline_value": contrast.get("baseline_value"),
            "variant_value": contrast.get("variant_value"),
            **(
                {
                    "family_overlap_shared": bool(family_overlap.get("shared")),
                    "family_overlap_families": list(family_overlap.get("families") or []),
                }
                if isinstance(family_overlap, dict)
                else {}
            ),
        },
        "effect": {
            "delta": contrast.get("delta"),
            "hedges_g": contrast.get("hedges_g"),
            "hedges_gz": contrast.get("hedges_gz"),
            "cohens_dz": contrast.get("cohens_dz"),
            "direction": contrast.get("verdict"),
            "interval": interval,
        },
        "significance": {
            "test": contrast.get("test"),
            "t": contrast.get("t"),
            "df": contrast.get("df"),
            "p_value": contrast.get("p_value"),
            "p_value_holm": contrast.get("p_value_holm"),
            "holm_alpha_threshold": contrast.get("holm_alpha_threshold"),
            "significant": bool(contrast.get("significant")),
            "significant_robust": contrast.get("significant_robust"),
            "randomization_p_value_holm": contrast.get("randomization_p_value_holm"),
        },
        "equivalence": {
            "margin_relative": contrast.get("equivalence_margin"),
            "margin_abs": contrast.get("equivalence_margin_abs"),
            "tost_p_value_holm": contrast.get("tost_p_value_holm"),
            "equivalent": bool(contrast.get("equivalent")),
            "blocker": contrast.get("equivalence_blocker"),
            "margin_needed_relative": contrast.get("equivalence_margin_needed_relative"),
        },
        "power": {
            "n_pairs": contrast.get("n_pairs"),
            "n_baseline": contrast.get("n_baseline"),
            "n_variant": contrast.get("n_variant"),
            "mde_80": contrast.get("mde_80"),
            "mde_80_relative": contrast.get("mde_80_relative"),
            "power_at_effect": contrast.get("power_at_effect"),
            "seeds_to_detect": contrast.get("seeds_to_detect"),
        },
        "fragility": {
            "verdict": (fragility.get("verdict") if isinstance(fragility, dict) else None),
            "max_leave_one_out_p_value": (
                fragility.get("max_leave_one_out_p_value") if isinstance(fragility, dict) else None
            ),
            "min_seed_deletions_to_lose_significance": (
                fragility.get("min_seed_deletions_to_lose_significance")
                if isinstance(fragility, dict)
                else None
            ),
        },
        "attrition": attrition_summary,
        "cost": {
            "verdict": contrast.get("cost_verdict"),
            "ratios": (
                contrast.get("cost", {}).get("ratios")
                if isinstance(contrast.get("cost"), dict)
                else None
            ),
        },
        "verdict_code": verdict_code,
        "verdict": verdict_text,
        "caveats": caveats,
    }
    if isinstance(family_overlap, dict):
        card["family_overlap"] = dict(family_overlap)
    bayesian = analysis.get("bayesian_analysis")
    if isinstance(bayesian, dict):
        for entry in bayesian.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("baseline")) == baseline and str(entry.get("variant")) == variant:
                card["bayesian"] = {
                    key: entry.get(key)
                    for key in (
                        "available",
                        "log_bayes_factor_10",
                        "bayes_factor_10",
                        "evidence_category",
                        "posterior_prob_alternative",
                        "posterior_prob_superior",
                        "posterior_mean",
                        "posterior_hdi95_low",
                        "posterior_hdi95_high",
                        "prior",
                    )
                }
                break
        else:
            card["bayesian"] = None
    else:
        card["bayesian"] = None
    return card


def _card_markdown(card: Dict[str, object]) -> str:
    """把结论卡片渲染成简短的 Markdown 报告。"""
    contrast = card.get("contrast") or {}
    effect = card.get("effect") or {}
    significance = card.get("significance") or {}
    equivalence = card.get("equivalence") or {}
    power = card.get("power") or {}
    lines = [
        f"# 结论卡片：{contrast.get('baseline')} → {contrast.get('variant')}",
        "",
        f"- 判定指标：`{card.get('study', {}).get('metric')}`"
        f"（对比家族：{contrast.get('family')}，因子：{contrast.get('factor')}）",
        f"- 效应：Δ={_format_finite(effect.get('delta'))}，"
        f"Hedges g={_format_finite(effect.get('hedges_g'))}",
        f"- 显著性：p={_format_finite(significance.get('p_value'))}，"
        f"Holm p={_format_finite(significance.get('p_value_holm'))}，"
        f"significant={significance.get('significant')}",
        f"- 等价性：TOST Holm p={_format_finite(equivalence.get('tost_p_value_holm'))}，"
        f"equivalent={equivalence.get('equivalent')}"
        f"（等价界 ±{_format_finite(equivalence.get('margin_relative'))}）",
        f"- 功效：n={power.get('n_pairs')}，MDE80={_format_finite(power.get('mde_80'))}，"
        f"power@effect={_format_finite(power.get('power_at_effect'))}，"
        f"检出约需种子={power.get('seeds_to_detect')}",
        f"- 脆弱性：{(card.get('fragility') or {}).get('verdict')}",
    ]
    family_overlap = card.get("family_overlap")
    if isinstance(family_overlap, dict) and family_overlap.get("shared"):
        overlap_families = ", ".join(
            str(name) for name in (family_overlap.get("families") or [])
        )
        effective_size = family_overlap.get("effective_family_size")
        lines.append(
            "- 家族重叠：同一检验同时出现在 "
            + (overlap_families or "多个")
            + " 家族（family_overlap_shared=True）；家族校正按并集家族"
            + (f" m={effective_size}" if effective_size is not None else "")
            + " 统一，本卡片只生成一次，不是独立重复检验"
        )
    attrition = card.get("attrition")
    if isinstance(attrition, dict) and attrition:
        lines.append(
            f"- 缺失界（attrition）：verdict={attrition.get('verdict')}，"
            f"missing_runs={attrition.get('missing_runs')}，"
            f"effect=[{_format_finite(attrition.get('effect_min'))}, "
            f"{_format_finite(attrition.get('effect_max'))}]，"
            f"sign_robust={attrition.get('sign_robust')}"
        )
    bayesian = card.get("bayesian")
    if isinstance(bayesian, dict) and bayesian.get("available"):
        lines.append(
            f"- 贝叶斯补充：lnBF10={_format_finite(bayesian.get('log_bayes_factor_10'), '+.2f')}，"
            f"P(δ>0|D)={_format_finite(bayesian.get('posterior_prob_superior'), '.3f')}"
            f"（{bayesian.get('evidence_category')}）"
        )
    lines += [
        "",
        f"**裁决（{card.get('verdict_code')}）**：{card.get('verdict')}",
    ]
    caveats = card.get("caveats") or []
    if caveats:
        lines.append("")
        lines.append("注意事项：")
        for caveat in caveats:
            lines.append(f"- {caveat}")
    lines.append("")
    return "\n".join(lines)


def write_conclusion_cards(
    out_dir: Path,
    analysis: Dict[str, object],
) -> Dict[str, object]:
    """
    为 ``--compare`` 分析的每个唯一对比写一张结论卡片。

    落盘 ``<out_dir>/<rq>_<baseline>__to__<variant>.json`` 与同名
    ``.md``，并写 ``index.json`` 汇总裁决分布。混杂对比不生成
    卡片（无法归因），只在 index 中点名。函数只读取分析结果，
    不做新的统计计算；重复调用会覆盖同路径卡片（卡片是派生
    产物，以最后一次分析为准）。

    单因子对比与 ``--compare-baseline`` 直接对比重叠时，同一唯一
    对比只生成一张卡片（单因子家族优先，与 ``family_overlap`` /
    ``contrast_deduplication`` 同一口径），``n_cards`` /
    ``verdict_counts`` 不重复计数；卡片与 index 条目会披露
    ``family_overlap_shared`` / 并集家族规模，基线独有的对比仍按
    原命名加 ``__baseline_family`` 后缀。
    """
    from exp.part_076_comparison_family import (
        family_membership_key,
        report_unique_contrasts,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rq_map = _card_rq_map(analysis)
    metric = analysis.get("metric")
    metric_key = str(metric) if metric is not None else None
    written: List[Dict[str, object]] = []
    skipped_confounded: List[Dict[str, object]] = []
    verdict_counts: Dict[str, int] = {}
    raw_contrasts = analysis.get("contrasts")
    raw_reference = analysis.get("reference_contrasts")
    contrast_entries = (
        [entry for entry in raw_contrasts if isinstance(entry, dict)]
        if isinstance(raw_contrasts, (list, tuple))
        else []
    )
    reference_entries = (
        [entry for entry in raw_reference if isinstance(entry, dict)]
        if isinstance(raw_reference, (list, tuple))
        else []
    )
    single_factor_ids = {id(entry) for entry in contrast_entries}
    families_by_key: Dict[Tuple[object, ...], List[str]] = {}
    for family_name, entries in (
        ("single_factor", contrast_entries),
        ("baseline", reference_entries),
    ):
        for entry in entries:
            key = family_membership_key(entry, metric_key)
            if key is None:
                continue
            names = families_by_key.setdefault(key, [])
            if family_name not in names:
                names.append(family_name)
    unique_contrasts = report_unique_contrasts(analysis)
    family_overlap_report = analysis.get("family_overlap")
    overlap_report = (
        family_overlap_report if isinstance(family_overlap_report, dict) else {}
    )
    union_family_size = overlap_report.get("union_eligible_family_size")
    if isinstance(union_family_size, bool) or not isinstance(union_family_size, int):
        union_family_size = overlap_report.get("union_family_size")
        if isinstance(union_family_size, bool) or not isinstance(union_family_size, int):
            union_family_size = None
    for contrast in unique_contrasts:
        if not isinstance(contrast, dict):
            continue
        family = "single_factor" if id(contrast) in single_factor_ids else "baseline"
        key = family_membership_key(contrast, metric_key)
        overlap_families = list(families_by_key.get(key, [family])) if key is not None else [family]
        if family not in overlap_families:
            overlap_families.append(family)
        shared = len(overlap_families) > 1 or contrast.get("family_overlap_shared") is True
        family_overlap_info: Optional[Dict[str, object]] = None
        if shared:
            effective_family_size = union_family_size
            if effective_family_size is None:
                size_value = contrast.get("significance_family_size")
                effective_family_size = (
                    int(size_value)
                    if isinstance(size_value, int) and not isinstance(size_value, bool)
                    else None
                )
            family_overlap_info = {
                "families": overlap_families,
                "shared": True,
                "effective_family_size": effective_family_size,
                "note": (
                    "同一检验同时出现在单因子与基线直接两个家族：统计判定与"
                    "家族校正已按并集家族统一，本卡片只生成一次；"
                    "family_overlap_shared=True 表示该对比不是独立重复检验"
                ),
            }
        if contrast.get("confounded"):
            skipped_confounded.append(
                {
                    "family": family,
                    "baseline": contrast.get("baseline"),
                    "variant": contrast.get("variant"),
                    "differing_factors": contrast.get("differing_factors"),
                }
            )
            continue
        card = conclusion_card_payload(
            analysis,
            contrast,
            family,
            rq_map,
            family_overlap=family_overlap_info,
        )
        rq_prefix = (
            "_".join(sorted(set(card["rq"] or []))).replace("/", "-")
            if card.get("rq")
            else "rq_unspecified"
        )
        slug = _card_slug(f"{card['contrast']['baseline']}__to__{card['contrast']['variant']}")
        if family == "baseline":
            slug = f"{slug}__baseline_family"
        stem = f"{_card_slug(rq_prefix)}_{slug}"
        card_path = out_dir / f"{stem}.json"
        md_path = out_dir / f"{stem}.md"
        _atomic_write_json(card_path, card)
        md_path.write_text(_card_markdown(card), encoding="utf-8")
        verdict_code = str(card.get("verdict_code"))
        verdict_counts[verdict_code] = verdict_counts.get(verdict_code, 0) + 1
        written_entry: Dict[str, object] = {
            "family": family,
            "baseline": card["contrast"]["baseline"],
            "variant": card["contrast"]["variant"],
            "verdict_code": verdict_code,
            "json": card_path.name,
            "markdown": md_path.name,
        }
        if family_overlap_info is not None:
            written_entry["family_overlap"] = family_overlap_info
        written.append(written_entry)
    n_contrasts_input = len(contrast_entries) + len(reference_entries)
    n_duplicates_skipped = max(0, n_contrasts_input - len(unique_contrasts))
    index = {
        "schema": "smelt-isr/conclusion-card-index/v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "metric": metric,
        "equivalence_margin": analysis.get("equivalence_margin"),
        "n_cards": len(written),
        "n_unique_contrasts": len(unique_contrasts),
        "n_contrasts_input": n_contrasts_input,
        "n_duplicate_contrasts_skipped": n_duplicates_skipped,
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "cards": written,
        "skipped_confounded": skipped_confounded,
        "note": (
            "结论卡片由 --compare 的既有判定字段自动合成，"
            "verdict 供排序与归档使用，不替代人工审阅；"
            "单因子与基线直接家族重叠时同一唯一对比只生成一张卡片"
            "（family_overlap_shared=True，n_cards/verdict_counts 不重复计数）；"
            "significant_but_fragile / significant_underpowered / "
            "inconclusive_*（含 inconclusive_attrition：需补齐缺失/失败运行）"
            " 的正确反应是增加独立种子、补齐运行或复核设计，"
            "不是反复换种子直到显著"
        ),
    }
    index_path = out_dir / _INDEX_NAME
    _atomic_write_json(index_path, index)
    return {
        "out_dir": str(out_dir),
        "n_cards": len(written),
        "n_unique_contrasts": len(unique_contrasts),
        "n_duplicate_contrasts_skipped": n_duplicates_skipped,
        "index_path": str(index_path),
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "cards": written,
        "skipped_confounded": skipped_confounded,
        "index_sha256": _sha256_file(index_path),
    }
