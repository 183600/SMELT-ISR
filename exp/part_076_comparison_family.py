from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ._helpers import _finite_float, _json_safe, inference_p_value
from .part_022_comparison_protocol import _SIGNIFICANCE_LEVEL
from .part_026_equivalence import _finite_probability

_FAMILY_REGISTRY: Dict[str, Dict[str, object]] = {}


def _family_id(
    members: List[Dict[str, object]],
    *,
    name: str = "",
    correction: str = "holm",
    alpha: Optional[float] = None,
) -> str:
    """按家族级属性与成员的 cells 对/指标/因子算稳定指纹，用于重复注册去重。

    指纹必须包含 name/correction/alpha：只按成员算时，「同一批成员、
    不同家族名或校正方式/alpha」的两个家族会得到同一个 family_id，
    后声明的家族覆盖进程级登记表里的前一个，``summarize_comparison_families``
    也会把两个家族读成同一份校正结果（T4 审计的低严重度发现）。
    """
    family_alpha = _SIGNIFICANCE_LEVEL if alpha is None else float(alpha)
    payload: List[str] = [
        f"name:{name}",
        f"correction:{correction}",
        f"alpha:{family_alpha!r}",
    ]
    for member in members:
        cells = member.get("cells")
        if isinstance(cells, (list, tuple)) and len(cells) == 2:
            a, b = str(cells[0]), str(cells[1])
            payload.append(f"cells:{min(a, b)}|{max(a, b)}")
        payload.append(f"metric:{member.get('metric')}")
        payload.append(f"factor:{member.get('factor')}")
    payload.sort()
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _member_p_value(member: Dict[str, object]) -> Optional[float]:
    """成员的判定用 p 值：参数检验不可用时退回符号翻转检验口径。

    与 ``_apply_multiple_comparison_correction`` 同口径：推断 p 值还
    必须有限且落在 [0, 1]，损坏/越界的记录不算可校正检验，也不
    计入家族规模。
    """
    value, _source = inference_p_value(member)
    return _finite_probability(value)


def declare_comparison_family(
    name: str,
    members: List[Dict[str, object]],
    *,
    correction: str = "holm",
    alpha: Optional[float] = None,
    description: str = "",
) -> Dict[str, object]:
    """
    显式声明一个对比家族。

    家族是多重比较校正的边界：同一家族内的全部检验共享 Holm/BH
    校正，未执行的检验（种子不足、缺指标、混杂对比）不参与
    家族计数。声明之后，任意把同一对比同时放入两个家族会被
    check_family_overlap 点名，防止「分家族校正」绕过多重比较
    惩罚或重复计算同一检验。

    参数：
    - name：家族名称，如 "RQ1_单因子对比" / "compare_baseline_direct" / "机制对照家族"。
    - members：对比记录列表（来自 factor_contrasts / compare_cells_to_baseline / 机制对照对比）。
    - correction："holm"（FWER，默认，保守）或 "bh"（FDR）。
    - alpha：显著性水平，缺省 0.05。
    - description：人类可读的家族用途说明，写入报告。

    返回家族记录，包含 family_id（成员指纹）、n（成员数）、eligible（可校正成员数）、
    correction、alpha、status="declared"，成员不在此函数内被校正，
    校正由 apply_family_correction 统一执行。
    """
    if correction not in ("holm", "bh"):
        raise ValueError(f"不支持的多重比较校正方式: {correction!r}，可用: holm / bh")
    if alpha is None:
        alpha = _SIGNIFICANCE_LEVEL
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 之间，得到: {alpha!r}")

    eligible = [m for m in members if _member_p_value(m) is not None]
    family = {
        "name": str(name),
        "family_id": _family_id(
            members,
            name=str(name),
            correction=correction,
            alpha=alpha,
        ),
        "correction": correction,
        "alpha": alpha,
        "description": str(description),
        "n_members": len(members),
        "n_eligible": len(eligible),
        "status": "declared",
        "members": [_json_safe(dict(m)) for m in members],
        "corrected": [],
    }
    _FAMILY_REGISTRY[family["family_id"]] = family
    return family


def get_family_registry() -> Dict[str, Dict[str, object]]:
    """返回已声明的全部对比家族（按 family_id 索引），只读副本。"""
    return {fid: _json_safe(dict(fam)) for fid, fam in _FAMILY_REGISTRY.items()}


def reset_family_registry() -> int:
    """清空已声明的对比家族，返回被清掉的家族数。

    家族登记是进程级状态：同一进程里做多次独立分析（例如批量
    重算或测试）时，上一次分析的家族会留在登记里，让
    ``get_family_registry`` 混入无关记录。独立分析开始前调用它
    可以把状态收敛到本次分析。
    """
    count = len(_FAMILY_REGISTRY)
    _FAMILY_REGISTRY.clear()
    return count


def _sync_family_dependent_verdicts(
    contrast: Dict[str, object],
    significant: bool,
    *,
    correction: str,
    alpha: float,
    family_alpha: float,
) -> None:
    """把依赖显著性判定的派生结论同步到家族校正后的判定。

    规则与 _apply_multiple_comparison_correction 相同：效率权衡结论
    （cost_verdict）按最终显著性重算；脆弱性只在最终显著时保留
    判定，否则降级为 not_significant；稳健显著与等价主张都按家族
    自己的 alpha 与校正方式判定。此前这里只改写 ``significant``，
    家族 alpha 或规模把显著性翻转为 False 后，成员仍带着先前隐式
    校正留下的 gain_balanced / fragile / significant_robust=True。
    """
    from .part_024_window_comparison import _paired_result_fragility
    from .part_027_aggregation import _cost_verdict_from_ratios

    cost = contrast.get("cost")
    if isinstance(cost, dict):
        ratios = cost.get("ratios")
        low_confidence_timing: List[str] = []
        for key in ("timing_noise_fields", "unverifiable_timing_fields"):
            fields = cost.get(key)
            if isinstance(fields, list):
                low_confidence_timing.extend(str(field) for field in fields)
        overflow_fields = cost.get("ratio_overflow_fields")
        contrast["cost_verdict"] = _cost_verdict_from_ratios(
            ratios if isinstance(ratios, dict) else {},
            str(contrast.get("verdict")),
            significant,
            noisy_timing_fields=low_confidence_timing or None,
            ratio_overflow_fields=overflow_fields if isinstance(overflow_fields, list) else None,
        )

    paired_values = contrast.get("paired_differences")
    if isinstance(paired_values, list):
        if significant:
            contrast["fragility"] = _paired_result_fragility(
                paired_values,
                contrast.get("paired_seeds"),
                alpha=alpha,
            )
        else:
            fragility = contrast.get("fragility")
            if isinstance(fragility, dict):
                fragility = dict(fragility)
                if fragility.get("available") and fragility.get("verdict") != "not_significant":
                    fragility["verdict"] = "not_significant"
                    fragility["holm_step_down_valid"] = False
                    fragility["note"] = (
                        str(fragility.get("note", ""))
                        + " 该对比未通过家族校正后的最终显著性判定，"
                        "脆弱性结论降级为 not_significant。"
                    )
                contrast["fragility"] = fragility

    randomization_p = _finite_float(
        contrast.get("randomization_p_value_bh" if correction == "bh" else "randomization_p_value_holm")
    )
    if randomization_p is not None:
        contrast["randomization_significant"] = bool(randomization_p <= family_alpha)
    contrast["significant_robust"] = bool(significant and contrast.get("randomization_significant"))

    tost_p = _finite_float(contrast.get("tost_p_value_bh" if correction == "bh" else "tost_p_value_holm"))
    if tost_p is not None:
        if "equivalent_raw" not in contrast:
            contrast["equivalent_raw"] = bool(contrast.get("equivalent"))
        contrast["equivalent"] = bool(tost_p <= family_alpha)
    elif not significant:
        # 没有可校正的 TOST p 值时，等价主张不能独立于显著性残留。
        contrast["equivalent"] = False


def apply_family_correction(family: Dict[str, object]) -> Dict[str, object]:
    """
    对已声明家族内的全部可校正检验做 Holm / BH 多重比较校正，并把
    family_name / family_size / holm_alpha_threshold 写回每个成员。

    行为与 _apply_multiple_comparison_correction 一致：仅对 p_value
    非空的成员校正；校正后的 ``significant`` 按家族声明的校正方式
    判定——``holm`` 用 Holm 校正 p（FWER），``bh`` 用 BH 校正 p
    （FDR，alpha 即 q 水平）——两种校正值都随成员落盘，保留
    significant_raw 供追溯；把 family_size 记为本家族的合格检验数，
    供功效/MDE 补算使用，避免「一边用校正后判定、一边用未校正
    功效」高估可判定性；功效量按家族自己的 alpha 计算。
    """
    from .part_026_equivalence import _holm_bonferroni, _benjamini_hochberg, _holm_rank_thresholds
    from .part_025_statistics import _attach_family_power

    fid = str(family.get("family_id"))
    if fid not in _FAMILY_REGISTRY:
        raise ValueError(f"未登记的对比家族: {fid}")

    members = family.get("members", [])
    eligible = [m for m in members if _member_p_value(m) is not None]
    p_values = [float(_member_p_value(m)) for m in eligible]
    holm_values = _holm_bonferroni(p_values)
    bh_values = _benjamini_hochberg(p_values)

    correction = str(family.get("correction") or "holm")
    if correction not in ("holm", "bh"):
        raise ValueError(f"不支持的多重比较校正方式: {correction!r}，可用: holm / bh")
    family_alpha = _finite_float(family.get("alpha"))
    if family_alpha is None or not 0.0 < family_alpha < 1.0:
        raise ValueError(f"家族 alpha 必须在 (0, 1) 之间，得到: {family.get('alpha')!r}")
    # Holm 逐步阈值必须按家族自己声明的 alpha 计算：沿用全局默认
    # 0.05 会把 alpha=0.01 家族的阈值记成 0.05/m，下方按该阈值
    # 重算的脆弱性判定（_sync_family_dependent_verdicts）也随之偏松。
    holm_thresholds = _holm_rank_thresholds(p_values, alpha=family_alpha)

    corrected_members = []
    for member, holm_p, bh_p, holm_threshold in zip(
        eligible, holm_values, bh_values, holm_thresholds
    ):
        corrected_member = _json_safe(dict(member))
        corrected_member["family_name"] = str(family.get("name"))
        corrected_member["family_id"] = fid
        corrected_member["family_size"] = len(eligible)
        corrected_member["family_correction"] = correction
        corrected_member["holm_alpha_threshold"] = holm_threshold
        if "significant_raw" not in corrected_member:
            corrected_member["significant_raw"] = bool(corrected_member.get("significant"))
        # 显著性按家族选定的校正方式判定：声明 "bh" 的家族不能仍以
        # Holm 校正 p 为准，否则 correction="bh" 只是记录、不起作用。
        selected_p = bh_p if correction == "bh" else holm_p
        now_significant = bool(selected_p is not None and float(selected_p) <= family_alpha)
        corrected_member["significant"] = now_significant
        corrected_member["p_value_holm"] = holm_p
        corrected_member["p_value_bh"] = bh_p
        # 功效量（MDE/功效/所需种子数/所需等价界）按家族自己的
        # alpha 计算，与上面的判定同口径。
        _attach_family_power(corrected_member, len(eligible), family_alpha)
        _sync_family_dependent_verdicts(
            corrected_member,
            now_significant,
            correction=correction,
            alpha=holm_threshold if correction == "holm" and holm_threshold is not None else family_alpha,
            family_alpha=family_alpha,
        )
        corrected_members.append(corrected_member)

    family_copy = _json_safe(dict(family))
    family_copy["status"] = "corrected"
    family_copy["corrected"] = corrected_members
    _FAMILY_REGISTRY[fid] = family_copy
    return family_copy


def cells_key(contrast: Dict[str, object]) -> Optional[Tuple[str, str]]:
    """把一个对比记录归约为无序的 (cells[0], cells[1]) 键，用于跨家族重复检测。"""
    cells = contrast.get("cells")
    if isinstance(cells, (list, tuple)) and len(cells) == 2:
        return tuple(sorted((str(cells[0]), str(cells[1]))))
    return None


def check_family_overlap(families: List[Dict[str, object]]) -> Dict[str, object]:
    """
    检查多个家族之间是否重复包含同一对比（同一 cells 对）。

    同一对比出现在两个以上家族时，分家族校正会低估真实的多重
    比较负担：该对比被多次「免费」检验，FWER 会被悄悄抬高。
    返回重复细节，供报告中标记 [family-overlap] 并建议合并家族
    或剔除重复成员。
    """
    cell_to_families: Dict[Tuple[str, str], List[str]] = {}
    for fam in families:
        fam_name = str(fam.get("name"))
        for member in fam.get("members", []):
            key = cells_key(member)
            if key is None:
                continue
            cell_to_families.setdefault(key, []).append(fam_name)

    overlaps = []
    for key, fam_names in cell_to_families.items():
        unique = []
        for n in fam_names:
            if n not in unique:
                unique.append(n)
        if len(unique) > 1:
            overlaps.append(
                {
                    "cells": list(key),
                    "families": unique,
                    "n_families": len(unique),
                }
            )

    return {
        "has_overlap": bool(overlaps),
        "overlaps": overlaps,
        "note": (
            "同一 cells 对出现在多个对比家族时，分家族 Holm/BH 校正会"
            "低估多重比较惩罚；建议把重复对比并入一个家族，或"
            "在报告中以最大家族尺寸重新校正。"
        ),
    }


def _overlap_factor_identity(contrast: Dict[str, object]) -> Optional[str]:
    """去重身份里的因子部分。

    普通对比取 ``factor``；混杂对比在单因子家族里只写
    ``differing_factors``（没有 factor），在基线家族里则写
    ``factor="mode"``；按差异因子集合归一，同一混杂配对的两种
    表示才会得到同一个去重身份。
    """
    factor = contrast.get("factor")
    differing = contrast.get("differing_factors")
    differing_keys = (
        "+".join(sorted(str(item) for item in differing))
        if isinstance(differing, (list, tuple)) and differing
        else None
    )
    if contrast.get("confounded") and differing_keys is not None:
        return differing_keys
    if factor is not None:
        return str(factor)
    return differing_keys


def family_membership_key(
    contrast: Dict[str, object],
    metric: Optional[str] = None,
) -> Optional[Tuple[object, ...]]:
    """对比在多个检验家族之间的去重身份键。

    键 = 无序 ``(baseline, variant)`` + 因子（或 design/effect_name）+
    指标。单因子对比与 ``--compare-baseline`` 直接对比可能把同一假设
    以相反方向各记一次（如 ``A→B`` 与 ``B→A``）：两边的 p 值相同、
    方向相反，按无序臂对归并，保留先出现的记录（分析流程里单因子
    家族优先）。全因子消融效应没有 baseline/variant，用 design +
    effect_name 作为身份。

    返回 None 表示缺少任何可识别身份（无法安全去重，调用方应原样保留）。
    """
    baseline = contrast.get("baseline")
    variant = contrast.get("variant")
    arm_labels = [str(value) for value in (baseline, variant) if value is not None]
    if len(arm_labels) == 2:
        pair: Optional[Tuple[str, str]] = (min(arm_labels), max(arm_labels))
    elif len(arm_labels) == 1:
        pair = (arm_labels[0], "")
    else:
        pair = cells_key(contrast)
    factor = _overlap_factor_identity(contrast)
    design = contrast.get("design")
    effect_name = contrast.get("effect_name")
    contrast_metric = contrast.get("metric")
    metric_value = (
        str(contrast_metric)
        if contrast_metric is not None
        else (str(metric) if metric is not None else None)
    )
    if pair is None and factor is None and design is None and effect_name is None:
        return None
    return (
        pair,
        factor,
        str(design) if design is not None else None,
        str(effect_name) if effect_name is not None else None,
        metric_value,
    )


def deduplicate_family_members(
    contrasts: Sequence[Dict[str, object]],
    reference: Sequence[Dict[str, object]],
    *,
    metric: Optional[str] = None,
) -> Dict[str, object]:
    """按 ``family_membership_key`` 对单因子与基线直接两个家族去重。

    先遍历单因子对比（``contrasts``）再遍历基线直接对比
    （``reference``），同一身份只保留第一次出现的成员，避免同一假设
    进入元分析/脆弱性/裁决时被当成两个独立研究。返回：

    - ``unique``：去重后的成员列表（保留原对象引用）；
    - ``duplicates``：被跳过的成员描述（JSON 安全）；
    - ``duplicate_pairs``：``(保留家族, 保留成员, 重复成员)`` 三元组，
      供调用方把重复成员同步到统一的家族校正判定；
    - ``n_duplicates_skipped``：被跳过的成员数。
    """
    unique: List[Dict[str, object]] = []
    seen: Dict[Tuple[object, ...], Tuple[str, Dict[str, object]]] = {}
    duplicates: List[Dict[str, object]] = []
    duplicate_pairs: List[Tuple[str, Dict[str, object], Dict[str, object]]] = []
    for family_name, entries in (("single_factor", contrasts), ("baseline", reference)):
        for contrast in entries:
            if not isinstance(contrast, dict):
                continue
            key = family_membership_key(contrast, metric)
            if key is not None and key in seen:
                kept_family, kept = seen[key]
                cells = cells_key(contrast)
                duplicates.append(
                    {
                        "family": family_name,
                        "kept_family": kept_family,
                        "baseline": contrast.get("baseline"),
                        "variant": contrast.get("variant"),
                        "factor": contrast.get("factor"),
                        "cells": list(cells) if cells is not None else None,
                    }
                )
                duplicate_pairs.append((kept_family, kept, contrast))
                continue
            unique.append(contrast)
            if key is not None:
                seen[key] = (family_name, contrast)
    return {
        "unique": unique,
        "duplicates": duplicates,
        "duplicate_pairs": duplicate_pairs,
        "n_duplicates_skipped": len(duplicates),
    }


def report_unique_contrasts(analysis: Mapping[str, object]) -> List[Dict[str, object]]:
    """从对比分析报告/结果中取出去重后的唯一对比列表。

    去重身份与 ``--compare`` 写入报告的 ``family_overlap`` /
    ``contrast_deduplication`` 完全一致：``family_membership_key``
    按无序 ``(baseline, variant)``/cells + factor/design/effect_name +
    metric 归并，单因子家族优先、基线重复成员跳过。重复成员若带有
    ``family_overlap_shared=True`` 标记也会被排除（兼容旧报告或
    手工构造报告）。

    ``analysis`` 可以是 ``print_comparison_analysis`` 的返回值，也可以
    是从 JSON 读回的 ``comparison_analysis.json``。缺失/损坏的
    ``contrasts`` 或 ``reference_contrasts`` 按空序列处理；缺少可识别
    身份的条目原样保留，避免在无法判断时误删证据。
    """
    contrast_entries = analysis.get("contrasts")
    reference_entries = analysis.get("reference_contrasts")
    contrast_list = (
        [entry for entry in contrast_entries if isinstance(entry, dict)]
        if isinstance(contrast_entries, (list, tuple))
        else []
    )
    reference_list = (
        [entry for entry in reference_entries if isinstance(entry, dict)]
        if isinstance(reference_entries, (list, tuple))
        else []
    )
    raw_metric = analysis.get("metric")
    metric = str(raw_metric) if raw_metric is not None else None

    unique: List[Dict[str, object]] = []
    seen: set = set()
    for family_name, entries in (("single_factor", contrast_list), ("baseline", reference_list)):
        for contrast in entries:
            if family_name == "baseline" and contrast.get("family_overlap_shared") is True:
                # 分析流程已明确标记该基线直接对比是单因子对比的重复
                # 成员：即使去重身份因旧报告/手工编辑缺失也不重复计数。
                continue
            key = family_membership_key(contrast, metric)
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            unique.append(contrast)
    return unique


# 家族校正后依赖家族规模/校正方式的字段：重复成员必须与首个成员
# 共享这些判定，否则同一报告里同一假设会出现两套 Holm/BH/TOST
# 结论与功效口径（T4-F1）。
_FAMILY_DEPENDENT_FIELDS: Tuple[str, ...] = (
    "p_value_holm",
    "p_value_bh",
    "p_value_correction_basis",
    "p_value_source",
    "significant",
    "holm_alpha_threshold",
    "significance_family_size",
    "alpha_bonferroni",
    "mde_80_bonferroni",
    "power_at_effect_bonferroni",
    "seeds_to_detect_bonferroni",
    "seeds_to_detect_design",
    "equivalence_margin_needed_bonferroni",
    "equivalence_margin_needed_bonferroni_relative",
    "tost_p_value_holm",
    "tost_p_value_bh",
    "equivalent",
    "randomization_p_value_holm",
    "randomization_p_value_bh",
    "randomization_significant",
    "significant_robust",
)

# 家族校正后的 Bonferroni 同时区间字段：方向敏感（区间围绕目标
# 记录自己的 delta），同步时按目标 delta/se 与共享的临界值重算。
_FAMILY_INTERVAL_FIELDS: Tuple[str, ...] = (
    "ci_family_adjusted_low",
    "ci_family_adjusted_high",
    "ci_family_adjusted_alpha",
    "ci_family_adjusted_family_size",
    "ci_family_adjusted_critical",
    "ci_family_adjusted_method",
    "ci_family_adjusted_excludes_zero",
    "ci_family_adjusted_decision_consistent",
    "ci_family_adjusted_note",
)


def _synchronize_shared_family_member(
    target: Dict[str, object],
    source: Dict[str, object],
    *,
    source_family: str,
    family_size: int,
    threshold: Optional[float],
) -> None:
    """把并集家族的校正判定同步到重复成员（原地更新）。

    ``source`` 是并集家族校正后的首个成员（单因子对比优先），
    ``target`` 是同一检验在另一个家族里的重复记录（如基线直接
    对比）。家族相关字段从 ``source`` 复制；方向敏感字段（配对
    差值符号、fragility 的 n_positive/n_negative、delta）保留
    ``target`` 自己的方向，脆弱性用同一家族阈值在 ``target`` 的
    ``paired_differences`` 上重算，避免 A→B 与 B→A 的方向/符号
    不一致。
    """
    from .part_024_window_comparison import _paired_result_fragility

    for field in _FAMILY_DEPENDENT_FIELDS:
        if field in source:
            target[field] = source[field]
        elif field in target:
            target.pop(field, None)

    # 效率权衡结论依赖效应方向与最终显著性：按目标记录自己的
    # verdict 与共享显著性重算，避免把源方向（如 A→B 改善）的
    # 结论照搬到反方向的重复记录（B→A 变差）。
    cost = target.get("cost")
    if isinstance(cost, dict):
        from .part_027_aggregation import _cost_verdict_from_ratios

        ratios = cost.get("ratios")
        low_confidence_timing: List[str] = []
        for key in ("timing_noise_fields", "unverifiable_timing_fields"):
            fields = cost.get(key)
            if isinstance(fields, list):
                low_confidence_timing.extend(str(field) for field in fields)
        overflow_fields = cost.get("ratio_overflow_fields")
        target["cost_verdict"] = _cost_verdict_from_ratios(
            ratios if isinstance(ratios, dict) else {},
            str(target.get("verdict")),
            bool(target.get("significant")),
            noisy_timing_fields=low_confidence_timing or None,
            ratio_overflow_fields=(
                overflow_fields if isinstance(overflow_fields, list) else None
            ),
        )
    elif "cost_verdict" in source:
        target["cost_verdict"] = source["cost_verdict"]
    elif "cost_verdict" in target:
        target.pop("cost_verdict", None)

    # 家族校正后的同时区间同样按目标方向重算（共享临界值/方法），
    # 否则反方向重复记录会拿到围绕源 delta 的区间。
    target_effect = _finite_float(target.get("delta"))
    if target_effect is None:
        target_effect = _finite_float(target.get("effect"))
    if target_effect is None:
        target_effect = _finite_float(target.get("mean_effect"))
    target_se = _finite_float(target.get("se"))
    critical = _finite_float(source.get("ci_family_adjusted_critical"))
    interval_low: Optional[float] = None
    interval_high: Optional[float] = None
    if (
        critical is not None
        and target_effect is not None
        and target_se is not None
        and target_se > 0.0
    ):
        candidate_low = target_effect - critical * target_se
        candidate_high = target_effect + critical * target_se
        if (
            _finite_float(candidate_low) is not None
            and _finite_float(candidate_high) is not None
        ):
            interval_low = candidate_low
            interval_high = candidate_high
    if interval_low is not None and interval_high is not None:
        excludes_zero = bool(interval_low > 0.0 or interval_high < 0.0)
        target["ci_family_adjusted_low"] = interval_low
        target["ci_family_adjusted_high"] = interval_high
        target["ci_family_adjusted_excludes_zero"] = excludes_zero
        target["ci_family_adjusted_decision_consistent"] = bool(
            (not excludes_zero) or bool(target.get("significant"))
        )
        for field in (
            "ci_family_adjusted_alpha",
            "ci_family_adjusted_family_size",
            "ci_family_adjusted_critical",
            "ci_family_adjusted_method",
            "ci_family_adjusted_note",
        ):
            if field in source:
                target[field] = source[field]
            elif field in target:
                target.pop(field, None)
    else:
        for field in _FAMILY_INTERVAL_FIELDS:
            if field in source:
                target[field] = source[field]
            elif field in target:
                target.pop(field, None)

    paired_values = target.get("paired_differences")
    source_fragility = source.get("fragility")
    if isinstance(paired_values, list):
        fragility = _paired_result_fragility(
            paired_values,
            target.get("paired_seeds"),
            alpha=threshold if threshold is not None else _SIGNIFICANCE_LEVEL,
        )
        if (
            not bool(target.get("significant"))
            and fragility.get("available")
            and fragility.get("verdict") != "not_significant"
        ):
            fragility = dict(fragility)
            fragility["verdict"] = "not_significant"
            fragility["holm_step_down_valid"] = False
            fragility["note"] = (
                str(fragility.get("note", ""))
                + " 该对比未通过家族校正后的最终显著性判定，"
                "脆弱性结论降级为 not_significant。"
            )
        target["fragility"] = fragility
    elif isinstance(source_fragility, dict):
        target["fragility"] = _json_safe(dict(source_fragility))
    elif "fragility" in target:
        target.pop("fragility", None)

    # 显式标记：该记录不是独立检验，其家族校正结果与 source_family
    # 的首个成员共享（报告读者据此理解 family_size 为何大于本家族成员数）。
    target["family_overlap_shared"] = True
    target["family_overlap_source_family"] = str(source_family)
    target["family_overlap_effective_family_size"] = int(family_size)


def reconcile_overlapping_families(
    contrasts: Sequence[Dict[str, object]],
    reference: Sequence[Dict[str, object]],
    *,
    metric: Optional[str] = None,
) -> Dict[str, object]:
    """检测单因子与基线直接两个检验家族的重叠，并用并集家族统一校正。

    背景（T4-F1 / T6-1）：默认 ``--compare-factors`` 含 ``mode`` 时，
    ``factor_contrasts`` 已计算全部单因子两两对比；自动采用的预注册
    基线又驱动 ``compare_cells_to_baseline`` 再算一遍基线与各臂的
    直接对比。两处原本各自按更小的家族规模做 Holm 校正，同一对比
    在同一报告里会既显著又不显著；扩展分析把它当两个研究重复计入。

    本函数：

    1. 用 ``check_family_overlap`` 按无序 cells 对检测重叠；
    2. 用 ``deduplicate_family_members`` 按无序 (baseline, variant) +
       因子/design/effect_name 去重，保留先出现者（单因子家族优先）；
    3. 存在重复时，对并集唯一成员重新执行一次多重比较校正，使两个
       家族的所有成员共享同一 Holm/BH/TOST/功效口径；重复成员再同步
       首个成员的家族校正判定（``family_overlap_shared=True``）；
    4. 返回 JSON 安全的 ``family_overlap`` 诊断块、去重后的成员列表
       与重复成员对，供分析流程后续统一使用。
    """
    from .part_028_contrasts import _apply_multiple_comparison_correction

    contrast_members = [member for member in contrasts if isinstance(member, dict)]
    reference_members = [member for member in reference if isinstance(member, dict)]
    overlap = check_family_overlap(
        [
            {"name": "single_factor", "members": contrast_members},
            {"name": "baseline", "members": reference_members},
        ]
    )
    dedup = deduplicate_family_members(contrast_members, reference_members, metric=metric)
    unique = dedup["unique"]
    duplicate_pairs = dedup["duplicate_pairs"]
    reconciled = bool(duplicate_pairs)
    union_family_size: Optional[int] = None
    union_eligible_family_size: Optional[int] = None
    if reconciled:
        # 并集家族 = 单因子全部成员 + 基线家族里未重复的成员。重复成员
        # 不再参与一次独立检验，因此不重复计入家族规模。
        _apply_multiple_comparison_correction(unique)
        union_family_size = len(unique)
        union_eligible_family_size = sum(
            1 for member in unique if _member_p_value(member) is not None
        )
        for source_family, kept, duplicate in duplicate_pairs:
            threshold = _finite_float(kept.get("holm_alpha_threshold"))
            if threshold is None:
                threshold = _finite_float(kept.get("alpha_bonferroni"))
            _synchronize_shared_family_member(
                duplicate,
                kept,
                source_family=source_family,
                family_size=union_eligible_family_size,
                threshold=threshold,
            )
    has_overlap = bool(overlap.get("has_overlap") or duplicate_pairs)
    if reconciled:
        note = (
            "同一检验同时出现在单因子与基线直接两个家族：已按并集家族规模"
            f" m={union_eligible_family_size} 统一重算，重复的基线直接对比"
            "复用单因子家族的 Holm/BH、TOST 等价性与功效口径"
            "（family_overlap_shared=True），不再各自按更小家族校正"
        )
    elif has_overlap:
        note = str(overlap.get("note"))
    else:
        note = "单因子对比与基线直接对比未发现重叠成员"
    report = {
        "schema": "smelt-isr/family-overlap/v1",
        "metric": metric,
        "has_overlap": has_overlap,
        "overlap_detected_by_cells": bool(overlap.get("has_overlap")),
        "overlaps": overlap.get("overlaps", []),
        "n_duplicate_contrasts_skipped": int(dedup["n_duplicates_skipped"]),
        "duplicates_skipped": dedup["duplicates"],
        "reconciled": reconciled,
        "single_factor_family_size": len(contrast_members),
        "baseline_family_size": len(reference_members),
        "union_family_size": union_family_size,
        "union_eligible_family_size": union_eligible_family_size,
        "note": note,
    }
    return {
        "unique": unique,
        "duplicates": dedup["duplicates"],
        "duplicate_pairs": duplicate_pairs,
        "family_overlap": _json_safe(report),
    }


def summarize_comparison_families(families: List[Dict[str, object]]) -> Dict[str, object]:
    """汇总每个家族的规模、校正方式、alpha、合格检验数与已校正成员数。"""
    summary = []
    for fam in families:
        fid = str(fam.get("family_id"))
        registry_entry = _FAMILY_REGISTRY.get(fid, fam)
        corrected = registry_entry.get("corrected", [])
        n_significant = sum(1 for m in corrected if bool(m.get("significant")))
        summary.append(
            {
                "name": str(fam.get("name")),
                "family_id": fid,
                "correction": str(fam.get("correction")),
                "alpha": float(fam.get("alpha", _SIGNIFICANCE_LEVEL)),
                "n_members": int(fam.get("n_members", 0)),
                "n_eligible": int(fam.get("n_eligible", 0)),
                "n_corrected": len(corrected),
                "n_significant": n_significant,
                "status": str(fam.get("status")),
                "description": str(fam.get("description", "")),
            }
        )
    return {
        "families": summary,
        "n_families": len(summary),
        "total_eligible": sum(s["n_eligible"] for s in summary),
        "total_significant": sum(s["n_significant"] for s in summary),
    }


def report_comparison_family_bounds(
    contrasts: List[Dict[str, object]],
    family_name: str,
    *,
    alpha: Optional[float] = None,
) -> Dict[str, object]:
    """
    便捷入口：把一组对比当作一个家族声明并立即校正，返回带家族边界
    元信息的校正后对比列表，可直接替代隐式的「把全部对比塞进一次
    _apply_multiple_comparison_correction」的做法，使多重比较的家族
    边界可审计、可追溯。
    """
    family = declare_comparison_family(
        family_name,
        contrasts,
        alpha=alpha,
        description="由 report_comparison_family_bounds 自动声明的对比家族",
    )
    corrected_family = apply_family_correction(family)
    return {
        "family": _json_safe(
            {
                "name": corrected_family.get("name"),
                "family_id": corrected_family.get("family_id"),
                "correction": corrected_family.get("correction"),
                "alpha": corrected_family.get("alpha"),
                "n_members": corrected_family.get("n_members"),
                "n_eligible": corrected_family.get("n_eligible"),
                "status": corrected_family.get("status"),
            }
        ),
        "contrasts": corrected_family.get("corrected", []),
    }


__all__ = [
    "declare_comparison_family",
    "get_family_registry",
    "reset_family_registry",
    "apply_family_correction",
    "cells_key",
    "check_family_overlap",
    "family_membership_key",
    "deduplicate_family_members",
    "report_unique_contrasts",
    "reconcile_overlapping_families",
    "summarize_comparison_families",
    "report_comparison_family_bounds",
    "_FAMILY_REGISTRY",
]
