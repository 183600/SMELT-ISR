from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Tuple

from ._helpers import _finite_float, _json_safe, inference_p_value
from .part_022_comparison_protocol import _SIGNIFICANCE_LEVEL
from .part_026_equivalence import _finite_probability

_FAMILY_REGISTRY: Dict[str, Dict[str, object]] = {}


def _family_id(members: List[Dict[str, object]]) -> str:
    """按成员的 cells 对与指标算一个稳定的家族指纹，用于重复注册去重。"""
    payload: List[str] = []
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
        "family_id": _family_id(members),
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
    "summarize_comparison_families",
    "report_comparison_family_bounds",
    "_FAMILY_REGISTRY",
]
