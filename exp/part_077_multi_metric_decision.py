from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from ._helpers import _finite_float, _json_safe
from .part_022_comparison_protocol import _SIGNIFICANCE_LEVEL
from .part_027_aggregation import metric_higher_is_better

# 指标族：用于判定「次要指标显著回退」时，哪些指标属于同一评价
# 维度，避免把不相关的指标（如路由诊断 vs 端到端 loss）混在一起否决。
METRIC_FAMILIES: Dict[str, List[str]] = {
    "loss": [
        "val_loss",
        "val_loss_at_common_step",
        "val_loss_at_matched_flops",
        "val_ppl",
        "val_bits_per_byte",
        "val_macro_nll",
        "_curve_mean_metric",
    ],
    "classification": [
        "val_token_accuracy",
        "val_micro_f1",
        "val_macro_f1",
        "val_weighted_f1",
        "val_precision_macro",
        "val_precision_weighted",
        "val_recall_macro",
        "val_recall_weighted",
        "val_pr_auc_macro",
        "val_pr_auc_macro_lift",
        "val_roc_auc_macro",
    ],
    "routing": [
        "routing_jaccard_branch",
        "routing_slot_reuse_branch",
        "routing_jaccard_token",
        "routing_branch_self_reuse",
        "routing_r1_load_entropy",
        "routing_r2_load_entropy",
        "routing_r2_dead_experts",
        "routing_r2_router_entropy",
        "routing_branch_cosine",
    ],
}

# 指标改善方向：True 表示数值越大越好；False 表示越小越好。
# 方向判定统一委托 part_027 的 metric_higher_is_better（权威表
# _LOWER_IS_BETTER_METRICS 覆盖全部 *_at_common_step 派生指标）：
# 此前的本地表漏掉派生指标，未知指标按 higher-is-better 处理，
# lower-is-better 的改善（如 val_macro_nll_at_common_step 下降）
# 会被误判成「显著回退」并错误否决主指标主张。METRIC_DIRECTION
# 仅保留为兼容导出（不再被读取）。
METRIC_DIRECTION: Dict[str, bool] = {
    "val_loss": False,
    "val_loss_at_common_step": False,
    "val_loss_at_matched_flops": False,
    "val_ppl": False,
    "val_bits_per_byte": False,
    "val_macro_nll": False,
    "_curve_mean_metric": False,
    "val_token_accuracy": True,
    "val_micro_f1": True,
    "val_macro_f1": True,
    "val_weighted_f1": True,
    "val_precision_macro": True,
    "val_precision_weighted": True,
    "val_recall_macro": True,
    "val_recall_weighted": True,
    "val_pr_auc_macro": True,
    "val_pr_auc_macro_lift": True,
    "val_roc_auc_macro": True,
    "routing_jaccard_branch": False,
    "routing_slot_reuse_branch": False,
    "routing_jaccard_token": False,
    "routing_branch_self_reuse": False,
    "routing_r1_load_entropy": True,
    "routing_r2_load_entropy": True,
    "routing_r2_dead_experts": False,
    "routing_r2_router_entropy": True,
    "routing_branch_cosine": False,
}


def _improvement_sign(delta: Optional[float], metric: str) -> Optional[int]:
    """返回 1（改善）/ -1（回退）/ 0（持平）/ None（缺值），按 metric 方向。"""
    if delta is None:
        return None
    higher_is_better = metric_higher_is_better(metric)
    if delta > 0.0:
        return 1 if higher_is_better else -1
    if delta < 0.0:
        return -1 if higher_is_better else 1
    return 0


def _metric_family(metric: str) -> Optional[str]:
    for fam, metrics in METRIC_FAMILIES.items():
        if metric in metrics:
            return fam
    return None


def _significant_at(contrast: Dict[str, object], alpha: float) -> bool:
    """按 ``p_value_holm`` 与调用方 alpha 判定显著性。

    之前 ``alpha`` 参数只被回显，主/次显著性一律读对比记录里按 0.05
    算好的 ``significant`` 布尔值：调用方传 ``alpha=0.01`` 或 ``0.10``
    时判定不会改变，与文档「alpha：显著性水平」不符。这里在有有限
    ``p_value_holm`` 时以 ``p_holm <= alpha`` 重算；缺少该字段的旧/手工
    记录退回记录自带的 ``significant`` 标记，保持既有调用兼容。
    """
    p_holm = _finite_float(contrast.get("p_value_holm"))
    if p_holm is not None and 0.0 <= p_holm <= 1.0:
        return p_holm <= alpha
    return bool(contrast.get("significant"))


def joint_metric_decision(
    primary_contrast: Dict[str, object],
    secondary_contrasts: Optional[List[Dict[str, object]]] = None,
    *,
    primary_metric: Optional[str] = None,
    require_primary_significant: bool = True,
    forbid_secondary_regression: bool = True,
    equivalence_counts_as_rejection: bool = True,
    alpha: Optional[float] = None,
) -> Dict[str, object]:
    """
    多指标联合判定（交叉-并集规则）。

    单凭一个主指标显著就宣称组件有效，容易因指标 cherry-pick、波动
    或次要指标回退而得出虚假结论。本规则要求：

    1. 主指标必须显著改善（Holm 校正后 significant，且方向与预期一致）；
    2. 主指标不得落在等价界内（等价意味着「无实质差异」，与「有效」
       主张矛盾）；
    3. 任一次要指标若显著回退（同方向显著变差），则判定被次要指标
       否决，即使主指标显著；
    4. 主指标不显著且未等价时，判定为「证据不足」，而非「无效应」。

    参数：
    - primary_contrast：主指标对比记录（需含 p_value_holm / significant / delta / metric）。
    - secondary_contrasts：次要指标对比记录列表，逐项核对是否显著回退。
    - primary_metric：主指标名（缺省从 primary_contrast["metric"] 读取）。
    - require_primary_significant：是否强制要求主指标显著（False 时只做
      方向与回退检查，适合探索性汇总）。
    - forbid_secondary_regression：是否把任一次要指标显著回退判为否决。
    - equivalence_counts_as_rejection：主指标落在等价界内时是否判为拒绝
      主张（True 推荐；False 时等价仅记录 advisory，不阻断 supported）。
    - alpha：显著性水平，缺省 0.05。给出有限 ``p_value_holm`` 时，主指标
      与次要指标是否显著均按 ``p_value_holm <= alpha`` 重算（不再只读
      按 0.05 预计算的 ``significant`` 布尔值）；缺少 ``p_value_holm`` 时
      回退到记录自带的 ``significant``。非法 alpha（非有限或不在 (0,1)）
      回退为 0.05。

    返回 verdict：
    - "supported"：主指标显著改善、未等价、无次要指标回退。
    - "rejected_primary_not_significant"：主指标未显著（证据不足）。
    - "rejected_primary_equivalent"：主指标落在等价界内（无实质差异）。
    - "rejected_secondary_regression"：主指标改善但次要指标显著回退。
    - "inconclusive"：主指标缺失或方向不可判。
    """
    if alpha is None:
        alpha = _SIGNIFICANCE_LEVEL
    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError):
        alpha = _SIGNIFICANCE_LEVEL
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        alpha = _SIGNIFICANCE_LEVEL

    secondary_contrasts = secondary_contrasts or []
    if primary_metric is None:
        primary_metric = str(primary_contrast.get("metric") or "")

    primary_delta = _finite_float(primary_contrast.get("delta"))
    primary_p_holm = _finite_float(primary_contrast.get("p_value_holm"))
    primary_significant = _significant_at(primary_contrast, alpha)
    primary_equivalent = bool(primary_contrast.get("equivalent"))
    primary_direction = _improvement_sign(primary_delta, primary_metric)

    advisories: List[str] = []
    rejected_reasons: List[str] = []

    # 主指标缺失或方向不可判。
    if primary_delta is None or primary_direction is None:
        return _json_safe(
            {
                "verdict": "inconclusive",
                "primary_metric": primary_metric,
                "primary_delta": primary_delta,
                "primary_p_holm": primary_p_holm,
                "primary_significant": primary_significant,
                "primary_equivalent": primary_equivalent,
                "primary_direction": primary_direction,
                "rejected_reasons": ["primary_metric_missing_or_unjudgeable"],
                "secondary_regressions": [],
                "advisories": ["主指标缺失或方向不可判，不能做联合判定"],
            }
        )

    # 规则 2：等价性优先于显著性——统计显著但落在等价界内，不支持「有效」。
    if primary_equivalent and equivalence_counts_as_rejection:
        rejected_reasons.append("primary_equivalent")
        advisories.append(
            f"主指标 {primary_metric} 虽显著但落在等价界内（|Δ|≤等价界），"
            "不支持「有实质改善」的主张"
        )

    # 规则 1：主指标必须显著改善（方向一致且校正后显著）。
    # 方向检查不依赖 require_primary_significant：该开关为 False 时
    # 文档约定「只做方向与回退检查」，此前方向检查被包在开关里，
    # 显著变差的主指标也会得到 supported。
    direction_ok = primary_direction == 1  # 1 = 按 metric 方向改善
    if require_primary_significant and not primary_significant:
        rejected_reasons.append("primary_not_significant")
        advisories.append(
            f"主指标 {primary_metric} 未达 Holm 校正后显著（p_holm="
            f"{_format_p(primary_p_holm)}），不能据此声称改善"
        )
    elif not direction_ok:
        rejected_reasons.append("primary_wrong_direction")
        advisories.append(f"主指标 {primary_metric} 效应方向与预期相反，不支持改善主张")

    # 规则 3：次要指标不得显著回退。
    secondary_regressions: List[Dict[str, object]] = []
    if forbid_secondary_regression:
        primary_family = _metric_family(primary_metric)
        for sc in secondary_contrasts:
            sc_metric = str(sc.get("metric") or "")
            sc_delta = _finite_float(sc.get("delta"))
            sc_p_holm = _finite_float(sc.get("p_value_holm"))
            sc_significant = _significant_at(sc, alpha)
            sc_direction = _improvement_sign(sc_delta, sc_metric)
            # 只在同一指标族且显著回退时否决；跨族指标只作 advisory。
            same_family = primary_family is not None and _metric_family(sc_metric) == primary_family
            if sc_delta is not None and sc_significant and sc_direction == -1:
                entry = {
                    "metric": sc_metric,
                    "delta": sc_delta,
                    "p_holm": sc_p_holm,
                    "same_family": same_family,
                }
                secondary_regressions.append(entry)
                # 否决只限同一指标族；跨族指标仅作 advisory（见上方注释）。
                # 此前无条件追加否决理由，跨族回退同样得到 rejected。
                if same_family:
                    rejected_reasons.append("secondary_regression")
                if same_family:
                    advisories.append(
                        f"次要指标 {sc_metric} 显著回退（Δ={sc_delta:+.4g}, "
                        f"p_holm={_format_p(sc_p_holm)}），与主指标 "
                        f"{primary_metric} 同族，否决主指标改善主张"
                    )
                else:
                    advisories.append(
                        f"[跨族] 次要指标 {sc_metric} 显著回退（Δ={sc_delta:+.4g}, "
                        f"p_holm={_format_p(sc_p_holm)}），与主指标 "
                        f"{primary_metric} 不在同一指标族，建议与主指标同族一并解读；"
                        "若视该指标为关键次要口径，仍视为否决。"
                    )

    if rejected_reasons:
        # 优先级：等价 > 次要回退 > 主不显著 > 方向反
        if "primary_equivalent" in rejected_reasons:
            verdict = "rejected_primary_equivalent"
        elif "secondary_regression" in rejected_reasons:
            verdict = "rejected_secondary_regression"
        elif "primary_not_significant" in rejected_reasons:
            verdict = "rejected_primary_not_significant"
        else:
            verdict = "rejected_primary_wrong_direction"
    else:
        verdict = "supported"

    return _json_safe(
        {
            "verdict": verdict,
            "primary_metric": primary_metric,
            "primary_delta": primary_delta,
            "primary_p_holm": primary_p_holm,
            "primary_significant": primary_significant,
            "primary_equivalent": primary_equivalent,
            "primary_direction": primary_direction,
            "rejected_reasons": rejected_reasons,
            "secondary_regressions": secondary_regressions,
            "advisories": advisories,
            "alpha": alpha,
            "require_primary_significant": require_primary_significant,
            "forbid_secondary_regression": forbid_secondary_regression,
        }
    )


def _format_p(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.3g}"
    except (TypeError, ValueError):
        return "NA"


def multi_metric_consistency(
    contrasts: List[Dict[str, object]],
    *,
    direction_must_agree: bool = True,
) -> Dict[str, object]:
    """
    多指标一致性诊断：统计各指标对比的方向分布与显著性一致性。

    用于回答「主指标显著时，其余指标是否大体同向」，把「只有一个
    指标显著、其余都相反或空白」的 cherry-pick 风险显性化。
    """
    directions: Dict[str, int] = {"改善": 0, "回退": 0, "持平": 0, "缺值": 0}
    significant_improvement = 0
    significant_regression = 0
    per_metric: List[Dict[str, object]] = []
    for c in contrasts:
        metric = str(c.get("metric") or "")
        delta = _finite_float(c.get("delta"))
        direction = _improvement_sign(delta, metric)
        label = {1: "改善", -1: "回退", 0: "持平", None: "缺值"}[direction]
        directions[label] += 1
        entry = {
            "metric": metric,
            "delta": delta,
            "p_holm": _finite_float(c.get("p_value_holm")),
            "significant": bool(c.get("significant")),
            "direction": label,
            "equivalent": bool(c.get("equivalent")),
        }
        per_metric.append(entry)
        if direction == 1 and bool(c.get("significant")):
            significant_improvement += 1
        elif direction == -1 and bool(c.get("significant")):
            significant_regression += 1

    n_total = len(contrasts)
    agree_share = None
    if direction_must_agree and n_total > 0:
        dominant = max(directions["改善"], directions["回退"])
        agree_share = dominant / n_total

    return _json_safe(
        {
            "n_metrics": n_total,
            "direction_counts": directions,
            "significant_improvement": significant_improvement,
            "significant_regression": significant_regression,
            "direction_agree_share": agree_share,
            "per_metric": per_metric,
            "note": (
                "若显著改善的指标远少于显著回退或方向不一致的指标，主指标"
                "的显著性更可能是指标特异性波动而非方法收益，联合判定应"
                "保持谨慎。"
            ),
        }
    )


__all__ = [
    "joint_metric_decision",
    "multi_metric_consistency",
    "METRIC_FAMILIES",
    "METRIC_DIRECTION",
    "_improvement_sign",
    "_metric_family",
]
