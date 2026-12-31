# 数据质量评分卡（2026-12-15 批次，P0 项 G2）。
#
# 动机：`audit_data_splits()` 产出数十条 warnings/violations 分散在
# `data_audit` 各段，研究者需逐条翻阅才能判定「这批数据可用吗」。
# 本模块把泄露、分布偏移、标签噪声、重复、清洗影响、切分漂移、
# 时间边界漂移、退化值八个维度聚合为 0..100 的子分与总分，并给
# 出可行动的通过/建议/拒绝判定，随 `--data-card` 一并归档进
# `config.json` 的 `data_quality` 段。
#
# 约束：只读（不删除/不改写任何字节）；不改变任何硬门行为；
# 输出全 JSON 安全（无张量、无 set、无 None 嵌套）；无随机性；
# 缺失段按「该维度无证据」降级为 100 分（不虚假扣分）；新字段
# 只增不改，未启用时协议记录不含 `data_quality` 键。

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

# 各维度权重（总和 1.0）。泄露与标签噪声权重最高：二者直接污染
# 监督位或让评估不再独立，是「不可接受」级问题；分布偏移与
# 清洗影响次之；切分/时间/退化/重复为提示性维度。
_W_LEAKAGE = 0.25
_W_LABEL_NOISE = 0.20
_W_DISTRIBUTION_SHIFT = 0.15
_W_CLEANING_IMPACT = 0.12
_W_DUPLICATION = 0.10
_W_SPLIT_DRIFT = 0.08
_W_TEMPORAL_DRIFT = 0.06
_W_DEGENERACY = 0.04

# 各维度不通过时的固定扣分（与权重解耦，便于阈值调优）。
_PENALTY_LEAKAGE = 40.0
_PENALTY_LABEL_NOISE = 30.0
_PENALTY_SHIFT_HIGH = 20.0
_PENALTY_CLEANING_HIGH = 15.0
_PENALTY_DUP_HIGH = 15.0
_PENALTY_SPLIT_DRIFT = 10.0
_PENALTY_TEMPORAL = 10.0
_PENALTY_DEGEN = 5.0

# 阈值：与 part_007/part_010 的告警阈值同一口径，避免「审计告警
# 但评分卡通过」的矛盾。
_SHIFT_WARN = 0.1

# 评估集中 (上下文, 目标) 转移在 train 从未出现的比例告警线：
# 超过该值说明评估指标包含大量不可约外推误差。
_UNSEEN_TRANSITION_WARN = 0.5
_DROP_FRACTION_WARN = 0.20
_DELETION_BIAS_WARN = 0.10
_UNSEEN_LABEL_WARN = 1e-4
_SPLIT_FRACTION_DRIFT = 0.2


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _dim_score(
    passed: bool,
    penalty: float,
    extra_deduction: float = 0.0,
) -> float:
    """单维度分：通过且无额外扣时 100，否则按罚分线性折损。"""
    base = 100.0 if passed else 100.0 - penalty
    return round(max(0.0, base - extra_deduction), 2)


def _leakage_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """泄露维度：跨 split 窗口/群组/内容分块重复；硬门未通过 = 不通过。

    只看 ``leakage_violations``：总 ``violations`` 里还混有越界
    token / UTF-8 损坏等标签噪声，那部分由标签噪声维度计分。
    """
    reasons: List[str] = []
    leakage = report.get("leakage_violations") or []
    # 窗口签名扫描非穷尽时，零发现只是抽样范围内的负结果，记为 advisory
    # 而非扣分（证据边界已在 leakage_scan_coverage 段交代）。
    coverage = report.get("leakage_scan_coverage") or {}
    if not coverage.get("exhaustive", True):
        reasons.append("窗口签名扫描未穷尽（stride>1），零发现不等于无泄露")

    passed = len(leakage) == 0
    score = _dim_score(passed, _PENALTY_LEAKAGE)
    if not passed:
        reasons.append(f"检测到 {len(leakage)} 处跨 split 泄露（窗口/群组/内容分块）")
    elif reasons:
        score = round(score, 2)
    return score, passed, reasons


def _label_noise_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """标签噪声维度：越界 token、非法 UTF-8、NUL 字节；val 噪声权重更高。"""
    reasons: List[str] = []
    splits = report.get("splits") or {}
    val_noise = report.get("val_label_noise") or {}
    total_invalid = 0
    total_utf8 = 0
    total_nul = 0
    for split, info in splits.items():
        if not isinstance(info, dict):
            continue
        total_invalid += int(info.get("invalid_tokens", 0) or 0)
        total_utf8 += int(info.get("utf8_replacements", 0) or 0)
        total_nul += int(info.get("nul_bytes", 0) or 0)

    passed = total_invalid == 0 and total_utf8 == 0 and total_nul == 0
    # val 用于 checkpoint/早停选型，val 上任意标签噪声更严重。
    if val_noise.get("has_label_noise"):
        passed = False
        reasons.append("val 集含标签噪声（越界/非法 UTF-8/NUL），会扭曲 checkpoint 选型")

    extra = 0.0
    if total_utf8 > 0:
        extra += min(10.0, total_utf8)
    if total_nul > 0:
        extra += min(10.0, total_nul)
    if total_invalid > 0:
        reasons.append(f"共 {total_invalid} 个越界 token")

    score = _dim_score(passed, _PENALTY_LABEL_NOISE, extra)
    if not passed and not reasons:
        reasons.append("检测到标签噪声（越界 token、非法 UTF-8 或 NUL 字节）")
    return score, passed, reasons


def _distribution_shift_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """分布偏移维度：单字节/二元组/条件 JS 距离。"""
    reasons: List[str] = []
    shift = report.get("distribution_shift") or {}
    shift_bigram = report.get("distribution_shift_bigram") or {}
    shift_cond = report.get("distribution_shift_conditional") or {}
    unseen = report.get("unseen_transition_share") or {}

    max_shift = 0.0
    for key in ("train_val", "train_test", "val_test"):
        for section in (shift, shift_bigram, shift_cond):
            val = section.get(key)
            if isinstance(val, (int, float)):
                max_shift = max(max_shift, float(val))

    passed = max_shift <= _SHIFT_WARN
    extra = 0.0
    if max_shift > _SHIFT_WARN:
        reasons.append(f"最大分布偏移 JS={max_shift:.4f} > 告警阈值 {_SHIFT_WARN:.2f}")
        extra = min(15.0, (max_shift - _SHIFT_WARN) * 100.0)

    # 未见转移比例：评估集中 (上下文,目标) 转移在 train 从未出现。
    max_unseen = 0.0
    for key, val in unseen.items():
        if isinstance(val, (int, float)):
            max_unseen = max(max_unseen, float(val))
    if max_unseen > _UNSEEN_TRANSITION_WARN:
        passed = False
        reasons.append(f"未见 (上下文,目标) 转移占比 {max_unseen:.1%} > {_UNSEEN_TRANSITION_WARN:.0%}")

    score = _dim_score(passed, _PENALTY_SHIFT_HIGH, extra)
    return score, passed, reasons


def _cleaning_impact_score(
    report: Dict[str, object],
    train_cleaning: Optional[Dict[str, object]],
) -> Tuple[float, bool, List[str]]:
    """清洗影响维度：drop_fraction、删除偏差 byte_js/bigram_js、MDE 膨胀。"""
    reasons: List[str] = []
    bias = {}
    if isinstance(train_cleaning, dict):
        bias = train_cleaning.get("deletion_bias") or {}

    drop_fraction = 0.0
    if isinstance(bias, dict):
        df = bias.get("drop_fraction")
        if isinstance(df, (int, float)):
            drop_fraction = float(df)

    byte_js = 0.0
    bigram_js = 0.0
    if isinstance(bias, dict):
        bj = bias.get("byte_js")
        if isinstance(bj, (int, float)):
            byte_js = float(bj)
        bg = bias.get("bigram_js")
        if isinstance(bg, (int, float)):
            bigram_js = float(bg)

    # 清洗统计影响段（audit_data_splits 默认注入）。
    cleaning_impact = report.get("cleaning_statistical_impact") or {}
    mde_inflation = cleaning_impact.get("mde_inflation_factor")
    if mde_inflation is None and isinstance(train_cleaning, dict):
        mde_inflation = train_cleaning.get("mde_inflation_factor")

    passed = (
        drop_fraction <= _DROP_FRACTION_WARN
        and byte_js <= _DELETION_BIAS_WARN
        and bigram_js <= _DELETION_BIAS_WARN
        and (mde_inflation is None or float(mde_inflation) <= 1.10)
    )
    extra = 0.0
    if drop_fraction > _DROP_FRACTION_WARN:
        reasons.append(
            f"清洗删除了 {drop_fraction:.1%} 训练字节 > {_DROP_FRACTION_WARN:.0%}"
        )
        extra += min(10.0, (drop_fraction - _DROP_FRACTION_WARN) * 50.0)
    if byte_js > _DELETION_BIAS_WARN:
        reasons.append(f"删除偏差 byte_js={byte_js:.4f} > {_DELETION_BIAS_WARN:.2f}")
        extra += min(10.0, (byte_js - _DELETION_BIAS_WARN) * 50.0)
    if bigram_js > _DELETION_BIAS_WARN:
        reasons.append(f"删除偏差 bigram_js={bigram_js:.4f} > {_DELETION_BIAS_WARN:.2f}")
        extra += min(10.0, (bigram_js - _DELETION_BIAS_WARN) * 50.0)
    if isinstance(mde_inflation, (int, float)) and float(mde_inflation) > 1.10:
        reasons.append(f"MDE 膨胀 {float(mde_inflation):.2f}x > 1.10x")
        extra += min(10.0, (float(mde_inflation) - 1.10) * 50.0)

    score = _dim_score(passed, _PENALTY_CLEANING_HIGH, extra)
    return score, passed, reasons


def _duplication_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """重复维度：训练集近重复、评估集内部/跨 split 近重复、完全重复群组、内容定义分块共享。

    训练侧 ``near_duplicates``（train 与 val/test 或更早 train 的
    shingle Jaccard 达到阈值）与 ``evaluation_near_duplicates``（val/test
    内部与 val↔test）是两类不同证据；前者此前未进入本维度，审计已
    发出近重复 warning 时评分卡仍可能报 100 分通过。
    """
    reasons: List[str] = []
    eval_near = report.get("evaluation_near_duplicates") or {}
    per_split = eval_near.get("per_split") or {}
    cross_split = eval_near.get("cross_split") or {}

    total_within_pairs = 0
    total_cross_pairs = 0
    for split, info in per_split.items():
        if isinstance(info, dict):
            total_within_pairs += int(info.get("within_pairs", 0) or 0)
    for pair, info in cross_split.items():
        if isinstance(info, dict):
            total_cross_pairs += int(info.get("pairs", 0) or 0)

    # 内容定义分块跨 split 共享（已在 leakage_violations 里拦截，这里
    # 只做重复维度的补充披露，不重复扣分）。
    content_chunks = report.get("content_chunks") or {}
    chunks_cross = content_chunks.get("cross_split") or {}
    shared_chunks_total = 0
    for pair, info in chunks_cross.items():
        if isinstance(info, dict):
            shared_chunks_total += int(info.get("shared_chunks", 0) or 0)

    # 精确重复群组：内容级完全相同的群组与「近重复」是两类证据。
    # 此前只统计近重复对与分块共享，val/test 内部完全重复群组（评估
    # 重复硬门会拒绝运行）在重复维度上仍得 100 分且 passed=True，
    # 评分卡会把已被硬门拦下的数据报成「重复维度通过」。
    groups = report.get("groups") or {}
    content_duplicates = groups.get("content_duplicates") if isinstance(groups, dict) else None
    exact_within_duplicates = 0
    exact_cross_duplicates = 0
    if isinstance(content_duplicates, dict):
        exact_per_split = content_duplicates.get("per_split") or {}
        if isinstance(exact_per_split, dict):
            for info in exact_per_split.values():
                if isinstance(info, dict):
                    exact_within_duplicates += int(info.get("within_split_duplicates", 0) or 0)
        exact_cross = content_duplicates.get("cross_split") or {}
        if isinstance(exact_cross, dict):
            for info in exact_cross.values():
                if isinstance(info, dict):
                    exact_cross_duplicates += int(info.get("shared_groups", 0) or 0)
    evaluation_violations = report.get("evaluation_violations") or []
    evaluation_violation_count = (
        len(evaluation_violations) if isinstance(evaluation_violations, list) else 0
    )
    # 训练侧近重复审计（--near-duplicate-audit /
    # --drop-train-near-duplicate-groups）：train 群组与 val/test 或更早
    # train 群组的 shingle Jaccard 达到阈值。此前该证据只在顶层
    # warnings/near_duplicates 里，未进入重复维度，评分卡会把已有明确
    # 近重复 warning 的训练集报成 duplication=100/passed=True。
    near_duplicates = report.get("near_duplicates") or {}
    train_near_duplicate_groups = 0
    near_duplicate_by_split: Dict[str, int] = {}
    if isinstance(near_duplicates, dict):
        try:
            train_near_duplicate_groups = max(
                0,
                int(near_duplicates.get("groups_flagged", 0) or 0),
            )
        except (TypeError, ValueError):
            train_near_duplicate_groups = 0
        flagged_by_split = near_duplicates.get("flagged_duplicate_of")
        if isinstance(flagged_by_split, dict):
            for split_name in ("val", "test", "train"):
                try:
                    flagged_count = max(0, int(flagged_by_split.get(split_name, 0) or 0))
                except (TypeError, ValueError):
                    flagged_count = 0
                if flagged_count > 0:
                    near_duplicate_by_split[split_name] = flagged_count

    passed = (
        total_within_pairs == 0
        and total_cross_pairs == 0
        and shared_chunks_total == 0
        and exact_within_duplicates == 0
        and exact_cross_duplicates == 0
        and evaluation_violation_count == 0
        and train_near_duplicate_groups == 0
    )
    extra = 0.0
    if total_within_pairs > 0:
        reasons.append(f"评估集内部近重复群组对 {total_within_pairs} 对")
        extra += min(10.0, total_within_pairs)
    if total_cross_pairs > 0:
        reasons.append(f"跨 split 近重复群组对 {total_cross_pairs} 对")
        extra += min(10.0, total_cross_pairs)
    if train_near_duplicate_groups > 0:
        split_detail = (
            "（匹配 "
            + "、".join(
                f"{split_name}={count}"
                for split_name, count in near_duplicate_by_split.items()
            )
            + "）"
            if near_duplicate_by_split
            else ""
        )
        reasons.append(
            f"训练集近重复审计标记 {train_near_duplicate_groups} 个群组{split_detail}"
            "（shingle Jaccard 达到阈值，可能把评估集或更早训练内容带入训练）"
        )
        extra += min(10.0, float(train_near_duplicate_groups))
    if shared_chunks_total > 0:
        reasons.append(f"内容定义分块跨 split 共享 {shared_chunks_total} 个块")
        extra += min(10.0, shared_chunks_total)
    if exact_within_duplicates > 0:
        reasons.append(f"split 内部完全重复群组 {exact_within_duplicates} 个")
        extra += min(10.0, exact_within_duplicates)
    if exact_cross_duplicates > 0:
        reasons.append(f"跨 split 完全重复群组 {exact_cross_duplicates} 个")
        extra += min(10.0, exact_cross_duplicates)
    if evaluation_violation_count > 0 and not (exact_within_duplicates or exact_cross_duplicates):
        # 审计报告只带 evaluation_violations（未带 groups 明细）时
        # 仍必须扣分：它对应评估集重复硬门。
        reasons.append(f"评估集重复硬门违规 {evaluation_violation_count} 条")
        extra += min(10.0, float(evaluation_violation_count))

    score = _dim_score(passed, _PENALTY_DUP_HIGH, extra)
    return score, passed, reasons


def _split_drift_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """切分漂移维度：实际 split 占比偏离名义值。"""
    reasons: List[str] = []
    splits = report.get("splits") or {}
    max_drift = 0.0
    drift_detail = ""
    for split, info in splits.items():
        if not isinstance(info, dict):
            continue
        actual = float(info.get("fraction", 0.0) or 0.0)
        nominal = float(info.get("nominal_fraction", 0.0) or 0.0)
        if nominal <= 0.0:
            continue
        drift = abs(actual - nominal) / max(nominal, 1e-8)
        if drift > max_drift:
            max_drift = drift
            drift_detail = f"{split}: 实际 {actual:.4f} vs 名义 {nominal:.4f}"

    passed = max_drift <= _SPLIT_FRACTION_DRIFT
    extra = 0.0
    if not passed:
        reasons.append(f"分割占比漂移 {max_drift:.1%} > {_SPLIT_FRACTION_DRIFT:.0%}" + (f"（{drift_detail}）" if drift_detail else ""))
        extra = min(10.0, max_drift * 25.0)

    score = _dim_score(passed, _PENALTY_SPLIT_DRIFT, extra)
    return score, passed, reasons


def _temporal_drift_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """时间边界漂移维度：train 尾↔val 头、val 尾↔test 头的 JS 距离。"""
    reasons: List[str] = []
    temporal = report.get("temporal_boundary_shift") or {}
    pairs = temporal.get("pairs") or {}
    max_js = 0.0
    for key, info in pairs.items():
        if not isinstance(info, dict):
            continue
        js = info.get("js")
        if isinstance(js, (int, float)):
            max_js = max(max_js, float(js))

    passed = max_js <= _SHIFT_WARN
    extra = 0.0
    if not passed:
        reasons.append(f"时间边界 JS={max_js:.4f} > {_SHIFT_WARN:.2f}")
        extra = min(10.0, (max_js - _SHIFT_WARN) * 50.0)

    score = _dim_score(passed, _PENALTY_TEMPORAL, extra)
    return score, passed, reasons


def _degeneracy_score(report: Dict[str, object]) -> Tuple[float, bool, List[str]]:
    """退化值维度：退化连续段、退化群组、最高频字节占比。"""
    reasons: List[str] = []
    degenerate_runs = report.get("degenerate_runs") or {}
    runs = int(degenerate_runs.get("runs", 0) or 0) if isinstance(degenerate_runs, dict) else 0
    degenerate_bytes = int(degenerate_runs.get("degenerate_bytes", 0) or 0) if isinstance(degenerate_runs, dict) else 0

    groups = report.get("groups") or {}
    content_health = groups.get("content_health") if isinstance(groups, dict) else None
    degenerate_groups = 0
    if isinstance(content_health, dict):
        degenerate_groups = int(content_health.get("degenerate_groups", 0) or 0)

    # split 内最高频字节占比（已在 splits 报告里）。
    splits = report.get("splits") or {}
    max_top_share = 0.0
    for split, info in splits.items():
        if not isinstance(info, dict):
            continue
        top_bytes = info.get("top_bytes") or []
        for entry in top_bytes:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                max_top_share = max(max_top_share, float(entry[1]))

    passed = runs == 0 and degenerate_groups == 0 and max_top_share <= 0.5
    extra = 0.0
    if runs > 0:
        reasons.append(f"退化连续段 {runs} 个，共 {degenerate_bytes} 字节")
        extra += min(5.0, runs)
    if degenerate_groups > 0:
        reasons.append(f"退化群组 {degenerate_groups} 个")
        extra += min(5.0, degenerate_groups)
    if max_top_share > 0.5:
        reasons.append(f"最高频字节占比 {max_top_share:.1%} > 50%")
        extra += min(5.0, (max_top_share - 0.5) * 10.0)

    score = _dim_score(passed, _PENALTY_DEGEN, extra)
    return score, passed, reasons


def build_data_quality_scorecard(
    report: Dict[str, object],
    train_cleaning: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    从数据审计报告构建数据质量评分卡（只读，schema
    ``smelt-isr/data-quality-scorecard/v1``）。

    聚合八个维度，每个维度输出子分（0..100）、是否通过、扣分理由；
    总分为加权平均。缺失段按「无证据」降级为 100 分（不虚假扣分）。

    参数：
        report：`audit_data_splits()` 的返回字典。
        train_cleaning：`dataset.train_cleaning` 记录（含 deletion_bias）。

    返回：
        - ``schema``、``version``；
        - ``overall_score``（0..100，加权平均，保留 2 位）；
        - ``overall_passed``（全部子维度通过且无硬门违规）；
        - ``dimensions``：逐维度 ``{score, passed, weight, reasons}``；
        - ``recommendations``：可行动建议列表（按严重度排序）；
        - ``hard_gate_violations``：泄露/标签噪声等硬门违规计数；
        - ``warnings``：提示性说明（覆盖边界、非穷尽扫描等）。
    """
    dimensions: List[Dict[str, object]] = []

    leakage_score, leakage_passed, leakage_reasons = _leakage_score(report)
    dimensions.append({
        "name": "leakage",
        "label": "跨 split 泄露",
        "score": leakage_score,
        "passed": leakage_passed,
        "weight": _W_LEAKAGE,
        "reasons": leakage_reasons,
    })

    label_score, label_passed, label_reasons = _label_noise_score(report)
    dimensions.append({
        "name": "label_noise",
        "label": "标签噪声",
        "score": label_score,
        "passed": label_passed,
        "weight": _W_LABEL_NOISE,
        "reasons": label_reasons,
    })

    shift_score, shift_passed, shift_reasons = _distribution_shift_score(report)
    dimensions.append({
        "name": "distribution_shift",
        "label": "分布偏移",
        "score": shift_score,
        "passed": shift_passed,
        "weight": _W_DISTRIBUTION_SHIFT,
        "reasons": shift_reasons,
    })

    cleaning_score, cleaning_passed, cleaning_reasons = _cleaning_impact_score(
        report, train_cleaning,
    )
    dimensions.append({
        "name": "cleaning_impact",
        "label": "清洗统计影响",
        "score": cleaning_score,
        "passed": cleaning_passed,
        "weight": _W_CLEANING_IMPACT,
        "reasons": cleaning_reasons,
    })

    dup_score, dup_passed, dup_reasons = _duplication_score(report)
    dimensions.append({
        "name": "duplication",
        "label": "重复与近重复",
        "score": dup_score,
        "passed": dup_passed,
        "weight": _W_DUPLICATION,
        "reasons": dup_reasons,
    })

    split_score, split_passed, split_reasons = _split_drift_score(report)
    dimensions.append({
        "name": "split_drift",
        "label": "切分占比漂移",
        "score": split_score,
        "passed": split_passed,
        "weight": _W_SPLIT_DRIFT,
        "reasons": split_reasons,
    })

    temporal_score, temporal_passed, temporal_reasons = _temporal_drift_score(report)
    dimensions.append({
        "name": "temporal_drift",
        "label": "时间边界漂移",
        "score": temporal_score,
        "passed": temporal_passed,
        "weight": _W_TEMPORAL_DRIFT,
        "reasons": temporal_reasons,
    })

    degen_score, degen_passed, degen_reasons = _degeneracy_score(report)
    dimensions.append({
        "name": "degeneracy",
        "label": "退化值",
        "score": degen_score,
        "passed": degen_passed,
        "weight": _W_DEGENERACY,
        "reasons": degen_reasons,
    })

    # 总分：加权平均（权重和为 1.0，缺失段已按 100 分纳入）。
    total_weight = sum(d["weight"] for d in dimensions)
    overall_score = round(
        sum(d["score"] * d["weight"] for d in dimensions) / max(total_weight, 1e-8),
        2,
    )
    # 硬门违规计数（与 enforce_*_gate 口径对齐）：严格审计的
    # ``violations``（跨 split 泄露 + 标签噪声）与评估集重复门
    # 的 ``evaluation_violations``。泄露消息同时出现在两个列表里，
    # 只计一次；审计报告若只填了 leakage_violations 也不漏计。
    leakage_violations = report.get("leakage_violations") or []
    evaluation_violations = report.get("evaluation_violations") or []
    violations = report.get("violations") or []
    hard_gate_violations = len(violations) + len(
        [item for item in leakage_violations if item not in violations]
    ) + len(evaluation_violations)
    # 与 docstring 一致：overall_passed = 全部子维度通过且无硬门违规。
    # 此前只看子维度，存在重复评估群组（硬门违规）但重复维度未计入时
    # 会把整体通过标成 True。
    overall_passed = all(d["passed"] for d in dimensions) and hard_gate_violations == 0

    # 可行动建议（按严重度：硬门 > 高权重维度 > 提示性维度）。
    recommendations: List[str] = []
    if not leakage_passed:
        recommendations.append(
            "【拒绝】存在跨 split 泄露：先去重/清洗重复内容，或显式 --allow-data-leakage 并写入配置"
        )
    if not label_passed:
        recommendations.append(
            "【拒绝】存在标签噪声：修复 UTF-8/NUL/越界 token，或用 --strict-data-audit 拒绝训练"
        )
    if not shift_passed:
        recommendations.append(
            "【建议】分布偏移较大：检查切分点、是否存在时间漂移或领域配比失衡"
        )
    if not cleaning_passed:
        recommendations.append(
            "【建议】清洗影响显著：清洗/未清洗运行指标不可直接比较，建议补记额外种子数"
        )
    if not dup_passed:
        recommendations.append(
            "【建议】存在重复/近重复群组：评估集内部重复会虚增样本量，跨 split 重复会破坏独立性"
        )
    if not split_passed:
        recommendations.append(
            "【提示】切分占比偏离名义值：群组边界吸附可能压缩评估集，核对统计功效"
        )
    if not temporal_passed:
        recommendations.append(
            "【提示】时间边界漂移：train 尾↔val 头分布突变，检查是否存在主题/格式渐变"
        )
    if not degen_passed:
        recommendations.append(
            "【提示】检测到退化值：考虑 --drop-train-degenerate-groups/--drop-train-degenerate-runs 清洗 train"
        )

    warnings: List[str] = []
    coverage = report.get("leakage_scan_coverage") or {}
    if coverage.get("residual_risk"):
        warnings.append(str(coverage["residual_risk"]))
    repro = report.get("data_processing_reproducibility") or {}
    if isinstance(repro, dict) and not repro.get("reproducible", True):
        warnings.append("数据处理流程非位级复现：两次协议指纹不一致，受控变量协议可能受污染")
    split_first = report.get("split_first_then_process") or {}
    if isinstance(split_first, dict) and not split_first.get("compliant", True):
        warnings.append("先划分再处理原则未通过：清洗决策可能读取了 eval 内容")

    return {
        "schema": "smelt-isr/data-quality-scorecard/v1",
        "version": 1,
        "overall_score": overall_score,
        "overall_passed": overall_passed,
        "hard_gate_violations": hard_gate_violations,
        "dimensions": dimensions,
        "recommendations": recommendations,
        "warnings": warnings,
    }


def scorecard_verdict(
    scorecard: Dict[str, object],
    *,
    min_score: float = 70.0,
    require_no_leakage: bool = True,
    require_no_label_noise: bool = True,
) -> Tuple[bool, str]:
    """
    基于评分卡给出可用性判定（只读）。

    判定规则（按顺序）：
    - require_no_leakage 且泄露维度不通过 → 不通过；
    - require_no_label_noise 且标签噪声维度不通过 → 不通过；
    - 卡片报告硬门违规（``hard_gate_violations > 0``）→ 不通过；
    - 卡片 ``overall_passed is False`` → 不通过（文案列出失败维度）；
    - 任一子维度 ``passed`` 为假（未被 ``require_no_*`` 显式豁免）
      → 不通过（文案列出失败维度，不声称「所有子维度达标」）；
    - 总分 < min_score → 不通过；
    - 否则通过。

    评分卡自身的 ``overall_passed`` 与 ``hard_gate_violations`` 是
    权威口径：主流程生成的卡片总会带这两个字段，即使总分高于
    ``min_score``，硬门违规或失败维度也不能被判为「通过」。对
    缺少这两个字段的旧/最小卡片（例如只手工填了 ``overall_score``
    与两个硬门维度），保留原有按维度与总分判定的兼容行为。
    ``require_no_leakage`` / ``require_no_label_noise`` 只在对应
    维度失败时决定是否立即拒绝，并豁免旧卡片上该维度的阻断；
    它们不能覆盖卡片声明的硬门违规或 ``overall_passed=False``。

    返回：(passed, verdict_text)。
    """
    overall_score = float(scorecard.get("overall_score", 0.0) or 0.0)
    dimensions = [
        dimension
        for dimension in (scorecard.get("dimensions", []) or [])
        if isinstance(dimension, dict)
    ]
    dims = {str(dimension.get("name")): dimension for dimension in dimensions}
    failed_dimensions = [
        str(dimension.get("name"))
        for dimension in dimensions
        if not bool(dimension.get("passed", True))
    ]

    if require_no_leakage and not dims.get("leakage", {}).get("passed", True):
        return False, "不通过：跨 split 泄露（硬门，不可接受）"
    if require_no_label_noise and not dims.get("label_noise", {}).get("passed", True):
        return False, "不通过：标签噪声（硬门，不可接受）"

    raw_hard_gate = scorecard.get("hard_gate_violations")
    hard_gate_violations = 0
    if isinstance(raw_hard_gate, bool):
        hard_gate_violations = int(raw_hard_gate)
    elif isinstance(raw_hard_gate, (int, float)) and math.isfinite(float(raw_hard_gate)):
        hard_gate_violations = max(0, int(raw_hard_gate))
    if hard_gate_violations > 0:
        detail = f"，失败维度：{', '.join(failed_dimensions)}" if failed_dimensions else ""
        return False, f"不通过：存在 {hard_gate_violations} 项硬门违规{detail}"

    if scorecard.get("overall_passed") is False:
        detail = (
            f"失败维度：{', '.join(failed_dimensions)}"
            if failed_dimensions
            else "全部子维度未全部通过或存在未通过项"
        )
        return False, f"不通过：评分卡 overall_passed=False（{detail}）"

    exempted = {"leakage"} if not require_no_leakage else set()
    if not require_no_label_noise:
        exempted.add("label_noise")
    blocking_failed = [
        name for name in failed_dimensions if name not in exempted
    ]
    if blocking_failed:
        return False, f"不通过：子维度未达标：{', '.join(blocking_failed)}"
    if overall_score < min_score:
        return False, f"不通过：总分 {overall_score} < 最低分 {min_score}"
    if failed_dimensions:
        # 仅剩 require_no_* 显式豁免的失败维度：通过但如实披露。
        return True, f"通过：总分 {overall_score}（已豁免维度：{', '.join(failed_dimensions)}）"
    return True, f"通过：总分 {overall_score}，所有子维度达标"
