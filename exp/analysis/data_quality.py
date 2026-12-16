# 群组级数据质量评分（2026-12-15 批次，数据处理科研方法改进）。
#
# 动机：现有清洗管线是「二值剔除」（群组进 train 或被整组删除），
# 缺乏对「数据质量」的连续度量。二值剔除无法表达「该群组质量
# 中等、可降采样而非删除」的细微决策，也无法在训练时按质量
# 加权采样。本段按研究者声明的领域清单与群组边界，对每个训练
# 群组打多维度质量分（0~1），输出可供 --doc-weights 使用的软权重，
# 并把分布写入 data_audit.data_quality，让清洗决策从「留/删」扩展
# 为「留 / 降权 / 软剔除」。
#
# 约束：只读（不删除/不改写任何字节）；全部证据只进 data_quality 段；
# 默认不改变任何硬门行为；不改变采样概率（除非显式
# --quality-weighted-sampling）；test 默认不参与；无随机性。

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

from exp.part_006_dataset import _iter_group_spans  # local import, no cycle
from exp.part_007_data_pipeline import _js_distance  # local import, no cycle

# 可读性下限：连续单一字节占比超过该值时，群组被标记为低信息。
_READABILITY_TOP_BYTE_WARN = 0.90

# 字节多样性下限：出现的不同字节类少于该值时，群组被标记为贫乏。
_READABILITY_MIN_BYTE_TYPES = 16

# 重复率上限：群组内与自身前一半内容的二元组重叠比例超过该值时，
# 群组被标记为高度重复（转载/拼接低信息）。
_DUPLICATION_SELF_OVERLAP_WARN = 0.70

# 短群组下限：字节数少于该值的群组被标记为过短（上下文不足）。
_GROUP_MIN_BYTES = 64

# 超长群组上限：字节数超过该值的群组被标记为超长（等字节策略
# 下会被超长文档主导）。
_GROUP_MAX_BYTES_WARN = 1_000_000

# 质量分权重（各维度贡献比例，总和为 1）。
_QUALITY_WEIGHTS = {
    "readability": 0.30,  # 单字节分布与二元组多样性
    "duplication": 0.30,  # 群组内自我重复率
    "length": 0.20,  # 长度是否落在合理区间
    "diversity": 0.20,  # 出现字节类数与频次均匀性
}

_QUALITY_SCHEMA = "smelt-isr/data-quality/v1"

# 低质量分阈值：低于此分的群组被标记为低质量。
_LOW_QUALITY_SCORE = 0.40

# 可读性告警阈值。
_READABILITY_WARN = 0.30

# 长度告警阈值。
_LENGTH_WARN = 0.50

# 多样性告警阈值。
_DIVERSITY_WARN = 0.30


def _byte_entropy(counts: torch.Tensor) -> float:
    """归一化香农熵（0~1，1 表示 256 类均匀分布）。"""
    total = int(counts.sum())
    if total <= 0:
        return 0.0
    probs = counts.to(torch.float64) / max(total, 1)
    mask = probs > 0
    if not mask.any():
        return 0.0
    entropy = float(-(probs[mask] * probs[mask].log2()).sum())
    return round(entropy / math.log2(256.0), 6)


def _bigram_entropy(counts: torch.Tensor) -> float:
    """归一化二元组香农熵（0~1）。"""
    total = int(counts.sum())
    if total <= 0:
        return 0.0
    probs = counts.to(torch.float64) / max(total, 1)
    mask = probs > 0
    if not mask.any():
        return 0.0
    entropy = float(-(probs[mask] * probs[mask].log2()).sum())
    max_entropy = math.log2(256.0 * 256.0)
    return round(entropy / max_entropy, 6)


def _top_byte_share(counts: torch.Tensor) -> float:
    """最高频字节占比（0~1，越低越多样）。"""
    total = int(counts.sum())
    if total <= 0:
        return 0.0
    return round(float(counts.max()) / max(total, 1), 6)


def _group_byte_counts(
    raw: memoryview,
    begin: int,
    end: int,
) -> torch.Tensor:
    """统计 [begin, end) 内的字节频次（256 类，int64）。"""
    counts = torch.zeros(256, dtype=torch.int64)
    position = begin
    step = max(1, 1 << 20)
    while position < end:
        stop = min(position + step, end)
        block = torch.frombuffer(
            bytearray(raw[position:stop]),
            dtype=torch.uint8,
        )
        counts += torch.bincount(block, minlength=256)
        position = stop
    return counts


def _group_bigram_counts(
    raw: memoryview,
    begin: int,
    end: int,
) -> torch.Tensor:
    """统计 [begin, end) 内的相邻字节对频次（256*256，int64）。"""
    vocab_size = 256
    counts = torch.zeros(vocab_size * vocab_size, dtype=torch.int64)
    if end - begin < 2:
        return counts
    position = begin
    step = max(2, 1 << 20)
    while position < end - 1:
        stop = min(position + step, end)
        block_view = raw[position:stop]
        block = torch.frombuffer(
            bytearray(block_view) if block_view.readonly else block_view,
            dtype=torch.uint8,
        )
        left = block[:-1].to(torch.int64)
        right = block[1:].to(torch.int64)
        counts += torch.bincount(
            left * vocab_size + right,
            minlength=vocab_size * vocab_size,
        )
        if stop >= end:
            break
        position = stop - 1
    return counts


def _self_overlap_score(
    raw: memoryview,
    begin: int,
    end: int,
    seq_len: int,
) -> float | None:
    """
    群组内自我重复评分（0~1，越低越重复）。

    取群组前半段与后半段的字节直方图，计算 JS 距离；距离越小
    说明前后两半分布越相似（即群组内容高度重复/自相似）。
    群组过短时返回 None（无法计算）。
    """
    if end - begin < 2 * (seq_len + 1):
        return None
    mid = (begin + end) // 2
    left_counts = _group_byte_counts(raw, begin, mid)
    right_counts = _group_byte_counts(raw, mid, end)
    left_total = int(left_counts.sum())
    right_total = int(right_counts.sum())
    if left_total <= 0 or right_total <= 0:
        return None
    distance = _js_distance(
        left_counts.to(torch.float64) / left_total,
        right_counts.to(torch.float64) / right_total,
    )
    return round(distance, 6)


def score_group_quality(
    raw: memoryview,
    group_id: int,
    group_begin: int,
    group_end: int,
    seq_len: int,
) -> dict[str, object]:
    """
    对单个群组打多维度质量分（0~1，越高越高质）。

    维度：
    - readability：基于字节熵、二元组熵、最高频字节占比的综合可读性；
    - duplication：基于群组内前后半段字节分布 JS 距离的去重复性；
    - length：基于群组长度是否落在 [_GROUP_MIN_BYTES, _GROUP_MAX_BYTES_WARN]；
    - diversity：基于出现字节类数与分布均匀性。

    返回 schema ``smelt-isr/data-quality/v1`` 的群组质量记录。
    """
    length = group_end - group_begin
    counts = _group_byte_counts(raw, group_begin, group_end)
    bigram_counts = _group_bigram_counts(raw, group_begin, group_end)

    # ---- readability：可读性 ----
    entropy = _byte_entropy(counts)
    bigram_ent = _bigram_entropy(bigram_counts)
    top_share = _top_byte_share(counts)
    byte_types = int((counts > 0).sum())
    readability_components = [
        entropy,  # 字节熵（高=好）
        bigram_ent,  # 二元组熵（高=好）
        max(0.0, 1.0 - top_share),  # 非主导字节占比（高=好）
    ]
    readability = round(sum(readability_components) / len(readability_components), 6)

    # ---- duplication：去重复性（JS 距离越高=前后两半越不同=越好）----
    overlap = _self_overlap_score(raw, group_begin, group_end, seq_len)
    duplication: float | None = None
    if overlap is not None:
        duplication = round(overlap, 6)

    # ---- length：长度合理性 ----
    if length < _GROUP_MIN_BYTES:
        length_score = round(length / max(_GROUP_MIN_BYTES, 1), 6)
    elif length > _GROUP_MAX_BYTES_WARN:
        length_score = round(_GROUP_MAX_BYTES_WARN / max(length, 1), 6)
    else:
        length_score = 1.0

    # ---- diversity：字节类数与分布均匀性 ----
    max_types = 256.0
    type_coverage = round(byte_types / max_types, 6)
    uniform_penalty = (top_share - (1.0 / 256.0)) / (1.0 - (1.0 / 256.0))
    uniformity = round(max(0.0, 1.0 - uniform_penalty), 6)
    diversity = round((type_coverage + uniformity) / 2.0, 6)

    # ---- 加权总分（仅对有定义的维度计算，缺失维度按 0 权重重归一化）----
    dim_scores: list[tuple[str, float | None, float]] = [
        ("readability", readability, _QUALITY_WEIGHTS["readability"]),
        ("duplication", duplication, _QUALITY_WEIGHTS["duplication"]),
        ("length", length_score, _QUALITY_WEIGHTS["length"]),
        ("diversity", diversity, _QUALITY_WEIGHTS["diversity"]),
    ]
    weighted_sum = 0.0
    total_weight = 0.0
    dim_detail: dict[str, object] = {}
    for name, score, weight in dim_scores:
        if score is not None:
            weighted_sum += score * weight
            total_weight += weight
        dim_detail[name] = {
            "score": score,
            "weight": weight,
        }
    overall = round(weighted_sum / total_weight, 6) if total_weight > 0 else None

    # ---- 软权重建议：基于总分的采样权重（0~1，可直接用作 doc_weights）----
    soft_weight = round(max(0.0, min(1.0, overall)), 6) if overall is not None else None

    return {
        "schema": _QUALITY_SCHEMA,
        "group_id": int(group_id),
        "group_begin": int(group_begin),
        "group_end": int(group_end),
        "length": int(length),
        "byte_types": int(byte_types),
        "top_byte_share": top_share,
        "byte_entropy": entropy,
        "bigram_entropy": bigram_ent,
        "self_overlap_js": overlap,
        "dimensions": dim_detail,
        "overall": overall,
        "soft_weight": soft_weight,
        "warnings": _group_quality_warnings(
            readability, duplication, length_score, diversity, length
        ),
    }


def _group_quality_warnings(
    readability: float,
    duplication: float | None,
    length_score: float,
    diversity: float,
    length: int,
) -> list[str]:
    """基于各维度分生成提示性警告（只读，不改变任何决策）。"""
    warnings: list[str] = []
    if readability < _READABILITY_WARN:
        warnings.append(
            f"可读性偏低（{readability}）：字节/二元组分布高度集中，可能是填充、重复字符或编码损坏"
        )
    if duplication is not None and duplication < _DUPLICATION_SELF_OVERLAP_WARN:
        warnings.append(
            f"群组内自我重复较高（JS 距离 {duplication}）：前后两半"
            "字节分布相近，内容可能为转载或低信息拼接"
        )
    if length_score < _LENGTH_WARN:
        warnings.append(
            f"群组长度异常（{length}B）：过短（上下文不足）或过长（等字节策略下会被超长文档主导）"
        )
    if diversity < _DIVERSITY_WARN:
        warnings.append(
            f"字节多样性偏低（{diversity}）：出现字节类少或分布高度不均，信息密度可能不足"
        )
    return warnings


def score_all_train_groups(
    dataset,
    seq_len: int,
) -> dict[str, object]:
    """
    对训练 split 内全部群组打质量分（只读，不改变数据集）。

    返回：
    - ``groups``：逐群组质量记录列表；
    - ``summary``：整体统计（均值/中位数/标准差、低质量群组数、
      软权重总和、可用作 --doc-weights 的权重列表）；
    - ``recommended_doc_weights``：基于质量分的软权重列表（与群组
      序号对齐，可直接传入 --doc-weights，总和归一化为 1）；
    - ``schema``：``smelt-isr/data-quality/v1``。
    """
    separator = dataset.group_separator
    if separator is None:
        return {
            "schema": _QUALITY_SCHEMA,
            "available": False,
            "reason": "需要 --group-separator 才能对群组打质量分",
            "groups": [],
            "summary": {},
            "recommended_doc_weights": None,
        }

    n_train = int(dataset.split_bounds["train"][1])
    groups: list[dict[str, object]] = []
    for group_id, (span_start, span_end) in enumerate(
        _iter_group_spans(dataset._raw_buffer, separator, 0, n_train)
    ):
        record = score_group_quality(
            dataset._raw,
            group_id,
            span_start,
            span_end,
            seq_len,
        )
        groups.append(record)

    overall_scores = [g["overall"] for g in groups if g.get("overall") is not None]
    soft_weights = [g["soft_weight"] for g in groups if g.get("soft_weight") is not None]

    summary: dict[str, object] = {
        "groups_total": len(groups),
        "groups_scored": len(overall_scores),
    }
    if overall_scores:
        mean_score = sum(overall_scores) / len(overall_scores)
        sorted_scores = sorted(overall_scores)
        n_scores = len(sorted_scores)
        median_score = (
            sorted_scores[n_scores // 2]
            if n_scores % 2 == 1
            else (sorted_scores[n_scores // 2 - 1] + sorted_scores[n_scores // 2]) / 2
        )
        variance = sum((s - mean_score) ** 2 for s in overall_scores) / max(len(overall_scores), 1)
        summary.update(
            {
                "mean": round(mean_score, 6),
                "median": round(median_score, 6),
                "std": round(math.sqrt(variance), 6),
                "min": round(min(overall_scores), 6),
                "max": round(max(overall_scores), 6),
                "low_quality_count": sum(1 for s in overall_scores if s < _LOW_QUALITY_SCORE),
                "low_quality_fraction": round(
                    sum(1 for s in overall_scores if s < _LOW_QUALITY_SCORE)
                    / max(len(overall_scores), 1),
                    6,
                ),
            }
        )
        if soft_weights:
            weight_total = sum(soft_weights)
            if weight_total > 0:
                normalized_weights = [round(w / weight_total, 6) for w in soft_weights]
                summary["recommended_doc_weights_total"] = round(weight_total, 6)
                summary["recommended_doc_weights"] = normalized_weights
            else:
                summary["recommended_doc_weights"] = None
                summary["recommended_doc_weights_total"] = 0.0
    else:
        summary["recommended_doc_weights"] = None
        summary["recommended_doc_weights_total"] = None

    return {
        "schema": _QUALITY_SCHEMA,
        "available": True,
        "groups": groups,
        "summary": summary,
        "recommended_doc_weights": summary.get("recommended_doc_weights"),
    }


def build_data_quality_audit(
    dataset,
    seq_len: int,
) -> dict[str, object]:
    """
    构建数据质量审计段（只读，schema ``smelt-isr/data-quality/v1``）。

    该段可并入 config.json 的 data_audit，供 --compare 与
    预注册核对「数据质量协议」是否一致。不改变任何采样
    或清洗决策；仅在 --quality-weighted-sampling 显式开启时，
    建议的 doc_weights 才会被采用。
    """
    scored = score_all_train_groups(dataset, seq_len)
    return {
        "schema": _QUALITY_SCHEMA,
        "available": scored.get("available", False),
        "summary": scored.get("summary", {}),
        "groups": scored.get("groups", []),
        "recommended_doc_weights": scored.get("recommended_doc_weights"),
        "reason": scored.get("reason"),
    }
