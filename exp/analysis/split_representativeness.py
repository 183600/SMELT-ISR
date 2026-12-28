# 切分代表性验证（2026-12-15 批次，数据处理科研方法改进）。
#
# 动机：现有管线只保证 train/val/test「互不重叠、首尾相接」，
# 缺乏对「val/test 是否代表 train 分布」的验证。val 用于选型/早停，
# test 用于最终评估，若 val/test 与 train 分布差异过大，选型与
# 最终评估都可能失效（例如 val 全是论坛体而 train 主要是新闻体）。
# 本段按字节分布、二元组分布、条件分布、群组长度分布、未见
# 标签占比等多维度比较 val/test 与 train，输出代表性审计段，
# 让代表性问题在训练前可见而非事后才知。
#
# 约束：只读（不改数据）；是否核对 test 由调用方的 include_test
# 决定（没有对应的 CLI 开关）：ByteDataset 的数据审计在数据集带
# test split 时自动带上，其它调用方默认只核对 val；结果仅进
# data_audit，不改变任何硬门或早停逻辑；无随机性。

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch

from exp.part_006_dataset import _iter_group_spans  # local import, no cycle
from exp.part_007_data_pipeline import _js_distance, _subtract_byte_intervals

# 字节/二元组/条件 JS 距离超过该值时报非代表性警告。
_REPRESENTATIVENESS_SHIFT_WARN = 0.10

# 未见标签占比超过该值时报警告。
_REPRESENTATIVENESS_UNSEEN_WARN = 1e-4

# 群组长度 total variation 超过该值时报长度分布非代表性警告。
_REPRESENTATIVENESS_LENGTH_TV_WARN = 0.20

# 评估 split 字节数少于该值时跳过代表性检查（抽样噪声淹没信号）。
_REPRESENTATIVENESS_MIN_BYTES = 4096

_REPR_SCHEMA = "smelt-isr/split-representativeness/v1"


def _split_byte_distribution(
    dataset,
    split: str,
    excluded_spans: list[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, int]:
    """返回 split 的归一化字节分布与实际字节数。

    ``excluded_spans`` 与 ``ByteDataset.train_excluded_spans`` 同为
    绝对语料坐标，``dataset.split_bounds`` 也是绝对偏移；而
    ``dataset.<split>`` 张量是 split 相对的。区间必须先减去 split
    起点再切片：此前直接用绝对偏移切相对张量，val/test 的切片
    越出张量范围而恒为空，``used`` 却仍按区间长度累计，任何
    val/test 都被报告成 JS=sqrt(0.5) 的「最大差异」。
    """
    tokens = getattr(dataset, split)
    begin, end = dataset.split_bounds[split]
    counts = torch.zeros(256, dtype=torch.int64)
    intervals = _subtract_byte_intervals(begin, end, list(excluded_spans or []))
    used = 0
    for span_begin, span_end in intervals:
        if span_end - span_begin < 1:
            continue
        block = tokens[span_begin - begin : span_end - begin]
        counts += torch.bincount(block.to(torch.int64), minlength=256)
        used += span_end - span_begin
    if used <= 0:
        return torch.zeros(256, dtype=torch.float64), 0
    return counts.to(torch.float64) / max(used, 1), used


def _split_bigram_distribution(
    dataset,
    split: str,
    excluded_spans: list[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, int]:
    """返回 split 的归一化二元组分布与实际对数。

    坐标口径与 ``_split_byte_distribution`` 相同：绝对区间减去
    split 起点后再切 split 相对的张量。
    """
    vocab_size = 256
    tokens = getattr(dataset, split)
    begin, end = dataset.split_bounds[split]
    counts = torch.zeros(vocab_size * vocab_size, dtype=torch.int64)
    intervals = _subtract_byte_intervals(begin, end, list(excluded_spans or []))
    used = 0
    for span_begin, span_end in intervals:
        if span_end - span_begin < 2:
            continue
        block = tokens[span_begin - begin : span_end - begin]
        left = block[:-1].to(torch.int64)
        right = block[1:].to(torch.int64)
        pairs = left * vocab_size + right
        counts += torch.bincount(pairs, minlength=vocab_size * vocab_size)
        used += span_end - span_begin - 1
    if used <= 0:
        return torch.zeros(vocab_size * vocab_size, dtype=torch.float64), 0
    return counts.to(torch.float64) / max(used, 1), used


def _split_conditional_distribution(
    train_bigram: torch.Tensor,
    eval_bigram: torch.Tensor,
    vocab_size: int = 256,
) -> dict[str, float]:
    """计算 eval 相对 train 的条件分布偏移（P(y|x)）。"""
    train = train_bigram.view(vocab_size, vocab_size).to(torch.float64)
    evaluation = eval_bigram.view(vocab_size, vocab_size).to(torch.float64)

    train_ctx = train.sum(dim=1)
    eval_ctx = evaluation.sum(dim=1)
    total_eval_pairs = float(eval_ctx.sum())

    if total_eval_pairs <= 0.0:
        return {
            "conditional_js": 0.0,
            "seen_context_share": 0.0,
            "unseen_transition_share": 0.0,
            "eval_pairs": 0.0,
        }

    supported = (eval_ctx > 0) & (train_ctx > 0)
    seen_pairs = float(eval_ctx[supported].sum())
    seen_context_share = seen_pairs / max(total_eval_pairs, 1)

    unseen_pairs = float((evaluation * (train == 0)).sum())
    unseen_transition_share = unseen_pairs / max(total_eval_pairs, 1)

    if seen_pairs <= 0.0:
        conditional_js = 1.0
    else:
        train_rows = train[supported] + 1.0
        eval_rows = evaluation[supported] + 1.0
        train_probs = train_rows / train_rows.sum(dim=1, keepdim=True)
        eval_probs = eval_rows / eval_rows.sum(dim=1, keepdim=True)
        mean_probs = 0.5 * (train_probs + eval_probs)

        def _kl_rows(left, right):
            return (left * (left / right).log2()).sum(dim=1)

        js_rows = 0.5 * _kl_rows(train_probs, mean_probs) + 0.5 * _kl_rows(eval_probs, mean_probs)
        distances = js_rows.clamp_min(0.0).sqrt()
        weights = eval_ctx[supported]
        conditional_js = float((distances * weights).sum() / weights.sum().clamp_min(1))

    return {
        "conditional_js": round(conditional_js, 6),
        "seen_context_share": round(seen_context_share, 6),
        "unseen_transition_share": round(unseen_transition_share, 6),
        "eval_pairs": round(total_eval_pairs, 6),
    }


def _group_length_distribution(
    dataset,
    split: str,
    excluded_spans: Optional[list[tuple[int, int]]] = None,
) -> list[int]:
    """返回 split 内各群组的长度列表（仅 group_separator 非 None 时有效）。

    ``excluded_spans`` 为绝对语料坐标（train 的清洗剔除群组）；被清洗
    剔除的群组不进入长度分布，与字节/二元组分布使用同一「有效训练
    内容」口径，避免把模型不会看到的群组算进 train 代表性对比。
    """
    separator = dataset.group_separator
    if separator is None:
        return []
    begin, end = dataset.split_bounds[split]
    excluded = set(excluded_spans or [])
    lengths: list[int] = []
    for span_start, span_end in _iter_group_spans(dataset._raw_buffer, separator, begin, end):
        if (span_start, span_end) in excluded:
            continue
        if span_end > span_start:
            lengths.append(span_end - span_start)
    return lengths


def _length_distribution_tv(
    train_lengths: list[int],
    eval_lengths: list[int],
) -> float:
    """计算两个长度分布的总变差距离（0~1）。

    按出现过的长度值建稀疏计数（Counter），避免按 max_len+1 分配
    致密直方图——群组长度上界等于群组字节数，极端超长群组会把
    OOM 风险引入审计路径（TV 只需要对出现过的取值求和）。
    """
    if not train_lengths or not eval_lengths:
        return 0.0
    train_counts = Counter(train_lengths)
    eval_counts = Counter(eval_lengths)
    all_lengths = set(train_counts) | set(eval_counts)
    train_total = float(sum(train_counts.values()))
    eval_total = float(sum(eval_counts.values()))
    tv = 0.0
    for length in all_lengths:
        if length <= 0:
            continue
        tv += abs(
            train_counts.get(length, 0) / train_total - eval_counts.get(length, 0) / eval_total
        )
    return round(0.5 * tv, 6)


def _unseen_label_share(
    train_byte: torch.Tensor,
    eval_byte: torch.Tensor,
) -> float:
    """计算 eval 中 train 未出现的字节类占比。"""
    train_total = int(train_byte.sum())
    eval_total = int(eval_byte.sum())
    if train_total <= 0 or eval_total <= 0:
        return 0.0
    train_present = train_byte > 0
    eval_unseen_mask = (eval_byte > 0) & (~train_present)
    unseen_bytes = int(eval_byte[eval_unseen_mask].sum())
    return round(unseen_bytes / max(eval_total, 1), 6)


def assess_split_representativeness(
    dataset,
    *,
    include_test: bool = False,
) -> dict[str, object]:
    """
    评估 val（及可选 test）与 train 的代表性（只读）。

    多维度比较：
    - 字节分布 JS 距离；
    - 二元组分布 JS 距离；
    - 条件分布 P(y|x) JS 距离；
    - 未见标签占比；
    - 群组长度分布 TV（仅群组语料）。

    返回 schema ``smelt-isr/split-representativeness/v1`` 的记录。
    """
    train_byte_dist, train_bytes = _split_byte_distribution(
        dataset, "train", dataset.train_excluded_spans
    )
    train_bigram_dist, train_bigram_pairs = _split_bigram_distribution(
        dataset, "train", dataset.train_excluded_spans
    )

    results: dict[str, object] = {}
    warnings: list[str] = []

    splits_to_check: list[str] = ["val"]
    if include_test and dataset.has_test:
        splits_to_check.append("test")

    for split in splits_to_check:
        if split == "test" and not dataset.has_test:
            continue
        eval_bytes_total = int(dataset.split_bounds[split][1] - dataset.split_bounds[split][0])
        if eval_bytes_total < _REPRESENTATIVENESS_MIN_BYTES:
            results[split] = {
                "skipped": True,
                "reason": f"split 字节数 {eval_bytes_total} 低于阈值 "
                f"{_REPRESENTATIVENESS_MIN_BYTES}",
            }
            continue

        eval_byte_dist, eval_bytes = _split_byte_distribution(dataset, split)
        eval_bigram_dist, eval_bigram_pairs = _split_bigram_distribution(dataset, split)

        byte_js = round(_js_distance(train_byte_dist, eval_byte_dist), 6)
        bigram_js = round(_js_distance(train_bigram_dist, eval_bigram_dist), 6)
        cond = _split_conditional_distribution(
            train_bigram_dist * max(train_bigram_pairs, 1),
            eval_bigram_dist * max(eval_bigram_pairs, 1),
        )
        unseen_share = _unseen_label_share(
            # 归一化分布 × 字节数反推的计数带浮点舍入误差
            # （c/n·n ≠ c）：未见字节只占极少数时，下游 int()
            # 截断会少算一个字节，直接改变是否越过阈值的判定。
            # 先 round 回精确的整数计数。
            (train_byte_dist * max(train_bytes, 1)).round(),
            (eval_byte_dist * max(eval_bytes, 1)).round(),
        )

        entry: dict[str, object] = {
            "bytes": eval_bytes,
            "bigram_pairs": eval_bigram_pairs,
            "byte_js": byte_js,
            "bigram_js": bigram_js,
            "byte_js_exceeds_warn": byte_js > _REPRESENTATIVENESS_SHIFT_WARN,
            "bigram_js_exceeds_warn": bigram_js > _REPRESENTATIVENESS_SHIFT_WARN,
            "conditional_js": cond["conditional_js"],
            "conditional_js_exceeds_warn": cond["conditional_js"] > _REPRESENTATIVENESS_SHIFT_WARN,
            "seen_context_share": cond["seen_context_share"],
            "unseen_transition_share": cond["unseen_transition_share"],
            "unseen_label_share": unseen_share,
            "unseen_label_exceeds_warn": unseen_share > _REPRESENTATIVENESS_UNSEEN_WARN,
        }

        # 群组长度分布 TV（仅群组语料）：train 侧与字节/二元组分布
        # 同一口径，扣除清洗剔除的群组。
        train_lengths = _group_length_distribution(
            dataset,
            "train",
            getattr(dataset, "train_excluded_spans", None),
        )
        eval_lengths = _group_length_distribution(dataset, split)
        if train_lengths and eval_lengths:
            length_tv = _length_distribution_tv(train_lengths, eval_lengths)
            entry["length_tv"] = length_tv
            entry["length_tv_exceeds_warn"] = length_tv > _REPRESENTATIVENESS_LENGTH_TV_WARN
            if length_tv > _REPRESENTATIVENESS_LENGTH_TV_WARN:
                warnings.append(
                    f"{split} 群组长度分布与 train 差异较大（TV={length_tv}）："
                    "等字节策略在两侧的有效样本构成不同，选型口径需谨慎"
                )

        results[split] = entry

        if byte_js > _REPRESENTATIVENESS_SHIFT_WARN:
            warnings.append(
                f"{split} 字节分布与 train 差异较大（JS={byte_js}）："
                "val/test 可能不具备代表性，选型与最终评估均可能失效"
            )
        if bigram_js > _REPRESENTATIVENESS_SHIFT_WARN:
            warnings.append(
                f"{split} 二元组分布与 train 差异较大（JS={bigram_js}）："
                "上下文结构与 train 不一致，泛化指标可能偏乐观或偏悲观"
            )
        if cond["conditional_js"] > _REPRESENTATIVENESS_SHIFT_WARN:
            warnings.append(
                f"{split} 条件分布与 train 差异较大（JS={cond['conditional_js']}）："
                "监督信号 P(y|x) 已漂移，选型依据的 val 损失可能不反映 test"
            )
        if unseen_share > _REPRESENTATIVENESS_UNSEEN_WARN:
            warnings.append(
                f"{split} 未见标签占比 {unseen_share}：训练集从未出现的"
                "字节类在评估集中占比过高，不可约外推误差较大"
            )

    # ---- 整体代表性摘要 ----
    any_nonrepresentative = False
    for _split, entry in results.items():
        if (
            isinstance(entry, dict)
            and not entry.get("skipped", False)
            and (
                entry.get("byte_js_exceeds_warn", False)
                or entry.get("bigram_js_exceeds_warn", False)
                or entry.get("conditional_js_exceeds_warn", False)
                or entry.get("unseen_label_exceeds_warn", False)
                or entry.get("length_tv_exceeds_warn", False)
            )
        ):
            any_nonrepresentative = True
            break

    return {
        "schema": _REPR_SCHEMA,
        "results": results,
        "any_nonrepresentative": bool(any_nonrepresentative),
        "warn_threshold": _REPRESENTATIVENESS_SHIFT_WARN,
        "unseen_warn_threshold": _REPRESENTATIVENESS_UNSEEN_WARN,
        "length_tv_warn_threshold": _REPRESENTATIVENESS_LENGTH_TV_WARN,
        "warnings": warnings,
    }
