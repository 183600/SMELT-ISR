# 训练期数据漂移监控（2026-12-15 批次，数据处理科研方法改进）。
#
# 动机：现有数据审计只在加载时做一次（split 切分、清洗、分布偏移），
# 缺乏对「训练期批次分布是否持续代表完整 train split」的在线监控。
# 若采样器 bug、缩放截断、或加权采样导致训练批逐步偏离预期分布，
# 单次加载时审计无法发现。本段在训练检查点处采样固定批次，将其
# 字节/二元组分布与完整 train split 做 JS 距离比较，写入
# data_audit.data_drift，让漂移在训练期间可见而非事后才知。
#
# 约束：只读（不改模型权重、不改数据）；评估窗口固定、不随机；
# test 默认不参与；每个检查点只抽取固定数量批次，开销可控；
# 结果仅进 data_audit，不改变任何硬门或早停逻辑。

from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

import torch

from exp.part_006_dataset import _expected_window_pairs  # local import, no cycle
from exp.part_007_data_pipeline import (
    _byte_bigram_counts,
    _js_distance,
    _subtract_byte_intervals,
)

# 每个检查点采样的批次数（固定，保证跨检查点可比）。
_DRIFT_BATCHES_PER_CHECKPOINT = 4

# 每批窗口数（固定 batch_size，与 probe 口径一致）。
_DRIFT_BATCH_SIZE = 4

# byte/bigram JS 距离超过该值时报漂移警告。
_DRIFT_SHIFT_WARN = 0.10

# 条件分布 JS 距离超过该值时报监督漂移警告。
_DRIFT_CONDITIONAL_SHIFT_WARN = 0.10

_DRIFT_SCHEMA = "smelt-isr/data-drift/v1"


def _batch_byte_counts(
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """统计批次内输入 x 与目标 y 的字节频次（各 256 类，int64）。"""
    x_counts = torch.bincount(
        x.to(torch.int64).reshape(-1),
        minlength=256,
    )
    y_counts = torch.bincount(
        y.to(torch.int64).reshape(-1),
        minlength=256,
    )
    return x_counts, y_counts


def _batch_bigram_counts_local(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """统计批次内 (x_t, y_t) 相邻对的频次（256*256，int64）。"""
    vocab_size = 256
    pairs = x.to(torch.int64).reshape(-1) * vocab_size + y.to(torch.int64).reshape(-1)
    return torch.bincount(pairs, minlength=vocab_size * vocab_size)


def _split_full_distributions(
    dataset,
    split: str,
    excluded_spans: list[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    返回 split 的全量字节计数、二元组计数与条件二元组计数。

    清洗区间不参与统计，与训练窗口/统计基线口径一致。
    """
    tokens = getattr(dataset, split)
    begin, end = dataset.split_bounds[split]
    byte_counts = torch.zeros(256, dtype=torch.int64)
    bigram_counts = torch.zeros(256 * 256, dtype=torch.int64)

    intervals = _subtract_byte_intervals(begin, end, list(excluded_spans or []))
    for span_begin, span_end in intervals:
        if span_end - span_begin < 1:
            continue
        block = tokens[span_begin:span_end]
        byte_counts += torch.bincount(block.to(torch.int64), minlength=256)
        if span_end - span_begin >= 2:
            left = block[:-1].to(torch.int64)
            right = block[1:].to(torch.int64)
            pairs = left * 256 + right
            bigram_counts += torch.bincount(pairs, minlength=256 * 256)

    conditional_counts = bigram_counts.view(256, 256).to(torch.float64)
    row_sums = conditional_counts.sum(dim=1, keepdim=True).clamp_min(1)
    conditional_counts = (conditional_counts / row_sums).view(-1)
    return byte_counts, bigram_counts, conditional_counts


def _sample_checkpoint_batches(
    dataset,
    split: str,
    batch_size: int,
    batches: int,
    seed: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    从指定 split 采样固定批次（可复现，与 probe 口径一致）。

    直接复用 ``dataset.batch`` 口径，保证与训练实际数据一致；
    不再对 start 做跨 split 交叉验证（start 来自 train，而
    batch 来自指定 split，直接比较会越界）。

    每个批次使用独立的随机状态（通过连续调用同一个 generator），
    确保多次采样获得不同的数据片段，从而使漂移检测能真正反映
    训练批与完整 split 之间的分布差异。
    """
    generator = torch.Generator().manual_seed(seed)
    result: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(batches):
        x, y = dataset.batch(split, batch_size, generator, device)
        result.append((x, y))
    return result


def _drift_js_metrics(
    source_dist: dict[str, torch.Tensor],
    batch_list: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float, float]:
    """
    聚合采样批次的字节/二元组/条件分布，与参照分布比较 JS 距离。

    返回（byte_js, bigram_js, conditional_js），均为保留 6 位小数
    的有限浮点。
    """
    agg_byte = torch.zeros(256, dtype=torch.int64)
    agg_bigram = torch.zeros(256 * 256, dtype=torch.int64)
    agg_cond_bigram = torch.zeros(256 * 256, dtype=torch.int64)
    for x, y in batch_list:
        x_counts, y_counts = _batch_byte_counts(x, y)
        agg_byte += x_counts + y_counts
        agg_bigram += _batch_bigram_counts_local(x, y)
        agg_cond_bigram += _batch_bigram_counts_local(x, y)

    ref_byte = source_dist["byte"]
    ref_bigram = source_dist["bigram"]
    ref_cond = source_dist["conditional"]
    byte_js = round(
        _js_distance(
            ref_byte.to(torch.float64) / max(int(ref_byte.sum()), 1),
            agg_byte.to(torch.float64) / max(int(agg_byte.sum()), 1),
        ),
        6,
    )
    bigram_js = round(
        _js_distance(
            ref_bigram.to(torch.float64) / max(int(ref_bigram.sum()), 1),
            agg_bigram.to(torch.float64) / max(int(agg_bigram.sum()), 1),
        ),
        6,
    )
    # 条件分布 P(y\|x)：对二元组计数按行归一化，再比较。
    agg_cond = agg_cond_bigram.view(256, 256).to(torch.float64)
    agg_row_sums = agg_cond.sum(dim=1, keepdim=True).clamp_min(1)
    agg_cond = (agg_cond / agg_row_sums).view(-1)
    cond_js = round(
        _js_distance(
            ref_cond,
            agg_cond,
        ),
        6,
    )
    return byte_js, bigram_js, cond_js


def monitor_data_drift(
    dataset,
    device: torch.device,
    *,
    checkpoint_step: int,
    batches: int = _DRIFT_BATCHES_PER_CHECKPOINT,
    batch_size: int = _DRIFT_BATCH_SIZE,
    seed: int = 20240607,
    include_val: bool = True,
    include_test: bool = False,
) -> dict[str, object]:
    """
    在指定训练步数处监控数据漂移（只读）。

    对每个纳入的 split 采样固定批次，将其字节/二元组/条件分布与
    该 split 自己的全量分布做 JS 距离比较（train 入口即训练批 vs
    完整 train split；val/test 检验各自的采样是否持续代表完整
    split）。距离过大表明采样批次分布已漂离预期，训练/评估指标
    可能不再反映完整语料的泛化能力。

    返回 schema ``smelt-isr/data-drift/v1`` 的记录，可并入
    metrics.jsonl 或 data_audit.data_drift。
    """
    seq_len = dataset.seq_len
    _ = seq_len  # 保留供未来扩展（按 seq_len 切分批次）
    train_byte, train_bigram, train_cond = _split_full_distributions(
        dataset, "train", dataset.train_excluded_spans
    )
    train_total = int(train_byte.sum())

    drift_entries: list[dict[str, object]] = []
    warnings: list[str] = []

    splits_to_check: list[str] = ["train"]
    if include_val and dataset.val.numel() > 0:
        splits_to_check.append("val")
    if include_test and dataset.has_test:
        splits_to_check.append("test")

    for split in splits_to_check:
        if split == "train":
            source_dist = {
                "byte": train_byte,
                "bigram": train_bigram,
                "conditional": train_cond,
            }
        else:
            eval_byte, eval_bigram, eval_cond = _split_full_distributions(
                dataset,
                split,
                (dataset.train_excluded_spans if split == "train" else []),
            )
            source_dist = {
                "byte": eval_byte,
                "bigram": eval_bigram,
                "conditional": eval_cond,
            }

        try:
            batch_list = _sample_checkpoint_batches(
                dataset, split, batch_size, batches, seed, device
            )
        except (AssertionError, RuntimeError, ValueError) as error:
            drift_entries.append(
                {
                    "split": split,
                    "checkpoint_step": checkpoint_step,
                    "error": str(error),
                    "sampled": False,
                }
            )
            warnings.append(f"{split} split 在步 {checkpoint_step} 的漂移采样失败：{error}")
            continue

        # 聚合批次并与该 split 自己的参照分布比较（口径见
        # _drift_js_metrics；此前误把所有 split 都与 train 全量比较，
        # val/test 条目实际报告的是 train/val 内容差异而非采样漂移）。
        byte_js, bigram_js, cond_js = _drift_js_metrics(source_dist, batch_list)

        entry: dict[str, object] = {
            "split": split,
            "checkpoint_step": int(checkpoint_step),
            "batches": int(batches),
            "batch_size": int(batch_size),
            "sampled": True,
            "byte_js": byte_js,
            "bigram_js": bigram_js,
            "conditional_js": cond_js,
            "byte_js_exceeds_warn": byte_js > _DRIFT_SHIFT_WARN,
            "bigram_js_exceeds_warn": bigram_js > _DRIFT_SHIFT_WARN,
            "conditional_js_exceeds_warn": cond_js > _DRIFT_CONDITIONAL_SHIFT_WARN,
        }
        drift_entries.append(entry)

        if byte_js > _DRIFT_SHIFT_WARN:
            warnings.append(
                f"{split} 字节分布漂移（步 {checkpoint_step}，JS={byte_js}）："
                f"采样批次字节分布已偏离完整 {split} split"
            )
        if bigram_js > _DRIFT_SHIFT_WARN:
            warnings.append(
                f"{split} 二元组分布漂移（步 {checkpoint_step}，JS={bigram_js}）："
                f"采样批次上下文分布已偏离完整 {split} split"
            )
        if cond_js > _DRIFT_CONDITIONAL_SHIFT_WARN:
            warnings.append(
                f"{split} 条件分布漂移（步 {checkpoint_step}，JS={cond_js}）："
                f"采样批次监督信号 P(y|x) 已偏离完整 {split} split"
            )

    # ---- 整体漂移摘要 ----
    max_byte_js = max(
        (
            e.get("byte_js", 0.0)
            for e in drift_entries
            if isinstance(e.get("byte_js"), (int, float))
        ),
        default=0.0,
    )
    max_bigram_js = max(
        (
            e.get("bigram_js", 0.0)
            for e in drift_entries
            if isinstance(e.get("bigram_js"), (int, float))
        ),
        default=0.0,
    )
    max_cond_js = max(
        (
            e.get("conditional_js", 0.0)
            for e in drift_entries
            if isinstance(e.get("conditional_js"), (int, float))
        ),
        default=0.0,
    )
    any_drift = (
        max_byte_js > _DRIFT_SHIFT_WARN
        or max_bigram_js > _DRIFT_SHIFT_WARN
        or max_cond_js > _DRIFT_CONDITIONAL_SHIFT_WARN
    )

    fingerprint_input = json.dumps(
        {
            "checkpoint_step": checkpoint_step,
            "entries": drift_entries,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    drift_sha256 = hashlib.sha256(fingerprint_input).hexdigest()

    return {
        "schema": _DRIFT_SCHEMA,
        "checkpoint_step": int(checkpoint_step),
        "drift_sha256": drift_sha256,
        "entries": drift_entries,
        "max_byte_js": round(max_byte_js, 6),
        "max_bigram_js": round(max_bigram_js, 6),
        "max_conditional_js": round(max_cond_js, 6),
        "any_drift": bool(any_drift),
        "warn_threshold": _DRIFT_SHIFT_WARN,
        "conditional_warn_threshold": _DRIFT_CONDITIONAL_SHIFT_WARN,
        "warnings": warnings,
    }


def compare_drift_records(
    earlier: dict[str, object],
    later: dict[str, object],
) -> dict[str, object]:
    """
    比较两个漂移记录，判定漂移是否随训练加剧（只读）。

    返回：
    - ``drift_worsened``：布尔，任何指标是否显著增大；
    - ``delta``：各指标的绝对变化；
    - ``warnings``：提示性说明。
    """
    if earlier.get("schema") != _DRIFT_SCHEMA or later.get("schema") != _DRIFT_SCHEMA:
        raise ValueError("漂移记录 schema 不匹配，不可比较")

    earlier_entries = {e["split"]: e for e in earlier.get("entries", []) if isinstance(e, dict)}
    later_entries = {e["split"]: e for e in later.get("entries", []) if isinstance(e, dict)}

    deltas: dict[str, dict[str, float]] = {}
    worsened = False
    for split in set(earlier_entries) | set(later_entries):
        entry_earlier = earlier_entries.get(split)
        entry_later = later_entries.get(split)
        if entry_earlier is None or entry_later is None:
            continue
        split_delta: dict[str, float] = {}
        for metric in ("byte_js", "bigram_js", "conditional_js"):
            ev = entry_earlier.get(metric)
            lv = entry_later.get(metric)
            if isinstance(ev, (int, float)) and isinstance(lv, (int, float)):
                delta = round(float(lv) - float(ev), 6)
                split_delta[metric] = delta
                if delta > _DRIFT_SHIFT_WARN:
                    worsened = True
        if split_delta:
            deltas[split] = split_delta

    warnings: list[str] = []
    if worsened:
        warnings.append(
            "数据漂移随训练加剧：部分 split 的 JS 距离增加超过"
            f"{_DRIFT_SHIFT_WARN}，建议检查采样器、缩放截断或加权采样"
        )
    else:
        warnings.append("数据漂移未随训练显著加剧：各 split JS 距离变化在阈值以内")

    return {
        "schema": "smelt-isr/data-drift-compare/v1",
        "earlier_step": earlier.get("checkpoint_step"),
        "later_step": later.get("checkpoint_step"),
        "deltas": deltas,
        "drift_worsened": bool(worsened),
        "warnings": warnings,
    }
