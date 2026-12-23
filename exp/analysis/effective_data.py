# 训练集有效唯一数据量推导（effective train data）。
#
# 动机：仓库的数据审计已经分别统计了 train 内部重复（窗口签名
# 抽样、内容定义分块指纹、群组精确指纹），但没有把这些计数转换
# 成「一个 epoch 内平均每字节唯一内容被重复看到多少次」以及它对
# 统计功效的含义。数据受限 scaling（Muennighoff et al., 2023）表明
# 重复 token 的边际收益递减；当 train 内部重复率不可忽略时，
# 「训练字节数」会高估有效数据量，基于总字节数的 MDE/种子规划
# 也会偏乐观。本模块把既有审计计数推导成显式口径，供报告与
# 种子规划引用，不重新扫描语料、不改变任何审计行为。
#
# 口径优先级（谁更穷尽用谁）：
# 1. content_chunks（内容定义分块，穷尽扫描；min_chunk ≥ seq_len+1）
# 2. groups.content_duplicates（群组精确指纹，需要群组分隔符；
#    粒度是整个群组，群组级重复率高不代表字节级重复率高）
# 3. duplicate_windows（窗口签名，超上限时按 stride 抽样，
#    只是抽样范围内的估计，必须带覆盖率解读）
#
# 约束：只读纯函数；输入是 config.json 里的 data_audit（可缺失
# 任何段，缺段时 available=false 并给原因）；无随机性。

from __future__ import annotations

import math

EFFECTIVE_DATA_SCHEMA = "smelt-isr/effective-train-data/v1"

# 有效唯一占比低于该值时提示「重复数据的边际收益递减」。
_LOW_UNIQUE_FRACTION = 0.90

# 评估 split 的有效唯一占比低于该值时提示 bootstrap 区间可能偏窄
# （与 part_010 审计的提示口径一致）。
_LOW_EVAL_UNIQUE_FRACTION = 0.98


def _ratio(numerator: object, denominator: object) -> float | None:
    """安全比例；分母非正或输入不是数值时返回 None。"""
    if isinstance(numerator, bool) or isinstance(denominator, bool):
        return None
    if not isinstance(numerator, (int, float)) or not isinstance(denominator, (int, float)):
        return None
    denominator = float(denominator)
    if denominator <= 0:
        return None
    return round(float(numerator) / denominator, 10)


_SPLIT_KEYS = ("train", "val", "test")


def _per_split_stats(
    data_audit: dict[str, object],
    *path: str,
) -> dict[str, dict[str, object]]:
    """按路径取出审计报告里的 per_split 字典（缺失时返回空）。"""
    node: object = data_audit
    for key in path:
        if not isinstance(node, dict):
            return {}
        node = node.get(key)
    if not isinstance(node, dict):
        return {}
    per_split = node.get("per_split")
    if isinstance(per_split, dict):
        return {str(k): v for k, v in per_split.items() if isinstance(v, dict) and k in _SPLIT_KEYS}
    # duplicate_windows 直接就是 {split: {...}, "train_val": {...}} 形态。
    if "train" in node:
        return {str(k): v for k, v in node.items() if isinstance(v, dict) and k in _SPLIT_KEYS}
    return {}


def _chunk_source_record(stats: dict[str, object]) -> dict[str, object] | None:
    chunks = stats.get("chunks")
    unique_chunks = stats.get("unique_chunks")
    fraction = _ratio(unique_chunks, chunks)
    if fraction is None:
        return None
    record: dict[str, object] = {
        "available": True,
        "exhaustive": True,
        "units": "chunks",
        "total": chunks,
        "unique": unique_chunks,
        "within_duplicates": stats.get("within_split_duplicates"),
        "effective_unique_fraction": fraction,
    }
    return record


def _group_source_record(stats: dict[str, object]) -> dict[str, object] | None:
    groups = stats.get("groups")
    unique_groups = stats.get("unique_groups")
    fraction = _ratio(unique_groups, groups)
    if fraction is None:
        return None
    return {
        "available": True,
        "exhaustive": True,
        "units": "groups",
        "total": groups,
        "unique": unique_groups,
        "within_duplicates": stats.get("within_split_duplicates"),
        "effective_unique_fraction": fraction,
    }


def _window_source_record(
    stats: dict[str, object],
) -> dict[str, object] | None:
    total = stats.get("total")
    within = stats.get("within_duplicates")
    if isinstance(total, bool) or isinstance(within, bool):
        return None
    if not isinstance(total, (int, float)) or not isinstance(within, (int, float)):
        return None
    if total <= 0:
        return None
    stride = stats.get("stride", 1)
    try:
        stride_value = int(stride)
    except (TypeError, ValueError):
        stride_value = 0
    # 穷尽与否只看 stride（与审计侧 _leakage_scan_coverage 同一规则）：
    # 窗口总数超过 max_windows 才按 stride>1 等间距抽样，stride == 1
    # 就是全部窗口都扫描过。此前写成「没有采样且 stride == 1」，
    # 而审计只要扫描过窗口 sampled 就非零，穷尽扫描也被判成抽样。
    exhaustive = stride_value == 1
    # 审计记录（_window_signature_scan → duplicate_windows[split]）里的
    # sampled 是「实际扫描的窗口数」，within_duplicates 也只在这些被
    # 扫描的窗口内计数：唯一窗口数与占比必须以 sampled 为分母。此前
    # 把 sampled 当布尔值，占比改用窗口总数 total 做分母，抽样扫描
    # （stride>1）时占比被系统性高估，且重复越多偏差越大
    # （偏差约为 (stride-1) × within / total）。
    sampled = stats.get("sampled")
    if (
        isinstance(sampled, bool)
        or not isinstance(sampled, (int, float))
        or not math.isfinite(sampled)
        or sampled <= 0
    ):
        # sampled 缺失或无法解读：穷尽扫描时窗口总数就是扫描数，
        # 可以作分母；抽样扫描没有采样规模就无法解读占比，该来源
        # 按不可用处理，不给出可能失真的数字。
        if not exhaustive:
            return None
        sampled = total
    unique = sampled - within
    fraction = _ratio(unique, sampled)
    if fraction is None:
        return None
    return {
        "available": True,
        "exhaustive": exhaustive,
        "units": "windows",
        "total": total,
        "unique": unique,
        "within_duplicates": within,
        "effective_unique_fraction": fraction,
        "sampled": sampled,
        "stride": stride,
    }


_SOURCE_ORDER = (
    ("content_chunks", _chunk_source_record),
    ("groups", _group_source_record),
    ("windows", _window_source_record),
)


def derive_effective_train_data(
    data_audit: dict[str, object],
    *,
    current_seeds: int | None = None,
) -> dict[str, object]:
    """从 data_audit 推导 train 有效唯一数据量口径（只读纯函数）。

    返回 schema ``smelt-isr/effective-train-data/v1`` 的记录：

    - ``sources``：每个可用来源的重复统计与有效唯一占比；
    - ``primary_source``：按「穷尽程度」选择的口径名；
    - ``effective_unique_fraction``：主口径下唯一单元占比（0~1）；
    - ``repetition_factor``：1/fraction，即「平均每份唯一内容在
      一个 epoch 内被看到的次数」的近似（重复单元按计数折算）；
    - ``mde_inflation_relative``：√(1/fraction)，与清洗统计影响
      （quantify_cleaning_statistical_impact）同一公式口径：有效
      样本量缩到 fraction 倍时，同功效 MDE 放大该倍数；
    - ``seeds_needed_same_power``：给定 current_seeds 时维持同功效
      所需种子数（ceil(seeds / fraction)）；
    - ``eval_splits``：val/test 的同口径统计（评估 split 内部重复
      会把重复窗口当独立抽样单位，bootstrap 区间可能偏窄）；
    - ``notes``：解读提示（只提示，不改变任何判定）。

    输入可来自任意 run 目录的 config.json ``data_audit`` 段；段
    缺失时对应来源标记不可用，全部缺失时 ``available=false``。
    """
    if not isinstance(data_audit, dict):
        raise ValueError("data_audit 必须是字典（config.json 的 data_audit 段）")
    if current_seeds is not None and (
        isinstance(current_seeds, bool) or not isinstance(current_seeds, int) or current_seeds < 1
    ):
        raise ValueError("current_seeds 必须是正整数或 None")

    chunk_stats = _per_split_stats(data_audit, "content_chunks")
    group_stats = _per_split_stats(data_audit, "groups", "content_duplicates")
    window_stats = _per_split_stats(data_audit, "duplicate_windows")

    train_sources: dict[str, dict[str, object]] = {}
    for name, builder in _SOURCE_ORDER:
        stats_map = {
            "content_chunks": chunk_stats,
            "groups": group_stats,
            "windows": window_stats,
        }[name]
        record = builder(stats_map.get("train", {}))
        if record is not None:
            train_sources[name] = record

    eval_sources: dict[str, dict[str, object]] = {}
    for split in ("val", "test"):
        split_records: dict[str, dict[str, object]] = {}
        for name, builder in _SOURCE_ORDER:
            stats_map = {
                "content_chunks": chunk_stats,
                "groups": group_stats,
                "windows": window_stats,
            }[name]
            record = builder(stats_map.get(split, {}))
            if record is not None:
                split_records[name] = record
        if split_records:
            eval_sources[split] = split_records

    available = bool(train_sources)
    notes: list[str] = []
    primary_source: str | None = None
    fraction: float | None = None

    if available:
        for name, _ in _SOURCE_ORDER:
            if name in train_sources:
                primary_source = name
                fraction = float(train_sources[name]["effective_unique_fraction"])
                break
        if fraction is not None and fraction < _LOW_UNIQUE_FRACTION:
            notes.append(
                f"train 有效唯一占比 {fraction:.4f} 低于 "
                f"{_LOW_UNIQUE_FRACTION}：一个 epoch 内平均每份唯一内容"
                f"被重复看到约 {1.0 / max(fraction, 1e-10):.2f} 次；"
                "重复 token 的边际收益递减，按总字节数解读数据规模会"
                "高估有效数据量"
            )
        if primary_source == "windows":
            record = train_sources["windows"]
            # 只要窗口来源不是穷尽扫描就提示：此前按 sampled 的真值
            # 判断，而审计只要扫描过窗口 sampled 就非零，穷尽扫描也
            # 被提示为「按 stride 抽样」。
            if not record.get("exhaustive", False):
                notes.append(
                    "窗口来源按 stride 抽样：该占比只是抽样范围内的估计，"
                    "应以穷尽的 content_chunks 段为准（需要重新运行审计"
                    "或启用数据卡归档）"
                )
        if primary_source == "groups":
            notes.append(
                "群组口径的粒度是整个群组：群组级重复率高不直接等于"
                "字节级重复率高，解读时结合 content_chunks 段"
            )
        for split, split_records in eval_sources.items():
            record = split_records.get(primary_source or "windows")
            if record is None:
                continue
            eval_fraction = float(record["effective_unique_fraction"])
            if eval_fraction < _LOW_EVAL_UNIQUE_FRACTION:
                notes.append(
                    f"{split} 内部存在重复单元（有效唯一占比 "
                    f"{eval_fraction:.4f}）：固定窗口 bootstrap 会把重复"
                    "窗口当作独立抽样单位，评估区间可能偏窄"
                )
    else:
        notes.append(
            "data_audit 中没有可用的 train 重复统计段"
            "（content_chunks / groups / duplicate_windows 均缺失）"
        )

    result: dict[str, object] = {
        "schema": EFFECTIVE_DATA_SCHEMA,
        "available": available,
        "primary_source": primary_source,
        "sources": train_sources,
        "eval_splits": eval_sources,
        "effective_unique_fraction": fraction,
        "repetition_factor": (round(1.0 / fraction, 6) if fraction and fraction > 0 else None),
        "mde_inflation_relative": (
            round(1.0 / math.sqrt(fraction), 6) if fraction and fraction > 0 else None
        ),
        "seeds_needed_same_power": (
            math.ceil(current_seeds / fraction)
            if current_seeds is not None and fraction and fraction > 0
            else None
        ),
        "current_seeds": current_seeds,
        "notes": notes,
    }
    return result


def format_effective_train_data_summary(
    report: dict[str, object],
    *,
    label: str = "",
) -> list[str]:
    """把有效数据量报告渲染成控制台可读行。"""
    prefix = f"[effective-data] {label}".rstrip() if label else "[effective-data]"
    if not report.get("available", False):
        lines = [f"{prefix} 不可用"]
        for note in report.get("notes", []):
            lines.append(f"{prefix} [note] {note}")
        return lines
    fraction = report.get("effective_unique_fraction")
    repetition = report.get("repetition_factor")
    inflation = report.get("mde_inflation_relative")
    source = report.get("primary_source")
    lines = [
        f"{prefix} 主口径={source} 有效唯一占比={fraction} "
        f"重复因子≈{repetition}× MDE 膨胀≈×{inflation}"
    ]
    seeds = report.get("seeds_needed_same_power")
    if seeds is not None:
        lines.append(
            f"{prefix} 维持同功效所需种子数（当前 {report.get('current_seeds')}）：{seeds}"
        )
    for note in report.get("notes", []):
        lines.append(f"{prefix} [note] {note}")
    return lines
