# 种子化重切分敏感性审计（2026-12-03 批次，回应
# docs/data_processing_methodology_improvements_20261129.md §6
# 的「单一切分点的方差仍不可估计」）。
#
# 动机：全部切分审计（分布偏移、重复窗口、近重复、时间边界
# 漂移）都只在一个切分点上成立。协议冻结了 val/test 比例，但
# 「比例相同、边界落在相邻群组/字节位置」的切分同样合理——
# 若换一个这样的边界，train↔val 偏移统计量会怎么变？单切分
# 无法回答，审计结论默认承担了不可见的切分点选择风险。
#
# 本段用 K 个确定性子种子重切语料（重切分各自抖动切分点，
# 比例保持在标称值的 ±50% 相对误差内），重算 train↔val 的
# 单字节/二元组 JS 与 val 未见字节值，报告跨重切分的
# mean/sd/min/max，并把观测切分点的统计量换算成 z 分数。
#
# 约束：只读（不删除/不改写任何字节，不改动原数据集的切分）；
# 证据只进 ``resplit_sensitivity`` 段与 ``warnings``，不改变任何
# 硬门行为；test 不参与（切分点敏感性在训练前审计，重切分
# 只重划 train/val 侧且切分点限制在观测非 test 区域内，test 的
# 独立审计由解封时的既有段承担）；
# 随机性全部走局部 torch.Generator + sha256 派生确定性子种子，
# 同输入永远得到同一重切分集合。


import bisect
import hashlib

# 重切分次数上限：K 次 × 全量直方图扫描的成本上限。
_RESPLIT_MAX_COUNT = 64

# 主开关/显式开关下未指定次数时的默认重切分次数。
_RESPLIT_DEFAULT_COUNT = 12

# 重切分的基础种子（每个重切分再用 sha256 派生子种子）。
_RESPLIT_DEFAULT_SEED = 20261203

# 切分点抖动幅度：重切分的 val/test 目标比例在标称值的
# ±50% 相对误差内均匀抽取（比例冻结的是协议口径，重切分
# 回答的是「同协议下边界位置的敏感性」，不是放开比例）。
_RESPLIT_FRACTION_JITTER_REL = 0.5

# 重切分两侧的最小字节数：更小的重切分只丢弃，不进入统计
# （小块 JS 被抽样噪声淹没）。
_RESPLIT_MIN_SPLIT_BYTES = 256

# 二元组直方图的扫描分块（字节）：控制临时张量内存。
_RESPLIT_HISTOGRAM_CHUNK = 1 << 20

# 重切分间二元组 JS 相对波动（sd/mean）的披露线：超过说明
# 单切分审计结论对切分点敏感。
_RESPLIT_BIGRAM_CV_WARN = 0.5


def _resplit_sub_seed(base_seed: int, index: int) -> int:
    """从基础种子与重切分序号派生确定性子种子。"""
    payload = f"smelt-isr/resplit:{int(base_seed)}:{int(index)}".encode("utf-8")
    return int.from_bytes(
        hashlib.sha256(payload).digest()[:8],
        "big",
    )


def _resplit_cut_candidates(
    dataset: ByteDataset,
) -> Optional[Sequence[int]]:
    """
    候选切分点（升序，全部位于语料内部）。

    有群组分隔符时切分点吸附到群组边界（同一群组永不跨
    split，与主协议一致）；无分隔符时每个字节位置都是候选。
    语料太短（没有内部切分点）时返回 None。
    """
    num_bytes = int(dataset.num_bytes)
    if dataset.group_separator is not None:
        # 与主协议 _snap_group_split 同一候选集：群组起点是分隔符之后
        # 的位置（_iter_group_boundaries 产出分隔符末端），而不是群组
        # 内容末端 span_end（分隔符之前）。用 span_end 会让观测切分点
        # 永远不在重切分候选集中，并把每个边界的分隔符归到相反的
        # split（重切分归后一侧、观测归前一侧），observed_z 的参照
        # 分布与观测统计量口径不一致。
        cuts = [
            cut
            for cut in _iter_group_boundaries(
                dataset._raw_buffer,
                dataset.group_separator,
                0,
            )
            if 0 < cut < num_bytes
        ]
    else:
        # 无分隔符时每个字节位置都是候选，但候选集只被 len / 下标 /
        # bisect 读取：用 range 即可，与 list 逐位同义。此前写
        # list(range(1, num_bytes))，为语料的每个字节各分配一个 int
        # （约 36B/字节，16MB 语料约 0.6GB），内存随语料规模线性
        # 增长，只为给二分查找提供下标。
        cuts = range(1, num_bytes)
    if not cuts:
        return None
    return cuts


def _resplit_observed_test_start(
    dataset: ByteDataset,
) -> int:
    """
    观测 test 区域的起点（无 test 区域时等于语料末尾）。

    训练前重切分审计不读取原始 test 字节：重切分的 train/val
    边界只能落在 ``[0, 观测 test 起点)`` 内，否则抖动出的 val
    区间会扫进原 test 字节，使重切分结果依赖 test 内容。
    """
    num_bytes = int(dataset.num_bytes)
    bounds = getattr(dataset, "split_bounds", None)
    if not isinstance(bounds, dict):
        return num_bytes
    test_bounds = bounds.get("test")
    if test_bounds is None:
        return num_bytes
    try:
        start = int(test_bounds[0])
    except (TypeError, ValueError, IndexError):
        return num_bytes
    return max(0, min(start, num_bytes))


def _resplit_nearest_cut(
    cuts: Sequence[int],
    target: int,
    *,
    begin: int = 0,
    end: Optional[int] = None,
) -> int:
    """候选切分点中与 target 最近的元素（二分查找）。

    ``begin`` / ``end`` 把搜索限定在下标窗口 ``[begin, end)`` 内
    （``end=None`` 表示到末尾），窗口必须非空，由调用方保证。
    窗口只按下标界定、不切片物化：无分隔符时 ``cuts`` 是覆盖全部
    字节的 range，每次重切分再切片会重新分配整段候选集。
    """
    stop = len(cuts) if end is None else end
    index = bisect.bisect_left(cuts, target, begin, stop)
    if index <= begin:
        return cuts[begin]
    if index >= stop:
        return cuts[stop - 1]
    before, after = cuts[index - 1], cuts[index]
    return after if (after - target) < (target - before) else before


def _resplit_region_histograms(
    raw: memoryview,
    begin: int,
    end: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    一个字节区间的单字节与二元组直方图（256 / 65536 维
    float64 计数）。分块扫描控制临时内存；分块边界处的
    跨块二元组单独补计，与整段扫描逐位一致。
    """
    unigram = torch.zeros(256, dtype=torch.float64)
    bigram = torch.zeros(256 * 256, dtype=torch.float64)
    position = begin
    previous_last: Optional[int] = None
    while position < end:
        stop = min(position + _RESPLIT_HISTOGRAM_CHUNK, end)
        # bytearray 副本既满足 frombuffer 的可写要求，也把
        # memoryview 切片物化成独立缓冲。
        piece = torch.frombuffer(
            bytearray(raw[position:stop]),
            dtype=torch.uint8,
        ).to(torch.int64)
        unigram += torch.bincount(piece, minlength=256).to(torch.float64)
        if previous_last is not None:
            boundary_pair = previous_last * 256 + int(piece[0])
            bigram += torch.bincount(
                torch.tensor(
                    [boundary_pair],
                    dtype=torch.int64,
                ),
                minlength=256 * 256,
            ).to(torch.float64)
        if piece.numel() >= 2:
            pair_index = piece[:-1] * 256 + piece[1:]
            bigram += torch.bincount(
                pair_index,
                minlength=256 * 256,
            ).to(torch.float64)
        previous_last = int(piece[-1])
        position = stop
    return unigram, bigram


def _resplit_effective_spans(
    dataset: ByteDataset,
    split: str,
) -> List[Tuple[int, int]]:
    """
    split 的有效内容区间（train 扣除清洗剔除区间；val/test
    无清洗）。与审计/训练的「有效训练内容」口径一致。
    """
    begin, end = dataset.split_bounds[split]
    if split == "train" and dataset.train_excluded_spans:
        return _subtract_byte_intervals(
            begin,
            end,
            list(dataset.train_excluded_spans),
        )
    return [(int(begin), int(end))]


def _resplit_js_from_spans(
    raw: memoryview,
    spans: List[Tuple[int, int]],
    vocab_bins: int,
) -> Optional[torch.Tensor]:
    """聚合若干区间的直方图（unigram 返回 256 维，bigram 65536 维）。

    最小字节数按合并后的总量判定：零假设重切分的 train 侧同样是
    合并全部有效区间后只按整侧大小决定是否丢弃，观测统计量必须
    与它同口径。此前逐区间套用该下限，群组清洗把 train 切成许多
    短于 256 字节的区间时，观测直方图恒为空、``observed`` /
    ``observed_z`` 整体缺失；部分区间被丢弃时，观测与零假设比较
    的也不是同一份内容。
    """
    total = torch.zeros(vocab_bins, dtype=torch.float64)
    pooled_bytes = 0
    for begin, end in spans:
        if end - begin < 1:
            continue
        if vocab_bins == 256:
            counts, _ = _resplit_region_histograms(raw, begin, end)
        else:
            _, counts = _resplit_region_histograms(raw, begin, end)
        total += counts
        pooled_bytes += end - begin
    if pooled_bytes < _RESPLIT_MIN_SPLIT_BYTES or float(total.sum()) <= 0.0:
        return None
    return total


def _resplit_normalized_js(
    left: Optional[torch.Tensor],
    right: Optional[torch.Tensor],
) -> Optional[float]:
    """两侧直方图归一化后取 JS 距离；任一侧缺失返回 None。"""
    if left is None or right is None:
        return None
    left_total = float(left.sum())
    right_total = float(right.sum())
    if left_total <= 0.0 or right_total <= 0.0:
        return None
    return float(
        _js_distance(
            left / left_total,
            right / right_total,
        )
    )


def _resplit_draw_jittered_fractions(
    val_fraction: float,
    test_fraction: float,
    generator: torch.Generator,
    num_bytes: int,
) -> Tuple[float, float]:
    """
    抽取重切分的目标比例：标称值 × (1 + U(-0.5, 0.5))。

    绝对下限由两侧最小字节数决定（而不是固定比例），避免小
    比例协议的抖动被钳位吞掉；上界保证 train/val(/test) 都能
    留出最小字节数。
    """
    jitter = _RESPLIT_FRACTION_JITTER_REL

    def _jitter(fraction: float) -> float:
        draw = float(torch.rand(1, generator=generator))
        return fraction * (1.0 + (2.0 * draw - 1.0) * jitter)

    val = _jitter(val_fraction)
    test = _jitter(test_fraction) if test_fraction > 0.0 else 0.0
    # 两侧各留最小字节：比例下限 = 2×min/num（train+val 至少
    # 各占一份），上界 = 1 - 2×min/num（test 侧也留一份）。
    floor_fraction = 2.0 * _RESPLIT_MIN_SPLIT_BYTES / max(num_bytes, 1)
    ceiling_fraction = 1.0 - floor_fraction
    val = min(max(val, floor_fraction), max(ceiling_fraction, 0.0))
    test = min(
        max(test, 0.0),
        max(ceiling_fraction - val, 0.0),
    )
    return val, test


def _resplit_bounds_from_fractions(
    cuts: Sequence[int],
    num_bytes: int,
    val_fraction: float,
    test_fraction: float,
    *,
    max_val_end: Optional[int] = None,
) -> Optional[Tuple[int, int, float, float]]:
    """
    按目标比例选最近的候选切分点，返回
    ``(train_end, val_end, val_fraction, test_fraction)``。

    切分点必须保持时序协议（train 在前、val 居中、test 在
    尾部）：先按 val 比例选 train 侧边界，再在剩余候选里按
    test 比例选 val 侧边界，防止两段抖动交叉。任一侧不足
    ``_RESPLIT_MIN_SPLIT_BYTES`` 字节时返回 None（该重切分被
    丢弃并计数，不伪造小样本统计）。

    ``max_val_end`` 给定时（观测原始 test 起点），``train_end``
    与 ``val_end`` 都限制在 ``[0, max_val_end]`` 内：重切分只
    重划观测 train/val 区域，不读取原 test 字节。默认 None 保持
    旧口径（候选切分点可延伸到语料末尾）。
    """
    min_bytes = _RESPLIT_MIN_SPLIT_BYTES
    limit = (
        num_bytes
        if max_val_end is None
        else max(0, min(int(max_val_end), num_bytes))
    )
    # 与主协议同一累积语义：train_end = N×(1 - vf - tf)，
    # val_end = N×(1 - tf)；val 区间 = N×vf，test 区间 = N×tf。
    # 不能分别对两个比例独立抖动边界（那会让 val 区间变成
    # N×(vf - tf)，甚至为负）。
    val_target = max(
        min_bytes,
        int(round(num_bytes * val_fraction)),
    )
    test_target = (
        max(
            min_bytes,
            int(round(num_bytes * test_fraction)),
        )
        if test_fraction > 0.0
        else 0
    )
    if limit < num_bytes:
        # 受限口径：val_end 不得超过观测 test 起点；同时给 val
        # 与 train 各留出 min_bytes。抖动后的 test 目标小于观测
        # test 区域时 val_end 封顶到 limit，此时 val 区间仍按
        # val_target 长度选择 train_end；抖动后的 test 目标更大时
        # val_end 回退到 N - test_target（仍 <= limit）。
        train_upper = limit - min_bytes
        if train_upper < min_bytes:
            return None
        train_upper_index = bisect.bisect_right(cuts, train_upper)
        if train_upper_index <= 0:
            return None
        if test_fraction > 0.0:
            val_end_target = min(num_bytes - test_target, limit)
            if val_end_target < min_bytes:
                return None
            train_target = val_end_target - val_target
            train_end = _resplit_nearest_cut(
                cuts,
                train_target,
                begin=0,
                end=train_upper_index,
            )
            if train_end < min_bytes:
                return None
            lower_exclusive = train_end + min_bytes
            lower_index = bisect.bisect_right(cuts, lower_exclusive)
            upper_limit = min(num_bytes - min_bytes, limit)
            upper_index = bisect.bisect_right(cuts, upper_limit)
            if lower_index >= upper_index:
                return None
            val_end = _resplit_nearest_cut(
                cuts,
                val_end_target,
                begin=lower_index,
                end=upper_index,
            )
        else:
            train_target = limit - val_target
            train_end = _resplit_nearest_cut(
                cuts,
                train_target,
                begin=0,
                end=train_upper_index,
            )
            if train_end < min_bytes:
                return None
            val_end = limit
        if not train_end < val_end <= limit:
            return None
        if (val_end - train_end) < min_bytes:
            return None
        if test_fraction > 0.0 and (num_bytes - val_end) < min_bytes:
            return None
        actual_val = (val_end - train_end) / num_bytes
        actual_test = (num_bytes - val_end) / num_bytes if test_fraction > 0.0 else 0.0
        return train_end, val_end, actual_val, actual_test

    train_end = _resplit_nearest_cut(
        cuts,
        num_bytes - val_target - test_target,
    )
    if train_end < min_bytes:
        return None
    if test_fraction > 0.0:
        # val_end 必须严格在 train_end 之后：候选限制在
        # (train_end + min_bytes, num_bytes - min_bytes] 内。
        # 候选集升序，这个区间就是一段连续的下标窗口
        # [lower_index, upper_index)：按下标界定窗口，不切片
        # 物化（无分隔符时候选集是覆盖全部字节的 range，每次重
        # 切分切片都会复制整段候选集）。
        lower_exclusive = train_end + min_bytes
        lower_index = bisect.bisect_right(cuts, lower_exclusive)
        upper_index = bisect.bisect_right(cuts, num_bytes - min_bytes)
        if lower_index >= upper_index:
            return None
        val_end = _resplit_nearest_cut(
            cuts,
            num_bytes - test_target,
            begin=lower_index,
            end=upper_index,
        )
    else:
        val_end = num_bytes
    if not train_end < val_end <= num_bytes:
        return None
    if (val_end - train_end) < min_bytes:
        return None
    if test_fraction > 0.0 and (num_bytes - val_end) < min_bytes:
        return None
    actual_val = (val_end - train_end) / num_bytes
    actual_test = (num_bytes - val_end) / num_bytes if test_fraction > 0.0 else 0.0
    return train_end, val_end, actual_val, actual_test


def _resplit_summary(
    values: List[float],
    observed: Optional[float],
) -> Dict[str, object]:
    """跨重切分的 mean/sd/min/max 与观测切分点的 z 分数。"""
    if not values:
        return {}
    tensor = torch.tensor(values, dtype=torch.float64)
    mean = float(tensor.mean())
    sd = float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0
    summary: Dict[str, object] = {
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "min": round(float(tensor.min()), 6),
        "max": round(float(tensor.max()), 6),
        "n": len(values),
    }
    if observed is not None:
        summary["observed"] = round(float(observed), 6)
        if sd > 0.0:
            summary["observed_z"] = round(
                (float(observed) - mean) / sd,
                4,
            )
        else:
            summary["observed_z"] = None
    return summary


def build_resplit_sensitivity(
    dataset: ByteDataset,
    *,
    count: int = _RESPLIT_DEFAULT_COUNT,
    seed: int = _RESPLIT_DEFAULT_SEED,
) -> Dict[str, object]:
    """
    种子化重切分敏感性审计（只读，schema
    ``smelt-isr/resplit-sensitivity/v1``）。

    用 ``count`` 个确定性子种子重切语料（重切分边界抖动保持在
    标称比例 ±50% 相对误差内、群组不跨界），对每个重切分计算
    train↔val 的单字节 JS 与二元组 JS、val 未见字节值，并报告：

    - ``resplits``：逐重切分的切分点、实际比例与统计量；
    - ``summary``：各统计量的跨重切分 mean/sd/min/max，以及
      观测切分点的 z 分数（z 超出 [-2, 2] 说明该切分点的偏移
      水平对边界选择不典型）；
    - ``discarded``：因两侧太小被丢弃的重切分数。

    告警（只进 ``warnings``，提示性）：

    - 观测 JS 落在重切分分布之外（该切分点不典型）；
    - 二元组 JS 的相对波动超过披露线（单切分结论对切分点
      敏感，结论应披露该敏感性）。

    test 不参与重切分（训练前审计不触碰 test）：候选切分点
    限制在观测非 test 区域内，``train_end``/``val_end`` 不超过
    原始 test 起点，重切分统计只读取原始 train/val 字节；无
    群组分隔符时切分点在字节位置上选取。全部字段 JSON 安全，
    无张量。
    """
    section: Dict[str, object] = {
        "schema": "smelt-isr/resplit-sensitivity/v1",
        "available": False,
        "warnings": [],
        "note": (
            "种子化重切分敏感性：同协议比例下抖动切分点，估计"
            "train↔val 偏移统计量的跨切分波动；观测切分点的 z "
            "分数把「切分点选择风险」变成可量化的证据。只读，"
            "不改变任何硬门行为；重切分只在观测非 test 区域内"
            "重划 train/val 边界，不读取原始 test 字节"
        ),
    }
    if not isinstance(count, int) or isinstance(count, bool):
        section["reason"] = "重切分次数必须是整数"
        return section
    if count < 2:
        section["reason"] = "重切分次数至少为 2"
        return section
    if count > _RESPLIT_MAX_COUNT:
        section["reason"] = f"重切分次数最多 {_RESPLIT_MAX_COUNT}"
        return section
    if not isinstance(seed, int) or isinstance(seed, bool):
        section["reason"] = "重切分种子必须是整数"
        return section

    cuts = _resplit_cut_candidates(dataset)
    if cuts is None:
        section["reason"] = "语料太短，没有可用的内部切分点"
        return section

    num_bytes = int(dataset.num_bytes)
    raw = dataset._raw
    resplit_limit = _resplit_observed_test_start(dataset)
    original_test_region_excluded = resplit_limit < num_bytes

    # 观测切分点（原数据集）的同口径统计量。
    observed_unigram = _resplit_normalized_js(
        _resplit_js_from_spans(
            raw,
            _resplit_effective_spans(dataset, "train"),
            256,
        ),
        _resplit_js_from_spans(
            raw,
            _resplit_effective_spans(dataset, "val"),
            256,
        ),
    )
    observed_bigram = _resplit_normalized_js(
        _resplit_js_from_spans(
            raw,
            _resplit_effective_spans(dataset, "train"),
            256 * 256,
        ),
        _resplit_js_from_spans(
            raw,
            _resplit_effective_spans(dataset, "val"),
            256 * 256,
        ),
    )

    resplit_records: List[Dict[str, object]] = []
    # 冻结的清洗剔除区间（绝对字节坐标）：重切分的 train 侧按同一
    # 协议扣除；val/test 无清洗，保持 raw 口径。
    resplit_excluded_spans = list(getattr(dataset, "train_excluded_spans", []) or [])
    unigram_values: List[float] = []
    bigram_values: List[float] = []
    discarded = 0

    for index in range(count):
        sub_seed = _resplit_sub_seed(seed, index)
        generator = torch.Generator()
        generator.manual_seed(sub_seed)
        val_fraction, test_fraction = _resplit_draw_jittered_fractions(
            float(dataset.val_fraction),
            float(dataset.test_fraction),
            generator,
            num_bytes,
        )
        bounds = _resplit_bounds_from_fractions(
            cuts,
            num_bytes,
            val_fraction,
            test_fraction,
            max_val_end=(resplit_limit if original_test_region_excluded else None),
        )
        if bounds is None:
            discarded += 1
            continue
        train_end, val_end, actual_val, actual_test = bounds
        # 零假设切分的 train 侧必须与观测统计量同内容口径：清洗剔除
        # 区间是冻结数据协议的一部分（按内容剔除，与切分点无关），
        # 重切分后同样扣除。此前 null 用 raw 区域直方图而观测用清洗
        # 后内容，清洗剔除的字节分布若与保留内容不同，observed_z 会
        # 被系统性偏置（误报「切分点不典型」）。无清洗时两者等价。
        if resplit_excluded_spans:
            train_unigram = torch.zeros(256, dtype=torch.float64)
            train_bigram = torch.zeros(256 * 256, dtype=torch.float64)
            for span_begin, span_end in _subtract_byte_intervals(
                0, train_end, resplit_excluded_spans
            ):
                if span_end - span_begin < 1:
                    continue
                span_unigram, span_bigram = _resplit_region_histograms(
                    raw,
                    span_begin,
                    span_end,
                )
                train_unigram += span_unigram
                train_bigram += span_bigram
        else:
            train_unigram, train_bigram = _resplit_region_histograms(
                raw,
                0,
                train_end,
            )
        val_unigram, val_bigram = _resplit_region_histograms(
            raw,
            train_end,
            val_end,
        )
        unigram_js = _resplit_normalized_js(
            train_unigram,
            val_unigram,
        )
        bigram_js = _resplit_normalized_js(
            train_bigram,
            val_bigram,
        )
        val_unseen: Optional[int] = None
        if float(train_unigram.sum()) > 0.0 and float(val_unigram.sum()) > 0.0:
            val_unseen = int(((val_unigram > 0) & (train_unigram <= 0)).sum())
        record: Dict[str, object] = {
            "index": index,
            "sub_seed": sub_seed,
            "train_end": int(train_end),
            "val_end": int(val_end),
            "val_fraction": round(actual_val, 6),
            "test_fraction": round(actual_test, 6),
            "train_val_unigram_js": (round(unigram_js, 6) if unigram_js is not None else None),
            "train_val_bigram_js": (round(bigram_js, 6) if bigram_js is not None else None),
            "val_unseen_byte_values": val_unseen,
        }
        resplit_records.append(record)
        if unigram_js is not None:
            unigram_values.append(unigram_js)
        if bigram_js is not None:
            bigram_values.append(bigram_js)

    resplit_region = {
        "begin": 0,
        "end": int(resplit_limit),
        "num_bytes": int(num_bytes),
        "original_test_start": (int(resplit_limit) if original_test_region_excluded else None),
        "original_test_region_excluded": bool(original_test_region_excluded),
    }
    if not resplit_records:
        # 全部候选重切分都被丢弃时不能报 available=True + summary={}：
        # 前者会让调用方以为拿到了切分点敏感性的统计，后者却没有任何
        # 数值。与 train_drift/shift_null_calibration 同口径显式不可用
        # 并给出原因，同时保留计数/区域证据供核对。
        reason = (
            f"所有 {int(count)} 次重切分均被丢弃（discarded={int(discarded)}）："
            "观测非 test 区域或群组边界不足以在 train/val(/test) 之间"
            f"各保留 {_RESPLIT_MIN_SPLIT_BYTES}B，无法估计切分点敏感性"
        )
        section["available"] = False
        section["reason"] = reason
        section["count_requested"] = int(count)
        section["count_used"] = 0
        section["discarded"] = int(discarded)
        section["seed"] = int(seed)
        section["resplit_region"] = resplit_region
        section["warnings"] = [f"重切分敏感性审计不可用：{reason}"]
        return section
    section["available"] = True
    section["count_requested"] = int(count)
    section["count_used"] = len(resplit_records)
    section["discarded"] = discarded
    section["seed"] = int(seed)
    section["resplit_region"] = resplit_region
    jitter_policy = (
        "val/test 目标比例 = 标称值 × (1 + U(-0.5, 0.5))，"
        "切分点吸附到最近的群组边界（无分隔符时为字节位置）；"
        "两侧不足 "
        f"{_RESPLIT_MIN_SPLIT_BYTES}B 的重切分被丢弃并计数"
        + (
            "；重切分 train 侧按冻结清洗协议扣除同一批剔除区间"
            if resplit_excluded_spans
            else ""
        )
    )
    if original_test_region_excluded:
        jitter_policy += (
            f"；原始 test 区域 [{int(resplit_limit)}, {int(num_bytes)}) 不参与重切分："
            f"train_end/val_end 限制在观测非 test 区域 [0, {int(resplit_limit)}) 内，"
            "重切分统计只读取原始 train/val 字节；逐条记录的 test_fraction "
            "仅表示切分几何上剩余给 test 的字节占比，这些字节不被扫描"
        )
    section["jitter_policy"] = jitter_policy
    section["resplits"] = resplit_records

    section_warnings: List[str] = []
    summary: Dict[str, object] = {}
    if unigram_values:
        summary["train_val_unigram_js"] = _resplit_summary(
            unigram_values,
            observed_unigram,
        )
    if bigram_values:
        summary["train_val_bigram_js"] = _resplit_summary(
            bigram_values,
            observed_bigram,
        )
        bigram_summary = summary["train_val_bigram_js"]
        mean = float(bigram_summary.get("mean") or 0.0)
        sd = float(bigram_summary.get("sd") or 0.0)
        if mean > 0.0 and sd / mean > _RESPLIT_BIGRAM_CV_WARN and len(bigram_values) >= 3:
            section_warnings.append(
                f"train↔val 二元组 JS 的跨重切分相对波动 "
                f"(sd/mean={sd / mean:.2f}) 超过披露线 "
                f"{_RESPLIT_BIGRAM_CV_WARN:.2f}：单切分审计结论"
                "对切分点选择敏感，结论应披露该敏感性"
            )
    for stat_name, stats in summary.items():
        observed_z = stats.get("observed_z")
        if observed_z is None:
            continue
        if abs(float(observed_z)) > 2.0:
            direction = "高于" if float(observed_z) > 0 else "低于"
            section_warnings.append(
                f"观测切分点的 {stat_name} 落在重切分分布之外 "
                f"(z={float(observed_z):.2f})：该切分点的偏移水平"
                f"显著{direction}同协议下其他合理切分点，"
                "单切分结论的切分点选择风险需要披露"
            )
    section["summary"] = summary
    section["warnings"] = section_warnings
    return section
