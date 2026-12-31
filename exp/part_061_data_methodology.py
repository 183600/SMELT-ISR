# 数据处理科研方法扩展（2026-11-29 批次；2026-12-01 批次追加
from collections import OrderedDict

import numpy as np
# CLI 接线与预注册冻结，见文件末尾与
# docs/data_processing_methodology_improvements_20261201.md）。
#
# 本批改进补齐既有数据审计的四个方法论盲区（详见
# docs/data_processing_methodology_improvements_20261129.md）：
#
# 1. 分布偏移的零假设标定：固定阈值（如字节 JS 0.1）在不同
#    规模/不同词表熵的语料上含义完全不同；把观测 JS 与
#    「混合后随机重分」的零分布比较，给出 p 值与分位，
#    让「偏移多大算大」有语料特异的标尺。
# 2. train 内部漂移扫描：temporal_boundary_shift 只看
#    train 尾↔val 头，不跨 split 边界的渐进非平稳完全不可见；
#    对 train 做 K 块两两 JS 扫描补上这个盲区。
# 3. 近重复阈值的敏感性披露：阈值是研究者事先声明的门槛，
#    但单一运行点无法说明结论对该选择是否稳健；只读收集
#    候选对的精确分数，报告阈值附近的近失配对与翻转表。
# 4. 包含度（containment）审计：Jaccard 对「短内容整体嵌入
#    长文档」存在盲区（|A∩B| 大但 |A∪B| 被长文档稀释）；
#    containment = |A∩B|/min(|A|,|B|) 补上这一类泄露证据
#    （methodology_audit.md §35 遗留 TODO）。
#
# 另附两个廉价但此前缺失的校验/诊断：
# 5. 群组长度分布诊断（每 split 的分位数与不均衡比）；
# 6. 时间清单与群组数的交叉核对（read_time_order_manifest
#    此前只验单调性，清单行数与群组数不对齐会静默通过）。
#
# 约束：全部只读（不删除/不改写任何字节）；不设全局随机
# 种子（局部 torch.Generator）；所有入口默认关闭，由
# audit_data_splits 的关键字参数逐项启用；新字段只增不改。

# 近重复分数扫描的候选/精确复核上限：超过后停止扩展并显式
# 披露截断，而不是让审计在病态语料（几乎所有群组互为候选）
# 上退化为 O(N^2) 全对比比较。
_DATA_METHODOLOGY_MAX_EXACT_PAIRS = 50_000

# 零假设标定的混合观测上限：混合池超过该值时按固定种子
# 随机下采样到上限并披露。8e6 个 int64 观测约 64MB，是
# 诊断用途可接受的内存上界。
_SHIFT_NULL_MAX_POOLED = 8_000_000

# 零假设设置换次数上界：p 值分辨率 1/(B+1)，512 已远超
# 审计告警的决策需要；更高只浪费算力。
_SHIFT_NULL_MAX_PERMUTATIONS = 512

# 近重复敏感性默认近失带宽度：阈值下方 0.1 以内的配对视为
# 「换一个同样合理的阈值就可能翻转」的证据。
_NEAR_DUP_SENSITIVITY_DEFAULT_MARGIN = 0.1

# 包含度/敏感性示例列表的披露上限：完整数值随 config.json
# 归档时只保留前若干条，避免病态语料撑爆记录。
_NEAR_DUP_MAX_EXAMPLES = 20

# 包含度候选精确生成的评估侧哈希预算：(哈希, 群组) 各 8 字节，
# 3200 万个约 512MB。超过预算时退回 bottom-k 草图候选，并在
# 结果里标注召回口径（短片段嵌在长文档里的配对可能漏检）。
_NEAR_DUP_CONTAINMENT_MAX_EVAL_HASHES = 32_000_000

# 精确候选计数时单次展开 (train 哈希, 评估群组) 命中对的上限：
# 同一 shingle 哈希可能被多个评估群组共享（近重复/重复群组），
# 按命中区间展开计数时分块处理，避免病态重复语料把临时索引数组
# 撑到与评估侧哈希数同量级的内存尖峰。
_NEAR_DUP_CONTAINMENT_CHUNK_HITS = 1 << 20

# 群组长度不均衡的告警线：max/median 超过该值时，等字节
# 策略（窗口、分块、bootstrap）会由少数超长文档主导。
_GROUP_LENGTH_IMBALANCE_WARN = 100.0

# 训练内部漂移扫描的默认块数：8 块在原型语料上足够暴露
# 「块级非平稳」，又不会把块切得比典型群组还小。
_DATA_METHODOLOGY_DEFAULT_TRAIN_DRIFT_BLOCKS = 8


def _linear_quantile(
    sorted_values: List[float],
    q: float,
) -> float:
    """线性插值分位数（numpy ``linear`` 口径），空列表返回 0.0。"""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _span_intersects_merged_intervals(
    span_start: int,
    span_end: int,
    merged_intervals: List[Tuple[int, int]],
) -> bool:
    """区间 [span_start, span_end) 是否与任一已合并排除区间相交。"""
    for excluded_start, excluded_end in merged_intervals:
        if excluded_start >= span_end:
            break
        if excluded_end > span_start:
            return True
    return False


def _effective_region_bytes(
    begin: int,
    end: int,
    merged_intervals: List[Tuple[int, int]],
) -> int:
    """[begin, end) 扣除排除区间后的有效字节数（与 effective_train_bytes 同口径）。"""
    if end <= begin:
        return 0
    excluded_bytes = 0
    for excluded_start, excluded_end in merged_intervals:
        if excluded_end <= begin:
            continue
        if excluded_start >= end:
            break
        excluded_bytes += min(excluded_end, end) - max(excluded_start, begin)
    return max(0, (end - begin) - excluded_bytes)


def _effective_value_tensor(
    tokens: torch.Tensor,
    excluded_spans: Optional[List[Tuple[int, int]]],
) -> torch.Tensor:
    """返回扣除清洗区间后的取值张量（int64）。

    审计的分布统计使用有效训练内容口径（被剔除的区间不进入
    神经网络，也不应进入分布比较）；零假设标定必须复用同一
    口径，否则观测值与零分布描述的不是同一份数据。
    """
    if tokens.dtype == torch.uint8:
        values = tokens.to(torch.int64)
    else:
        values = tokens.to(torch.int64)
    if not excluded_spans:
        return values
    pieces: List[torch.Tensor] = []
    for begin, end in _subtract_byte_intervals(
        0,
        int(tokens.numel()),
        list(excluded_spans),
    ):
        if end > begin:
            pieces.append(values[begin:end])
    if not pieces:
        return values[:0].to(torch.int64)
    return torch.cat(pieces)


def _effective_bigram_values(
    tokens: torch.Tensor,
    excluded_spans: Optional[List[Tuple[int, int]]],
) -> torch.Tensor:
    """返回有效内容内相邻字节对的扁平取值（prev*256+next）。

    与 _byte_bigram_counts 同一口径：清洗区间两侧的字节不
    组成跨越被删内容的虚假二元组；零假设在「二元组观测」
    这一层的可交换性重分，等价于 H0（两侧观测来自同一分布）。
    """
    if tokens.dtype == torch.uint8:
        values = tokens.to(torch.int64)
    else:
        values = tokens.to(torch.int64)
    pieces: List[torch.Tensor] = []
    for begin, end in _subtract_byte_intervals(
        0,
        int(tokens.numel()),
        list(excluded_spans or []),
    ):
        if end - begin < 2:
            continue
        left = values[begin : end - 1]
        right = values[begin + 1 : end]
        pieces.append(left * 256 + right)
    if not pieces:
        return values[:0].to(torch.int64)
    return torch.cat(pieces)


def _subsample_pooled(
    pooled: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """混合池超上限时按固定种子下采样（是否下采样由调用方以
    池大小小于两侧观测总数判断），保证超大语料上诊断仍可运行。"""
    if pooled.numel() <= _SHIFT_NULL_MAX_POOLED:
        return pooled
    order = torch.randperm(
        pooled.numel(),
        generator=generator,
    )[:_SHIFT_NULL_MAX_POOLED]
    return pooled[order].contiguous()


def _null_summary(
    observed: float,
    null_values: List[float],
) -> Dict[str, object]:
    """单个统计量的零假设摘要：分位、p 值与超阈值判定。"""
    ordered = sorted(null_values)
    count = len(ordered)
    if count == 0:
        return {}
    # 置换检验标准口径：p = (1 + #{null >= observed}) / (1 + B)，
    # 分子分母各加 1 避免 p=0 的过度声明。
    exceed = sum(1 for value in ordered if value >= observed)
    p_value = (1 + exceed) / (1 + count)
    p95 = _linear_quantile(ordered, 0.95)
    p99 = _linear_quantile(ordered, 0.99)
    return {
        "observed": round(float(observed), 6),
        "null_mean": round(
            sum(ordered) / max(count, 1),
            6,
        ),
        "null_p95": round(p95, 6),
        "null_p99": round(p99, 6),
        "null_max": round(ordered[-1], 6),
        "p_value": round(p_value, 6),
        "exceeds_null_p95": bool(observed > p95),
        "exceeds_null_p99": bool(observed > p99),
    }


def _permutation_null_for_pair(
    left_values: torch.Tensor,
    right_values: torch.Tensor,
    metric: str,
    permutations: int,
    generator: torch.Generator,
) -> Tuple[List[float], bool]:
    """把两侧观测混合后随机重分 B 次，返回零分布。

    metric：``unigram``（字节取值）、``bigram``（扁平二元组
    取值）或 ``conditional``（同一二元组计数上重算条件偏移）。
    重分在观测层做（H0 下两侧观测可交换），因此 unigram 对
    字节观测重分、bigram/conditional 对二元组观测重分。
    """
    # 按真实样本量比例分配重分的两侧：零分布描述的是
    # 「同样规模的两侧在 H0 下能看到多大的 JS」。比例必须
    # 用下采样前的原始两侧规模计算——混合池超上限被下采样
    # 后，pooled 总量不再反映两侧的真实比例；用下采样后的
    # 总量去乘原始一侧规模，会把一侧挤到 0（两侧都达到上限
    # 时 n_left 被钳到 total，另一侧为空），零分布坍缩成
    # 全 0，观测 JS 恒「超过 p99」，在大型语料上制造系统性
    # 假阳性。
    original_left = int(left_values.numel())
    original_right = int(right_values.numel())
    pooled = torch.cat([left_values, right_values])
    pooled = _subsample_pooled(pooled, generator)
    total = int(pooled.numel())
    n_left = int(round(total * (original_left / max(original_left + original_right, 1))))
    n_left = min(max(n_left, 0), total)
    null_values: List[float] = []
    for _ in range(permutations):
        order = torch.randperm(total, generator=generator)
        left = pooled[order[:n_left]]
        right = pooled[order[n_left:]]
        if metric == "unigram":
            left_hist = torch.bincount(left, minlength=256)
            right_hist = torch.bincount(right, minlength=256)
            left_sum = float(left_hist.sum())
            right_sum = float(right_hist.sum())
            if left_sum <= 0 or right_sum <= 0:
                null_values.append(0.0)
                continue
            distance = _js_distance(
                left_hist.to(torch.float64) / left_sum,
                right_hist.to(torch.float64) / right_sum,
            )
        elif metric == "bigram":
            left_hist = torch.bincount(left, minlength=256 * 256)
            right_hist = torch.bincount(right, minlength=256 * 256)
            left_sum = float(left_hist.sum())
            right_sum = float(right_hist.sum())
            if left_sum <= 0 or right_sum <= 0:
                null_values.append(0.0)
                continue
            distance = _js_distance(
                left_hist.to(torch.float64) / left_sum,
                right_hist.to(torch.float64) / right_sum,
            )
        else:
            left_counts = torch.bincount(left, minlength=256 * 256)
            right_counts = torch.bincount(right, minlength=256 * 256)
            distance = float(
                _conditional_bigram_shift(
                    left_counts,
                    right_counts,
                )["conditional_js"]
            )
        null_values.append(float(distance))
    return null_values, total < (left_values.numel() + right_values.numel())


def build_shift_null_calibration(
    dataset,
    observed_unigram: Dict[str, float],
    observed_bigram: Dict[str, float],
    observed_conditional: Dict[str, float],
    include_test: bool = False,
    permutations: int = 64,
    seed: int = 20261129,
) -> Dict[str, object]:
    """
    分布偏移零假设标定（只读，独立于固定告警阈值）。

    对每个观测配对（默认 train↔val；解封后含 test 的配对），
    把两侧的观测（字节 / 二元组）混合后随机重分，得到
    「H0：两侧来自同一分布，仅样本量不同」下的 JS 零分布；
    观测值与零分布比较给出 p 值与 95/99 分位。固定阈值
    （如 0.1）在小型语料上可能把抽样噪声误报为偏移，在
    大型语料上又可能漏报真实偏移；零标定提供语料特异的标尺，
    与固定阈值互为补充而不是替代。

    观测列表必须来自同一次 audit_data_splits 的
    distribution_shift* 字段，保证观测与零分布是同一口径。
    """
    if (
        not isinstance(permutations, int)
        or isinstance(permutations, bool)
        or not 1 <= permutations <= _SHIFT_NULL_MAX_PERMUTATIONS
    ):
        raise ValueError(f"shift-null permutations 必须是 1..{_SHIFT_NULL_MAX_PERMUTATIONS} 的整数")
    split_names = ["train", "val"]
    if include_test and dataset.has_test:
        split_names.append("test")

    metric_sources = (
        ("unigram", observed_unigram, "unigram"),
        ("bigram", observed_bigram, "bigram"),
        ("conditional", observed_conditional, "conditional"),
    )
    pairs_report: Dict[str, object] = {}
    section_warnings: List[str] = []
    any_subsampled = False

    for left_index in range(len(split_names)):
        for right_index in range(
            left_index + 1,
            len(split_names),
        ):
            left = split_names[left_index]
            right = split_names[right_index]
            key = f"{left}_{right}"
            pair_report: Dict[str, object] = {}
            for metric_name, observed_map, metric_kind in metric_sources:
                if key not in observed_map:
                    continue
                if metric_kind == "unigram":
                    left_values = _effective_value_tensor(
                        getattr(dataset, left),
                        (dataset.train_excluded_spans if left == "train" else None),
                    )
                    right_values = _effective_value_tensor(
                        getattr(dataset, right),
                        (dataset.train_excluded_spans if right == "train" else None),
                    )
                else:
                    left_values = _effective_bigram_values(
                        getattr(dataset, left),
                        (dataset.train_excluded_spans if left == "train" else None),
                    )
                    right_values = _effective_bigram_values(
                        getattr(dataset, right),
                        (dataset.train_excluded_spans if right == "train" else None),
                    )
                if left_values.numel() == 0 or right_values.numel() == 0:
                    continue
                # 每个配对×统计量使用独立但确定性的子种子：
                # 同一输入永远得到同一零分布，且单个统计量的
                # 抽取不依赖其他统计量的执行顺序。子种子由
                # sha256 派生——不能用 hash()：字符串哈希按
                # 进程加盐（PYTHONHASHSEED），跨进程不可复现。
                digest = hashlib.sha256(f"{key}|{metric_name}".encode("utf-8")).digest()
                sub_seed = (int(seed) * 1_000_003 + int.from_bytes(digest[:4], "big")) % (2**31 - 1)
                generator = torch.Generator()
                generator.manual_seed(sub_seed)
                null_values, subsampled = _permutation_null_for_pair(
                    left_values,
                    right_values,
                    metric_kind,
                    permutations,
                    generator,
                )
                any_subsampled = any_subsampled or subsampled
                summary = _null_summary(
                    float(observed_map[key]),
                    null_values,
                )
                if not summary:
                    continue
                pair_report[metric_name] = summary
                if summary["exceeds_null_p99"]:
                    section_warnings.append(
                        f"{key} {metric_name} 偏移 "
                        f"{summary['observed']} 超过同分布零假设 "
                        f"p99（{summary['null_p99']}）："
                        "不太可能由抽样噪声解释"
                    )
            if pair_report:
                pairs_report[key] = pair_report

    return {
        "schema": "smelt-isr/shift-null-calibration/v1",
        "permutations": permutations,
        "seed": int(seed),
        "pooled_cap": _SHIFT_NULL_MAX_POOLED,
        "subsampled": any_subsampled,
        "pairs": pairs_report,
        "warnings": section_warnings,
        "note": (
            "零假设：两侧观测来自同一分布、仅样本量不同。"
            "混合后随机重分给出语料特异的 JS 零分布；"
            "exceeds_null_p95/p99 与固定阈值（0.1 等）互为补充，"
            "p 值分辨率受置换次数限制（1/(B+1)）"
        ),
    }


def build_train_drift_scan(
    dataset,
    n_blocks: int = 8,
) -> Dict[str, object]:
    """
    train 内部 K 块漂移扫描（只读）。

    把有效训练内容按字节量等分为 K 块（有群组分隔符时块边界
    吸附到群组边界，块内不跨群组），计算块间字节分布两两 JS：
    max/mean/首尾块偏移。temporal_boundary_shift 只能发现
    「恰好跨越 train 尾→val 头」的漂移；语料内部缓慢的主题/
    格式渐变（例如按来源拼接的文档流）不跨 split 边界时
    完全不可见，这里补上该盲区。

    块数 K 是诊断参数不是结论参数：K 越大单块越小、JS 的
    抽样噪声越大；解读应结合 shift_null_calibration 的
    零标定，而不是只看固定阈值。
    """
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool) or not 2 <= n_blocks <= 64:
        raise ValueError("train drift n_blocks 必须是 2..64 的整数")

    tokens = dataset.train
    valid_intervals = _subtract_byte_intervals(
        0,
        int(tokens.numel()),
        list(dataset.train_excluded_spans or []),
    )
    valid_total = sum(end - begin for begin, end in valid_intervals)
    if valid_total < 2 * n_blocks:
        return {
            "schema": "smelt-isr/train-drift/v1",
            "available": False,
            "n_blocks": n_blocks,
            "reason": (f"有效训练内容 {valid_total} 字节不足以分成 {n_blocks} 个非空块"),
            "warnings": [],
            "note": "train 内部漂移扫描需要每个块至少 2 字节",
        }

    # 块边界吸附：把名义等分边界映射到最近的「有效字节累计
    # 偏移」位置；有群组分隔符时进一步吸附到群组边界，
    # 保证块内不跨群组（与群组完整性协议一致）。
    boundaries = {0, valid_total}
    for index in range(1, n_blocks):
        nominal = valid_total * index // n_blocks
        boundaries.add(nominal)
    block_edges = sorted(boundaries)

    if dataset.group_separator:
        # 群组边界吸附：块边界必须落在群组边界上，块内不跨
        # 群组（与群组完整性协议一致）。吸附在「有效字节累计
        # 坐标」里做——清洗已剔除的群组不应撑起名义边界，
        # 因此每个群组终点先换算成其对应的累计有效字节数。
        def _valid_offset_at(token_pos: int) -> int:
            total = 0
            for begin, end in valid_intervals:
                if begin >= token_pos:
                    break
                total += min(end, token_pos) - begin
            return total

        train_end = dataset.split_bounds["train"][1]
        cumulative: List[int] = []
        for _span_start, span_end in _iter_group_spans(
            dataset._raw_buffer,
            dataset.group_separator,
            0,
            train_end,
        ):
            cumulative.append(_valid_offset_at(min(span_end, train_end)))
        if cumulative:
            cumulative = sorted(set(cumulative))
            snapped = {0, valid_total}
            for edge in block_edges:
                if edge in (0, valid_total):
                    snapped.add(edge)
                    continue
                nearest = min(
                    cumulative,
                    key=lambda value: (abs(value - edge), value),
                )
                snapped.add(nearest)
            block_edges = sorted(snapped)
        if len(block_edges) < 3:
            block_edges = [0, valid_total]

    # 把有效字节累计偏移转回原始 token 坐标（扣除清洗区间）。
    def _locate(target: int) -> int:
        consumed = 0
        for begin, end in valid_intervals:
            length = end - begin
            if consumed + length >= target:
                return begin + (target - consumed)
            consumed += length
        return valid_intervals[-1][1]

    block_hists: List[torch.Tensor] = []
    block_sizes: List[int] = []
    for index in range(len(block_edges) - 1):
        start = _locate(block_edges[index])
        stop = _locate(block_edges[index + 1])
        if stop <= start:
            continue
        span = tokens[start:stop]
        # 块边界落在清洗区间内部时，切片仍可能包含被删字节；
        # 按有效区间重新取数，保证块直方图只含实际训练内容。
        pieces: List[torch.Tensor] = []
        for begin, end in _subtract_byte_intervals(
            start,
            stop,
            list(dataset.train_excluded_spans or []),
        ):
            if end > begin:
                pieces.append(tokens[begin:end].to(torch.int64))
        if pieces:
            span = torch.cat(pieces)
        else:
            continue
        counts = torch.bincount(span, minlength=256)
        total = float(counts.sum())
        if total <= 0:
            continue
        block_hists.append(counts.to(torch.float64) / total)
        block_sizes.append(int(total))

    count = len(block_hists)
    if count < 2:
        return {
            "schema": "smelt-isr/train-drift/v1",
            "available": False,
            "n_blocks": n_blocks,
            "reason": "非空块不足 2 个，无法计算块间偏移",
            "warnings": [],
            "note": "清洗区间可能吞掉了名义块",
        }

    pairwise: Dict[str, float] = {}
    max_value = -1.0
    max_pair = ""
    values: List[float] = []
    for i in range(count):
        for j in range(i + 1, count):
            distance = _js_distance(
                block_hists[i],
                block_hists[j],
            )
            label = f"{i}~{j}"
            pairwise[label] = round(distance, 6)
            values.append(distance)
            if distance > max_value:
                max_value = distance
                max_pair = label

    first_last = _js_distance(block_hists[0], block_hists[-1])
    section_warnings: List[str] = []
    exceed_pairs = [label for label, value in pairwise.items() if value > _AUDIT_SHIFT_WARN]
    if exceed_pairs:
        section_warnings.append(
            "train 内部块间字节 JS 超过告警阈值 "
            f"（{_AUDIT_SHIFT_WARN}）：{', '.join(exceed_pairs[:8])}"
            "；语料内部可能存在渐进非平稳（主题/格式渐变），"
            "固定阈值划分下的 train 并非同质"
        )

    return {
        "schema": "smelt-isr/train-drift/v1",
        "available": True,
        "n_blocks": count,
        "group_aligned": bool(dataset.group_separator),
        "block_bytes": block_sizes,
        "pairwise_js": pairwise,
        "max_pairwise_js": round(max_value, 6),
        "max_pair": max_pair,
        "mean_pairwise_js": round(sum(values) / max(len(values), 1), 6),
        "first_vs_last_js": round(float(first_last), 6),
        "threshold_reference": _AUDIT_SHIFT_WARN,
        "exceeds_threshold_pairs": len(exceed_pairs),
        "warnings": section_warnings,
        "note": (
            "train 内部 K 块两两字节 JS 扫描，与 "
            "temporal_boundary_shift（train 尾↔val 头）互补；"
            "块越小抽样噪声越大，解读请结合 "
            "shift_null_calibration 的零标定"
        ),
    }


def build_group_length_diagnostics(
    dataset,
    include_test: Optional[bool] = None,
) -> Dict[str, object]:
    """
    群组长度分布诊断（每 split 的分位数与不均衡比，只读）。

    等字节切分、固定窗口与群组级清洗/bootstrap 都隐含
    「群组长度不会极端失衡」的假设；单个超长群组会主导
    分块、清洗与有效群组数。此前审计只记录群组计数，
    长度分布完全不可见。

    ``include_test`` 为 None 时保持直接调用的旧行为（数据集有
    test 即纳入）；显式 False 时排除 test（训练期审计默认）。
    train 按有效训练内容口径扣除 ``train_excluded_spans``：
    与清洗剔除区间相交的群组不进入长度分布，``bytes`` 为有效
    字节数、``raw_bytes`` 为原始 split 区域字节数。
    """
    if dataset.group_separator is None:
        return {
            "schema": "smelt-isr/group-length-diagnostics/v1",
            "available": False,
            "reason": "未提供群组分隔符，语料没有群组定义",
            "warnings": [],
            "note": (
                "群组长度诊断需要 --group-separator；无群组语料只有单一字节流，长度分布无定义"
            ),
        }

    splits_report: Dict[str, object] = {}
    section_warnings: List[str] = []
    include_test_split = (
        dataset.has_test if include_test is None else (bool(include_test) and dataset.has_test)
    )
    split_names = ["train", "val"]
    if include_test_split:
        split_names.append("test")
    excluded_merged = _merge_byte_intervals(
        list(getattr(dataset, "train_excluded_spans", []) or [])
    )
    for split in split_names:
        begin, end = dataset.split_bounds[split]
        lengths: List[int] = []
        split_excluded = excluded_merged if split == "train" else []
        for span_start, span_end in _iter_group_spans(
            dataset._raw_buffer,
            dataset.group_separator,
            begin,
            end,
        ):
            if split_excluded and _span_intersects_merged_intervals(
                span_start,
                span_end,
                split_excluded,
            ):
                continue
            lengths.append(span_end - span_start)
        raw_bytes = int(end - begin)
        effective_bytes = (
            _effective_region_bytes(begin, end, excluded_merged)
            if split == "train"
            else raw_bytes
        )
        if not lengths:
            splits_report[split] = {
                "groups": 0,
                "bytes": effective_bytes,
                "raw_bytes": raw_bytes,
            }
            continue
        ordered = sorted(float(value) for value in lengths)
        total = sum(ordered)
        median = _linear_quantile(ordered, 0.5)
        p90 = _linear_quantile(ordered, 0.9)
        top_decile_share = sum(value for value in ordered if value >= p90) / max(total, 1.0)
        max_value = ordered[-1]
        imbalance = max_value / median if median > 0 else float("inf")
        splits_report[split] = {
            "groups": len(ordered),
            "bytes": effective_bytes,
            "raw_bytes": raw_bytes,
            "min": int(ordered[0]),
            "p25": round(_linear_quantile(ordered, 0.25), 1),
            "median": round(median, 1),
            "p75": round(_linear_quantile(ordered, 0.75), 1),
            "p90": round(p90, 1),
            "p99": round(_linear_quantile(ordered, 0.99), 1),
            "max": int(max_value),
            "mean": round(total / len(ordered), 1),
            "max_over_median": (round(imbalance, 2) if math.isfinite(imbalance) else None),
            "top_decile_byte_share": round(top_decile_share, 4),
        }
        if math.isfinite(imbalance) and imbalance > _GROUP_LENGTH_IMBALANCE_WARN:
            section_warnings.append(
                f"{split}: 群组长度 max/median={imbalance:.0f}，"
                f"最大群组 {int(max_value)} 字节；等字节策略"
                "（分块、清洗、群组 bootstrap）会被少数超长"
                "群组主导，有效群组数可能远低于名义群组数"
            )

    return {
        "schema": "smelt-isr/group-length-diagnostics/v1",
        "available": True,
        "separator": dataset.group_separator.decode(
            "utf-8",
            errors="backslashreplace",
        ),
        "splits": splits_report,
        "warnings": section_warnings,
        "note": (
            "群组长度分布是等字节切分/分块清洗/群组 bootstrap "
            "等隐含假设的直接证据；分位数为线性插值口径；"
            "train 扣除清洗剔除群组后统计，bytes 为有效字节数"
            "（raw_bytes 为原始 split 区域字节数）；test 仅在 "
            "include_test=True 且数据集有 test 时纳入"
        ),
    }


def collect_near_duplicate_pair_scores(
    raw: bytearray,
    separator: bytes,
    train_end: int,
    eval_ranges: Dict[str, Tuple[int, int]],
    already_excluded: List[Tuple[int, int]],
    threshold: float,
    shingle_bytes: int = _NEAR_DUP_DEFAULT_SHINGLE_BYTES,
    sketch_size: int = _NEAR_DUP_DEFAULT_SKETCH_SIZE,
    score_floor: float = 0.5,
    max_exact_pairs: int = _DATA_METHODOLOGY_MAX_EXACT_PAIRS,
) -> Dict[str, object]:
    """
    只读收集 train↔eval 群组的近重复精确分数（Jaccard 与包含度）。

    复用近重复清洗的候选机制（bottom-k 草图倒排 + 完整 shingle
    集合精确复核），但不做删除：返回每个候选对的精确
    Jaccard 与 containment（|A∩B|/min(|A|,|B|)），供阈值
    敏感性披露与包含度审计消费。``score_floor`` 之下的配对
    直接丢弃（审计关心的是阈值附近与以上的行为）；允许
    ``score_floor == threshold``（低阈值下近失带下限随阈值缩放，
    不可高于阈值），并保留浮点舍入容差。
    """
    if separator is None or len(separator) == 0:
        raise ValueError("近重复分数扫描需要非空群组分隔符")
    for name, value in (
        ("threshold", threshold),
        ("score_floor", score_floor),
    ):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} 必须是数值") from error
        if not math.isfinite(number) or not 0.0 < number <= 1.0:
            raise ValueError(f"{name} 必须落在 (0, 1]")
    if not 0.0 < float(score_floor) <= float(threshold) + 1e-9:
        raise ValueError("score_floor 不能高于 threshold（否则审计看不到阈值附近的行为）")

    excluded_merged = _merge_byte_intervals(list(already_excluded or []))

    def _is_excluded(start: int, end: int) -> bool:
        for ex_start, ex_end in excluded_merged:
            if start >= ex_start and end <= ex_end:
                return True
            if ex_start >= end:
                break
        return False

    eval_groups: List[Tuple[str, int, int]] = []
    # bottom-k 草图倒排：保留为超大语料（评估侧哈希数超过预算）时的
    # 候选回退路径。
    eval_index: Dict[int, List[int]] = {}
    # 包含度候选生成所需的评估侧数据：每个群组去重后的 shingle 哈希
    # 数，以及全部（哈希, 所属群组）对。
    eval_sizes: List[int] = []
    eval_hash_blocks: List[object] = []
    eval_owner_blocks: List[object] = []
    eval_hashes_total = 0
    skipped_oversized = 0
    skipped_short = 0

    eval_order = [split for split in ("val", "test") if split in eval_ranges]
    eval_order.extend(sorted(split for split in eval_ranges if split not in ("val", "test")))
    for split in eval_order:
        begin, end = eval_ranges[split]
        if end <= begin:
            continue
        for span_start, span_end in _iter_group_spans(
            raw,
            separator,
            begin,
            end,
        ):
            if span_end - span_start > _NEAR_DUP_MAX_GROUP_BYTES:
                skipped_oversized += 1
                continue
            # 去重后的完整 shingle 哈希（升序）：前 sketch_size 个就是
            # bottom-k 草图，不必再对同一群组滚动哈希一遍。
            values, _ = _near_duplicate_exact_values(
                raw,
                span_start,
                span_end,
                shingle_bytes,
            )
            size = int(values.size) if np is not None else len(values)
            if size <= 0:
                skipped_short += 1
                continue
            group_index = len(eval_groups)
            eval_groups.append((split, span_start, span_end))
            eval_sizes.append(size)
            sketch = values[:sketch_size] if np is not None else sorted(values)[:sketch_size]
            for value in sketch:
                eval_index.setdefault(int(value), []).append(group_index)
            eval_hashes_total += size
            if np is not None:
                eval_hash_blocks.append(values)
                eval_owner_blocks.append(np.full(size, group_index, dtype=np.int64))

    # 候选生成口径。bottom-k 草图只对「两个集合都把某个值排进各自
    # 最小的 k 个」敏感：短片段嵌在长文档里时，短片段的最小值几乎
    # 不会落进长文档的 bottom-k，而这正是包含度审计要找的情形
    # （实测 1.5KB 的 train 文档摘录放进 400KB 文档时恒为 0 对）。
    # 由于 containment = |A∩B|/min(|A|,|B|) 恒不小于 Jaccard，
    # ``max(jaccard, containment) >= score_floor`` 等价于
    # ``containment >= score_floor``：对评估侧全部哈希做精确交集
    # 计数即可不漏任何候选，复杂度仍为线性（每个 train 哈希一次
    # 二分查找）。评估侧哈希数超出预算时退回草图候选并在结果中
    # 如实标注召回口径。
    exact_candidates = False
    eval_keys = None
    eval_owners = None
    if np is not None and eval_hash_blocks and eval_hashes_total <= _NEAR_DUP_CONTAINMENT_MAX_EVAL_HASHES:
        keys = np.concatenate(eval_hash_blocks)
        owners = np.concatenate(eval_owner_blocks)
        order = np.argsort(keys, kind="stable")
        eval_keys = keys[order]
        eval_owners = owners[order]
        exact_candidates = True
    eval_hash_blocks.clear()
    eval_owner_blocks.clear()
    eval_size_array = np.asarray(eval_sizes, dtype=np.float64) if eval_sizes else None

    exact_cache: "OrderedDict[Tuple[int, int], Tuple[object, int]]" = OrderedDict()
    exact_cache_bytes = 0

    def _full_shingles(span: Tuple[int, int]):
        nonlocal exact_cache_bytes
        cached = exact_cache.get(span)
        if cached is not None:
            exact_cache.move_to_end(span)
            return cached[0]
        values, nbytes = _near_duplicate_exact_values(
            raw,
            span[0],
            span[1],
            shingle_bytes,
        )
        exact_cache[span] = (values, nbytes)
        exact_cache_bytes += nbytes
        while exact_cache_bytes > _NEAR_DUP_EXACT_CACHE_BYTES and len(exact_cache) > 1:
            _, (_, freed) = exact_cache.popitem(last=False)
            exact_cache_bytes -= freed
        return values

    def _overlap(left, right) -> Tuple[int, int, int]:
        if np is not None and isinstance(left, np.ndarray):
            intersection = int(np.intersect1d(left, right, assume_unique=True).size)
            size_left = int(left.size)
            size_right = int(right.size)
        else:
            intersection = len(left & right)
            size_left = len(left)
            size_right = len(right)
        return intersection, size_left, size_right

    pairs: List[Dict[str, object]] = []
    truncated = False

    for span_start, span_end in _iter_group_spans(
        raw,
        separator,
        0,
        train_end,
    ):
        if truncated:
            break
        if _is_excluded(span_start, span_end):
            continue
        if span_end - span_start > _NEAR_DUP_MAX_GROUP_BYTES:
            skipped_oversized += 1
            continue
        train_values = _full_shingles((span_start, span_end))
        if np is not None and isinstance(train_values, np.ndarray):
            train_size = int(train_values.size)
        else:
            train_size = len(train_values)
        if train_size <= 0:
            skipped_short += 1
            continue
        candidates: set = set()
        if exact_candidates and isinstance(train_values, np.ndarray) and eval_size_array is not None:
            # 每个 train 哈希在评估侧排序数组里定位其全部相等键区间
            # [left, right)：同一 shingle 哈希可能同时出现在多个评估
            # 群组（近重复/完全重复评估群组共享 shingle），只取最左
            # 出现会把命中全部记到最早的群组、漏掉其余群组。这里按
            # 区间展开精确统计每个评估群组的交集大小，再与
            # min(|train|, |eval_g|) 比较——包含度分母是较小一侧；
            # 只用 |eval_g| 做门槛会在「短 train 片段嵌入长 eval 文
            # 档」时系统性漏检（正是包含度审计的目标场景）。
            left = np.searchsorted(eval_keys, train_values, side="left")
            right = np.searchsorted(eval_keys, train_values, side="right")
            lengths = right - left
            hits = np.zeros(len(eval_groups), dtype=np.int64)
            matched_keys = np.flatnonzero(lengths > 0)
            if matched_keys.size:
                matched_left = left[matched_keys]
                matched_lengths = lengths[matched_keys]
                cumulative = np.cumsum(matched_lengths)
                total_hits = int(cumulative[-1])
                if total_hits <= _NEAR_DUP_CONTAINMENT_CHUNK_HITS:
                    chunk_starts = [0]
                else:
                    boundaries = np.searchsorted(
                        cumulative,
                        np.arange(
                            _NEAR_DUP_CONTAINMENT_CHUNK_HITS,
                            total_hits,
                            _NEAR_DUP_CONTAINMENT_CHUNK_HITS,
                        ),
                        side="right",
                    )
                    chunk_starts = [0]
                    for boundary in boundaries.tolist():
                        index = int(boundary)
                        if 0 < index < int(matched_keys.size) and index > chunk_starts[-1]:
                            chunk_starts.append(index)
                chunk_starts.append(int(matched_keys.size))
                for start, stop in zip(chunk_starts, chunk_starts[1:]):
                    chunk_lengths = matched_lengths[start:stop]
                    acc = int(chunk_lengths.sum())
                    offsets = np.arange(acc, dtype=np.int64) - np.repeat(
                        np.cumsum(chunk_lengths) - chunk_lengths,
                        chunk_lengths,
                    )
                    positions = np.repeat(matched_left[start:stop], chunk_lengths) + offsets
                    hits += np.bincount(
                        eval_owners[positions],
                        minlength=len(eval_groups),
                    )
            min_sizes = np.minimum(float(train_size), eval_size_array)
            for index in np.flatnonzero(hits + 1e-9 >= score_floor * min_sizes):
                candidates.add(int(index))
        else:
            # 回退：train 的 bottom-k 与评估群组的 bottom-k 共享值才
            # 成为候选（短片段嵌在长文档里时会漏检，见上方说明）。
            sketch = (
                train_values[:sketch_size]
                if np is not None and isinstance(train_values, np.ndarray)
                else sorted(train_values)[:sketch_size]
            )
            for value in sketch:
                candidates.update(eval_index.get(int(value), ()))
        if not candidates:
            continue
        for eval_index_value in sorted(candidates):
            eval_split, eval_start, eval_end = eval_groups[eval_index_value]
            eval_values = _full_shingles(
                (eval_start, eval_end),
            )
            intersection, size_left, size_right = _overlap(
                train_values,
                eval_values,
            )
            if intersection <= 0:
                continue
            union_size = size_left + size_right - intersection
            jaccard = intersection / max(union_size, 1)
            containment = intersection / max(
                min(size_left, size_right),
                1,
            )
            if max(jaccard, containment) < score_floor:
                continue
            pairs.append(
                {
                    "train_group": [
                        span_start,
                        span_end,
                        span_end - span_start,
                    ],
                    "eval_split": eval_split,
                    "eval_group": [
                        eval_start,
                        eval_end,
                        eval_end - eval_start,
                    ],
                    "jaccard": round(jaccard, 6),
                    "containment": round(containment, 6),
                }
            )
            if len(pairs) >= max_exact_pairs:
                truncated = True
                break

    return {
        "pairs": pairs,
        "skipped_oversized_groups": skipped_oversized,
        "skipped_short_groups": skipped_short,
        "truncated": truncated,
        "max_exact_pairs": max_exact_pairs,
        "score_floor": float(score_floor),
        # exact_containment：对评估侧全部 shingle 做精确交集计数，
        # 包含度达到 score_floor 的配对不会漏检；sketch：评估侧
        # 哈希超出内存预算，退回 bottom-k 草图候选，短片段嵌在
        # 长文档里的配对可能漏检。
        "candidate_generation": "exact_containment" if exact_candidates else "sketch",
    }


def build_near_duplicate_threshold_sensitivity(
    pair_scores: Dict[str, object],
    threshold: float,
    margin: float = _NEAR_DUP_SENSITIVITY_DEFAULT_MARGIN,
) -> Dict[str, object]:
    """
    近重复阈值的敏感性披露（只读）。

    近重复阈值是研究者事先声明并冻结在预注册里的门槛；
    单一运行点只报告「该阈值下删除多少」，无法说明结论
    对阈值选择是否稳健。这里基于收集到的精确分数报告：
    阈值附近的近失带（换一个同样合理的阈值就会翻转的配对）、
    阈值下移不同幅度时会被新标记的群组数（翻转表），以及
    阈值下最大 Jaccard。若近失带非空，结论应披露该敏感性。
    """
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("threshold 必须是数值") from error
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("threshold 必须落在 (0, 1]")
    try:
        margin = float(margin)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("margin 必须是数值") from error
    if not math.isfinite(margin) or not 0.0 < margin < 1.0:
        raise ValueError("margin 必须落在 (0, 1)")

    pairs = list(pair_scores.get("pairs") or [])
    flagged_by_split: Dict[str, int] = {}
    flagged_total = 0
    near_miss = 0
    near_miss_groups: set = set()
    max_below = None
    containment_only = 0
    for pair in pairs:
        jaccard = float(pair["jaccard"])
        containment = float(pair["containment"])
        if jaccard >= threshold:
            flagged_total += 1
            split = str(pair["eval_split"])
            flagged_by_split[split] = flagged_by_split.get(split, 0) + 1
        else:
            if max_below is None or jaccard > max_below:
                max_below = jaccard
            if jaccard >= threshold - margin:
                near_miss += 1
                near_miss_groups.add((int(pair["train_group"][0]), int(pair["train_group"][1])))
        if containment >= threshold > jaccard:
            containment_only += 1

    flip_table: List[Dict[str, object]] = []
    for delta in (0.2, 0.1, 0.05, 0.02, 0.01):
        lowered = threshold - delta
        if lowered <= 0:
            continue
        new_pairs = 0
        new_groups: set = set()
        for pair in pairs:
            jaccard = float(pair["jaccard"])
            if lowered <= jaccard < threshold:
                new_pairs += 1
                new_groups.add((int(pair["train_group"][0]), int(pair["train_group"][1])))
        flip_table.append(
            {
                "threshold": round(lowered, 6),
                "newly_flagged_pairs": new_pairs,
                "newly_flagged_train_groups": len(new_groups),
            }
        )

    section_warnings: List[str] = []
    # 翻转表的 threshold 已四舍五入到 6 位小数，而 threshold - 0.05 是
    # 未舍入的浮点数（如 0.4 - 0.05 == 0.35000000000000003）：直接比较
    # 会把恰好低 0.05 的那一档排除出「0.05 以内」，近失警告在 0.4、
    # 0.2 这类阈值下被静默抑制。比较时留出舍入容差。
    close_band_floor = threshold - 0.05 - 1e-9
    close_band = [
        entry
        for entry in flip_table
        if entry["threshold"] >= close_band_floor and entry["newly_flagged_pairs"] > 0
    ]
    if close_band:
        section_warnings.append(
            f"阈值下 0.05 以内有 {close_band[0]['newly_flagged_pairs']}"
            " 对近失配对：结论对阈值选择敏感，预注册披露应"
            "包含该敏感性（换用邻近阈值会改变删除集合）"
        )

    return {
        "schema": "smelt-isr/near-dup-sensitivity/v1",
        "threshold": threshold,
        "margin": margin,
        "score_floor": pair_scores.get("score_floor"),
        "candidate_pairs": len(pairs),
        "flagged_by_jaccard": {
            "all": flagged_total,
            **flagged_by_split,
        },
        "near_miss_band": {
            "low": round(threshold - margin, 6),
            "high": threshold,
            "pairs": near_miss,
            "train_groups_affected": len(near_miss_groups),
        },
        "max_jaccard_below_threshold": (round(max_below, 6) if max_below is not None else None),
        "containment_only_pairs": containment_only,
        "flip_table": flip_table,
        "truncated": bool(pair_scores.get("truncated")),
        "warnings": section_warnings,
        "note": (
            "近失带 = Jaccard 落在 [threshold-margin, threshold) "
            "的配对；翻转表报告阈值下移时会被新标记的配对/群组。"
            "分数来自完整 shingle 集合的精确复核（64 位哈希口径）"
        ),
    }


def build_near_dup_containment_audit(
    pair_scores: Dict[str, object],
    threshold: float,
) -> Dict[str, object]:
    """
    包含度（containment）审计（只读，不删除内容）。

    Jaccard 的分母是并集：短内容整体嵌入长文档时，|A∩B| 很大
    但 |A∪B| 被长文档稀释，Jaccard 可能远低于阈值——这正是
    转载/摘录类泄露的常见形态（methodology_audit.md §35 的
    遗留空档）。containment = |A∩B|/min(|A|,|B|) 以较小集合
    为分母，把这类配对找出来。审计只报告证据：是否删除仍由
    研究者按预注册口径决定。
    """
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("threshold 必须是数值") from error
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("threshold 必须落在 (0, 1]")

    pairs = list(pair_scores.get("pairs") or [])
    flagged: List[Dict[str, object]] = []
    counts_by_split: Dict[str, int] = {}
    for pair in pairs:
        jaccard = float(pair["jaccard"])
        containment = float(pair["containment"])
        if containment < threshold or jaccard >= threshold:
            continue
        counts_by_split[str(pair["eval_split"])] = (
            counts_by_split.get(str(pair["eval_split"]), 0) + 1
        )
        if len(flagged) < _NEAR_DUP_MAX_EXAMPLES:
            flagged.append(pair)

    section_warnings: List[str] = []
    candidate_generation = str(pair_scores.get("candidate_generation") or "sketch")
    if candidate_generation != "exact_containment":
        section_warnings.append(
            "评估侧 shingle 哈希数超出内存预算，包含度候选退回 bottom-k "
            "草图口径：短内容整体嵌入长文档的配对可能漏检，"
            "「未检测到」不能读成「不存在」"
        )
    if flagged or counts_by_split:
        section_warnings.append(
            "检测到 "
            f"{sum(counts_by_split.values())} 对"
            "「包含度高但 Jaccard 低于阈值」的跨 split 群组"
            f"（containment ≥ {threshold}）：短内容可能整体"
            "嵌入长文档，Jaccard 口径对其盲视；请核对是否属于"
            "转载/摘录类泄露并披露处理口径"
        )

    return {
        "schema": "smelt-isr/near-dup-containment/v1",
        "threshold": threshold,
        "containment_only_pairs": sum(counts_by_split.values()),
        "counts_by_eval_split": counts_by_split,
        "examples": flagged,
        "skipped_oversized_groups": pair_scores.get("skipped_oversized_groups"),
        "truncated": bool(pair_scores.get("truncated")),
        "candidate_generation": candidate_generation,
        "warnings": section_warnings,
        "note": (
            "containment = |A∩B|/min(|A|,|B|)，以较小 shingle "
            "集合为分母；只报告 Jaccard 盲区内的配对"
            "（containment ≥ 阈值且 Jaccard < 阈值），不做删除"
        ),
    }


def crosscheck_time_order_manifest(
    manifest: Optional[Dict[str, object]],
    group_count: Optional[int],
) -> Dict[str, object]:
    """
    时间清单与语料群组数的交叉核对。

    read_time_order_manifest 只验证时间戳单调不减；清单行数
    与语料群组数不对齐（清单截断、群组分隔符变更后未重生成
    清单）时会静默通过，而时间切分的语义是「第 i 个群组 ↔
    第 i 个时间戳」。本核对要求两者严格相等，否则给出
    violation（与实体清单的计数核对同一口径）。
    """
    section: Dict[str, object] = {
        "schema": "smelt-isr/time-manifest-crosscheck/v1",
        "ok": None,
        "violations": [],
        "note": ("时间切分语义：第 i 个群组对应清单第 i 条时间戳；记录数与群组数必须严格相等"),
    }
    if manifest is None:
        section["note"] = "未提供时间清单，无可核对项"
        return section
    records = manifest.get("records")
    if records is None:
        section["violations"].append("时间清单缺少 records 计数，无法交叉核对")
        section["ok"] = False
        return section
    section["records"] = int(records)
    if group_count is None:
        section["note"] = (
            "语料未定义群组（无分隔符），记录数无法与群组数核对；"
            "时间戳只能按文件顺序对齐字节流，证据强度有限"
        )
        return section
    section["groups"] = int(group_count)
    if int(records) != int(group_count):
        section["ok"] = False
        section["violations"].append(
            f"时间清单记录数 {records} 与语料群组数 "
            f"{group_count} 不一致：清单可能截断，或群组分隔符"
            "与清单生成口径不一致；--split-policy chronological "
            "的「按时间切分」声明不成立"
        )
    else:
        section["ok"] = True
    return section


# ============================================================
# CLI 接线与预注册冻结（2026-12-01 批次）。
#
# 2026-11-29 批次的六个方法论扩展此前只能通过
# audit_data_splits 的关键字参数在 Python 里启用，训练入口
# 从未传入这些参数——审计段在真实运行中从未执行过。本批：
#
# 1. `data_methodology_effective_settings`：从 CLI 参数计算
#    方法论扩展的生效设置（canonical 键、含默认值），是
#    kwargs 构造与预注册核对的共同口径；
# 2. `data_methodology_audit_kwargs`：把生效设置转成
#    audit_data_splits 的关键字参数，主训练入口与测试集
#    解封入口共用；
# 3. `preregistration_methodology_extensions_error`：把
#    data.methodology_extensions 与当前生效设置逐键核对，
#    遵循清洗开关同一条「训练前冻结、不得事后改」的纪律。
#
# 约束不变：全部只读诊断；主开关只启用廉价只读段
# （漂移/长度/近重复敏感性/包含度），计算更重的零假设
# 标定仍需显式 --shift-null-permutations；显式命令行取值
# 覆盖主开关推导值。
# ============================================================

# 主开关启用 train 漂移扫描时的默认块数：8 块在原型语料上
# 足够暴露「块级非平稳」，又不会把块切得比典型群组还小。
_DATA_METHODOLOGY_DEFAULT_TRAIN_DRIFT_BLOCKS = 8

# 生效设置的 canonical 键与默认值（未启用时的取值）。
# 预注册未声明的键按这里的默认值核对（与清洗开关同一
# 「未声明按关闭/默认解释」的口径）；``time_order_manifest_used``
# 不是 CLI 开关，由是否提供 --time-order-manifest 派生，
# 单独处理。
_DATA_METHODOLOGY_SETTING_DEFAULTS: Dict[str, object] = {
    "data_methodology_audit": False,
    "shift_null_permutations": 0,
    "shift_null_seed": 20261129,
    "train_drift_blocks": 0,
    "group_length_diagnostics": False,
    "near_dup_threshold_sensitivity": False,
    "near_dup_containment_audit": False,
    "near_dup_sensitivity_margin": 0.1,
    "subpopulation_shift_audit": False,
    "resplit_sensitivity_audit": False,
    "resplit_count": 0,
    # 与 part_066 的 _RESPLIT_DEFAULT_SEED 一致；模块级字典在
    # part_066 执行前求值，只能写字面量（执行序约束）。
    "resplit_seed": 20261203,
}

_DATA_METHODOLOGY_KWARG_NAMES = (
    "data_methodology_audit",
    "shift_null_permutations",
    "shift_null_seed",
    "train_drift_blocks",
    "group_length_diagnostics",
    "near_dup_threshold_sensitivity",
    "near_dup_containment_audit",
    "near_dup_sensitivity_margin",
    "subpopulation_shift_audit",
    "resplit_sensitivity_audit",
    "resplit_count",
    "resplit_seed",
)


def _methodology_int_setting(
    args,
    attr: str,
    *,
    minimum: int,
    maximum: int,
    allow_zero: bool,
) -> int:
    value = getattr(args, attr, None)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"--{attr.replace('_', '-')} 必须是整数，收到 {value!r}")
    if value == 0 and allow_zero:
        return 0
    if not minimum <= value <= maximum:
        upper_note = f"或 0（显式关闭）" if allow_zero else ""
        raise ValueError(
            f"--{attr.replace('_', '-')} 必须落在 {minimum}..{maximum}{upper_note}，收到 {value}"
        )
    return value


def data_methodology_effective_settings(args) -> Dict[str, object]:
    """
    从 CLI 参数计算方法论扩展的生效设置（canonical 键）。

    返回字典包含 ``_DATA_METHODOLOGY_SETTING_DEFAULTS`` 的全部
    键，取值规则：

    - ``data_methodology_audit``（主开关）为真时，未显式给出
      的 ``train_drift_blocks`` / ``group_length_diagnostics`` /
      ``near_dup_threshold_sensitivity`` /
      ``near_dup_containment_audit`` /
      ``subpopulation_shift_audit`` 被推导为启用（漂移块数取
      ``_DATA_METHODOLOGY_DEFAULT_TRAIN_DRIFT_BLOCKS``）；
      显式命令行取值始终优先（例如主开关 + ``--train-drift-blocks 0``
      表示开启其余段、显式关闭漂移扫描）。
    - ``shift_null_permutations`` 只由显式
      ``--shift-null-permutations`` 启用：置换零标定在大型
      语料上是最贵的一段，不随主开关自动开启。
    - ``resplit_sensitivity_audit`` / ``resplit_count`` 只由
      显式 ``--resplit-sensitivity-audit`` 或
      ``--resplit-count`` 启用：每次重切分都要对全量语料扫
      单字节/二元组直方图，与零假设标定同属「昂贵段」，
      不随主开关自动开启（开关开启且未给次数时默认 12 次）。
    - ``time_order_manifest_used`` 由 ``args.time_order_evidence``
      （data_protocol_cli_setup 解析的清单证据）派生，不是
      CLI 布尔开关。

    非法取值（非整数、越界、margin 出 (0,1)）在这里直接抛
    ValueError，让错误在训练入口早期暴露，而不是等到审计
    深处的调用点。
    """
    master = bool(getattr(args, "data_methodology_audit", False))

    explicit_drift = getattr(args, "train_drift_blocks", None)
    if explicit_drift is None:
        drift_blocks = _DATA_METHODOLOGY_DEFAULT_TRAIN_DRIFT_BLOCKS if master else 0
    else:
        drift_blocks = _methodology_int_setting(
            args,
            "train_drift_blocks",
            minimum=2,
            maximum=64,
            allow_zero=True,
        )

    permutations = _methodology_int_setting(
        args,
        "shift_null_permutations",
        minimum=1,
        maximum=_SHIFT_NULL_MAX_PERMUTATIONS,
        allow_zero=True,
    )

    seed = getattr(args, "shift_null_seed", None)
    if seed is None:
        seed = _DATA_METHODOLOGY_SETTING_DEFAULTS["shift_null_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"--shift-null-seed 必须是整数，收到 {seed!r}")

    margin = getattr(args, "near_dup_sensitivity_margin", None)
    if margin is None:
        margin = _DATA_METHODOLOGY_SETTING_DEFAULTS["near_dup_sensitivity_margin"]
    try:
        margin_value = float(margin)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("--near-dup-sensitivity-margin 必须是数值") from error
    if not math.isfinite(margin_value) or not 0.0 < margin_value < 1.0:
        raise ValueError(f"--near-dup-sensitivity-margin 必须落在 (0, 1)，收到 {margin!r}")

    # 重切分敏感性：与零假设标定同类——每次重切分都要全量
    # 扫直方图，不随主开关自动启用，只由显式
    # --resplit-sensitivity-audit / --resplit-count 启用；
    # 显式 --resplit-count 优先，未给出时开关开启即默认 12 次。
    explicit_resplit = getattr(args, "resplit_count", None)
    if explicit_resplit is None:
        resplit_count = (
            _RESPLIT_DEFAULT_COUNT
            if bool(
                getattr(
                    args,
                    "resplit_sensitivity_audit",
                    False,
                )
            )
            else 0
        )
    else:
        resplit_count = _methodology_int_setting(
            args,
            "resplit_count",
            minimum=2,
            maximum=_RESPLIT_MAX_COUNT,
            allow_zero=True,
        )

    resplit_seed = getattr(args, "resplit_seed", None)
    if resplit_seed is None:
        resplit_seed = _DATA_METHODOLOGY_SETTING_DEFAULTS["resplit_seed"]
    if isinstance(resplit_seed, bool) or not isinstance(resplit_seed, int):
        raise ValueError(f"--resplit-seed 必须是整数，收到 {resplit_seed!r}")

    # ── 方法论扩展生效标志（此前已由 data_methodology_effective_settings
    #     统一布尔化，此处只读取已转换后的布尔整数） ─────────────────────
    _master = (
        bool(master)
        if isinstance(master, bool)
        else bool(getattr(args, "data_methodology_audit", False))
    )
    group_length_diagnostics = getattr(args, "group_length_diagnostics", None)
    if group_length_diagnostics is None:
        group_length_diagnostics = _master
    else:
        group_length_diagnostics = bool(group_length_diagnostics)

    subpopulation_shift_audit = getattr(args, "subpopulation_shift_audit", None)
    if subpopulation_shift_audit is None:
        subpopulation_shift_audit = _master
    else:
        subpopulation_shift_audit = bool(subpopulation_shift_audit)

    near_dup_threshold_sensitivity = getattr(args, "near_dup_threshold_sensitivity", None)
    if near_dup_threshold_sensitivity is None:
        near_dup_threshold_sensitivity = _master
    else:
        near_dup_threshold_sensitivity = bool(near_dup_threshold_sensitivity)

    near_dup_containment_audit = getattr(args, "near_dup_containment_audit", None)
    if near_dup_containment_audit is None:
        near_dup_containment_audit = _master
    else:
        near_dup_containment_audit = bool(near_dup_containment_audit)

    resplit_sensitivity_audit = getattr(args, "resplit_sensitivity_audit", None)
    if resplit_sensitivity_audit is None:
        resplit_sensitivity_audit = False
    else:
        resplit_sensitivity_audit = bool(resplit_sensitivity_audit)
    # ─────────────────────────────────────────────────────────────────

    return {
        "data_methodology_audit": _master,
        "shift_null_permutations": permutations,
        "shift_null_seed": int(seed),
        "train_drift_blocks": int(drift_blocks),
        "group_length_diagnostics": group_length_diagnostics or _master,
        "near_dup_threshold_sensitivity": near_dup_threshold_sensitivity or _master,
        "near_dup_containment_audit": near_dup_containment_audit or _master,
        "near_dup_sensitivity_margin": margin_value,
        "subpopulation_shift_audit": subpopulation_shift_audit or _master,
        "resplit_sensitivity_audit": resplit_sensitivity_audit,
        "resplit_count": int(resplit_count),
        "resplit_seed": int(resplit_seed),
        "time_order_manifest_used": (getattr(args, "time_order_evidence", None) is not None),
    }


def data_methodology_audit_kwargs(args) -> Dict[str, object]:
    """
    把生效设置转成 ``audit_data_splits`` 的方法论扩展 kwargs。

    只包含已启用的键：未启用的段完全不进入审计（返回值里
    不会出现对应段键，与「未启用的段完全不出现」的既有约定
    一致）。``time_order_manifest`` 透传已解析的时间清单证据，
    使 ``time_manifest_crosscheck`` 交叉核对在真实运行中执行；
    ``domain_manifest`` 透传已解析的领域清单证据，使
    ``subpopulation_shift`` 分层审计在真实运行中执行。
    """
    settings = data_methodology_effective_settings(args)
    kwargs: Dict[str, object] = {}
    if int(settings["shift_null_permutations"]) > 0:
        kwargs["shift_null_permutations"] = int(settings["shift_null_permutations"])
        kwargs["shift_null_seed"] = int(settings["shift_null_seed"])
    if int(settings["train_drift_blocks"]) >= 2:
        kwargs["train_drift_blocks"] = int(settings["train_drift_blocks"])
    if settings["group_length_diagnostics"]:
        kwargs["group_length_diagnostics"] = True
    near_dup_enabled = bool(
        settings["near_dup_threshold_sensitivity"] or settings["near_dup_containment_audit"]
    )
    if settings["near_dup_threshold_sensitivity"]:
        kwargs["near_dup_sensitivity"] = True
    if settings["near_dup_containment_audit"]:
        kwargs["near_dup_containment"] = True
    if near_dup_enabled:
        kwargs["near_dup_sensitivity_margin"] = float(settings["near_dup_sensitivity_margin"])
    if settings["subpopulation_shift_audit"]:
        kwargs["domain_manifest"] = getattr(args, "domain_manifest_evidence", None)
    if int(settings["resplit_count"]) >= 2:
        kwargs["resplit_count"] = int(settings["resplit_count"])
        kwargs["resplit_seed"] = int(settings["resplit_seed"])
    evidence = getattr(args, "time_order_evidence", None)
    if evidence is not None:
        kwargs["time_order_manifest"] = evidence
    # 「先划分再处理」自检的允许标志必须来自显式开关：ByteDataset 只有在
    # --allow-eval-content-for-cleaning / --clean-train-against-test 下才
    # 把 test 纳入清洗参照；把允许标志取自数据集自己的记录等于用
    # 「记录说自己被允许」来核对记录，检查永远不会触发。
    if _clean_against_test_effective(args):
        kwargs["allow_eval_content_for_cleaning"] = True
    return kwargs


def preregistration_methodology_extensions_error(
    declared: object,
    args,
) -> Optional[str]:
    """
    核对预注册 ``data.methodology_extensions`` 与当前生效设置。

    与清洗开关同一纪律：审计设计参数（置换次数、漂移块数、
    敏感性 margin）在训练/解封前冻结，看到结果后再改等于
    事后选择审计口径。未声明的键按
    ``_DATA_METHODOLOGY_SETTING_DEFAULTS`` 的默认值解释，
    因此「预注册完全未声明 + 运行时启用任何扩展」也会被
    拒绝，不能通过漏写字段绕过冻结。

    ``shift_null_seed`` 只在置换标定启用时核对（关闭时的
    种子不影响任何计算，比较它会制造无意义的冲突）；
    ``near_dup_sensitivity_margin`` 只在任一近重复扩展启用时
    核对；``time_order_manifest_used`` 是派生键，声明取值
    必须与「是否提供 --time-order-manifest」一致（清单内容
    本身已由 time_order_manifest_sha256 单独核对）。
    """
    if declared is None:
        declared = {}
    if not isinstance(declared, dict):
        return "data.methodology_extensions 必须是对象或 null"
    unknown = sorted(
        set(declared) - set(_DATA_METHODOLOGY_SETTING_DEFAULTS) - {"time_order_manifest_used"}
    )
    if unknown:
        return "data.methodology_extensions 含未知键: " + ", ".join(unknown)
    for key, value in declared.items():
        default = _DATA_METHODOLOGY_SETTING_DEFAULTS.get(key)
        if key == "time_order_manifest_used":
            if not isinstance(value, bool):
                return "data.methodology_extensions.time_order_manifest_used 必须是布尔值"
            continue
        if isinstance(default, bool):
            if not isinstance(value, bool):
                return f"data.methodology_extensions.{key} 必须是布尔值"
            continue
        if isinstance(default, int) and not isinstance(default, bool):
            if isinstance(value, bool) or not isinstance(value, int):
                return f"data.methodology_extensions.{key} 必须是整数"
            continue
        # 浮点键（margin）
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"data.methodology_extensions.{key} 必须是数值"

    settings = data_methodology_effective_settings(args)
    shift_null_on = int(settings["shift_null_permutations"]) > 0
    near_dup_on = bool(
        settings["near_dup_threshold_sensitivity"] or settings["near_dup_containment_audit"]
    )
    resplit_on = int(settings["resplit_count"]) >= 2
    for key, default in _DATA_METHODOLOGY_SETTING_DEFAULTS.items():
        if key == "shift_null_seed" and not shift_null_on:
            continue
        if key == "near_dup_sensitivity_margin" and not near_dup_on:
            continue
        if key == "resplit_seed" and not resplit_on:
            continue
        expected = declared.get(key, default)
        actual = settings[key]
        if isinstance(default, float):
            try:
                same = math.isclose(
                    float(expected),
                    float(actual),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            except (TypeError, ValueError, OverflowError):
                same = False
        else:
            same = expected == actual
        if not same:
            return (
                f"预注册 data.methodology_extensions.{key}="
                f"{expected!r} 与当前生效设置 {actual!r} 不一致："
                "审计设计参数必须在训练/解封前冻结，不能在看到"
                "结果后再改；未声明的键按默认值 "
                f"{default!r} 核对"
            )
    if "time_order_manifest_used" in declared:
        expected_used = bool(declared["time_order_manifest_used"])
        actual_used = bool(settings["time_order_manifest_used"])
        if expected_used != actual_used:
            return (
                "预注册 data.methodology_extensions."
                f"time_order_manifest_used={expected_used} 与当前 "
                f"{actual_used} 不一致：是否提供时间清单是时间"
                "切分证据的一部分，不能在看到结果后再改"
            )
    return None
