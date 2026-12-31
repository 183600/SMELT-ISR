from __future__ import annotations

import bisect
import hashlib
import json
import math
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Define default near-duplicate threshold and shingle bytes used across the codebase.
_NEAR_DUP_DEFAULT_THRESHOLD: float = 0.8
_NEAR_DUP_DEFAULT_SHINGLE_BYTES: int = 8


def _effective_start_support_intervals(
    dataset: "ByteDataset",
    total_starts: int,
) -> List[Tuple[int, int]]:
    """训练窗口起点的有效采样支持（半开区间，升序）。

    口径与 ``_build_doc_weight_sampler`` 的 ``support`` 掩码一致：
    先取清洗后的合法起点区间（闭区间转半开），再与
    ``--train-scale`` 的前缀支持取交集。未启用清洗/缩放时返回
    ``[(0, total_starts)]``。
    """
    intervals = dataset._train_start_intervals
    if intervals is not None:
        support = [(int(low), int(high) + 1) for low, high in intervals]
    else:
        support = [(0, int(total_starts))]
    cut_start = dataset._train_scale_cut_start
    if cut_start is not None:
        limit = int(cut_start) + 1
        support = [
            (low, min(high, limit))
            for low, high in support
            if low < limit
        ]
    return [(low, high) for low, high in support if high > low]


def _support_count_in_range(
    support_starts: List[int],
    support_ends: List[int],
    support_prefix: List[int],
    start: int,
    end: int,
) -> int:
    """``[start, end)`` 内的有效起点数（支持区间互不重叠、按升序）。"""
    if end <= start or not support_starts:
        return 0

    def _covered_before(position: int) -> int:
        full = bisect.bisect_right(support_ends, position)
        covered = support_prefix[full]
        if full < len(support_starts) and support_starts[full] < position < support_ends[full]:
            covered += position - support_starts[full]
        return covered

    return _covered_before(end) - _covered_before(start)


class ByteDataset:
    """
    字节级语言模型数据集。

    数据协议（防止数据泄露）：
    - 先划分、后处理：按原始字节流的时间先后顺序切成
      train / val / test 三段，三个 split 在原语料中前后相邻、
      互不重叠，切分全程不随机打乱（时序数据用过去训练、用未来
      验证和测试）；训练阶段的批级 shuffle 由随机采样窗口起点
      承担，不改变 split 边界；
    - 群组整体不跨界：传入 group_separator 时，切分位置吸附到
      群组边界（同一文档/同一用户的内容不会被拆到两个 split），
      train/val/test 任意两侧之间都不共享半个群组；
    - 训练期间 test 保持尘封：训练循环只访问 train，周期性验证
      只访问 val，test 仅在最终评估（--evaluate-test）时访问一次；
      训练集清洗默认也只对照 val 与更早的 train 群组，绝不用
      test 内容决定剔除哪些训练样本（那会让训练数据依赖 test）；
    - 本管线不做任何依赖全局统计量的预处理（标准化、归一化、
      缺失值填充等）；若后续扩展为连续值特征，必须只在 train 上
      fit，再 transform val/test，禁止在划分前用全量数据统计。

    token id 范围固定为 0..255；验证/测试窗口固定，避免不同实验
    之间采样噪声过大。
    """

    def __init__(
        self,
        filename: str,
        seq_len: int,
        val_fraction: float = 0.05,
        test_fraction: float = 0.05,
        device: Optional[torch.device] = None,
        group_separator: Optional[bytes] = None,
        deduplicate_train_groups: bool = False,
        drop_train_shared_chunks: bool = False,
        drop_train_near_duplicate_groups: bool = False,
        near_duplicate_audit: bool = False,
        near_duplicate_threshold: float = (_NEAR_DUP_DEFAULT_THRESHOLD),
        near_duplicate_shingle_bytes: int = (_NEAR_DUP_DEFAULT_SHINGLE_BYTES),
        drop_train_corrupt_groups: bool = False,
        drop_train_corrupt_bytes: bool = False,
        drop_train_degenerate_groups: bool = False,
        drop_train_degenerate_runs: bool = False,
        clean_train_against_test: bool = False,
        include_test_in_cleaning: bool = False,
        doc_weights: Optional[List[float]] = None,
        doc_weights_manifest_sha256: Optional[str] = None,
        train_scale: Optional[float] = None,
        mixture_spec: Optional[Dict[str, object]] = None,
        mixture_domains: Optional[List[str]] = None,
        mixture_domain_manifest_sha256: Optional[str] = None,
    ):
        # 两个入口名都保留：远程分支的 clean_train_against_test
        # 与本次修正的 include_test_in_cleaning 语义相同。
        include_test_in_cleaning = bool(include_test_in_cleaning or clean_train_against_test)
        data_path = Path(filename)

        if not 0.0 < val_fraction < 1.0:
            raise ValueError("val_fraction 必须落在 (0, 1)（验证集用于选型/早停，不能为空）")

        if not 0.0 <= test_fraction < 1.0:
            raise ValueError("test_fraction 必须落在 [0, 1)")

        if val_fraction + test_fraction >= 1.0:
            raise ValueError("val_fraction + test_fraction 必须小于 1（训练集不能为空）")

        # 文件在读取期间被截断时按实际读入长度处理。
        buf = bytearray(data_path.stat().st_size)
        with open(data_path, "rb") as handle:
            filled = handle.readinto(buf)

        if filled != len(buf):
            del buf[filled:]

        if len(buf) < seq_len + 2:
            raise ValueError("数据文件太小，至少需要 seq_len + 2 个字节")

        # 语料内容指纹：恢复训练时用来确认数据文件没有变化。
        self.data_sha256 = hashlib.sha256(buf).hexdigest()
        self.num_bytes = len(buf)
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction

        tokens = torch.frombuffer(buf, dtype=torch.uint8)

        # 数据审计（重复窗口扫描）直接读取原始字节缓冲区；
        # _raw_buffer 保留 bytearray 本身，供按分隔符切段扫描
        # （memoryview 不提供 find）。
        self._raw = memoryview(buf)
        self._raw_buffer = buf

        _ = device

        if group_separator is not None and len(group_separator) == 0:
            raise ValueError("group_separator 不能为空字节串")

        self.group_separator = group_separator
        self.group_cuts: Optional[Dict[str, int]] = None
        self.groups_per_split: Optional[Dict[str, int]] = None

        if deduplicate_train_groups and group_separator is None:
            raise ValueError(
                "deduplicate_train_groups 需要 group_separator："
                "没有显式的群组边界就无法在不改动 val/test 的"
                "前提下做内容级去重"
            )

        if drop_train_shared_chunks and group_separator is None:
            raise ValueError(
                "drop_train_shared_chunks 需要 group_separator："
                "没有显式的群组边界就无法整组剔除与 val/test "
                "共享内容的训练样本，也无法保证 val/test 不变"
            )
        self.drop_train_shared_chunks = bool(drop_train_shared_chunks)

        if drop_train_near_duplicate_groups and group_separator is None:
            raise ValueError(
                "drop_train_near_duplicate_groups 需要 "
                "group_separator：没有显式的群组边界就无法在"
                "不改动 val/test 的前提下整组剔除近重复训练"
                "样本"
            )
        self.drop_train_near_duplicate_groups = bool(drop_train_near_duplicate_groups)
        if near_duplicate_audit and group_separator is None:
            raise ValueError(
                "near_duplicate_audit 需要 group_separator："
                "近重复按群组定义，没有群组边界就无法区分"
                "文档/记录"
            )
        self.near_duplicate_audit = bool(near_duplicate_audit)
        try:
            checked_threshold = float(near_duplicate_threshold)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("near_duplicate_threshold 必须是数值") from error
        if not math.isfinite(checked_threshold) or not 0.0 < checked_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold 必须落在 (0, 1]")
        if (
            not isinstance(near_duplicate_shingle_bytes, int)
            or isinstance(near_duplicate_shingle_bytes, bool)
            or not 1 <= near_duplicate_shingle_bytes <= _NEAR_DUP_MAX_SHINGLE_BYTES
        ):
            raise ValueError(
                f"near_duplicate_shingle_bytes 必须是 1..{_NEAR_DUP_MAX_SHINGLE_BYTES} 的整数"
            )
        self.near_duplicate_threshold = checked_threshold
        self.near_duplicate_shingle_bytes = int(near_duplicate_shingle_bytes)

        if drop_train_corrupt_groups and group_separator is None:
            raise ValueError(
                "drop_train_corrupt_groups 需要 group_separator："
                "没有显式的群组边界就无法在不改动 val/test 的"
                "前提下整组剔除标签噪声"
            )
        self.drop_train_corrupt_groups = bool(drop_train_corrupt_groups)

        if drop_train_corrupt_bytes and group_separator is not None:
            raise ValueError(
                "drop_train_corrupt_bytes 仅用于无群组边界的"
                "连续字节流；有 --group-separator 时请使用 "
                "--drop-train-corrupt-groups 以保持群组完整"
            )
        self.drop_train_corrupt_bytes = bool(drop_train_corrupt_bytes)

        if drop_train_degenerate_runs and group_separator is not None:
            raise ValueError(
                "drop_train_degenerate_runs 仅用于无 "
                "--group-separator 的连续字节流；有群组边界时"
                "请使用 --drop-train-degenerate-groups 以保持"
                "群组完整"
            )
        self.drop_train_degenerate_runs = bool(drop_train_degenerate_runs)

        if drop_train_degenerate_groups and group_separator is None:
            raise ValueError(
                "drop_train_degenerate_groups 需要 "
                "group_separator：没有显式的群组边界就无法在"
                "不改动 val/test 的前提下整组剔除异常值"
            )
        self.drop_train_degenerate_groups = bool(drop_train_degenerate_groups)

        # test 只用于最终评估。训练集清洗若读取 test 群组/内容，
        # 训练样本集合就会依赖 test，「只解封一次」的协议被绕过；
        # 默认只对照 val 与更早的 train，旧行为必须显式开启并被
        # 记录。未启用任何对照 eval split 的清洗时该开关无效果。
        # include_test_in_cleaning 与 clean_train_against_test 是
        # 同义入口；两者任一为真都必须同时驱动清洗范围、校验
        # 与披露，不能只改 eval_content_access 造成假披露。
        self.clean_train_against_test = bool(include_test_in_cleaning)
        if self.clean_train_against_test and not (
            deduplicate_train_groups or drop_train_shared_chunks or drop_train_near_duplicate_groups
        ):
            raise ValueError(
                "clean_train_against_test 需要同时启用 "
                "deduplicate_train_groups、"
                "drop_train_shared_chunks 或 "
                "drop_train_near_duplicate_groups"
            )

        # 文档级加权采样（--doc-weights）：训练窗口起点的采样
        # 概率与其所属群组（文档）的权重成正比。均匀采样下长
        # 文档按长度比例获得全部采样质量；加权后研究者可以按
        # 文档质量/来源调整训练分布。权重为 0 的群组不会出现在
        # 训练批里（等价于软剔除，且不改动 val/test 的字节）。
        # 未提供权重时保持既有均匀路径逐位一致。
        self.doc_weights: Optional[List[float]] = None
        self.doc_weights_manifest_sha256: Optional[str] = None
        self.doc_weighting: Optional[Dict[str, object]] = None
        self._doc_weight_cumulative: Optional[torch.Tensor] = None
        self._doc_weight_total: float = 0.0
        if doc_weights is not None:
            if group_separator is None:
                raise ValueError(
                    "doc_weights 需要 group_separator："
                    "文档权重按群组定义，没有显式群组边界就"
                    "无法把权重映射到训练窗口"
                )
            checked_weights: List[float] = []
            for weight_index, weight_value in enumerate(doc_weights):
                if isinstance(weight_value, bool) or not (isinstance(weight_value, (int, float))):
                    raise ValueError(
                        f"doc_weights[{weight_index}] 必须是数值，收到 {weight_value!r}"
                    )
                checked = float(weight_value)
                if not math.isfinite(checked) or checked < 0.0:
                    raise ValueError(
                        f"doc_weights[{weight_index}] 必须是有限非负数，收到 {checked!r}"
                    )
                checked_weights.append(checked)
            if not any(value > 0.0 for value in checked_weights):
                raise ValueError(
                    "doc_weights 全为 0：加权采样没有任何可采样内容，至少一个群组的权重必须大于 0"
                )
            self.doc_weights = checked_weights
            self.doc_weights_manifest_sha256 = doc_weights_manifest_sha256

        # 语料规模缩放（--train-scale，v5）：训练窗口采样支持
        # 取「合法窗口起点的前缀 floor(f * N) 个」。清洗协议在
        # 完整训练 split 上先行计算，缩放只限制采样支持——
        # val/test 与 split 名义边界完全不变。详见 part_071。
        self.train_scale: Optional[float] = None
        self.train_scale_keep_starts: Optional[int] = None
        self._train_scale_cut_start: Optional[int] = None
        self.train_scaling: Optional[Dict[str, object]] = None
        if train_scale is not None:
            self.train_scale = validate_train_scale(train_scale)

        # 数据配比协议（--mixture-spec，v5）：目标领域配比 →
        # 逐群组采样权重的闭式反解（在切分与清洗口径确定之后
        # 执行，求解与达成配比都以训练 split 的真实窗口起点
        # 数为准）。详见 part_070。
        self.mixture_spec: Optional[Dict[str, object]] = None
        self.mixture_domains: Optional[List[str]] = None
        self.mixture_domain_manifest_sha256: Optional[str] = None
        self._mixture_solved: Optional[Dict[str, object]] = None
        if mixture_spec is not None:
            if group_separator is None:
                raise ValueError(
                    "mixture_spec 需要 group_separator："
                    "配比按领域定义，领域清单按群组标注，"
                    "没有显式群组边界就无法把配比映射到"
                    "训练窗口"
                )
            if mixture_domains is None:
                raise ValueError(
                    "mixture_spec 需要 mixture_domains："
                    "目标配比按领域声明，没有群组 → 领域"
                    "标注就无法求解逐群组权重"
                )
            self.mixture_spec = dict(mixture_spec)
            self.mixture_domains = list(mixture_domains)
            self.mixture_domain_manifest_sha256 = mixture_domain_manifest_sha256

        # 训练集清洗（可选的群组级/字节级）：只剔除 train 中
        # 与 val/test 或更早训练群组完全重复的群组、损坏字节或
        # 退化群组。被剔除的字节不会进入任何训练窗口；val/test
        # 的字节与切分位置保持完全不变。
        self.train_excluded_spans: List[Tuple[int, int]] = []
        self.train_cleaning: Optional[Dict[str, object]] = None
        self._train_start_intervals: Optional[List[Tuple[int, int]]] = None
        self._train_interval_lows: Optional[torch.Tensor] = None
        self._train_interval_lengths: Optional[torch.Tensor] = None
        self._train_interval_cumulative: Optional[torch.Tensor] = None
        self.train_num_valid_starts: Optional[int] = None

        # 仅做时间顺序上的连续切分，不计算统计量、不打乱：
        # [0, n_train) 训练，[n_train, n_train + n_val) 验证，
        # 其余为测试。
        n_val = int(len(tokens) * val_fraction)
        n_test = int(len(tokens) * test_fraction)
        n_train = len(tokens) - n_val - n_test
        n_val_end = n_train + n_val

        if group_separator is not None:
            # 群组数据的防泄露协议：切分位置吸附到群组边界，
            # 同一群组的全部字节整体落在同一个 split，任何两侧
            # 之间都不交叉。吸附后会验证三段长度，宁可在划分
            # 阶段显式报错（避免无法对齐的评估协议）。
            cut_train, cut_val = _snap_group_split(
                buf,
                group_separator,
                n_train,
                n_val_end,
                min_len=seq_len + 1,
                has_test=test_fraction > 0.0,
            )
            n_train = cut_train
            n_val_end = cut_val
            self.group_cuts = {
                "train": cut_train,
                "val": cut_val,
            }
            self.groups_per_split = dict(
                zip(
                    ("train", "val", "test"),
                    _count_groups(
                        buf,
                        group_separator,
                        [cut_train, cut_val],
                    ),
                )
            )
            # 群组完整性由构造保证：分界点要么是分隔符之后的群组
            # 起始字节，要么是文件末尾（仅在 test_fraction=0 时
            # 作为 val 的右端）。这里再做一次防御性断言，任何
            # 重构错误的划界都会在数据加载阶段立刻暴露，而不是
            # 悄悄泄露。
            for cut in (cut_train, cut_val):
                if 0 < cut < len(buf):
                    if buf[cut - len(group_separator) : cut] != group_separator:
                        raise AssertionError("群组切分边界不在分隔符之后：内部错误，拒绝继续")

        self.split_bounds = {
            "train": (0, n_train),
            "val": (n_train, n_val_end),
            "test": (n_val_end, len(tokens)),
        }
        self.split_isolation = _split_isolation_record(
            self.split_bounds,
            len(tokens),
        )
        if (
            not self.split_isolation["contiguous"]
            or not self.split_isolation["covers_all_bytes"]
            or int(self.split_isolation["overlap_bytes"]) != 0
        ):
            raise AssertionError(
                "split 时序隔离检查失败：train/val/test 必须"
                "按时间顺序首尾相接、覆盖全部字节且互不重叠"
            )

        # 逐 split 内容指纹：整体数据 sha256 相同时，群组吸附/
        # 清洗/切分实现变化仍可能改变各段实际字节范围。把每段
        # 内容单独指纹化，resume 与跨运行核对才能确认 train/val/
        # test 仍是同一批字节，而不是只看整体文件与比例。
        self.split_sha256 = {
            split: hashlib.sha256(self._raw[begin:end]).hexdigest()
            for split, (begin, end) in self.split_bounds.items()
        }

        # 训练集清洗的评估内容访问口径：默认只用 val 决定
        # 删除哪些训练群组。test 内容参与删除决策会让「测试集
        # 全程尘封」不再成立（即使 test 字节本身不被修改）：
        # 数据集构建已经根据 test 内容筛掉了特定训练样本。
        # 只有显式 --allow-eval-content-for-cleaning 才把 test
        # 纳入清洗参照，并把访问事实写入 data_audit。
        self.eval_content_access = {
            "splits": (["val", "test"] if include_test_in_cleaning else ["val"]),
            "purpose": "train_cleaning_reference",
            "test_content_used": bool(include_test_in_cleaning),
            "note": (
                "默认只用 val 决定训练集删除；test 内容不参与"
                "数据集构建。启用 --allow-eval-content-for-cleaning "
                "后 test 内容会参与删除决策，必须披露且不能"
                "同时声称 test 全程未被读取"
            ),
        }
        dedup_excluded: List[Tuple[int, int]] = []
        dedup_stats: Optional[Dict[str, object]] = None

        # 默认只用 val（验证集用于选型/早停）作为训练集清洗的
        # 对照；test 必须保持尘封，不能参与「剔除哪些训练群组」
        # 的决定。显式 clean_train_against_test 才恢复旧行为，
        # 并把该事实写入 train_cleaning 供审计/对比核对。决定规则
        # 在 _cleaning_eval_ranges：规划/推荐路径（recommend_cleaning、
        # 渐进清洗工作流）与这里共用同一规则。
        cleaning_eval_ranges: Dict[str, Tuple[int, int]] = _cleaning_eval_ranges(self)

        if deduplicate_train_groups:
            dedup_excluded, dedup_stats = _plan_train_group_dedup(
                self._raw_buffer,
                group_separator,
                n_train,
                cleaning_eval_ranges,
            )

        shared_chunk_excluded: List[Tuple[int, int]] = []
        shared_chunk_stats: Optional[Dict[str, object]] = None

        if drop_train_shared_chunks:
            shared_min_chunk, shared_max_chunk = _shared_chunk_bounds(seq_len)
            shared_chunk_excluded, shared_chunk_stats = _plan_train_shared_chunk_cleaning(
                self._raw_buffer,
                group_separator,
                n_train,
                cleaning_eval_ranges,
                shared_min_chunk,
                shared_max_chunk,
                dedup_excluded,
            )

        near_duplicate_excluded: List[Tuple[int, int]] = []
        near_duplicate_stats: Optional[Dict[str, object]] = None

        if drop_train_near_duplicate_groups:
            (
                near_duplicate_excluded,
                near_duplicate_stats,
            ) = _plan_train_near_duplicate_cleaning(
                self._raw_buffer,
                group_separator,
                n_train,
                cleaning_eval_ranges,
                dedup_excluded + shared_chunk_excluded,
                threshold=self.near_duplicate_threshold,
                shingle_bytes=(self.near_duplicate_shingle_bytes),
                apply_cleaning=True,
            )

        corrupt_excluded: List[Tuple[int, int]] = []
        corrupt_stats: Optional[Dict[str, object]] = None

        if drop_train_corrupt_groups:
            corrupt_excluded, corrupt_stats = _plan_train_corruption_cleaning(
                self._raw_buffer,
                group_separator,
                n_train,
                (dedup_excluded + shared_chunk_excluded + near_duplicate_excluded),
            )

        corrupt_byte_excluded: List[Tuple[int, int]] = []
        corrupt_byte_stats: Optional[Dict[str, object]] = None

        if drop_train_corrupt_bytes:
            (
                corrupt_byte_excluded,
                corrupt_byte_stats,
            ) = _plan_train_corruption_cleaning_bytes(
                self._raw_buffer,
                n_train,
            )

        degenerate_run_excluded: List[Tuple[int, int]] = []
        degenerate_run_stats: Optional[Dict[str, object]] = None

        if drop_train_degenerate_runs:
            (
                degenerate_run_excluded,
                degenerate_run_stats,
            ) = _plan_train_degenerate_run_cleaning(
                self._raw_buffer,
                n_train,
                _AUDIT_DEGENERATE_RUN_MIN_BYTES,
                corrupt_byte_excluded,
            )

        degenerate_excluded: List[Tuple[int, int]] = []
        degenerate_stats: Optional[Dict[str, object]] = None

        if drop_train_degenerate_groups:
            degenerate_excluded, degenerate_stats = _plan_train_degenerate_cleaning(
                self._raw_buffer,
                group_separator,
                n_train,
                (
                    dedup_excluded
                    + shared_chunk_excluded
                    + near_duplicate_excluded
                    + corrupt_excluded
                ),
            )

        # 不同清洗项可能产生相邻区间（例如损坏字节后面紧跟
        # 退化段）；相邻区间合并是等价的排除集合，因此这里统一
        # 归并，而不是要求各规划器拼出的列表恰好首尾不相接。
        combined_excluded = _merge_byte_intervals(
            sorted(
                dedup_excluded
                + shared_chunk_excluded
                + near_duplicate_excluded
                + corrupt_excluded
                + corrupt_byte_excluded
                + degenerate_run_excluded
                + degenerate_excluded
            )
        )
        merged_excluded = combined_excluded
        if any(start < 0 or end > n_train or end <= start for start, end in merged_excluded):
            raise AssertionError("训练集清洗区间越出 train split：内部错误，拒绝继续")

        if (
            dedup_stats is not None
            or shared_chunk_stats is not None
            or near_duplicate_stats is not None
            or corrupt_stats is not None
            or degenerate_stats is not None
            or corrupt_byte_stats is not None
            or degenerate_run_stats is not None
        ):
            dropped_bytes = sum(end - start for start, end in merged_excluded)
            group_stats = [
                stats
                for stats in (
                    dedup_stats,
                    shared_chunk_stats,
                    near_duplicate_stats,
                    corrupt_stats,
                    degenerate_stats,
                )
                if stats is not None
            ]

            # 群组级统计的基座沿用第一种清洗的明细（例如
            # 去重的 dropped_duplicate_of、按原因拆分），
            # 再追加本次组合后的总量与字节级清洗。
            combined_stats: Dict[str, object] = dict(group_stats[0]) if group_stats else {}
            reason_stats: Dict[str, Dict[str, object]] = {}
            for reason, reason_payload in (
                ("duplicate", dedup_stats),
                ("shared_chunks", shared_chunk_stats),
                ("near_duplicate", near_duplicate_stats),
                ("corrupt", corrupt_stats),
                ("corrupt_bytes", corrupt_byte_stats),
                ("degenerate", degenerate_stats),
                ("degenerate_runs", degenerate_run_stats),
            ):
                if reason_payload is None:
                    continue
                compact: Dict[str, object] = {
                    "dropped_bytes": int(reason_payload.get("dropped_bytes", 0)),
                }
                for key in (
                    "groups_dropped",
                    "runs_dropped",
                    "groups_flagged",
                    "shared_chunks",
                    "invalid_utf8_bytes",
                    "nul_bytes",
                ):
                    if key in reason_payload:
                        compact[key] = int(reason_payload[key])
                reason_stats[reason] = compact
            combined_stats["reason_stats"] = reason_stats
            combined_stats.update(
                {
                    "enabled": True,
                    "cleaning_kinds": [],
                    "dropped_bytes": dropped_bytes,
                    "post_clean_train_bytes": (n_train - dropped_bytes),
                    # 清洗对照了哪些 split：test 出现在这里意味着
                    # 训练集内容选择读取过测试集，违反默认尘封协议；
                    # 只有显式开关才会出现。
                    "cleaning_eval_splits": sorted(cleaning_eval_ranges),
                    "test_used_for_cleaning": bool(self.clean_train_against_test),
                }
            )

            if group_stats:
                total_groups = int(group_stats[0]["groups_total"])
                groups_dropped = sum(int(stats["groups_dropped"]) for stats in group_stats)
                combined_stats["groups_total"] = total_groups
                combined_stats["groups_dropped"] = groups_dropped
                combined_stats["groups_kept"] = total_groups - groups_dropped

            if shared_chunk_stats is not None:
                combined_stats["shared_chunks"] = shared_chunk_stats
            if near_duplicate_stats is not None:
                combined_stats["near_duplicates"] = near_duplicate_stats
            if corrupt_stats is not None:
                combined_stats["corruption"] = corrupt_stats
            if corrupt_byte_stats is not None:
                combined_stats["corruption_bytes"] = corrupt_byte_stats
            if degenerate_stats is not None:
                combined_stats["degenerate"] = degenerate_stats
            if degenerate_run_stats is not None:
                combined_stats["degenerate_runs"] = degenerate_run_stats

            cleaning_kinds: List[str] = []
            if dedup_stats is not None:
                cleaning_kinds.append("duplicate")
            if shared_chunk_stats is not None:
                cleaning_kinds.append("shared_chunks")
            if near_duplicate_stats is not None:
                cleaning_kinds.append("near_duplicate")
            if corrupt_stats is not None:
                cleaning_kinds.append("corrupt")
            if degenerate_stats is not None:
                cleaning_kinds.append("degenerate")
            if corrupt_byte_stats is not None:
                cleaning_kinds.append("corrupt_bytes")
            if degenerate_run_stats is not None:
                cleaning_kinds.append("degenerate_runs")
            combined_stats["cleaning_kinds"] = cleaning_kinds

            policy_parts: List[str] = []
            if group_stats:
                policy_parts.append(
                    "drop train groups by kind(s): "
                    + ", ".join(kind for kind in cleaning_kinds if kind != "corrupt_bytes")
                )
            if corrupt_byte_stats is not None:
                policy_parts.append("drop train bytes with invalid UTF-8 or NUL")
            if degenerate_run_stats is not None:
                policy_parts.append(
                    "drop train byte runs of one value with "
                    "length >= "
                    f"{_AUDIT_DEGENERATE_RUN_MIN_BYTES}"
                )
            combined_stats["policy"] = (
                "; ".join(policy_parts) + ("; " if policy_parts else "") + "val/test untouched"
            )
            self.train_excluded_spans = merged_excluded
            self.train_cleaning = combined_stats

        self.train = tokens[:n_train]
        self.val = tokens[n_train:n_val_end]
        self.test = tokens[n_val_end:]
        self.seq_len = seq_len

        # 清洗的删除偏差随 train_cleaning 一起落盘：被删除与保留
        # 内容若分布不同，清洗后的训练分布就是选择性改变的，
        # 后续指标不能与未清洗运行直接比较。只在确有删除时计算，
        # 避免没有清洗的运行承担额外扫描成本。
        if self.train_cleaning is not None and self.train_excluded_spans:
            self.train_cleaning["deletion_bias"] = _deletion_bias_record(
                self._raw,
                n_train,
                self.train_excluded_spans,
            )
            if self.train_cleaning["deletion_bias"] is None:
                # 删除区间非空但无法形成有效统计：显式记录，
                # 不能静默省略字段让读者以为没有删除偏差。
                self.train_cleaning["deletion_bias"] = {
                    "schema": "smelt-isr/deletion-bias/v1",
                    "dropped_bytes": sum(
                        end - start
                        for start, end in _merge_byte_intervals(self.train_excluded_spans)
                    ),
                    "kept_bytes": 0,
                    "train_bytes": int(n_train),
                    "byte_js": None,
                    "bigram_js": None,
                    "note": "没有可用于比较的保留内容",
                }

        # 清洗后的有效训练集指纹：resume/对比不能只看整体数据
        # 指纹与清洗开关，必须确认剔除区间及保留内容完全一致。
        self.effective_train_sha256 = _effective_train_fingerprint(
            self._raw,
            n_train,
            self.train_excluded_spans,
        )

        # 窗口暂存槽按调用方的 device 决定是否启用。
        self._stage_slots = None
        self._stage_index = 0

        # 每个 split 至少需要一个完整窗口，否则采样/验证
        # 没有合法起点（fixed_eval_batch 依赖 num_starts >= 1，
        # evaluate 依赖至少一个评估 token 作分母）。
        if len(self.train) < seq_len + 1:
            raise ValueError("训练集长度不足（检查 val/test fraction 或语料大小）")

        if len(self.val) < seq_len + 1:
            raise ValueError("验证集长度不足（检查 val_fraction 或语料大小）")

        if test_fraction > 0.0 and len(self.test) < seq_len + 1:
            raise ValueError("测试集长度不足（检查 test_fraction 或语料大小）")

        if self.train_excluded_spans:
            total_starts = len(self.train) - seq_len
            valid_intervals = _valid_window_start_intervals(
                total_starts,
                seq_len,
                self.train_excluded_spans,
            )
            if not valid_intervals:
                raise ValueError(
                    "训练集清洗后没有剩余任何合法训练窗口："
                    "清洗比例过高（几乎全部训练内容与 val/test "
                    "重复、损坏或退化），请检查语料/清洗开关，"
                    "而不是在清洗后继续训练"
                )

            self._train_start_intervals = valid_intervals
            lengths = [high - low + 1 for low, high in valid_intervals]
            self._train_interval_lows = torch.tensor(
                [low for low, _ in valid_intervals],
                dtype=torch.long,
            )
            self._train_interval_lengths = torch.tensor(
                lengths,
                dtype=torch.long,
            )
            self._train_interval_cumulative = torch.cumsum(
                self._train_interval_lengths,
                dim=0,
            )
            self.train_num_valid_starts = int(self._train_interval_cumulative[-1])
            self.train_cleaning["valid_window_starts"] = self.train_num_valid_starts
            self.train_cleaning["total_window_starts"] = total_starts

        # 语料规模缩放（--train-scale）：清洗区间确定之后、
        # 采样表构建之前，把训练采样支持截为合法起点前缀。
        # 清洗统计（valid_window_starts 等）保持在完整训练
        # split 的口径上，不随 scale 变化——跨规模臂的清洗
        # 协议逐位一致。
        self._apply_train_scale()

        # 数据配比（--mixture-spec）：切分与清洗口径确定之后，
        # 按训练 split 的真实窗口起点数反解逐群组权重。
        if self.mixture_spec is not None:
            self._apply_mixture_weights()

        # 文档级加权采样表：必须在切分与清洗区间（与缩放支持、
        # 配比权重）都确定之后构建（逐起点权重 = 群组权重 ×
        # 合法起点掩码 × 缩放支持掩码）。
        if self.doc_weights is not None:
            self._build_doc_weight_sampler()

        # unfold 产生 [num_windows, seq_len + 1] 的滑动窗口
        # 视图（stride 为 1），采样时按起点 index_select。
        # 窗口只在各自 split 内部滑动，不跨越 split 边界。
        self._windows = {
            "train": self.train.unfold(
                0,
                seq_len + 1,
                1,
            ),
            "val": self.val.unfold(
                0,
                seq_len + 1,
                1,
            ),
        }
        if len(self.test) >= seq_len + 1:
            self._windows["test"] = self.test.unfold(
                0,
                seq_len + 1,
                1,
            )

        # 固定评估起点按 split 分开保存。
        self._fixed_starts: Dict[str, Dict[str, object]] = {}

        # 群组（文档）起始位置缓存：评估不确定性的 cluster
        # bootstrap 需要把同一文档的 token 当成一个抽样单位，
        # 而不是把窗口当独立样本。只在支持 --group-separator
        # 的数据上可用；没有群组边界时保持 None，不伪造簇。
        self._split_group_starts: Dict[str, Optional[List[int]]] = {}

        # 固定评估批的结果（设备侧）：键为
        # (split, batches, batch_size, batch_index, device)，
        # 值为 (x, y)；累计字节受 _EVAL_BATCH_CACHE_MAX_BYTES
        # 限制。
        self._fixed_batch_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._fixed_batch_cache_bytes = 0

    @property
    def has_test(self) -> bool:
        """
        是否存在可用的测试 split（test_fraction > 0 且长度足够）。
        """
        return "test" in self._windows

    @property
    def split_fractions(self) -> Dict[str, float]:
        """
        各 split 的实际字节占比（吸附到群组边界后的真实值）。
        """
        # ``total = max(1, ...)`` 已保证分母非零；加绝对 epsilon
        # 会让精确占比（如 40/80）不再是精确值。
        total = max(1, self.num_bytes)
        return {
            split: (end - begin) / max(total, 1)
            for split, (begin, end) in self.split_bounds.items()
        }

    @property
    def effective_train_bytes(self) -> int:
        """
        实际参与训练统计的 train 字节数（扣除被清洗内容）。

        神经网络窗口采样已由 ``train_excluded_spans`` 屏蔽；任何
        在 train 上拟合统计量的基线也必须使用同一口径，否则
        被清洗的重复群组/损坏字节仍会进入 unigram / max(n, 1)-gram 计数。
        """
        excluded = sum(
            end - start for start, end in _merge_byte_intervals(self.train_excluded_spans)
        )
        return len(self.train) - excluded

    def effective_train_byte_counts(self) -> torch.Tensor:
        """
        统计实际参与训练的 train 字节频次（256 个字节类）。

        被 ``--deduplicate-train-groups`` 或
        ``--drop-train-corrupt-bytes`` 剔除的区间不计入；返回
        int64 张量，供 unigram 参考基线与数据审计的分布偏移
        统计使用，保证它们与神经网络看到的训练数据一致。
        """
        try:
            counts = torch.bincount(
                self.train,
                minlength=256,
            )
        except RuntimeError:
            counts = torch.bincount(
                self.train.to(torch.int64),
                minlength=256,
            )

        for start, end in _merge_byte_intervals(self.train_excluded_spans):
            try:
                dropped = torch.bincount(
                    self.train[start:end],
                    minlength=256,
                )
            except RuntimeError:
                dropped = torch.bincount(
                    self.train[start:end].to(torch.int64),
                    minlength=256,
                )
            counts = counts - dropped

        if bool((counts < 0).any()):
            raise AssertionError("训练集清洗区间统计为负：内部错误，拒绝继续")

        return counts

    def _gather_windows(
        self,
        windows: torch.Tensor,
        starts: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        按窗口起点从 [num_windows, seq_len + 1] 的窗口视图收集字节，
        并搬运到目标设备（尚未转整数索引）。

        CUDA 下经暂存槽搬运，CPU 下走普通索引路径。
        """
        num_rows = starts.numel()

        if device.type != "cuda" or not torch.cuda.is_available():
            return torch.index_select(
                windows,
                0,
                starts,
            ).to(device)

        if self._stage_slots is None:
            # 每槽: [缓冲区或 None, 拷贝完成 Event 或 None]
            self._stage_slots = [[None, None], [None, None]]

        slot = self._stage_slots[self._stage_index]
        self._stage_index ^= 1

        # 使用槽位前确认上一次拷贝已完成。
        event = slot[1]
        if event is None:
            event = torch.cuda.Event()
            slot[1] = event
        else:
            event.synchronize()

        numel = num_rows * (self.seq_len + 1)
        buffer = slot[0]
        if buffer is None or buffer.numel() < numel:
            with torch.inference_mode(False):
                buffer = torch.empty(
                    numel,
                    dtype=torch.uint8,
                    pin_memory=True,
                )
            slot[0] = buffer

        staged = buffer[:numel].view(
            num_rows,
            self.seq_len + 1,
        )
        torch.index_select(windows, 0, starts, out=staged)

        chunks = staged.to(device, non_blocking=True)

        # 记录该槽位的完成时点。
        with torch.cuda.device(device):
            event.record()

        return chunks

    def _apply_train_scale(self) -> None:
        """
        把 ``--train-scale`` 落到训练采样支持上（只读语义）。

        未缩放起点数 = 清洗后合法起点数（有清洗时）或全部
        训练窗口起点数（无清洗时）；保留 floor(f * N) 个
        （至少 1 个）。清洗统计不在此处改写：跨规模臂的清洗
        协议必须逐位一致，缩放只限制采样支持。三条采样路径
        （均匀无清洗 / 均匀有清洗 / 文档加权）都按
        ``train_scale_keep_starts`` 与 ``_train_scale_cut_start``
        截断。
        """
        if self.train_scale is None:
            return
        total_starts = len(self.train) - self.seq_len
        if self._train_start_intervals is not None:
            unscaled = int(self.train_num_valid_starts or 0)
            intervals: Optional[List[Tuple[int, int]]] = list(self._train_start_intervals)
            cleaning_active = True
        else:
            unscaled = total_starts
            intervals = None
            cleaning_active = False
        if unscaled <= 0:
            raise ValueError("--train-scale 需要至少一个可采样的训练窗口起点")
        keep = max(1, int(math.floor(unscaled * self.train_scale)))
        keep = min(keep, unscaled)
        cut_start = train_scale_cut_start(intervals, unscaled, keep)
        first_discarded = train_scale_first_discarded(
            intervals,
            unscaled,
            cut_start,
        )
        self.train_scale_keep_starts = keep
        self._train_scale_cut_start = int(cut_start)
        self.train_scaling = build_train_scaling_record(
            scale=self.train_scale,
            unscaled_window_starts=unscaled,
            kept_window_starts=keep,
            cut_start=cut_start,
            first_discarded_start=first_discarded,
            data_sha256=str(self.data_sha256),
            effective_train_sha256=str(self.effective_train_sha256),
            seq_len=int(self.seq_len),
            cleaning_active=cleaning_active,
        )

    def _apply_mixture_weights(self) -> None:
        """
        按目标领域配比反解逐群组采样权重（闭式解）。

        求解口径：训练 split 内逐群组的**有效可采样**窗口起点数
        （起点 p 归属 max{i: group_start_i <= p} 的群组，与
        加权采样器同口径；同时扣除清洗剔除区间与
        ``--train-scale`` 截断点之后的起点）。目标领域在有效
        支持内没有任何起点时，配比不可达成，构造期直接拒绝；
        「实际达成的配比」在 ``_build_doc_weight_sampler`` 里
        按最终采样质量逐域聚合并写进协议记录。
        """
        spec = self.mixture_spec or {}
        targets = dict(spec.get("target_proportions") or {})
        domains = list(self.mixture_domains or [])
        corpus_groups = sum(
            1
            for _span in _iter_group_spans(
                self._raw_buffer,
                self.group_separator,
                0,
                self.num_bytes,
            )
        )
        if len(domains) != corpus_groups:
            raise ValueError(
                "--mixture-spec 领域清单覆盖 "
                f"{len(domains)}"
                " 个群组，与语料群组数 "
                f"{corpus_groups}"
                " 不一致：配比求解要求领域清单对齐语料的每个"
                "群组（清单可能过期：群组分隔符变更后未重新"
                "生成）"
            )
        train_begin, train_end = self.split_bounds["train"]
        total_starts = len(self.train) - self.seq_len
        counts = [0] * corpus_groups
        # 与加权采样器同一归属口径（_build_doc_weight_sampler）：
        # 起点归属 train 内每个非空群组「自己起点 → 下一群组起点」
        # 的半开区间——群组间分隔符字节并入前一群组，**前导分隔符
        # 与空前导群组产生的起点从 0 起并入第一个 train 群组**
        # （采样器对 searchsorted 结果 clamp 到 0），末群组延伸到
        # total_starts。此前只数 [span_start, span_end) 内容区间，
        # 分隔符起点被漏计；前导分隔符场景下归属也与采样器不一致。
        # 同时按清洗合法区间 ∩ train_scale 支持计数：被清洗/缩放
        # 清空的起点不再计入目标领域，否则不可达成配比会被静默放行。
        global_spans = list(
            _iter_group_spans(
                self._raw_buffer,
                self.group_separator,
                0,
                self.num_bytes,
            )
        )
        train_spans = [
            (index, max(span_start, train_begin) - train_begin)
            for index, (span_start, span_end) in enumerate(global_spans)
            if span_end > train_begin and span_start < train_end
        ]
        support_intervals = _effective_start_support_intervals(self, total_starts)
        support_starts = [low for low, _ in support_intervals]
        support_ends = [high for _, high in support_intervals]
        support_prefix = [0]
        for low, high in support_intervals:
            support_prefix.append(support_prefix[-1] + (high - low))
        for position, (index, rel_start) in enumerate(train_spans):
            next_rel = (
                train_spans[position + 1][1]
                if position + 1 < len(train_spans)
                else total_starts
            )
            # 合法窗口起点只有 [0, total_starts)。首群组从 0 起算
            # （前导分隔符起点由采样器 clamp 归入群组 0）；其余群组
            # 从自身起点起算。区间上界一律以 total_starts 封顶。
            attributed_start = 0 if position == 0 else rel_start
            range_end = min(next_rel, total_starts)
            counts[index] = _support_count_in_range(
                support_starts,
                support_ends,
                support_prefix,
                max(0, attributed_start),
                max(attributed_start, range_end),
            )
        solved = solve_mixture_weights(targets, domains, counts)
        if not solved.get("ok", False):
            raise ValueError(
                "--mixture-spec 无效: "
                + "; ".join(str(violation) for violation in (solved.get("violations") or []))
            )
        weights = list(solved.get("weights") or [])
        if not any(value > 0.0 for value in weights):
            raise ValueError(
                "--mixture-spec 求解结果全为 0：训练 split 内"
                "没有任何群组可代表目标配比（检查领域清单与"
                "训练集规模）"
            )
        self.doc_weights = weights
        # 生效权重清单内容指纹：与 write_mixture_weights 的
        # JSONL 序列化逐字节同构，--write-mixture-weights 冻结
        # 的清单与训练时再求解的权重可互相核对。
        content = "".join(
            json.dumps(
                {"group_id": index, "weight": weight},
                ensure_ascii=False,
            )
            + "\n"
            for index, weight in enumerate(weights)
        )
        self.doc_weights_manifest_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        self._mixture_solved = solved

    def _build_doc_weight_sampler(self) -> None:
        """
        构建文档级加权采样的逐起点权重表与可核对性记录。

        每个训练窗口起点的采样权重 = 其所属群组的权重（群组
        归属与 ``group_ids_for_starts`` 同一口径：起点位置 p 归
        ``max{i: group_start_i <= p}`` 的群组，前导分隔符并入
        第一个群组）。被清洗区间内的起点权重置 0，因此加权
        采样永远落在合法起点集合内；未启用清洗时全部起点合法。

        同时量化「加权相对均匀采样」改变了多少训练分布：
        群组采样质量的总变差（TV）与最大群组份额的前后对比。
        生效的逐起点权重向量计算 SHA-256 指纹，供 resume 与
        ``--compare`` 核对「加权协议」没有被替换。
        """
        total_starts = len(self.train) - self.seq_len
        weights = self.doc_weights or []
        train_begin, train_end = self.split_bounds["train"]
        corpus_groups = sum(
            1
            for _span in _iter_group_spans(
                self._raw_buffer,
                self.group_separator,
                0,
                self.num_bytes,
            )
        )
        if len(weights) != corpus_groups:
            raise ValueError(
                "--doc-weights 权重条目数 "
                f"{len(weights)}"
                " 与语料群组数 "
                f"{corpus_groups}"
                " 不一致：权重必须覆盖语料的每个群组"
                "（group_id 0..N-1）"
            )
        train_group_starts = sorted(
            {
                span_start - train_begin
                for span_start, _span_end in _iter_group_spans(
                    self._raw_buffer,
                    self.group_separator,
                    train_begin,
                    train_end,
                )
            }
        )
        if not train_group_starts:
            raise ValueError("训练 split 内没有任何群组，无法应用 --doc-weights")
        group_start_tensor = torch.tensor(
            train_group_starts,
            dtype=torch.long,
        )
        positions = torch.arange(
            total_starts,
            dtype=torch.long,
        )
        group_ids = (
            torch.searchsorted(
                group_start_tensor,
                positions,
                right=True,
            )
            - 1
        ).clamp_(min=0)
        weights_tensor = torch.tensor(
            weights,
            dtype=torch.float64,
        )
        # 有效采样支持（与权重无关）：清洗后的合法起点区间再与
        # --train-scale 前缀支持取交集。权重只决定支持内的相对
        # 概率，不能反过来改变「均匀采样基线」的分母。
        support = torch.ones(
            total_starts,
            dtype=torch.bool,
        )
        if self._train_start_intervals is not None:
            # 清洗剔除区间内的起点不可采样：权重置 0。
            valid = torch.zeros(
                total_starts,
                dtype=torch.bool,
            )
            lows = self._train_interval_lows.to(torch.long)
            lengths = self._train_interval_lengths.to(torch.long)
            flat_offsets = torch.arange(
                int(lengths.sum().item()),
                dtype=torch.long,
            )
            valid[
                torch.repeat_interleave(lows, lengths)
                + flat_offsets
                - torch.repeat_interleave(
                    torch.cumsum(lengths, 0) - lengths,
                    lengths,
                )
            ] = True
            support &= valid
        if self._train_scale_cut_start is not None:
            # 缩放截断点之后的合法起点不可采样：权重置 0
            # （清洗 × 加权 × 缩放的交互由生效逐起点权重指纹
            # 自动捕获）。
            support &= positions <= self._train_scale_cut_start
        per_start = weights_tensor[group_ids] * support.to(torch.float64)
        cumulative = torch.cumsum(per_start, dim=0)
        total_weight = float(cumulative[-1].item())
        if not math.isfinite(total_weight):
            # 极端但有限的大权重（如 1e308）会让 float64 累计和溢出为
            # inf：此时所有 uniforms * inf 都落到 searchsorted 末端，
            # 训练起点会坍缩成最后一个窗口，TV/weight_mean 也会变成
            # NaN/Inf。同比例缩放不改变采样分布，且只在溢出路径生效，
            # 正常量级权重的逐起点权重与指纹保持逐位不变。
            max_weight = float(weights_tensor.max().item())
            if not math.isfinite(max_weight) or max_weight <= 0.0:
                raise ValueError(
                    "文档权重累计和溢出且无法安全归一化（最大权重"
                    f" {max_weight!r}）：请缩小权重清单的量级"
                )
            weights_tensor = weights_tensor / max_weight
            per_start = weights_tensor[group_ids] * support.to(torch.float64)
            cumulative = torch.cumsum(per_start, dim=0)
            total_weight = float(cumulative[-1].item())
            if not math.isfinite(total_weight):
                raise ValueError(
                    "文档权重累计和溢出 float64：即使按最大权重归一化后"
                    "累计权重仍非有限值，请检查权重清单量级"
                )
        if total_weight <= 0.0:
            raise ValueError(
                "文档加权后没有任何可采样的合法训练窗口：全部"
                "非零权重群组的内容都被清洗剔除（或不足以构成"
                "窗口）。请检查权重清单与清洗开关的相互作用"
            )
        self._doc_weight_cumulative = cumulative
        self._doc_weight_total = total_weight
        # 采样质量偏移披露：均匀采样时每群组的窗口起点数占比，
        # 与加权后每群组采样质量占比的总变差（TV）。
        # 均匀采样基线必须以**有效采样支持**为口径：实际无加权路径
        # 只在清洗合法起点与缩放支持内均匀采样，被清洗/缩放剔除的
        # 起点不参与抽样。若用全部起点作分母，等权加权也会算出非零
        # TV（把清洗/缩放效应误记为权重效应），缩放截断后的群组也会
        # 被误标成「零权重」。
        support_counts = torch.bincount(
            group_ids[support],
            minlength=corpus_groups,
        ).to(torch.float64)
        group_mass = torch.bincount(
            group_ids,
            weights=per_start,
            minlength=corpus_groups,
        ).to(torch.float64)
        unweighted_share = support_counts / max(
            float(support_counts.sum().item()),
            1.0,
        )
        weighted_share = group_mass / max(
            total_weight,
            1e-300,
        )
        train_support = support_counts > 0
        train_weights = weights_tensor[train_support]
        self.doc_weighting = {
            "schema": "smelt-isr/doc-weighting/v1",
            "mode": "document_weighted_window_sampling",
            "manifest_sha256": (self.doc_weights_manifest_sha256),
            "corpus_groups": int(corpus_groups),
            "train_window_groups": int((train_support & (group_mass > 0)).sum().item()),
            "train_groups_with_zero_weight": int((train_support & (group_mass <= 0)).sum().item()),
            "total_window_starts": int(total_starts),
            "effective_window_starts": int((per_start > 0).sum().item()),
            "weight_min": (
                float(train_weights.min().item()) if bool(train_support.any()) else None
            ),
            "weight_max": (
                float(train_weights.max().item()) if bool(train_support.any()) else None
            ),
            "weight_mean": (
                float(train_weights.mean().item()) if bool(train_support.any()) else None
            ),
            "unweighted_top_group_share": float(unweighted_share.max().item()),
            "weighted_top_group_share": float(weighted_share.max().item()),
            "group_mass_total_variation": float(
                (0.5 * (unweighted_share - weighted_share).abs().sum()).item()
            ),
            "effective_weights_sha256": hashlib.sha256(
                per_start.detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest(),
        }
        if self._mixture_solved is not None:
            # 数据配比（--mixture-spec）：目标配比、实际达成
            # 配比（按最终采样质量——清洗 × 缩放之后的支持——
            # 逐域聚合）与求解口径证据只增不改地并入协议记录。
            self.doc_weighting["mixture"] = self._mixture_protocol_entry(
                group_mass,
                corpus_groups,
            )

    def _mixture_protocol_entry(
        self,
        group_mass: torch.Tensor,
        corpus_groups: int,
    ) -> Dict[str, object]:
        """把配比求解记录与实际达成配比合成协议子记录。"""
        solved = self._mixture_solved or {}
        domains = list(self.mixture_domains or [])
        total_mass = float(group_mass.sum().item())
        achieved: Dict[str, float] = {}
        for domain in sorted(set(domains)):
            mass = 0.0
            for index in range(corpus_groups):
                if index < len(domains) and domains[index] == domain:
                    mass += float(group_mass[index].item())
            achieved[domain] = mass / total_mass if total_mass > 0 else 0.0
        spec = self.mixture_spec or {}
        return {
            "schema": "smelt-isr/mixture-weights/v1",
            "spec_path": str(spec.get("path") or ""),
            "spec_sha256": str(spec.get("sha256") or ""),
            "domain_manifest_sha256": (self.mixture_domain_manifest_sha256),
            "target_proportions": {
                str(key): float(value)
                for key, value in dict(
                    (self.mixture_spec or {}).get("target_proportions") or {}
                ).items()
            },
            "achieved_proportions": {key: round(value, 9) for key, value in achieved.items()},
            "groups_by_domain": {
                str(key): int(value)
                for key, value in dict(solved.get("groups_by_domain") or {}).items()
            },
            "window_starts_by_domain": {
                str(key): int(value)
                for key, value in dict(solved.get("window_starts_by_domain") or {}).items()
            },
            "unrepresentable_groups": int(solved.get("unrepresentable_groups") or 0),
            "solved_from": "train_split_window_starts",
            "note": (
                "achieved_proportions 按清洗 × 缩放后的最终采样"
                "质量逐域聚合；与 target_proportions 的差来自"
                "清洗剔除与缩放截断的交互，由证据披露"
            ),
        }

    def _sample_train_starts(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """
        采样训练窗口起点；启用训练集群组清洗时只在合法起点
        区间内均匀采样，窗口不会触碰任何被剔除的群组内容。

        无清洗时走原路径（整个训练 split 均匀采样），保持
        随机流与历史运行逐位一致。
        """
        total_starts = len(self.train) - self.seq_len

        if self._doc_weight_cumulative is not None:
            # 文档级加权采样：P(起点) ∝ 其所属群组的权重（被
            # 清洗区间与零权重群组的起点权重为 0，永远不会被
            # 抽到）。一次 uniform + searchsorted 完成抽样，
            # 随机流只依赖传入的 generator，不触碰全局 RNG。
            uniforms = torch.rand(
                batch_size,
                generator=generator,
                dtype=torch.float64,
            )
            targets = uniforms * self._doc_weight_total
            weighted_starts = torch.searchsorted(
                self._doc_weight_cumulative,
                targets,
                right=True,
            )
            return weighted_starts.clamp(max=max(total_starts - 1, 0))

        if self._train_start_intervals is None:
            return torch.randint(
                low=0,
                high=(
                    self.train_scale_keep_starts
                    if self.train_scale_keep_starts is not None
                    else total_starts
                ),
                size=(batch_size,),
                generator=generator,
            )

        if (
            self._train_interval_lows is None
            or self._train_interval_lengths is None
            or self._train_interval_cumulative is None
            or self.train_num_valid_starts is None
        ):
            raise RuntimeError("训练区间尚未初始化，请先调用相应的区间构建方法")

        # 在每个合法区间内按区间长度均匀采样：先按累计长度
        # 抽全局序号，再映射回区间与区间内偏移。启用缩放时
        # 只抽前 floor(f * N) 个合法起点（合法起点升序，前缀
        # 即语料顺序的前部）。
        global_index = torch.randint(
            low=0,
            high=(
                self.train_scale_keep_starts
                if self.train_scale_keep_starts is not None
                else self.train_num_valid_starts
            ),
            size=(batch_size,),
            generator=generator,
        )
        interval = torch.searchsorted(
            self._train_interval_cumulative,
            global_index,
            right=True,
        )
        offsets = global_index - (
            self._train_interval_cumulative[interval] - self._train_interval_lengths[interval]
        )
        return self._train_interval_lows[interval] + offsets

    def batch(
        self,
        split: str,
        batch_size: int,
        generator: torch.Generator,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if split == "train":
            windows = self._windows["train"]
            data = self.train
        elif split == "val":
            windows = self._windows["val"]
            data = self.val
        elif split == "test":
            # 训练期间的随机批次绝不能碰测试集，
            # 否则测试集会在无感知的情况下被反复消费。
            raise ValueError("测试集在最终评估前必须尘封，不能通过 batch() 访问")
        else:
            raise ValueError(f"未知 split: {split}")

        if split == "train":
            starts = self._sample_train_starts(
                batch_size,
                generator,
            )
        else:
            max_start = len(data) - self.seq_len
            starts = torch.randint(
                low=0,
                high=max_start,
                size=(batch_size,),
                generator=generator,
            )

        # 窗口先以 uint8 搬运：输入 embedding 只接受 int32/int64，
        # 在目标设备上转 int32；目标 token 保持 uint8（cross_entropy
        # 直接支持 Byte 目标）。
        chunks = self._gather_windows(
            windows,
            starts,
            device,
        )

        x = chunks[:, :-1].to(torch.int32)
        y = chunks[:, 1:]

        return x, y

    def _eval_windows(
        self,
        split: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        取出指定评估 split 的窗口视图与底层 token 张量。

        batch() 只允许 train/val；test 只能经此处的固定窗口评估
        访问。
        """
        if split not in ("val", "test"):
            raise ValueError(f"未知评估 split: {split}")

        if split == "test" and not self.has_test:
            raise ValueError("测试集不可用（test_fraction 为 0 或语料不足）")

        windows = self._windows[split]
        data = self.val if split == "val" else self.test
        return windows, data

    def _ensure_fixed_starts(
        self,
        split: str,
        total_batches: int,
        num_starts: int,
    ) -> torch.Tensor:
        """生成（或复用）固定评估窗口起点。"""
        cache = self._fixed_starts.setdefault(
            split,
            {"total": None, "num_starts": None, "starts": None},
        )
        try:
            requested = int(total_batches)
        except (TypeError, ValueError, OverflowError):
            requested = 0
        try:
            available = int(num_starts)
        except (TypeError, ValueError, OverflowError):
            available = 0
        total_batches = max(0, min(requested, available))

        if cache["total"] != total_batches or cache["num_starts"] != num_starts:
            # 均匀覆盖整个评估流。total_batches <= num_starts，
            # linspace 的间距不小于 1，round 后不会重复。
            cache["starts"] = (
                torch.linspace(
                    0,
                    num_starts - 1,
                    steps=total_batches,
                    dtype=torch.float64,
                )
                .round()
                .long()
            )
            cache["total"] = total_batches
            cache["num_starts"] = num_starts
        starts = cache["starts"]
        if not isinstance(starts, torch.Tensor):
            raise TypeError(f"starts 必须是 torch.Tensor，实际类型: {type(starts)}")
        return starts

    def split_group_starts(
        self,
        split: str,
    ) -> Optional[List[int]]:
        """
        评估 split 内各群组（文档）的起始字节位置（相对 split
        起点）；没有 --group-separator 或 split 为空时返回 None。

        群组按 ``_iter_group_spans`` 的口径定义：分隔符之间的
        非空连续片段。分隔符本身不属于任何群组，但在下面的
        ``group_ids_for_starts`` 中并入前一个群组，保证每个
        目标 token 都能归属到一个文档簇；前导分隔符并入第一个
        群组。没有群组边界时不做任何近似（返回 None），避免
        把窗口当作文档簇写入报告。
        """
        if self.group_separator is None:
            return None
        if split not in self.split_bounds:
            raise ValueError(f"未知 split: {split}")
        if split in self._split_group_starts:
            return self._split_group_starts[split]

        begin, end = self.split_bounds[split]
        starts = sorted(
            {
                span_start - begin
                for span_start, _span_end in _iter_group_spans(
                    self._raw_buffer,
                    self.group_separator,
                    begin,
                    end,
                )
            }
        )
        result: Optional[List[int]]
        result = starts if starts else None
        self._split_group_starts[split] = result
        return result

    def group_assignment_fingerprint(self) -> Optional[str]:
        """群组定义指纹；没有群组分隔符时为 None。"""
        if self.group_separator is None:
            return None
        return hashlib.sha256(self.group_separator).hexdigest()

    def group_ids_for_starts(
        self,
        split: str,
        starts: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        固定评估窗口内每个**目标 token**（x 右移一位）所属的
        群组下标，形状 [n_windows, seq_len]，int64 CPU 张量。

        群组下标是 split 内部的 0 基序号，与
        ``split_group_starts`` 的顺序一致。位置 p 归属
        ``max{i: group_start_i <= p}``；因此分隔符与空群组
        并入前一个群组，前导分隔符并入第一个群组。没有群组
        边界时返回 None。
        """
        group_starts = self.split_group_starts(split)
        if group_starts is None:
            return None
        start_tensor = torch.tensor(
            group_starts,
            dtype=torch.long,
        )
        window_starts = torch.as_tensor(
            starts,
            dtype=torch.long,
        ).reshape(-1)
        if window_starts.numel() == 0:
            return torch.empty(
                (0, self.seq_len),
                dtype=torch.long,
            )
        offsets = torch.arange(
            1,
            self.seq_len + 1,
            dtype=torch.long,
        )
        positions = window_starts.unsqueeze(1) + offsets.unsqueeze(0)
        # right=True 让恰好落在群组起点的位置归入新群组；
        # clamp 处理前导分隔符（下标 -1）与空 split。
        ids = (
            torch.searchsorted(
                start_tensor,
                positions.reshape(-1),
                right=True,
            )
            - 1
        ).clamp_(min=0)
        return ids.view(positions.shape)

    def fixed_eval_group_ids(
        self,
        split: str,
        batches: int,
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        """全部固定评估窗口的目标 token 群组下标；不可用时 None。"""
        windows, data = self._eval_windows(split)
        _ = windows
        num_starts = len(data) - self.seq_len
        try:
            requested = int(batches * batch_size)
        except (TypeError, ValueError, OverflowError):
            return None
        total_batches = max(0, min(requested, num_starts))
        starts = self._ensure_fixed_starts(
            split,
            total_batches,
            num_starts,
        )
        return self.group_ids_for_starts(split, starts)

    def fixed_eval_batch(
        self,
        split: str,
        batch_index: int,
        batches: int,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回跨指定评估 split（val/test）均匀分布的固定窗口。

        不用随机数，因此评估估计不随运行进程、CUDA 状态或
        eval_batches 的调用顺序而变化；不同实验看到的窗口集合
        完全相同。请求窗口多于合法起点时仅取一遍无重复起点。

        固定窗口在多次评估间逐位相同，结果张量在设备侧保存；
        总量受 _EVAL_BATCH_CACHE_MAX_BYTES 限制。所有调用方只读
        返回的 x/y。
        """
        windows, data = self._eval_windows(split)

        # 合法起点共 len(data) - seq_len 个。
        num_starts = len(data) - self.seq_len
        total_batches = min(
            batches * batch_size,
            num_starts,
        )

        starts_all = self._ensure_fixed_starts(
            split,
            total_batches,
            num_starts,
        )

        cache_key = (
            split,
            batches,
            batch_size,
            batch_index,
            str(device),
        )
        cached = self._fixed_batch_cache.get(cache_key)
        if cached is not None:
            return cached

        begin = batch_index * batch_size
        # starts 为 CPU 张量，窗口收集与搬运与训练批一致。
        starts = starts_all[begin : begin + batch_size]

        chunks = self._gather_windows(
            windows,
            starts,
            device,
        )

        x = chunks[:, :-1].to(torch.int32)
        y = chunks[:, 1:]

        batch_bytes = x.numel() * x.element_size() + y.numel() * y.element_size()
        if self._fixed_batch_cache_bytes + batch_bytes <= _EVAL_BATCH_CACHE_MAX_BYTES:
            self._fixed_batch_cache[cache_key] = (x, y)
            self._fixed_batch_cache_bytes += batch_bytes

        return x, y

    def clear_eval_batch_cache(self) -> None:
        """
        释放固定评估批的设备侧结果。

        评估协议结束后（最终/测试评估完成）显式清空；评估起点
        （_fixed_starts）只是 CPU 索引，保留。
        """
        self._fixed_batch_cache.clear()
        self._fixed_batch_cache_bytes = 0

    def fixed_val_batch(
        self,
        batch_index: int,
        batches: int,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """fixed_eval_batch("val", ...) 的兼容包装。"""
        return self.fixed_eval_batch(
            "val",
            batch_index,
            batches,
            batch_size,
            device,
        )


# ============================================================
# Shared dataset construction
# ============================================================


def _cleaning_eval_ranges(dataset: ByteDataset) -> Dict[str, Tuple[int, int]]:
    """训练集清洗的评估参照区间（绝对语料坐标）。

    与 ``ByteDataset.__init__`` 的 ``cleaning_eval_ranges`` 是同一
    条决定规则：默认只对照 val；只有数据集显式启用 test 内容
    参与清洗（``--allow-eval-content-for-cleaning`` /
    ``--clean-train-against-test``，构造时归一化到
    ``clean_train_against_test``）时才把 test 纳入。估计「某个
    清洗开关会删多少」的路径（``recommend_cleaning``、渐进清洗
    工作流）必须用同一规则——传空区间时规划器直接跳过对照，
    val/test 一侧的重复与共享块永远不在估计里。
    """
    ranges: Dict[str, Tuple[int, int]] = {"val": dataset.split_bounds["val"]}
    if bool(getattr(dataset, "clean_train_against_test", False)):
        ranges["test"] = dataset.split_bounds["test"]
    return ranges


def _shared_chunk_bounds(seq_len: int) -> Tuple[int, int]:
    """跨 split 共享块清洗的分块窗口 (min_chunk, max_chunk)，单位字节。

    与 ``ByteDataset.__init__`` 同一公式：共享块至少一个完整窗口，
    上限随之抬到下限的 4 倍（且不低于 ``_AUDIT_CHUNK_MAX_BYTES``）。
    """
    shared_min_chunk = max(_AUDIT_CHUNK_MIN_BYTES, seq_len + 1)
    return shared_min_chunk, max(_AUDIT_CHUNK_MAX_BYTES, shared_min_chunk * 4)


def _train_text_integrity(
    dataset: "ByteDataset",
) -> Dict[str, int]:
    """训练 split 有效内容的文本完整性统计（与 audit_data_splits 同口径）。

    - 无群组分隔符：整段扫描 [0, n_train)，按 ``_scan_text_integrity``
      的 warmup/lookahead 处理跨 split 的合法多字节字符；若存在清洗
      剔除区间，则按全局非法/NUL 位置扣除，避免把模型不会看到的
      字节继续算成标签噪声。
    - 有群组分隔符：按 ``_iter_group_spans`` 逐群组独立解码，排除
      用户声明的分隔符字节（NUL / 非 UTF-8 分隔符是数据结构，不是
      语料损坏）以及已清洗剔除的群组。

    与 ``audit_data_splits`` 的 split 完整性扫描、``_plan_train_*``
    清洗规划器保持同一口径；``data_processing.text_integrity``、
    ``recommend_cleaning`` 与 ``_progressive_default_steps`` 共用本
    函数，避免「审计说 0 损坏、推荐却要求清洗」的矛盾。
    """
    raw_view = dataset._raw
    n_train = int(dataset.split_bounds["train"][1])
    num_bytes = int(dataset.num_bytes)
    separator = dataset.group_separator
    counts = {"utf8_replacements": 0, "nul_bytes": 0}
    if separator is None:
        excluded = _merge_byte_intervals(list(dataset.train_excluded_spans or []))
        if not excluded:
            return _scan_text_integrity(
                raw_view,
                0,
                n_train,
                final=n_train >= num_bytes,
                warmup=True,
            )
        excluded_index = 0
        for span_start, _span_end, kind in _invalid_utf8_nul_spans(
            raw_view,
            0,
            num_bytes,
            final=True,
        ):
            if span_start >= n_train:
                break
            while (
                excluded_index < len(excluded)
                and excluded[excluded_index][1] <= span_start
            ):
                excluded_index += 1
            if (
                excluded_index < len(excluded)
                and excluded[excluded_index][0] <= span_start < excluded[excluded_index][1]
            ):
                continue
            if kind == "invalid_utf8":
                counts["utf8_replacements"] += 1
            elif kind == "nul":
                counts["nul_bytes"] += 1
        return counts

    excluded_groups = set(dataset.train_excluded_spans or [])
    for span_start, span_end in _iter_group_spans(
        dataset._raw_buffer,
        separator,
        0,
        n_train,
    ):
        if (span_start, span_end) in excluded_groups:
            continue
        part = _scan_text_integrity(
            raw_view,
            span_start,
            span_end - span_start,
            final=True,
            warmup=False,
        )
        counts["utf8_replacements"] += int(part["utf8_replacements"])
        counts["nul_bytes"] += int(part["nul_bytes"])
    return counts


def build_data_processing_record(
    dataset: ByteDataset,
    args: object = None,
    *,
    include_test: bool = False,
) -> Dict[str, object]:
    """构建数据处理协议记录（只读）。

    ``include_test`` 控制内嵌的 ``split_representativeness`` 是否读取并
    统计 test split：默认 ``False``（训练期审计只核对 train/val，test
    保持尘封）；仅在最终解封测试集/记录 test 结果时由调用方显式传
    ``True``。此前该段无条件按 ``dataset.has_test`` 纳入 test，训练期
    审计会读取 test 内容并把 test 代表性统计写进 config.json。
    """
    raw_train_bytes = int(len(dataset.train))
    effective_train_bytes = int(dataset.effective_train_bytes)
    dropped_train_bytes = max(
        raw_train_bytes - effective_train_bytes,
        0,
    )
    cleaning = dataset.train_cleaning if isinstance(dataset.train_cleaning, dict) else {}
    cleaning_kinds = [str(kind) for kind in (cleaning.get("cleaning_kinds") or [])]
    eval_dependent_kinds = {
        "duplicate",
        "shared_chunks",
        "near_duplicate",
    }
    sample_selection_dependencies = ["train"]
    if any(kind in eval_dependent_kinds for kind in cleaning_kinds):
        access = (
            dataset.eval_content_access if isinstance(dataset.eval_content_access, dict) else {}
        )
        for split in access.get("splits") or []:
            split_name = str(split)
            if split_name in ("val", "test") and split_name not in sample_selection_dependencies:
                sample_selection_dependencies.append(split_name)
    protocol: Dict[str, object] = {
        "schema": "smelt-isr/data-processing/v1",
        "statistical_fit_scope": "train_only",
        "sample_selection_dependencies": (sample_selection_dependencies),
        "raw_train_bytes": raw_train_bytes,
        "effective_train_bytes": effective_train_bytes,
        "effective_train_sha256": (dataset.effective_train_sha256),
        "split_sha256": dict(dataset.split_sha256),
        "cleaning_kinds": cleaning_kinds,
    }
    # 文档级加权采样协议：只在启用时写入（未启用时保持既有
    # 协议记录逐位一致，旧运行记录不受影响）。清单指纹与
    # 生效逐起点权重指纹都进入 protocol_sha256，resume 与
    # --compare 才能核对「加权协议」没有被替换。
    if getattr(dataset, "doc_weighting", None) is not None:
        protocol["doc_weighting"] = dataset.doc_weighting
    # 语料规模缩放协议（--train-scale，v5）：只在启用时写入
    # （未启用时保持既有协议记录逐位一致，旧运行记录不受
    # 影响）。支持指纹进入 protocol_sha256，resume 与
    # --compare 才能核对「缩放协议」没有被替换。
    if getattr(dataset, "train_scaling", None) is not None:
        protocol["train_scaling"] = dataset.train_scaling
    protocol_sha256 = hashlib.sha256(
        json.dumps(
            protocol,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    reason_stats = (
        cleaning.get("reason_stats") if isinstance(cleaning.get("reason_stats"), dict) else {}
    )
    dropped_bytes_by_reason: Dict[str, int] = {}
    for reason, payload in reason_stats.items():
        if not isinstance(payload, dict):
            continue
        dropped_bytes_by_reason[str(reason)] = int(payload.get("dropped_bytes", 0))
    attributed_bytes = sum(dropped_bytes_by_reason.values())
    test_used_for_selection = "test" in (sample_selection_dependencies)

    # ---- 新增：文本完整性摘要 ----
    n_train = int(dataset.split_bounds["train"][1])
    # 与 audit_data_splits 同一口径：有群组分隔符时逐群组扫描并排除
    # 分隔符字节（NUL / 非 UTF-8 分隔符是用户声明的数据结构）。
    integrity = _train_text_integrity(dataset)
    text_integrity: Dict[str, object] = {
        "utf8_replacements": integrity["utf8_replacements"],
        "nul_bytes": integrity["nul_bytes"],
    }

    # ---- 新增：字节分布偏移（train vs val 头部）----
    left_hist, left_used = _effective_edge_histogram(
        dataset,
        "train",
        min(1024 * 1024, n_train),
        from_start=False,
    )
    right_hist, right_used = _effective_edge_histogram(
        dataset,
        "val",
        min(1024 * 1024, n_train),
        from_start=True,
    )
    boundary_shift: Optional[Dict[str, object]] = None
    if left_hist is not None and right_hist is not None and left_used > 0 and right_used > 0:
        js = _js_distance(left_hist, right_hist)
        boundary_shift = {
            "js": round(js, 6),
            "left_bytes": left_used,
            "right_bytes": right_used,
            "exceeds_warn": js > _AUDIT_BOUNDARY_SHIFT_WARN,
        }

    # ---- 新增：删除偏差预检查 ----
    deletion_bias_summary: Optional[Dict[str, object]] = None
    if dataset.train_cleaning is not None and dataset.train_excluded_spans:
        db = dataset.train_cleaning.get("deletion_bias", {})
        if db and isinstance(db.get("byte_js"), float) and db["byte_js"] is not None:
            deletion_bias_summary = {
                "dropped_bytes": db.get("dropped_bytes", 0),
                "kept_bytes": db.get("kept_bytes", 0),
                "byte_js": db.get("byte_js"),
                "bigram_js": db.get("bigram_js"),
                "drop_fraction": db.get("drop_fraction"),
                "warn_byte_js": db.get("warn_byte_js"),
                "interpretation": db.get("interpretation"),
            }

    return {
        "schema": "smelt-isr/data-processing/v1",
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "raw_train_bytes": raw_train_bytes,
        "effective_train_bytes": effective_train_bytes,
        "dropped_train_bytes": dropped_train_bytes,
        "retained_train_fraction": (
            effective_train_bytes / raw_train_bytes if raw_train_bytes > 0 else 0.0
        ),
        "cleaning_kinds": cleaning_kinds,
        "dropped_bytes_by_reason": dropped_bytes_by_reason,
        "reason_attributed_bytes": attributed_bytes,
        "reason_overlap_bytes": max(
            attributed_bytes - dropped_train_bytes,
            0,
        ),
        "reason_attribution_complete": (set(dropped_bytes_by_reason) == set(cleaning_kinds)),
        "deletion_bias": deletion_bias_summary,
        "validation_role": ("model_selection_and_hyperparameter_tuning"),
        "test_role": (
            "final_evaluation_and_train_sample_selection"
            if test_used_for_selection
            else "final_evaluation"
        ),
        "text_integrity": text_integrity,
        "boundary_shift": boundary_shift,
        # ---- 数据处理科研方法改进段 ----
        # 群组级数据质量评分与软权重（仅 group_separator 非 None 时可用）。
        "data_quality": _build_data_quality_section(dataset),
        # 切分代表性验证（默认只核对 val；解封 test 时显式 include_test=True）。
        "split_representativeness": _build_split_representativeness_section(
            dataset,
            include_test=include_test,
        ),
        # 数据来源溯源（需 CLI/data.provenance 声明，缺失字段标记 undeclared）。
        "data_provenance": _build_data_provenance_section(dataset, args),
    }


def _build_data_quality_section(
    dataset,
) -> Dict[str, object]:
    """群组级数据质量评分段（只读，schema smelt-isr/data-quality/v1）。"""
    from exp.analysis.data_quality import build_data_quality_audit  # local import

    return build_data_quality_audit(dataset, dataset.seq_len)


def _build_split_representativeness_section(
    dataset,
    *,
    include_test: bool = False,
) -> Dict[str, object]:
    """切分代表性验证段（只读，schema smelt-isr/split-representativeness/v1）。

    ``include_test`` 默认 False：训练期只核对 train/val，test 保持
    尘封；只有最终解封测试集（``--evaluate-test`` 的 test 审计/记录）
    才显式传 True。不能再用 ``dataset.has_test`` 自行纳入 test，否则
    训练期 ``data_processing`` 会读取 test 内容。
    """
    from exp.analysis.split_representativeness import (  # local import
        assess_split_representativeness,
    )

    include_test_split = bool(include_test) and bool(
        dataset.has_test and dataset.test_fraction > 0.0
    )
    return assess_split_representativeness(dataset, include_test=include_test_split)


def _build_data_provenance_section(
    dataset,
    args: object = None,
) -> Dict[str, object]:
    """数据来源溯源段（只读，schema smelt-isr/data-provenance/v1）。"""
    from exp.analysis.data_provenance import build_data_provenance  # local import

    if args is None:
        args = types.SimpleNamespace()
    return build_data_provenance(args, dataset)


def _byte_distribution_js(
    counts1: torch.Tensor,
    counts2: torch.Tensor,
) -> float:
    """Compute Jensen-Shannon divergence between two byte count distributions."""
    total1 = int(counts1.sum())
    total2 = int(counts2.sum())
    if total1 <= 0 or total2 <= 0:
        return 1.0
    p = counts1.to(torch.float64) / max(total1, 1)
    q = counts2.to(torch.float64) / max(total2, 1)
    m = 0.5 * (p + q)
    # Each KL term must be masked separately: p[i]*log2(p[i]/m[i])
    # produces NaN when p[i]=0 but m[i]>0 (i.e. q[i]>0), because
    # 0*log2(0) is NaN in IEEE 754.  Using a joint mask (m>0) is
    # insufficient; we must exclude zero-probability bins from each
    # summand independently.  When p[i]>0, m[i]>=0.5*p[i]>0, so the
    # denominator in log2(p/m) is always positive under mask_p.
    mask_p = p > 0
    mask_q = q > 0
    if not mask_p.any() and not mask_q.any():
        return 1.0
    kl_pm = (p[mask_p] * (p[mask_p] / m[mask_p]).log2()).sum() if mask_p.any() else 0.0
    kl_qm = (q[mask_q] * (q[mask_q] / m[mask_q]).log2()).sum() if mask_q.any() else 0.0
    js = 0.5 * kl_pm + 0.5 * kl_qm
    # Clamp to zero to guard against negative values from floating-point
    # cancellation (both kl terms are non-negative in exact arithmetic).
    return math.sqrt(max(float(js), 0.0))


def recommend_cleaning(
    dataset: ByteDataset,
) -> Dict[str, object]:
    """
    基于数据审计结果推荐清洗开关。

    扫描数据质量问题并返回哪些 --*train* 清洗开关最可能有帮助，
    以及每种开关的预期效果概述。仅用于指导；实际清洗决策仍需
    人工判断和 --domain-justification。
    """
    # 规划器（_plan_train_*）需要支持 .find 的 bytearray；文本
    # 完整性扫描用 memoryview 视图。
    raw = dataset._raw_buffer
    n_train = int(dataset.split_bounds["train"][1])

    report: Dict[str, object] = {
        "schema": "smelt-isr/cleaning-recommendation/v1",
        "data_summary": {
            "raw_train_bytes": n_train,
            "has_test": dataset.has_test,
        },
        "recommendations": [],
    }

    # 1. 文本完整性：UTF-8 解码失败与 NUL 字节
    # 与 audit_data_splits 同一口径：有群组分隔符时逐群组扫描并排除
    # 分隔符字节（NUL / 非 UTF-8 分隔符不能记作语料损坏）。
    integrity = _train_text_integrity(dataset)
    utf8_count = integrity["utf8_replacements"]
    nul_count = integrity["nul_bytes"]
    if utf8_count > 0 or nul_count > 0:
        # 推荐的开关必须是当前配置能接受的：ByteDataset 在有群组
        # 分隔符时拒绝字节级的 drop_train_corrupt_bytes（会切开
        # 群组），没有分隔符时拒绝整组的 drop_train_corrupt_groups
        # （没有群组边界）。而两个规划器都把非法 UTF-8 与 NUL 一并
        # 清除，所以口径只由「有没有分隔符」决定，与是哪一种损坏
        # 无关。此前按损坏种类各推荐一个开关（非法 UTF-8 → 整组、
        # NUL → 字节级），任一配置下都会推荐一个被拒绝的开关，
        # _progressive_default_steps 据此自动选出的步骤同样落在
        # 被拒绝的口径上。
        if dataset.group_separator is not None:
            # 整组剔除：删除的群组数取决于损坏字节分布在几个群组
            # 里，这里的估计只是启发式，实际数量以清洗统计为准。
            estimated_groups = max(1, (utf8_count + nul_count) // 100)
            recommended = [f"drop_train_corrupt_groups (estimated groups: {estimated_groups})"]
        else:
            # 字节级剔除逐字节定位：删除量就是 train 内的损坏字节数
            # （utf8_replacements 按字节计数，直接与 NUL 字节数相加）。
            recommended = [f"drop_train_corrupt_bytes (estimated bytes: {utf8_count + nul_count})"]
        report["recommendations"].append(
            {
                "issue": "text_integrity",
                "utf8_replacements": utf8_count,
                "nul_bytes": nul_count,
                "action": "drop_integrity_broken_bytes",
                "recommended_flags": recommended,
            }
        )

    # 2. 群组级异常值：单一字节占比极高的群组
    if dataset.group_separator is not None:
        _, degenerate_stats = _plan_train_degenerate_cleaning(
            raw,
            dataset.group_separator,
            n_train,
            [],
        )
        max_top_share = float(degenerate_stats["max_top_byte_share"])
        groups_dropped = int(degenerate_stats["groups_dropped"])
        if max_top_share >= _AUDIT_DEGENERATE_GROUP_TOP_SHARE and groups_dropped > 0:
            report["recommendations"].append(
                {
                    "issue": "degenerate_groups",
                    "max_top_byte_share": round(max_top_share, 4),
                    "groups_affected": groups_dropped,
                    "action": "drop_low_information_groups",
                    "recommended_flags": [
                        f"drop_train_degenerate_groups "
                        f"(threshold: {_AUDIT_DEGENERATE_GROUP_MIN_BYTES}B, "
                        f"top-share>={_AUDIT_DEGENERATE_GROUP_TOP_SHARE})"
                    ],
                }
            )

    # 3. 退化字节运行（无群组时）
    if dataset.group_separator is None:
        _, degenerate_run_stats = _plan_train_degenerate_run_cleaning(
            raw,
            n_train,
            _AUDIT_DEGENERATE_RUN_MIN_BYTES,
            [],
        )
        runs_dropped = int(degenerate_run_stats["runs_dropped"])
        if runs_dropped > 0:
            report["recommendations"].append(
                {
                    "issue": "degenerate_runs",
                    "runs_affected": runs_dropped,
                    "bytes_affected": int(degenerate_run_stats["dropped_bytes"]),
                    "action": "drop_long_consecutive_same_value_runs",
                    "recommended_flags": [
                        f"drop_train_degenerate_runs (min_bytes>={_AUDIT_DEGENERATE_RUN_MIN_BYTES})"
                    ],
                }
            )

    # 4. 近重复（需要群组边界与足够内容；无分隔符时规划器
    # 直接拒绝，这里先按前提跳过）。对照区间、阈值与 shingle
    # 取数据集自己的清洗口径：估计的正是「同一命令行加上
    # --drop-train-near-duplicate-groups 会删多少」。
    if dataset.group_separator is not None and n_train > 2 * dataset.seq_len:
        near_dup_threshold = float(dataset.near_duplicate_threshold)
        near_dup_shingle_bytes = int(dataset.near_duplicate_shingle_bytes)
        _, near_dup_stats = _plan_train_near_duplicate_cleaning(
            raw,
            dataset.group_separator,
            n_train,
            _cleaning_eval_ranges(dataset),
            [],
            threshold=near_dup_threshold,
            shingle_bytes=near_dup_shingle_bytes,
            apply_cleaning=False,
        )
        # 只读审计（apply_cleaning=False）不填 groups_dropped，
        # 被标记群组记在 groups_flagged——它才是开关启用后的
        # 预计删除量。
        if int(near_dup_stats.get("groups_flagged", 0)) > 0:
            report["recommendations"].append(
                {
                    "issue": "near_duplicates",
                    "groups_affected": int(near_dup_stats.get("groups_flagged", 0)),
                    "action": "drop_near_duplicate_train_groups",
                    "recommended_flags": [
                        "drop_train_near_duplicate_groups "
                        f"(threshold={near_dup_threshold}, "
                        f"shingle_bytes={near_dup_shingle_bytes})"
                    ],
                }
            )

    # 5. 跨 split 共享块
    if dataset.group_separator is not None:
        shared_min_chunk, shared_max_chunk = _shared_chunk_bounds(dataset.seq_len)
        _, shared_chunk_stats = _plan_train_shared_chunk_cleaning(
            raw,
            dataset.group_separator,
            n_train,
            _cleaning_eval_ranges(dataset),
            shared_min_chunk,
            shared_max_chunk,
            [],
        )
        shared_dropped = int(shared_chunk_stats.get("groups_dropped", 0))
        if shared_dropped > 0:
            report["recommendations"].append(
                {
                    "issue": "shared_chunks_train_val",
                    "groups_affected": shared_dropped,
                    "action": "drop_train_groups_sharing_chunks_with_val",
                    "recommended_flags": [
                        f"drop_train_shared_chunks (min_chunk={shared_min_chunk}B)"
                    ],
                }
            )

    # 6. 基础 group length diagnostics
    if dataset.group_separator is not None:
        from exp.part_008_data_audit import _interval_length_summary  # local import

        group_stats = _plan_train_group_health_audit(raw, dataset.group_separator, n_train, [])
        if group_stats.get("available", False):
            train_groups = group_stats.get("groups", 0)
            max_over_median = group_stats.get("max_over_median", 0.0)
            report["recommendations"].append(
                {
                    "issue": "group_imbalance",
                    "train_groups": train_groups,
                    "max_over_median": round(max_over_median, 3),
                    "action": "review_group_length_distribution",
                    "recommended_flags": [
                        "Consider --group-separator if not already set; "
                        "evaluate whether --drop-train-degenerate-groups "
                        "is appropriate"
                    ],
                }
            )

    # 7. 删除偏差预检查
    if dataset.train_cleaning is not None and dataset.train_excluded_spans:
        db = dataset.train_cleaning.get("deletion_bias", {})
        if db and isinstance(db.get("byte_js"), float) and db["byte_js"] is not None:
            byte_js = db["byte_js"]
            if byte_js > _AUDIT_DELETION_BIAS_WARN:
                report["recommendations"].append(
                    {
                        "issue": "deletion_bias",
                        "byte_js": round(byte_js, 4),
                        "drop_fraction": round(db.get("drop_fraction", 0), 4),
                        "action": "review_distributional_shift_post_cleaning",
                        "recommended_flags": [
                            "Review deletion_bias in config.json; "
                            "compare cleaned vs uncleaned results with "
                            "caution; consider --allow-data-leakage only "
                            "if leak is intentional"
                        ],
                    }
                )

    # 8. 总结与优先级
    if not report["recommendations"]:
        report["recommendations"].append(
            {
                "issue": "no_strong_candidates",
                "action": "no automated recommendations; "
                "consider running without cleaning flags first, "
                "then selectively enable based on audit results.",
            }
        )

    return report


def _plan_train_group_health_audit(
    raw: bytearray,
    separator: bytes,
    train_end: int,
    already_excluded: List[Tuple[int, int]],
) -> Dict[str, object]:
    """
    群组健康诊断：统计群组长度分布、最大/最小、中位数、均值与分位数，
    以及 max_over_median 比率警告。

    只返回统计；``already_excluded`` 里的群组不进入扫描计数。
    """
    excluded_set = set(already_excluded)
    stats: Dict[str, object] = {
        "available": True,
        "policy": "group health audit; val/test untouched",
        "groups_total": 0,
        "groups_scanned": 0,
        "groups_already_excluded": 0,
        "groups_dropped": 0,
        "dropped_bytes": 0,
        "max_top_byte_share": 0.0,
        "examples": [],
    }

    for span_start, span_end in _iter_group_spans(
        raw,
        separator,
        0,
        train_end,
    ):
        stats["groups_total"] += 1

        if (span_start, span_end) in excluded_set:
            stats["groups_already_excluded"] += 1
            continue

        stats["groups_scanned"] += 1

    # 汇总每个 split 的区间长度
    all_lengths: List[int] = []
    for span_start, span_end in _iter_group_spans(raw, separator, 0, train_end):
        if (span_start, span_end) in excluded_set:
            continue
        length = span_end - span_start
        if length > 0:
            all_lengths.append(length)

    if all_lengths:
        lengths_sorted = sorted(all_lengths)
        stats["groups"] = len(lengths_sorted)
        stats["min"] = lengths_sorted[0]
        stats["max"] = lengths_sorted[-1]
        stats["mean"] = sum(lengths_sorted) / len(lengths_sorted)
        n = len(lengths_sorted)
        stats["median"] = (
            lengths_sorted[n // 2]
            if n % 2 == 1
            else (lengths_sorted[n // 2 - 1] + lengths_sorted[n // 2]) / 2
        )
        # p90
        stats["p90"] = lengths_sorted[int(round(0.9 * (n - 1)))]
        # max_over_median
        if stats["median"] > 0:
            stats["max_over_median"] = stats["max"] / stats["median"]
        else:
            stats["max_over_median"] = float("inf")

    return stats


def build_byte_dataset(
    args: object,
    seq_len: int,
    group_separator: Optional[bytes],
    device: Optional[torch.device] = None,
) -> ByteDataset:
    """
    按当前命令行口径构造字节级数据集。

    训练入口与「数据协议准备」入口（``--write-data-plan`` /
    ``--check-data-plan``）共用同一份构造逻辑：清洗开关一旦只
    在一处维护，另一处就会悄悄用旧口径生成计划，预注册里的
    数据协议就会与实际训练的数据对不上。文档权重清单
    （``--doc-weights``）也在这里统一读取与校验（用真实语料
    群组数核对覆盖范围），保证两条入口用同一份权重口径。
    """
    doc_weights: Optional[List[float]] = None
    doc_weights_manifest_sha256: Optional[str] = None
    doc_weight_manifest_path = getattr(args, "doc_weights", None)
    if doc_weight_manifest_path:
        doc_weight_manifest = read_doc_weight_manifest(
            str(doc_weight_manifest_path),
            expected_groups=None,
        )
        # 未使用字段只是告警（read_doc_weight_manifest 的 ok=True），
        # 不能把告警当阻断性违规拒绝合法清单；只按 ok 判定。
        if not doc_weight_manifest.get("ok", False):
            raise ValueError(
                "--doc-weights 无效: "
                + "; ".join(str(violation) for violation in (doc_weight_manifest["violations"]))
            )
        doc_weights = list(doc_weight_manifest["weights"])
        doc_weights_manifest_sha256 = doc_weight_manifest.get("sha256")
    # 数据配比（--mixture-spec，v5）：领域清单在这里统一读取
    # 与校验（格式 + 覆盖范围），配比反解在 ByteDataset 内部
    # 用真实训练 split 的窗口起点数完成——训练入口、数据计划
    # 入口与 --write-mixture-weights 入口共用同一份求解口径。
    mixture_payload: Optional[Dict[str, object]] = None
    mixture_domains: Optional[List[str]] = None
    mixture_domain_manifest_sha256: Optional[str] = None
    if getattr(args, "mixture_spec", None):
        mixture_payload = read_mixture_spec(str(getattr(args, "mixture_spec")))
        if not mixture_payload.get("ok", False):
            raise ValueError(
                "--mixture-spec 无效: "
                + "; ".join(
                    str(violation) for violation in (mixture_payload.get("violations") or [])
                )
            )
        domain_evidence = read_domain_manifest(str(getattr(args, "domain_manifest")))
        if not domain_evidence.get("ok", False):
            raise ValueError(
                "--mixture-spec 的领域清单无效: "
                + "; ".join(
                    str(violation) for violation in (domain_evidence.get("violations") or [])
                )
            )
        mixture_domains = list(domain_evidence.get("domains") or [])
        mixture_domain_manifest_sha256 = domain_evidence.get("sha256")
    train_scale_value: Optional[float] = None
    if getattr(args, "train_scale", None) is not None:
        train_scale_value = validate_train_scale(getattr(args, "train_scale"))
    return ByteDataset(
        str(getattr(args, "data", "")),
        int(seq_len),
        val_fraction=float(getattr(args, "val_fraction", 0.05)),
        test_fraction=float(getattr(args, "test_fraction", 0.05)),
        device=device,
        group_separator=group_separator,
        deduplicate_train_groups=bool(getattr(args, "deduplicate_train_groups", False)),
        drop_train_shared_chunks=bool(getattr(args, "drop_train_shared_chunks", False)),
        drop_train_near_duplicate_groups=bool(
            getattr(args, "drop_train_near_duplicate_groups", False)
        ),
        near_duplicate_audit=bool(getattr(args, "near_duplicate_audit", False)),
        near_duplicate_threshold=float(
            getattr(
                args,
                "near_duplicate_threshold",
                _NEAR_DUP_DEFAULT_THRESHOLD,
            )
        ),
        near_duplicate_shingle_bytes=int(
            getattr(
                args,
                "near_duplicate_shingle_bytes",
                _NEAR_DUP_DEFAULT_SHINGLE_BYTES,
            )
        ),
        drop_train_corrupt_groups=bool(getattr(args, "drop_train_corrupt_groups", False)),
        drop_train_corrupt_bytes=bool(getattr(args, "drop_train_corrupt_bytes", False)),
        drop_train_degenerate_groups=bool(getattr(args, "drop_train_degenerate_groups", False)),
        drop_train_degenerate_runs=bool(getattr(args, "drop_train_degenerate_runs", False)),
        clean_train_against_test=_clean_against_test_effective(args),
        include_test_in_cleaning=bool(getattr(args, "allow_eval_content_for_cleaning", False)),
        doc_weights=doc_weights,
        doc_weights_manifest_sha256=doc_weights_manifest_sha256,
        train_scale=train_scale_value,
        mixture_spec=mixture_payload,
        mixture_domains=mixture_domains,
        mixture_domain_manifest_sha256=mixture_domain_manifest_sha256,
    )


# ============================================================
# Pre-training data pipeline probe
# ============================================================


def _expected_window_pairs(
    data: torch.Tensor,
    starts: torch.Tensor,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    按窗口起点从原始 split 字节张量重建 (x, y)。

    x 是窗口去除最后一个字节的输入，y 是窗口去除第一个字节的
    目标（下一 token 监督位）。这是数据协议对 (x, y) 的定义，
    独立于 ByteDataset 的 unfold/index_select 实现，用于核对
    两者的逐位一致性。
    """
    positions = starts.to(torch.long).unsqueeze(1) + torch.arange(
        seq_len + 1,
        dtype=torch.long,
    )
    windows = data[positions]
    return windows[:, :-1].to(torch.int32), windows[:, 1:]


# 渐进清洗工作流（progressive cleaning）：
# 分步规划训练集清洗，并在每步之后生成协议快照。
#
# 2026-12-03 修复批次：原实现有三处损坏——调用未定义的
# ``_freeze_dataset_state``（任何调用都 NameError）、用
# ``"x" in dir()`` 判定函数内局部名（恒为 False）、
# ``raw``/``n_train``/``step_kinds`` 在显式 steps 路径下从未
# 赋值（``cleaning_kinds`` 恒为空列表）。重写为单一表驱动
# 实现：步骤 → 清洗规划器全部来自共享命名空间（part_004/
# 008/009 的既有实现，与 ByteDataset.__init__ 的清洗完全
# 同口径），协议快照由 ``_freeze_dataset_state`` 提供。

# 每个清洗步骤对应的 cleaning_kinds 标签（与 ByteDataset.
# train_cleaning["cleaning_kinds"] 的口径一致）。
_PROGRESSIVE_STEP_KINDS: Dict[str, List[str]] = {
    "drop_train_corrupt_groups": ["corrupt"],
    "drop_train_corrupt_bytes": ["corrupt_bytes"],
    "drop_train_degenerate_groups": ["degenerate"],
    "drop_train_degenerate_runs": ["degenerate_runs"],
    "drop_train_near_duplicate_groups": ["near_duplicate"],
    "drop_train_shared_chunks": ["shared_chunks"],
}

# 显式 steps / 自动步骤都只接受这些清洗步骤。
_PROGRESSIVE_KNOWN_STEPS = tuple(_PROGRESSIVE_STEP_KINDS)

# ByteDataset 合并多种清洗时写出的 cleaning_kinds 固定顺序
# （见 ByteDataset.__init__ 里 combined_stats["cleaning_kinds"] 的
# 构造）。渐进清洗的快照按同一顺序排列累计种类，才能与同时启用
# 这些开关的真实记录逐位一致。
_CLEANING_KINDS_CANONICAL_ORDER: Tuple[str, ...] = (
    "duplicate",
    "shared_chunks",
    "near_duplicate",
    "corrupt",
    "degenerate",
    "corrupt_bytes",
    "degenerate_runs",
)


def _canonical_cleaning_kinds(kinds: List[str]) -> List[str]:
    """按 ByteDataset 的固定顺序排列清洗种类（未登记的种类按出现顺序排在最后）。"""
    order = {kind: index for index, kind in enumerate(_CLEANING_KINDS_CANONICAL_ORDER)}
    # 未登记的种类排在最后；sorted 是稳定排序，它们保持出现顺序。
    return sorted(kinds, key=lambda kind: order.get(kind, len(order)))

# 需要群组边界的清洗步骤（整组剔除以群组为单位）。
_PROGRESSIVE_STEPS_NEED_SEPARATOR = frozenset(
    {
        "drop_train_corrupt_groups",
        "drop_train_degenerate_groups",
        "drop_train_near_duplicate_groups",
        "drop_train_shared_chunks",
    }
)

# 仅用于无群组连续字节流的清洗步骤：与 --group-separator 互斥
# （ByteDataset.__init__ 对「有分隔符 + 字节级清洗」直接 ValueError，
# 因为字节级剔除会切开群组、破坏群组完整性协议）。渐进清洗规划器
# 必须同样拒绝，否则会产出真实 ByteDataset 无法实现的快照。
_PROGRESSIVE_STEPS_FORBID_SEPARATOR = frozenset(
    {
        "drop_train_corrupt_bytes",
        "drop_train_degenerate_runs",
    }
)

# 渐进清洗的归因/规划顺序：与 ByteDataset.__init__ 中各类清洗的
# 实际执行顺序一致（重叠群组只归因给最先执行的种类）。只有按这个
# 顺序重算累计排除区间，快照的 reason_stats/dropped_by_reason 才能
# 与「同时启用这些开关」的 ByteDataset 记录一致。
_PROGRESSIVE_CANONICAL_STEP_ORDER: Tuple[str, ...] = (
    "drop_train_shared_chunks",
    "drop_train_near_duplicate_groups",
    "drop_train_corrupt_groups",
    "drop_train_corrupt_bytes",
    "drop_train_degenerate_runs",
    "drop_train_degenerate_groups",
)


def _canonical_progressive_steps(step_names: List[str]) -> List[str]:
    """按 ByteDataset 固定执行顺序排列渐进清洗步骤（未登记步骤保持原序末尾）。"""
    order = {name: index for index, name in enumerate(_PROGRESSIVE_CANONICAL_STEP_ORDER)}
    return sorted(step_names, key=lambda name: order.get(name, len(order)))


def _refresh_snapshot_weighting_records(
    snapshot: types.SimpleNamespace,
    dataset: ByteDataset,
    merged: List[Tuple[int, int]],
) -> None:
    """按快照的清洗排除区间重算加权/缩放协议记录（只读、不改 base）。

    ``_freeze_dataset_state`` 此前直接复制 base 数据集的
    ``doc_weighting`` / ``train_scaling``：一旦本步清洗删除字节，
    有效采样支持随之变化，快照的加权/缩放协议就会与「同时启用
    这些清洗开关 + 相同权重/缩放」的真实 ``ByteDataset`` 不一致
    （``protocol_sha256`` 失配）。这里用与 ``ByteDataset.__init__``
    相同的实现，按快照状态重建采样支持并重算这两类记录。
    """
    if (
        getattr(dataset, "doc_weighting", None) is None
        and getattr(dataset, "train_scaling", None) is None
        and getattr(dataset, "mixture_spec", None) is None
    ):
        return
    total_starts = len(snapshot.train) - snapshot.seq_len
    valid_intervals: Optional[List[Tuple[int, int]]] = None
    lows_tensor = None
    lengths_tensor = None
    cumulative_tensor = None
    train_num_valid_starts: Optional[int] = None
    if merged:
        valid_intervals = _valid_window_start_intervals(
            total_starts,
            snapshot.seq_len,
            merged,
        )
        if not valid_intervals:
            # 没有任何合法训练窗口：真实 ByteDataset 构造会在更早
            # 阶段拒绝；保留原记录，不让快照在这里改抛新异常。
            return
        interval_lengths = [high - low + 1 for low, high in valid_intervals]
        lows_tensor = torch.tensor(
            [low for low, _ in valid_intervals],
            dtype=torch.long,
        )
        lengths_tensor = torch.tensor(interval_lengths, dtype=torch.long)
        cumulative_tensor = torch.cumsum(lengths_tensor, dim=0)
        train_num_valid_starts = int(cumulative_tensor[-1])

    proxy = object.__new__(ByteDataset)
    proxy._raw = snapshot._raw
    proxy._raw_buffer = snapshot._raw_buffer
    proxy.group_separator = snapshot.group_separator
    proxy.num_bytes = snapshot.num_bytes
    proxy.split_bounds = snapshot.split_bounds
    proxy.train = snapshot.train
    proxy.val = snapshot.val
    proxy.test = snapshot.test
    proxy.seq_len = snapshot.seq_len
    proxy.data_sha256 = snapshot.data_sha256
    proxy.effective_train_sha256 = snapshot.effective_train_sha256
    proxy.train_scale = getattr(dataset, "train_scale", None)
    proxy.train_scaling = None
    proxy.train_scale_keep_starts = None
    proxy._train_scale_cut_start = None
    proxy._train_start_intervals = valid_intervals
    proxy._train_interval_lows = lows_tensor
    proxy._train_interval_lengths = lengths_tensor
    proxy._train_interval_cumulative = cumulative_tensor
    proxy.train_num_valid_starts = train_num_valid_starts
    proxy.doc_weights = None
    proxy.doc_weights_manifest_sha256 = None
    proxy.doc_weighting = None
    proxy._doc_weight_cumulative = None
    proxy._doc_weight_total = 0.0
    proxy.mixture_spec = getattr(dataset, "mixture_spec", None)
    proxy.mixture_domains = getattr(dataset, "mixture_domains", None)
    proxy.mixture_domain_manifest_sha256 = getattr(
        dataset,
        "mixture_domain_manifest_sha256",
        None,
    )
    proxy._mixture_solved = None

    if proxy.train_scale is not None:
        ByteDataset._apply_train_scale(proxy)
        snapshot.train_scaling = proxy.train_scaling
    else:
        snapshot.train_scaling = None

    if getattr(dataset, "mixture_spec", None) is not None:
        # base 用配比求解得到权重：按快照支持重解，目标域被本步清洗
        # 清空时与真实构建一样抛「不可达成」；否则权重与达成配比同步。
        ByteDataset._apply_mixture_weights(proxy)
        ByteDataset._build_doc_weight_sampler(proxy)
        snapshot.doc_weighting = proxy.doc_weighting
    elif getattr(dataset, "doc_weights", None) is not None:
        proxy.doc_weights = list(dataset.doc_weights)
        proxy.doc_weights_manifest_sha256 = getattr(
            dataset,
            "doc_weights_manifest_sha256",
            None,
        )
        ByteDataset._build_doc_weight_sampler(proxy)
        snapshot.doc_weighting = proxy.doc_weighting
    else:
        snapshot.doc_weighting = None


def _freeze_dataset_state(
    dataset: ByteDataset,
    *,
    train_excluded_spans: List[Tuple[int, int]],
    train_cleaning: Dict[str, object],
) -> types.SimpleNamespace:
    """
    只读清洗状态快照：不改原数据集，用给定的清洗状态替代原
    状态，供 ``build_data_processing_record`` 生成「该步之后」
    的数据处理协议记录。

    覆盖 ``build_data_processing_record``（与
    ``_effective_edge_histogram`` 及其数据质量 / 切分代表性 /
    数据溯源子段）读取的全部属性：train/val/test 张量、
    split_bounds/split_sha256/split_fractions、eval_content_access、
    train_cleaning、train_excluded_spans、_raw、加权与缩放协议
    子记录（doc_weighting / train_scaling），以及按同一实现
    重算的 effective_train_bytes 与 effective_train_sha256。
    ``test_fraction`` / ``test`` / ``split_fractions`` 不能省：
    切分代表性段按 ``has_test and test_fraction > 0`` 决定是否
    读取 test 张量，数据溯源段读取 ``split_fractions``；此前
    快照缺这三项，含 test split 的数据集一进快照就
    AttributeError，无 test 时溯源段则悄悄少报切分占比。
    """
    merged = _merge_byte_intervals(list(train_excluded_spans))
    n_train = int(dataset.split_bounds["train"][1])
    dropped = sum(end - start for start, end in merged)
    snapshot = types.SimpleNamespace()
    snapshot.train = dataset.train
    snapshot.val = dataset.val
    snapshot.test = dataset.test
    snapshot.test_fraction = dataset.test_fraction
    snapshot.seq_len = dataset.seq_len
    snapshot.group_separator = dataset.group_separator
    snapshot.split_bounds = dataset.split_bounds
    snapshot.split_sha256 = dict(dataset.split_sha256)
    snapshot.split_fractions = dataset.split_fractions
    snapshot.eval_content_access = dict(dataset.eval_content_access)
    snapshot.train_cleaning = train_cleaning
    snapshot.train_excluded_spans = merged
    snapshot._raw = dataset._raw
    snapshot._raw_buffer = dataset._raw_buffer
    snapshot.has_test = dataset.has_test
    snapshot.data_sha256 = dataset.data_sha256
    snapshot.num_bytes = dataset.num_bytes
    snapshot.effective_train_bytes = max(n_train - dropped, 0)
    snapshot.effective_train_sha256 = _effective_train_fingerprint(
        dataset._raw,
        n_train,
        merged,
    )
    # 加权 / 缩放协议子记录：build_data_processing_record 用
    # getattr(..., None) 读取、启用时才写入协议。快照缺这些属性
    # 不会报错，却会静默丢掉 doc_weighting / train_scaling，
    # protocol_sha256 与「同开关真实构建」的记录对不上。
    # 有清洗删除时逐起点支持会变化，必须按快照状态重算而不是
    # 复制 base 的旧记录。
    snapshot.doc_weighting = None
    snapshot.train_scaling = None
    _refresh_snapshot_weighting_records(snapshot, dataset, merged)
    return snapshot


def _progressive_plan_step(
    dataset: ByteDataset,
    step_name: str,
    cumulative_excluded: List[Tuple[int, int]],
    n_train: int,
) -> Tuple[List[Tuple[int, int]], Dict[str, object]]:
    """
    规划单个清洗步骤：返回 (新增排除区间, 步骤统计)。

    与 ByteDataset.__init__ 的清洗口径一致：整组剔除保持
    val/test 字节与切分位置完全不变；对照区间按
    ``_cleaning_eval_ranges``（默认只对照 val，数据集显式放行
    test 内容参与清洗时才纳入 test），近重复的阈值 / shingle 与
    共享块的分块窗口都取数据集自己的参数，近重复按清洗模式
    规划（返回删除区间）。此前近重复与共享块两步传的是空对照
    区间 ``{"val": (0, 0)}``、近重复还是只读审计（恒返回空
    区间）：这两步在任何语料上都删 0 字节，快照与真实清洗
    对不上。
    """
    if step_name in _PROGRESSIVE_STEPS_NEED_SEPARATOR and dataset.group_separator is None:
        raise ValueError(
            f"清洗步骤 {step_name} 需要 --group-separator："
            "整组剔除以群组为单位，没有群组边界时无法只清洗 "
            "train 而不改动 val/test"
        )
    if step_name in _PROGRESSIVE_STEPS_FORBID_SEPARATOR and dataset.group_separator is not None:
        raise ValueError(
            f"清洗步骤 {step_name} 仅用于无群组边界的连续字节流；"
            "有 --group-separator 时请使用群组级步骤（"
            "drop_train_corrupt_groups / drop_train_degenerate_groups），"
            "字节级剔除会切开群组、违反群组完整性协议"
        )
    if step_name == "drop_train_corrupt_groups":
        return _plan_train_corruption_cleaning(
            dataset._raw_buffer,
            dataset.group_separator,
            n_train,
            list(cumulative_excluded),
        )
    if step_name == "drop_train_corrupt_bytes":
        return _plan_train_corruption_cleaning_bytes(
            dataset._raw_buffer,
            n_train,
        )
    if step_name == "drop_train_degenerate_groups":
        return _plan_train_degenerate_cleaning(
            dataset._raw_buffer,
            dataset.group_separator,
            n_train,
            list(cumulative_excluded),
        )
    if step_name == "drop_train_degenerate_runs":
        return _plan_train_degenerate_run_cleaning(
            dataset._raw_buffer,
            n_train,
            _AUDIT_DEGENERATE_RUN_MIN_BYTES,
            list(cumulative_excluded),
        )
    if step_name == "drop_train_near_duplicate_groups":
        return _plan_train_near_duplicate_cleaning(
            dataset._raw_buffer,
            dataset.group_separator,
            n_train,
            _cleaning_eval_ranges(dataset),
            list(cumulative_excluded),
            threshold=dataset.near_duplicate_threshold,
            shingle_bytes=dataset.near_duplicate_shingle_bytes,
            apply_cleaning=True,
        )
    if step_name == "drop_train_shared_chunks":
        shared_min_chunk, shared_max_chunk = _shared_chunk_bounds(dataset.seq_len)
        return _plan_train_shared_chunk_cleaning(
            dataset._raw_buffer,
            dataset.group_separator,
            n_train,
            _cleaning_eval_ranges(dataset),
            shared_min_chunk,
            shared_max_chunk,
            list(cumulative_excluded),
        )
    raise ValueError(f"未知的清洗步骤: {step_name}")


def _progressive_default_steps(dataset: ByteDataset) -> List[str]:
    """
    按清洗推荐结果自动选择步骤（无推荐时只检查文本完整性）。

    只接受 ``_PROGRESSIVE_STEP_KINDS`` 里的已知步骤；需要群组
    边界的步骤在无分隔符语料上自动跳过；损坏清洗依据是否有
    群组分隔符选择群组级或字节级口径。
    """
    selected: List[str] = []
    seen: set = set()
    recommendations = recommend_cleaning(dataset)
    for rec in recommendations.get("recommendations", []):
        if not isinstance(rec, dict):
            continue
        for flag in rec.get("recommended_flags", []):
            if not isinstance(flag, str) or "drop_train_" not in flag:
                continue
            flag_name = flag.split()[0]
            if flag_name not in _PROGRESSIVE_STEP_KINDS or (flag_name in seen):
                continue
            if dataset.group_separator is None and flag_name in _PROGRESSIVE_STEPS_NEED_SEPARATOR:
                continue
            if (
                dataset.group_separator is not None
                and flag_name in _PROGRESSIVE_STEPS_FORBID_SEPARATOR
            ):
                continue
            seen.add(flag_name)
            selected.append(flag_name)
    if selected:
        return _canonical_progressive_steps(selected)[:6]
    # 与 recommend_cleaning 同一口径：有群组分隔符时排除分隔符字节，
    # 不能把合法的 NUL / 非 UTF-8 分隔符当作损坏并自动选中清洗步骤。
    integrity = _train_text_integrity(dataset)
    if integrity["utf8_replacements"] > 0 or integrity["nul_bytes"] > 0:
        if dataset.group_separator is not None:
            return ["drop_train_corrupt_groups"]
        return ["drop_train_corrupt_bytes"]
    return []


def _progressive_canonical_plan(
    dataset: ByteDataset,
    active_steps: List[str],
) -> Tuple[List[Tuple[int, int]], Dict[str, Dict[str, object]], Dict[str, Dict[str, object]]]:
    """
    按 ByteDataset 的固定清洗顺序重算累计排除区间与按原因统计。

    各清洗规划器都会跳过 ``already_excluded`` 中已排除的群组，因此
    重叠命中（例如一个群组既损坏又与 val 近重复）的归因取决于执行
    顺序。这里统一按 ``_PROGRESSIVE_CANONICAL_STEP_ORDER``（与
    ``ByteDataset.__init__`` 的实际执行顺序一致）从零重算，保证
    快照的排除区间、``reason_stats`` 与同时启用这些开关的真实
    ``ByteDataset`` 记录逐位一致，不随 ``steps`` 的书写顺序漂移。

    返回 ``(累计排除区间, 按原因统计, 各步规划器统计)``。
    """
    n_train = int(dataset.split_bounds["train"][1])
    cumulative_excluded: List[Tuple[int, int]] = []
    reason_stats: Dict[str, Dict[str, object]] = {}
    step_stats_by_step: Dict[str, Dict[str, object]] = {}
    for step_name in _canonical_progressive_steps(list(active_steps)):
        new_excluded, step_stats = _progressive_plan_step(
            dataset,
            step_name,
            cumulative_excluded,
            n_train,
        )
        cumulative_excluded = _merge_byte_intervals(
            list(cumulative_excluded) + list(new_excluded)
        )
        if isinstance(step_stats, dict):
            compact: Dict[str, object] = {
                "dropped_bytes": int(step_stats.get("dropped_bytes", 0)),
            }
            for key in (
                "groups_dropped",
                "runs_dropped",
                "groups_flagged",
                "shared_chunks",
                "invalid_utf8_bytes",
                "nul_bytes",
            ):
                if key in step_stats:
                    compact[key] = int(step_stats[key])
            reason_stats[_PROGRESSIVE_STEP_KINDS[step_name][0]] = compact
            step_stats_by_step[step_name] = step_stats
    return cumulative_excluded, reason_stats, step_stats_by_step


def progressive_cleaning_workflow(
    dataset: ByteDataset,
    *,
    steps: Optional[List[str]] = None,
    default_steps: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    """
    progressive cleaning workflow：分步应用训练集清洗并返回每步的审计报告。

    用户可以传入 ``steps`` 显式指定要执行的清洗种类，也可以让
    函数根据 ``recommend_cleaning`` 的推荐自动选择步骤。每一步
    都返回一个审计字典：本步新增删除字节、累计删除、保留字节、
    本步的 cleaning_kinds、规划器统计，以及按该步状态冻结的数据
    处理协议快照（``build_data_processing_record``），便于对比不同
    清洗策略对训练数据的影响。快照里的 ``cleaning_kinds`` 是截至
    本步的累计种类（与同时启用这些开关的 ``ByteDataset`` 同口径），
    与报告级的本步 ``cleaning_kinds`` 含义不同。

    规划/归因顺序固定为 ``ByteDataset`` 的清洗执行顺序（不是
    ``steps`` 的书写顺序）：各规划器会跳过已排除群组，若按书写
    顺序累加，重叠命中群组会被最先写出的种类记账，快照的
    ``dropped_by_reason`` 与「同时启用这些开关」的真实记录不一致。
    报告仍按传入的 ``steps`` 顺序逐条输出（含重复步骤的 0 增量），
    但每条快照对应的累计排除区间与按原因统计都按固定顺序重算。

    约束：只读——本函数只做「规划 + 快照」，不改动传入的数据集，
    不写任何文件；实际清洗仍要通过清洗开关 + ``--domain-justification``
    在数据集构建时执行。未知步骤名直接抛 ValueError，不静默跳过。

    典型用法：
        # 自动根据数据特征选择步骤
        reports = progressive_cleaning_workflow(dataset)
        # 或显式指定
        reports = progressive_cleaning_workflow(dataset, steps=[
            "drop_train_corrupt_groups",
            "drop_train_degenerate_groups",
            "drop_train_near_duplicate_groups",
        ])

    返回结构：
        [
            {
                "step": 1,
                "enabled_flags": ["drop_train_corrupt_groups"],
                "dropped_bytes": 1234,          # 本步新增
                "dropped_bytes_total": 1234,    # 累计
                "retained_train_bytes": 50000,
                "cleaning_kinds": ["corrupt"],
                "step_stats": {...},            # 规划器统计
                "protocol": {...},              # build_data_processing_record 快照
            },
            ...
        ]
    """
    n_train = int(dataset.split_bounds["train"][1])
    if steps is None:
        if default_steps is None:
            steps = _progressive_default_steps(dataset)
        else:
            steps = list(default_steps)
    unknown = [step_name for step_name in steps if step_name not in _PROGRESSIVE_STEP_KINDS]
    if unknown:
        raise ValueError(
            "未知的清洗步骤: "
            + ", ".join(unknown)
            + "（允许: "
            + ", ".join(_PROGRESSIVE_KNOWN_STEPS)
            + "）"
        )

    reports: List[Dict[str, object]] = []
    active_steps: List[str] = []
    previous_total_bytes = 0
    # 快照的 cleaning_kinds 同样必须累计到「截至本步」：排除区间、
    # dropped_bytes 与 reason_stats 都是累计口径，而此前快照只写
    # 当前这一步的种类。多步工作流第 2 步起快照因此少报清洗种类，
    # 依赖它的 reason_attribution_complete（按原因归因的种类集合
    # == cleaning_kinds）恒为 False，sample_selection_dependencies
    # 也按最后一步的种类重新判定（val/test 依赖按种类判定），退化
    # 成只剩 train，与「同时启用这些开关」的 ByteDataset 记录矛盾。
    # 按首次出现的顺序累计；同一种类的步骤重复出现只记一次。写出
    # 快照时再按 ByteDataset 的固定种类顺序排列（见
    # _canonical_cleaning_kinds），使快照与「同时启用这些开关」的
    # ByteDataset 记录逐位一致（含 protocol_sha256），不随步骤顺序变化。
    cumulative_kinds: List[str] = []

    for step_idx, step_name in enumerate(steps, start=1):
        if step_name not in active_steps:
            active_steps.append(step_name)
        step_kinds = list(_PROGRESSIVE_STEP_KINDS[step_name])
        for kind in step_kinds:
            if kind not in cumulative_kinds:
                cumulative_kinds.append(kind)
        # 按 ByteDataset 固定顺序重算累计状态：重叠群组只归因给最先
        # 执行的清洗种类，与真实组合开关记录保持一致。步骤的书写
        # 顺序只决定报告输出顺序与「本步新增」的累计差值。
        cumulative_excluded, cumulative_reason_stats, canonical_step_stats = (
            _progressive_canonical_plan(dataset, active_steps)
        )
        total_bytes = sum(end - start for start, end in cumulative_excluded)
        dropped_this_step = max(0, total_bytes - previous_total_bytes)
        previous_total_bytes = total_bytes
        step_stats = canonical_step_stats.get(step_name, {})
        step_cleaning: Dict[str, object] = {
            "enabled": True,
            # 累计种类（不是本步新增）：与 ByteDataset 同时启用
            # 这些开关时的 combined_stats["cleaning_kinds"] 同口径。
            "cleaning_kinds": _canonical_cleaning_kinds(cumulative_kinds),
            "dropped_bytes": total_bytes,
            "post_clean_train_bytes": n_train - total_bytes,
            "reason_stats": {
                reason: dict(payload) for reason, payload in cumulative_reason_stats.items()
            },
            # 与 ByteDataset 的 combined_stats 同口径：对照了哪些
            # split、test 是否参与。此前写死 False，数据集显式放行
            # test 内容参与清洗时快照与真实记录相互矛盾。
            "cleaning_eval_splits": sorted(_cleaning_eval_ranges(dataset)),
            "test_used_for_cleaning": bool(getattr(dataset, "clean_train_against_test", False)),
        }
        if cumulative_excluded:
            # 删除偏差随清洗记录一起给出（ByteDataset.__init__ 的同一
            # 实现）；快照缺它时协议快照里的 deletion_bias 恒为 None。
            step_cleaning["deletion_bias"] = _deletion_bias_record(
                dataset._raw,
                n_train,
                cumulative_excluded,
            )
        frozen = _freeze_dataset_state(
            dataset,
            train_excluded_spans=cumulative_excluded,
            train_cleaning=step_cleaning,
        )
        reports.append(
            {
                "step": step_idx,
                "enabled_flags": [step_name],
                "dropped_bytes": dropped_this_step,
                "dropped_bytes_total": total_bytes,
                "retained_train_bytes": n_train - total_bytes,
                "cleaning_kinds": step_kinds,
                "step_stats": step_stats,
                "protocol": build_data_processing_record(frozen),
            }
        )

    return reports


# 重复窗口扫描的采样上限：窗口数超过该值时按等间距抽样。
_AUDIT_MAX_WINDOWS = 100000
