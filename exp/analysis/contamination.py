# 外部基准污染审计（benchmark contamination audit）。
#
# 动机：仓库现有的泄露硬门只覆盖「同一语料内部 train/val/test 之间」
# 的重复内容；对「外部评测基准（held-out 任务的测试文本、其他论文
# 的评测语料）是否混进了训练语料」此前没有任何工具。LM 研究声称
# 「测试集未污染」时需要这类证据（n-gram 碰撞审计，GPT-3 口径的
# 13-gram collision 检查即此家族），它是预注册/数据冻结前数据准备
# 阶段的一次性只读检查。
#
# 约束：完全只读（不改语料、不改切分、不参与任何特征计算或硬门）；
# 无随机性（同一输入两次运行逐位一致）；独立可导入（不依赖 exec
# 组合命名空间）；test split 归属只作展示，不改变本工具的任何行为。
#
# 口径：对语料与基准文件分别计算字节 n-gram 的 64 位多项式滚动
# 哈希（倍增折叠，uint64 环绕 = mod 2^64，与朴素逐窗口计算逐位
# 一致），把「基准 n-gram 是否出现在语料某 split」作为污染证据，
# 并把命中窗口合并成区间估计基准字节覆盖率（比 n-gram 命中数更
# 接近「多少内容被背下来」）。归一化模式（casefold + 空白折叠）
# 用于捕获大小写/空白变体；该模式下的坐标是归一化流坐标。
#
# 内存：基准文件整体载入（通常很小）；语料流会整体驻留内存
# （约等于语料字节数；用 corpus_max_bytes 限制扫描前缀来兜底）。

from __future__ import annotations

import codecs
import hashlib
import re
from pathlib import Path

import numpy as np

CONTAMINATION_SCHEMA = "smelt-isr/benchmark-contamination/v1"

#: 验证错误信息（中文，见 `validate_contamination_params` 中的 `ValueError` 抛出）
_INVALID_NGRAM_BYTES = "ngram_bytes 必须是整数"
_NGRAM_BYTES_OUT_OF_RANGE = (
    "ngram_bytes 必须落在 [{MIN_NGRAM_BYTES}, {MAX_NGRAM_BYTES}]（当前 {ngram_bytes}）"
)
_INVALID_NUMERICAL = "{name} 必须是数值"
_INVALID_FRACTION = "{name} 必须落在 [0, 1)（当前 {fraction}）"
_SUM_FRACTIONS_TOO_LARGE = "val_fraction + test_fraction 必须小于 1"
_INVALID_CHUNK_BYTES = "chunk_bytes 必须是整数"
_CHUNK_TOO_SMALL = "chunk_bytes 至少 4096 字节"
_INVALID_TOP_SPANS = "top_spans 必须是非负整数"

# 默认 n-gram 长度（字节）。64B ≈ 归一化后 10~13 个英文单词，
# 与 GPT-3 的 13-gram 词级碰撞检查同量级；更小会显著抬高自然
# 短语的基线碰撞率，解读时需结合报告里的命中密度与片段清单。
DEFAULT_NGRAM_BYTES = 64
MIN_NGRAM_BYTES = 8
MAX_NGRAM_BYTES = 4096

# 流式读取块大小（字节）。
DEFAULT_CHUNK_BYTES = 1 << 22

# 64 位多项式哈希的乘子（FNV-64 素数，奇数）。
_HASH_MULT = 0x100000001B3

_WHITESPACE_RE = re.compile(r"\s+")

# 归一化模式的跨界留置：空白串可能跨越读取块边界，必须留出
# 尾部与下一块合并后再折叠，否则边界空白会被折叠成两个空格。
_BOUNDARY_HOLDBACK = 64

# 预览截断长度（字符）。
_PREVIEW_CHARS = 160

_SPLITS = ("train", "val", "test")


def validate_contamination_options(
    *,
    ngram_bytes: int = DEFAULT_NGRAM_BYTES,
    normalize: bool = True,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    top_spans: int = 20,
    min_span_bytes: int | None = None,
    corpus_max_bytes: int | None = None,
) -> None:
    """校验污染审计参数，非法时抛出 ValueError（中文说明）。"""
    if not isinstance(ngram_bytes, int) or isinstance(ngram_bytes, bool):
        raise ValueError(_INVALID_NGRAM_BYTES)
    if not MIN_NGRAM_BYTES <= ngram_bytes <= MAX_NGRAM_BYTES:
        raise ValueError(
            _NGRAM_BYTES_OUT_OF_RANGE.format(
                ngram_bytes=ngram_bytes,
                MIN_NGRAM_BYTES=MIN_NGRAM_BYTES,
                MAX_NGRAM_BYTES=MAX_NGRAM_BYTES,
            )
        )
    for name, fraction in (
        ("val_fraction", val_fraction),
        ("test_fraction", test_fraction),
    ):
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError(_INVALID_NUMERICAL.format(name=name))
        if not 0.0 <= float(fraction) < 1.0:
            raise ValueError(_INVALID_FRACTION.format(name=name, fraction=fraction))
    if float(val_fraction) + float(test_fraction) >= 1.0:
        raise ValueError(_SUM_FRACTIONS_TOO_LARGE)
    if not isinstance(chunk_bytes, int) or isinstance(chunk_bytes, bool):
        raise ValueError(_INVALID_CHUNK_BYTES)
    if chunk_bytes < 1 << 12:
        raise ValueError(_CHUNK_TOO_SMALL)
    if not isinstance(top_spans, int) or isinstance(top_spans, bool) or top_spans < 0:
        raise ValueError(_INVALID_TOP_SPANS)
    if min_span_bytes is not None and (
        not isinstance(min_span_bytes, int)
        or isinstance(min_span_bytes, bool)
        or min_span_bytes < 1
    ):
        raise ValueError("min_span_bytes 必须是正整数或 None")
    if corpus_max_bytes is not None and (
        not isinstance(corpus_max_bytes, int)
        or isinstance(corpus_max_bytes, bool)
        or corpus_max_bytes < 1
    ):
        raise ValueError("corpus_max_bytes 必须是正整数或 None")
    if not isinstance(normalize, bool):
        raise ValueError("normalize 必须是布尔值")


def split_bounds_for_total(
    total: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, tuple[int, int]]:
    """镜像 ByteDataset 的连续前缀切分算术（exp/part_006_dataset.py）。

    n_val = int(total * val_fraction)；n_test = int(total * test_fraction)；
    train = [0, total - n_val - n_test)，val 紧随其后，test 为其余部分。
    tests 中与真实 ByteDataset 的 split_bounds 逐位对齐校验。仅当
    语料使用默认 contiguous 策略且未启用群组吸附时才与训练运行中
    的实际边界一致；群组语料的边界吸附差异见 docs/benchmark_contamination.md。
    """
    total = int(total)
    n_val = int(total * float(val_fraction))
    n_test = int(total * float(test_fraction))
    n_train = total - n_val - n_test
    val_end = n_train + n_val
    return {
        "train": (0, n_train),
        "val": (n_train, val_end),
        "test": (val_end, total),
    }


class _NormalizedStream:
    """把原始字节流增量转换为「UTF-8 解码 + casefold + 空白折叠」。

    无效 UTF-8 按 errors="replace" 变成 U+FFFD（与训练管线审计的
    解码口径一致）；空白串折叠为单个空格。跨界留置保证空白折叠
    在读取块边界处仍正确。输出是归一化流的增量字节；坐标也随之
    变为归一化流坐标（报告中已注明）。
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._pending = ""

    def feed(self, raw: bytes, final: bool = False) -> bytes:
        text = self._pending + self._decoder.decode(raw, final)
        text = _WHITESPACE_RE.sub(" ", text.casefold())
        if final:
            self._pending = ""
            return text.encode("utf-8")
        if len(text) <= _BOUNDARY_HOLDBACK:
            self._pending = text
            return b""
        emit = text[:-_BOUNDARY_HOLDBACK]
        self._pending = text[-_BOUNDARY_HOLDBACK:]
        return emit.encode("utf-8")


def ngram_hashes_block(data: np.ndarray, n: int) -> np.ndarray:
    """计算 uint8 数组中每个长度 n 窗口的 64 位多项式滚动哈希。

    返回长度 max(0, len(data) - n + 1) 的 uint64 数组，第 i 个元素
    是 data[i:i+n] 的哈希。使用「倍增折叠」：块哈希按
    W[2t][i] = W[t][i] * B^t + W[t][i+t] 逐级合并，再按 n 的二进制
    分解折叠出精确长度 n 的窗口哈希；全程 uint64 环绕（mod 2^64），
    与朴素逐窗口计算逐位一致（tests 中有对照）。
    """
    data = np.ascontiguousarray(data, dtype=np.uint8)
    total = int(data.size)
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("n 必须是正整数")
    if total < n:
        return np.empty(0, dtype=np.uint64)

    def power(exponent: int) -> np.uint64:
        return np.uint64(pow(_HASH_MULT, exponent, 1 << 64))

    blocks: list[np.ndarray] = [data.astype(np.uint64)]
    size = 1
    while size * 2 <= n:
        prev = blocks[-1]
        step = power(size)
        blocks.append(prev[:-size] * step + prev[size:])
        size *= 2

    result = blocks[-1][: total - n + 1].copy()
    offset = size
    bit = size >> 1
    while bit >= 1:
        if n & bit:
            step = power(bit)
            block = blocks[bit.bit_length() - 1]
            result = result * step + block[offset : offset + result.size]
            offset += bit
        bit >>= 1
    return result


def _read_stream_with_sha256(
    path: Path,
    normalize: bool,
    chunk_bytes: int,
    max_bytes: int | None,
) -> tuple[bytes, int, str, bool]:
    """流式读取文件，返回（哈希流字节, 原始字节数, sha256, 截断标志）。

    归一化关闭时流字节即原始字节；开启时为增量归一化后的字节。
    sha256 始终对**进入扫描的原始内容**计算（截断时只覆盖被扫描
    的前缀），与数据指纹口径一致；截断标志提醒覆盖率只反映前缀。
    """
    digest = hashlib.sha256()
    hasher = _NormalizedStream() if normalize else None
    pieces: list[bytes] = []
    raw_total = 0
    truncated = False
    with path.open("rb") as handle:
        while True:
            raw = handle.read(chunk_bytes)
            if not raw:
                break
            if max_bytes is not None and raw_total + len(raw) > max_bytes:
                raw = raw[: max(0, max_bytes - raw_total)]
                truncated = True
            if not raw:
                truncated = True
                break
            raw_total += len(raw)
            digest.update(raw)
            if hasher is not None:
                pieces.append(hasher.feed(raw))
            else:
                pieces.append(raw)
            if truncated:
                break
        if hasher is not None and not truncated:
            pieces.append(hasher.feed(b"", final=True))
    return b"".join(pieces), raw_total, digest.hexdigest(), truncated


def _merge_covered_spans(
    covered: np.ndarray,
    *,
    min_span_bytes: int,
) -> list[tuple[int, int]]:
    """从布尔覆盖掩码提取长度 ≥ min_span_bytes 的连续区间。"""
    if covered.size == 0:
        return []
    padded = np.concatenate(([False], covered.astype(bool), [False]))
    rising = np.nonzero(~padded[:-1] & padded[1:])[0]
    falling = np.nonzero(padded[:-1] & ~padded[1:])[0]
    return [
        (int(begin), int(end))
        for begin, end in zip(rising, falling, strict=False)
        if int(end) - int(begin) >= min_span_bytes
    ]


def _covered_mask_from_windows(
    window_indices: np.ndarray,
    n: int,
    stream_len: int,
) -> np.ndarray:
    """由命中的基准 n-gram 窗口下标构造字节覆盖掩码（差分数组）。"""
    mask = np.zeros(max(int(stream_len), 0), dtype=bool)
    if window_indices.size == 0 or stream_len <= 0:
        return mask
    diff = np.zeros(int(stream_len) + 1, dtype=np.int64)
    np.add.at(diff, window_indices.astype(np.int64), 1)
    ends = np.clip(window_indices.astype(np.int64) + n, 0, int(stream_len))
    np.subtract.at(diff, ends, 1)
    return np.cumsum(diff)[: int(stream_len)] > 0


def _preview_text(stream: bytes, begin: int, end: int) -> str:
    """解码命中片段用于人工核验（截断、去换行）。"""
    chunk = stream[max(0, begin) : max(0, end)]
    text = _WHITESPACE_RE.sub(" ", chunk.decode("utf-8", errors="replace"))
    text = text.strip()
    if len(text) > _PREVIEW_CHARS:
        text = text[:_PREVIEW_CHARS] + "…"
    return text


def _build_benchmark_index(
    resolved_benchmarks: list[Path],
    *,
    ngram_bytes: int,
    normalize: bool,
    chunk_bytes: int,
) -> dict[str, object]:
    """读取全部基准文件并构建「n-gram 哈希 → 唯一 id」倒排索引。

    跨基准文件边界的窗口作废（避免把两个文件的拼接当成长
    n-gram）；``bench_unique_of_sorted`` 把排序后的窗口位置映射
    到唯一 id，供命中展开。
    """
    bench_streams: list[bytes] = []
    bench_records: list[dict[str, object]] = []
    bench_boundaries = [0]
    for path in resolved_benchmarks:
        stream, raw_total, sha, _truncated = _read_stream_with_sha256(
            path, normalize, chunk_bytes, None
        )
        bench_streams.append(stream)
        bench_boundaries.append(bench_boundaries[-1] + len(stream))
        bench_records.append(
            {
                "path": str(path),
                "sha256": sha,
                "raw_bytes": int(raw_total),
                "stream_bytes": len(stream),
            }
        )
    bench_stream = b"".join(bench_streams)
    boundary_array = np.asarray(bench_boundaries, dtype=np.int64)

    window_count = max(0, len(bench_stream) - ngram_bytes + 1)
    if window_count > 0:
        bench_data = np.frombuffer(bench_stream, dtype=np.uint8)
        all_hashes = ngram_hashes_block(bench_data, ngram_bytes)
        window_start = np.arange(window_count, dtype=np.int64)
        start_file = np.searchsorted(boundary_array, window_start, side="right") - 1
        # 窗口 [s, s+n) 完整落在文件 f 内 <=> 首字节 s 与末字节 s+n-1
        # 同属 f。用排他端点 s+n 会把「恰好结束在文件边界」的窗口归给
        # 下一文件而误删（丢掉每个文件的最后一个 n-gram，污染审计
        # 假阴性）；末字节是 s+n-1。
        end_file = np.searchsorted(
            boundary_array, window_start + ngram_bytes - 1, side="right"
        ) - 1
        valid = start_file == end_file
        hashes = all_hashes[valid]
        window_file = start_file[valid]
        window_orig = window_start[valid]
    else:
        hashes = np.empty(0, dtype=np.uint64)
        window_file = np.empty(0, dtype=np.int64)
        window_orig = np.empty(0, dtype=np.int64)

    if hashes.size > 0:
        order = np.argsort(hashes, kind="stable")
        uniq_hashes, uniq_counts = np.unique(hashes[order], return_counts=True)
        bench_unique_of_sorted = np.repeat(
            np.arange(int(uniq_hashes.size), dtype=np.int64), uniq_counts
        )
    else:
        order = np.empty(0, dtype=np.int64)
        uniq_hashes = np.empty(0, dtype=np.uint64)
        uniq_counts = np.empty(0, dtype=np.int64)
        bench_unique_of_sorted = np.empty(0, dtype=np.int64)

    return {
        "stream": bench_stream,
        "records": bench_records,
        "boundaries": bench_boundaries,
        "boundary_array": boundary_array,
        "window_count": window_count,
        "hashes": hashes,
        "window_file": window_file,
        "window_orig": window_orig,
        "order": order,
        "uniq_hashes": uniq_hashes,
        "uniq_counts": uniq_counts,
        "bench_unique_of_sorted": bench_unique_of_sorted,
    }


def _scan_corpus_hits(
    corpus_path: Path,
    index: dict[str, object],
    *,
    ngram_bytes: int,
    normalize: bool,
    chunk_bytes: int,
    corpus_max_bytes: int | None,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, object]:
    """扫描语料窗口哈希并在基准索引中查询命中（按 split 归因）。

    窗口按**起点位置**归属 split（起点落在哪个区间就记哪个
    split），属诊断口径；归因使用的切分算术与 ByteDataset 一致。
    """
    uniq_hashes = index["uniq_hashes"]
    uniq_size = int(uniq_hashes.size)
    corpus_stream, corpus_raw, corpus_sha, corpus_truncated = _read_stream_with_sha256(
        corpus_path, normalize, chunk_bytes, corpus_max_bytes
    )
    bounds = split_bounds_for_total(len(corpus_stream), val_fraction, test_fraction)
    split_start = np.asarray([bounds[s][0] for s in _SPLITS], dtype=np.int64)

    corpus_data = np.frombuffer(corpus_stream, dtype=np.uint8)
    corpus_hashes = ngram_hashes_block(corpus_data, ngram_bytes)
    corpus_windows_total = int(corpus_hashes.size)
    corpus_starts = np.arange(corpus_windows_total, dtype=np.int64)

    seen_uniq_per_split: dict[str, np.ndarray] = {
        s: np.zeros(uniq_size, dtype=bool) for s in _SPLITS
    }
    corpus_windows = dict.fromkeys(_SPLITS, 0)
    corpus_hits = dict.fromkeys(_SPLITS, 0)

    if uniq_size > 0 and corpus_windows_total > 0:
        window_split = np.searchsorted(split_start, corpus_starts, side="right") - 1
        for split_index, s in enumerate(_SPLITS):
            corpus_windows[s] = int((window_split == split_index).sum())
        pos = np.searchsorted(uniq_hashes, corpus_hashes)
        pos_clipped = np.minimum(pos, uniq_size - 1)
        matched = uniq_hashes[pos_clipped] == corpus_hashes
        hit_ids = pos_clipped[matched]
        hit_splits = window_split[matched]
        for split_index, s in enumerate(_SPLITS):
            ids_s = hit_ids[hit_splits == split_index]
            corpus_hits[s] = int(ids_s.size)
            if ids_s.size > 0:
                seen_uniq_per_split[s][ids_s] = True

    return {
        "stream": corpus_stream,
        "raw_bytes": corpus_raw,
        "sha256": corpus_sha,
        "truncated": corpus_truncated,
        "bounds": bounds,
        "windows_total": corpus_windows_total,
        "windows_per_split": corpus_windows,
        "hits_per_split": corpus_hits,
        "seen_uniq_per_split": seen_uniq_per_split,
    }


def _expand_benchmark_reports(
    index: dict[str, object],
    scan: dict[str, object],
    *,
    ngram_bytes: int,
    top_spans: int,
    min_span_bytes: int,
) -> tuple[list[dict[str, object]], int, int]:
    """按基准 × split 展开命中：计数、覆盖率与人工核验片段。

    返回（逐基准报告列表，train 侧覆盖字节合计，train 侧基准流
    字节合计）。
    """
    bench_unique_of_sorted = index["bench_unique_of_sorted"]
    boundaries = index["boundaries"]
    bench_stream = index["stream"]
    records = index["records"]
    order = index["order"]
    file_of_sorted = index["window_file"][order] if order.size > 0 else index["window_file"]
    orig_of_sorted = index["window_orig"][order] if order.size > 0 else index["window_orig"]
    seen_uniq_per_split = scan["seen_uniq_per_split"]
    corpus_windows = scan["windows_per_split"]
    corpus_hits = scan["hits_per_split"]

    per_benchmark: list[dict[str, object]] = []
    total_train_covered = 0
    total_train_stream = 0
    for file_index, record in enumerate(records):
        file_mask = file_of_sorted == file_index
        file_ngrams = int(file_mask.sum())
        file_begin = boundaries[file_index]
        file_end = boundaries[file_index + 1]
        splits_report: dict[str, object] = {}
        spans_out: list[dict[str, object]] = []
        for s in _SPLITS:
            base_report: dict[str, object] = {
                "corpus_windows_total": corpus_windows[s],
                "corpus_windows_matched": corpus_hits[s],
                "corpus_hit_density": round(corpus_hits[s] / max(corpus_windows[s], 1), 10),
            }
            seen_ids = np.nonzero(seen_uniq_per_split[s])[0]
            if file_ngrams == 0 or seen_ids.size == 0:
                base_report.update(
                    {
                        "ngrams_matched": 0,
                        "ngrams_matched_fraction": 0.0,
                        "unique_ngrams_matched": 0,
                        "benchmark_bytes_covered": 0,
                        "benchmark_bytes_covered_fraction": 0.0,
                    }
                )
                splits_report[s] = base_report
                continue
            member = file_mask & np.isin(bench_unique_of_sorted, seen_ids)
            matched_positions = np.nonzero(member)[0]
            matched_windows = orig_of_sorted[matched_positions]
            unique_matched = int(np.unique(bench_unique_of_sorted[matched_positions]).size)
            covered = _covered_mask_from_windows(matched_windows, ngram_bytes, len(bench_stream))[
                file_begin:file_end
            ]
            covered_bytes = int(covered.sum())
            spans = _merge_covered_spans(covered, min_span_bytes=min_span_bytes)
            spans.sort(key=lambda span: span[1] - span[0], reverse=True)
            if s == "train" and top_spans > 0:
                spans_out = [
                    {
                        "begin": begin,
                        "end": end,
                        "length": end - begin,
                        "preview": _preview_text(
                            bench_stream, file_begin + begin, file_begin + end
                        ),
                    }
                    for begin, end in spans[:top_spans]
                ]
            base_report.update(
                {
                    "ngrams_matched": int(matched_windows.size),
                    "ngrams_matched_fraction": round(
                        matched_windows.size / max(file_ngrams, 1), 10
                    ),
                    "unique_ngrams_matched": unique_matched,
                    "benchmark_bytes_covered": covered_bytes,
                    "benchmark_bytes_covered_fraction": round(
                        covered_bytes / max(int(record["stream_bytes"]), 1), 10
                    ),
                }
            )
            splits_report[s] = base_report
        train_report = splits_report["train"]
        total_train_covered += int(train_report["benchmark_bytes_covered"])
        total_train_stream += int(record["stream_bytes"])
        per_benchmark.append(
            {
                "path": record["path"],
                "sha256": record["sha256"],
                "raw_bytes": record["raw_bytes"],
                "stream_bytes": record["stream_bytes"],
                "ngrams_total": file_ngrams,
                "splits": splits_report,
                "train_covered_spans": spans_out,
            }
        )
    return per_benchmark, total_train_covered, total_train_stream


def audit_benchmark_contamination(
    corpus_path: str | Path,
    benchmark_paths: list[str | Path],
    *,
    ngram_bytes: int = DEFAULT_NGRAM_BYTES,
    normalize: bool = True,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    top_spans: int = 20,
    min_span_bytes: int | None = None,
    corpus_max_bytes: int | None = None,
) -> dict[str, object]:
    """对外部基准文件与训练语料做 n-gram 污染审计（完全只读）。

    流程：
    1. 读取全部基准文件（整体载入），构建「n-gram 哈希 → 唯一 id」
       的倒排索引；跨越基准文件边界的窗口作废（避免把两个文件的
       拼接当成长 n-gram）；
    2. 计算语料的全部窗口哈希，在索引中查询命中，并按语料 split
       （连续前缀切分算术，见 ``split_bounds_for_total``）归因；
    3. 汇总每个基准 × 每个 split 的 n-gram 命中数、唯一命中数与
       基准字节覆盖率（命中窗口合并后的覆盖比例），提取最长命中
       片段供人工核验。

    返回 schema ``smelt-isr/benchmark-contamination/v1`` 的报告，
    可整体 JSON 序列化、随数据准备材料归档。本审计不改变任何
    训练行为，也不替代跨 split 泄露硬门（那由训练入口负责）；
    它回答的是另一个问题：**外部**评测内容有没有混进语料。
    """
    validate_contamination_options(
        ngram_bytes=ngram_bytes,
        normalize=normalize,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        chunk_bytes=chunk_bytes,
        top_spans=top_spans,
        min_span_bytes=min_span_bytes,
        corpus_max_bytes=corpus_max_bytes,
    )
    if not benchmark_paths:
        raise ValueError("至少提供一个基准文件")
    corpus_path = Path(corpus_path)
    if not corpus_path.is_file():
        raise ValueError(f"语料文件不存在：{corpus_path}")
    resolved_benchmarks = [Path(p) for p in benchmark_paths]
    for path in resolved_benchmarks:
        if not path.is_file():
            raise ValueError(f"基准文件不存在：{path}")
    if min_span_bytes is None:
        min_span_bytes = ngram_bytes

    index = _build_benchmark_index(
        resolved_benchmarks,
        ngram_bytes=ngram_bytes,
        normalize=normalize,
        chunk_bytes=chunk_bytes,
    )
    scan = _scan_corpus_hits(
        corpus_path,
        index,
        ngram_bytes=ngram_bytes,
        normalize=normalize,
        chunk_bytes=chunk_bytes,
        corpus_max_bytes=corpus_max_bytes,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )
    per_benchmark, total_train_covered, total_train_stream = _expand_benchmark_reports(
        index,
        scan,
        ngram_bytes=ngram_bytes,
        top_spans=int(top_spans),
        min_span_bytes=int(min_span_bytes),
    )

    warnings: list[str] = []
    overall_train_fraction = total_train_covered / max(total_train_stream, 1)
    if total_train_stream > 0 and overall_train_fraction > 0.01:
        warnings.append(
            f"train 侧基准字节覆盖率 {overall_train_fraction:.2%} 超过 1%："
            "训练语料很可能包含基准内容，泛化结论不能声称「基准未污染」"
        )
    elif total_train_stream > 0 and overall_train_fraction > 0.0:
        warnings.append(
            f"train 侧存在基准命中（覆盖率 {overall_train_fraction:.2%}）："
            "请结合 train_covered_spans 逐条人工核验是确有内容重合还是高频短语"
        )
    if scan["truncated"]:
        warnings.append("语料按 corpus_max_bytes 截断：覆盖率只反映被扫描前缀，不能作为全语料结论")
    if normalize:
        warnings.append(
            "归一化模式开启：坐标是 casefold+空白折叠后的归一化流坐标，与原始文件字节坐标不一致"
        )
    if int(index["window_count"]) == 0:
        warnings.append("基准内容短于一个 n-gram，无法产生命中证据")

    bounds = scan["bounds"]
    return {
        "schema": CONTAMINATION_SCHEMA,
        "available": True,
        "parameters": {
            "ngram_bytes": int(ngram_bytes),
            "normalize": bool(normalize),
            "val_fraction": float(val_fraction),
            "test_fraction": float(test_fraction),
            "chunk_bytes": int(chunk_bytes),
            "top_spans": int(top_spans),
            "min_span_bytes": int(min_span_bytes),
            "corpus_max_bytes": (None if corpus_max_bytes is None else int(corpus_max_bytes)),
        },
        "corpus": {
            "path": str(corpus_path),
            "sha256": scan["sha256"],
            "raw_bytes": int(scan["raw_bytes"]),
            "stream_bytes": len(scan["stream"]),
            "truncated": bool(scan["truncated"]),
            "split_bounds": {s: [int(bounds[s][0]), int(bounds[s][1])] for s in _SPLITS},
            "windows_total": int(scan["windows_total"]),
        },
        "benchmarks": index["records"],
        "per_benchmark": per_benchmark,
        "overall": {
            "train_bytes_covered": int(total_train_covered),
            "train_stream_bytes": int(total_train_stream),
            "train_bytes_covered_fraction": round(overall_train_fraction, 10),
        },
        "warnings": warnings,
    }


def format_contamination_summary(report: dict[str, object]) -> list[str]:
    """把污染审计报告渲染成控制台可读行（与 --compare 报告同风格）。"""
    lines: list[str] = []
    if not report.get("available", False):
        reason = report.get("reason", "未知原因")
        lines.append(f"[contamination] 审计不可用：{reason}")
        return lines
    params = report.get("parameters", {})
    corpus = report.get("corpus", {})
    overall = report.get("overall", {})
    lines.append(
        "[contamination] 外部基准污染审计"
        f"（ngram={params.get('ngram_bytes')}B, "
        f"normalize={'on' if params.get('normalize') else 'off'}）"
    )
    lines.append(
        f"[contamination] 语料 {corpus.get('path')} "
        f"sha256={str(corpus.get('sha256'))[:16]}… "
        f"({int(corpus.get('raw_bytes', 0)) / 1e6:.2f} MB 原始 / "
        f"{int(corpus.get('stream_bytes', 0)) / 1e6:.2f} MB 流)"
    )
    for entry in report.get("per_benchmark", []):
        train = entry.get("splits", {}).get("train", {})
        matched = train.get("ngrams_matched", 0)
        total = entry.get("ngrams_total", 0)
        covered = train.get("benchmark_bytes_covered_fraction", 0.0)
        spans = entry.get("train_covered_spans", [])
        lines.append(
            f"[contamination] {entry.get('path')}: train 命中 "
            f"{matched}/{total} n-gram；基准字节覆盖 {covered:.4%}"
            f"（{len(spans)} 个 ≥min-span 片段）"
        )
        for span in spans[:5]:
            preview = str(span.get("preview", ""))[:80]
            lines.append(f"[contamination]   span[{span.get('begin')}:{span.get('end')}] {preview}")
    lines.append(
        "[contamination] train 侧基准字节覆盖率合计 "
        f"{overall.get('train_bytes_covered_fraction', 0.0):.4%}"
    )
    for warning in report.get("warnings", []):
        lines.append(f"[contamination] [warn] {warning}")
    return lines
