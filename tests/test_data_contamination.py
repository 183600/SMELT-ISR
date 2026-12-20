"""外部基准污染审计（exp.analysis.contamination）的回归测试。

覆盖：
- 倍增折叠窗口哈希与朴素逐窗口计算逐位一致（多尺寸 / 边界）；
- split 切分算术与真实 ByteDataset 逐位对齐；
- 合成语料中植入基准内容后命中归因正确（train/val/test）；
- 归一化模式捕获大小写/空白变体；未归一化时不误报；
- 空基准、超短基准、多基准归属、截断扫描等边界；
- 报告 JSON 可序列化且两次运行逐位一致（无随机性）。
"""

from tests._core_support import *
from tests._core_support import _load_experiment

import hashlib
import json

from exp.analysis.contamination import (
    CONTAMINATION_SCHEMA,
    DEFAULT_NGRAM_BYTES,
    audit_benchmark_contamination,
    format_contamination_summary,
    ngram_hashes_block,
    split_bounds_for_total,
    validate_contamination_options,
)

_HASH_MULT = 0x100000001B3
_UINT64_MASK = (1 << 64) - 1


def _naive_window_hashes(data: bytes, n: int) -> list[int]:
    """朴素逐窗口多项式哈希（对照基准实现）。"""
    out = []
    for i in range(max(0, len(data) - n + 1)):
        value = 0
        for j in range(n):
            value = (value * _HASH_MULT + data[i + j]) & _UINT64_MASK
        out.append(value)
    return out


def _pseudo_text(tag: str, size: int, alphabet: str) -> bytes:
    """确定性伪随机文本（指定字母表，避免跨用例意外碰撞）。"""
    out = bytearray()
    counter = 0
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        for value in raw:
            out.append(ord(alphabet[value % len(alphabet)]))
        counter += 1
    return bytes(out[:size])


class NgramHashTests(unittest.TestCase):
    """倍增折叠哈希与朴素实现的逐位一致性。"""

    def test_matches_naive_reference_for_many_sizes(self):
        rng = np.random.default_rng(20261217)
        for n in (1, 7, 8, 13, 31, 64, 100):
            for total in (n - 1, n, n + 1, n + 5, 1023, 4096):
                data = rng.integers(0, 256, size=total, dtype=np.uint8)
                fast = ngram_hashes_block(data, n)
                slow = _naive_window_hashes(bytes(data), n)
                self.assertEqual(
                    [int(v) for v in fast],
                    slow,
                    msg=f"n={n} total={total}",
                )

    def test_rejects_invalid_n(self):
        data = np.zeros(16, dtype=np.uint8)
        with self.assertRaises(ValueError):
            ngram_hashes_block(data, 0)
        with self.assertRaises(ValueError):
            ngram_hashes_block(data, -3)
        with self.assertRaises(ValueError):
            ngram_hashes_block(data, True)


class SplitBoundsTests(unittest.TestCase):
    """split 切分算术必须与真实 ByteDataset 逐位一致。"""

    def _corpus_file(self, directory: str, size: int) -> str:
        path = Path(directory) / "corpus.txt"
        path.write_bytes(_pseudo_text("bounds", size, "abcdefghij"))
        return str(path)

    def test_mirrors_byte_dataset_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            for size, val_f, test_f in (
                (50_003, 0.05, 0.05),
                (37_777, 0.07, 0.03),
                (12_345, 0.10, 0.0),
                (8_191, 0.02, 0.10),
                (4_099, 0.5, 0.25),
            ):
                path = self._corpus_file(tmp, size)
                dataset = experiment.ByteDataset(
                    path,
                    seq_len=64,
                    val_fraction=val_f,
                    test_fraction=test_f,
                )
                expected = {split: list(bounds) for split, bounds in dataset.split_bounds.items()}
                derived = split_bounds_for_total(size, val_f, test_f)
                self.assertEqual(
                    {k: list(v) for k, v in derived.items()},
                    expected,
                    msg=f"size={size} val={val_f} test={test_f}",
                )

    def test_empty_test_split_kept_in_bounds(self):
        derived = split_bounds_for_total(1000, 0.1, 0.0)
        self.assertEqual(derived["train"], (0, 900))
        self.assertEqual(derived["val"], (900, 1000))
        self.assertEqual(derived["test"], (1000, 1000))


class PlantedContaminationTests(unittest.TestCase):
    """合成语料中植入基准内容的命中与归因。"""

    MARKER = "QWZXVKPLANTEDMARKER928173645 " * 6

    def _write(self, directory: str, name: str, payload: bytes) -> str:
        path = Path(directory) / name
        path.write_bytes(payload)
        return str(path)

    def test_planted_marker_in_train_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            filler = _pseudo_text("filler", 60_000, "abcdefghij")
            marker = self.MARKER.encode("ascii")
            # 植入位置放在 train 区间内（前 10%）。
            planted = filler[:3_000] + marker + filler[3_000 + len(marker) :]
            corpus = self._write(tmp, "corpus.txt", planted)
            benchmark = self._write(
                tmp, "bench.txt", marker + _pseudo_text("bench", 5_000, "klmnopqrst")
            )
            report = audit_benchmark_contamination(
                corpus,
                [benchmark],
                ngram_bytes=32,
                normalize=False,
            )
            entry = report["per_benchmark"][0]
            train = entry["splits"]["train"]
            self.assertGreater(train["ngrams_matched"], 0)
            self.assertGreater(train["benchmark_bytes_covered"], 0)
            self.assertGreater(train["unique_ngrams_matched"], 0)
            self.assertEqual(entry["splits"]["val"]["ngrams_matched"], 0)
            self.assertEqual(entry["splits"]["test"]["ngrams_matched"], 0)
            self.assertGreater(report["overall"]["train_bytes_covered_fraction"], 0.0)
            self.assertTrue(entry["train_covered_spans"])
            preview = " ".join(span["preview"] for span in entry["train_covered_spans"])
            self.assertIn("PLANTEDMARKER", preview)

    def test_planted_marker_in_test_region_attributed_to_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            filler = _pseudo_text("filler2", 60_000, "abcdefghij")
            marker = self.MARKER.encode("ascii")
            # 60_000 × 5% = 3_000：train=[0,54000)，val=[54000,57000)，
            # test=[57000,60000)。59_000 处的标记应整体落在 test。
            planted = filler[:59_000] + marker + filler[59_000 + len(marker) :]
            corpus = self._write(tmp, "corpus.txt", planted)
            benchmark = self._write(tmp, "bench.txt", marker)
            report = audit_benchmark_contamination(
                corpus,
                [benchmark],
                ngram_bytes=32,
                normalize=False,
            )
            entry = report["per_benchmark"][0]
            self.assertEqual(entry["splits"]["train"]["ngrams_matched"], 0)
            self.assertEqual(entry["splits"]["val"]["ngrams_matched"], 0)
            self.assertGreater(entry["splits"]["test"]["ngrams_matched"], 0)
            self.assertGreater(entry["splits"]["test"]["corpus_windows_matched"], 0)

    def test_clean_corpus_has_no_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write(tmp, "corpus.txt", _pseudo_text("clean-corpus", 40_000, "abcde"))
            benchmark = self._write(tmp, "bench.txt", _pseudo_text("clean-bench", 8_000, "fghij"))
            report = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=False
            )
            entry = report["per_benchmark"][0]
            for split in ("train", "val", "test"):
                self.assertEqual(entry["splits"][split]["ngrams_matched"], 0)
                self.assertEqual(entry["splits"][split]["benchmark_bytes_covered"], 0)
            self.assertEqual(report["overall"]["train_bytes_covered_fraction"], 0.0)

    def test_normalization_catches_case_and_whitespace_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = "The   Quick\tBrown FOX jumps Over 42 Lazy DOGS. "
            corpus = self._write(
                tmp,
                "corpus.txt",
                _pseudo_text("norm-corpus", 40_000, "abcdefghij")
                + marker.lower().encode("ascii")
                + _pseudo_text("norm-corpus", 40_000, "abcdefghij"),
            )
            benchmark = self._write(tmp, "bench.txt", marker.encode("ascii"))
            normalized = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=True
            )
            train = normalized["per_benchmark"][0]["splits"]["train"]
            self.assertGreater(train["ngrams_matched"], 0)
            raw = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=False
            )
            raw_train = raw["per_benchmark"][0]["splits"]["train"]
            self.assertEqual(raw_train["ngrams_matched"], 0)

    def test_multiple_benchmarks_attributed_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker_a = "PLANTTARGETALPHA777 " * 8
            marker_b = "PLANTTARGETBETA888 " * 8
            filler = _pseudo_text("multi", 60_000, "abcdefghij")
            corpus = self._write(
                tmp,
                "corpus.txt",
                filler[:5_000] + marker_a.encode() + filler[5_000:],
            )
            bench_a = self._write(tmp, "bench_a.txt", marker_a.encode())
            bench_b = self._write(tmp, "bench_b.txt", marker_b.encode())
            report = audit_benchmark_contamination(
                corpus, [bench_a, bench_b], ngram_bytes=32, normalize=False
            )
            by_name = {Path(e["path"]).name: e for e in report["per_benchmark"]}
            self.assertGreater(by_name["bench_a.txt"]["splits"]["train"]["ngrams_matched"], 0)
            self.assertEqual(by_name["bench_b.txt"]["splits"]["train"]["ngrams_matched"], 0)

    def test_determinism_and_json_serializable(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write(tmp, "corpus.txt", _pseudo_text("det", 20_000, "abcdefghij"))
            benchmark = self._write(tmp, "bench.txt", _pseudo_text("det-bench", 3_000, "fghij"))
            first = audit_benchmark_contamination(corpus, [benchmark], ngram_bytes=32)
            second = audit_benchmark_contamination(corpus, [benchmark], ngram_bytes=32)
            self.assertEqual(
                json.dumps(first, sort_keys=True),
                json.dumps(second, sort_keys=True),
            )
            json.dumps(first, sort_keys=True)  # 可序列化（不抛错）
            self.assertEqual(first["schema"], CONTAMINATION_SCHEMA)


class ContaminationEdgeCaseTests(unittest.TestCase):
    """边界条件与参数校验。"""

    def _write(self, directory: str, name: str, payload: bytes) -> str:
        path = Path(directory) / name
        path.write_bytes(payload)
        return str(path)

    def test_empty_benchmark_reports_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write(tmp, "corpus.txt", _pseudo_text("edge", 10_000, "abcdefghij"))
            benchmark = self._write(tmp, "bench.txt", b"")
            report = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=False
            )
            self.assertFalse(report["per_benchmark"][0]["ngrams_total"])
            self.assertTrue(any("短于一个 n-gram" in w for w in report["warnings"]))

    def test_benchmark_shorter_than_ngram(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write(tmp, "corpus.txt", _pseudo_text("edge2", 10_000, "abcdefghij"))
            benchmark = self._write(tmp, "bench.txt", b"too short")
            report = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=False
            )
            self.assertEqual(report["per_benchmark"][0]["ngrams_total"], 0)

    def test_corpus_shorter_than_ngram_has_no_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write(tmp, "corpus.txt", b"tiny")
            benchmark = self._write(
                tmp,
                "bench.txt",
                _pseudo_text("edge3", 2_000, "fghij"),
            )
            report = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=False
            )
            self.assertEqual(report["corpus"]["windows_total"], 0)
            for split in ("train", "val", "test"):
                self.assertEqual(
                    report["per_benchmark"][0]["splits"][split]["corpus_windows_matched"],
                    0,
                )

    def test_truncated_scan_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            filler = _pseudo_text("trunc", 40_000, "abcdefghij")
            marker = "TRUNCPLANTMARKER555 " * 8
            corpus = self._write(tmp, "corpus.txt", filler + marker.encode() + filler)
            benchmark = self._write(tmp, "bench.txt", marker.encode())
            report = audit_benchmark_contamination(
                corpus,
                [benchmark],
                ngram_bytes=32,
                normalize=False,
                corpus_max_bytes=20_000,
            )
            self.assertTrue(report["corpus"]["truncated"])
            self.assertTrue(any("截断" in w for w in report["warnings"]))
            self.assertEqual(
                report["per_benchmark"][0]["splits"]["train"]["ngrams_matched"],
                0,
            )

    def test_summary_lines_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write(tmp, "corpus.txt", _pseudo_text("sum", 10_000, "abcdefghij"))
            benchmark = self._write(tmp, "bench.txt", _pseudo_text("sum-bench", 2_000, "fghij"))
            report = audit_benchmark_contamination(
                corpus, [benchmark], ngram_bytes=32, normalize=False
            )
            lines = format_contamination_summary(report)
            self.assertTrue(any("[contamination]" in line for line in lines))
            self.assertTrue(any("train 侧基准字节覆盖率合计" in line for line in lines))

    def test_missing_files_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            audit_benchmark_contamination(Path(tmp) / "missing.txt", [Path(tmp) / "b.txt"])

    def test_validate_options_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            validate_contamination_options(ngram_bytes=4)
        with self.assertRaises(ValueError):
            validate_contamination_options(ngram_bytes=99999)
        with self.assertRaises(ValueError):
            validate_contamination_options(val_fraction=1.0)
        with self.assertRaises(ValueError):
            validate_contamination_options(val_fraction=0.6, test_fraction=0.5)
        with self.assertRaises(ValueError):
            validate_contamination_options(chunk_bytes=16)
        with self.assertRaises(ValueError):
            validate_contamination_options(top_spans=-1)
        with self.assertRaises(ValueError):
            validate_contamination_options(min_span_bytes=0)
        with self.assertRaises(ValueError):
            validate_contamination_options(corpus_max_bytes=0)


class ContaminationRealPipelineTests(unittest.TestCase):
    """与真实数据管线协同：ByteDataset + audit_data_splits 的证据联动。"""

    def test_train_region_windows_align_with_dataset_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_bytes(_pseudo_text("pipe", 30_000, "abcdefghij"))
            dataset = experiment.ByteDataset(
                str(corpus),
                seq_len=64,
                val_fraction=0.05,
                test_fraction=0.05,
            )
            bounds = split_bounds_for_total(corpus.stat().st_size, 0.05, 0.05)
            self.assertEqual(dataset.split_bounds["train"], bounds["train"])
            self.assertEqual(dataset.split_bounds["val"], bounds["val"])
            self.assertEqual(dataset.split_bounds["test"], bounds["test"])
            # 窗口按起点位置归属 split：起点落在 train 区间内的
            # 窗口数 = train 字节数（起点 0..n_train-1）。
            report = audit_benchmark_contamination(
                str(corpus),
                [str(corpus)],
                ngram_bytes=DEFAULT_NGRAM_BYTES,
                normalize=False,
            )
            train = report["per_benchmark"][0]["splits"]["train"]
            expected_windows = max(0, bounds["train"][1] - bounds["train"][0])
            self.assertEqual(train["corpus_windows_total"], expected_windows)


if __name__ == "__main__":
    unittest.main()
