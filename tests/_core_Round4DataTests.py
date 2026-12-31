"""Round 4 数据管线审计（2026-12-31）确认缺陷的回归测试。

覆盖 T2 数据审计报告的三项发现与一处统计基线接线修复：

- T4-F1：训练期 ``audit_data_splits(include_test=False)`` 与
  ``build_data_processing_record`` 不得读取/统计 test 内容；
  ``split_representativeness`` 默认只含 train/val，只有显式
  ``include_test=True``（最终 test 解封/记录）才纳入 test；
- T4-F2：数据质量评分卡的 ``duplication`` 维度必须纳入训练侧
  ``near_duplicates``（train↔eval / train 内部近重复），
  ``overall_passed`` 与 ``scorecard_verdict`` 不再把已有近重复
  warning 的语料判为「所有子维度达标」；
- T4-F3：重切分敏感性审计在所有重切分都被丢弃时必须显式
  ``available=False`` + ``reason``，不能返回 ``available=True`` +
  空 ``summary``。
"""

import json
import random
import tempfile
import unittest
from pathlib import Path

from _core_support import *

from exp.analysis.split_representativeness import assess_split_representativeness


def _iid(seed: int, size: int, alphabet: bytes = b"abcdefghijklmnopqrstuvwxyz") -> bytes:
    rng = random.Random(seed)
    return bytes(rng.choice(alphabet) for _ in range(size))


def _near_variant(raw: bytes) -> bytes:
    """与 raw 近似但不含 17B 相同窗口 / 32B 相同分块的变体。

    每 16 字节改 1 字节：最长相同连续段 15B（小于 seq_len+1=17），
    6B shingle 的 Jaccard 约 0.45，可被 near_duplicate_audit 以 0.4
    阈值命中，同时不触发窗口签名/内容定义分块泄露。
    """
    data = bytearray(raw)
    for position in range(16, len(data), 16):
        data[position] = 97 + ((data[position] - 97 + 1) % 4)
    # 同时改末尾字节：否则末尾 15B 相同 + 分隔符 + 下一群组首字节
    # 可能凑成一个相同的 17B 窗口（跨群组边界），触发窗口级泄露告警。
    data[-1] = 97 + ((data[-1] - 97 + 1) % 4)
    return bytes(data)


def _corpus_with_near_duplicate(tmp: str) -> Path:
    """构造 train 含 val 近重复群组、其余证据干净的群组语料。"""
    path = Path(tmp) / "near_dup_corpus.bin"
    base_docs = [_iid(3000 + index, 800, b"abcd") for index in range(45)]
    train_docs = [_near_variant(base_docs[0]), *base_docs[1:25]]
    val_docs = [*base_docs[25:35], base_docs[0]]
    test_docs = base_docs[35:40]
    path.write_bytes(b"\n".join(train_docs + val_docs + test_docs) + b"\n")
    return path


class Round4TrainingTestSealingTests(unittest.TestCase):
    """T4-F1：训练期 data_processing / split_representativeness 不触碰 test。"""

    @classmethod
    def _datasets(self, tmp: str):
        # train/val 完全相同，仅原始 test 区域不同；群组大小一致，
        # 吸附后的 split 边界完全一致。
        train_docs = [_iid(100 + index, 1500) for index in range(28)]
        val_docs = [_iid(200 + index, 1500) for index in range(8)]
        test_a = [_iid(300 + index, 1500) for index in range(4)]
        test_b = [bytes([65 + (index % 26)]) * 1500 for index in range(4)]
        path_a = Path(tmp) / "corpus_a.bin"
        path_b = Path(tmp) / "corpus_b.bin"
        path_a.write_bytes(b"\n".join(train_docs + val_docs + test_a) + b"\n")
        path_b.write_bytes(b"\n".join(train_docs + val_docs + test_b) + b"\n")
        kwargs = {
            "seq_len": 16,
            "val_fraction": 0.2,
            "test_fraction": 0.1,
            "group_separator": b"\n",
        }
        return (
            experiment.ByteDataset(str(path_a), **kwargs),
            experiment.ByteDataset(str(path_b), **kwargs),
        )

    def test_training_audit_processing_does_not_depend_on_test_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_a, dataset_b = self._datasets(tmp)
            self.assertTrue(dataset_a.has_test)
            self.assertEqual(dataset_a.split_bounds, dataset_b.split_bounds)
            audit_a = experiment.audit_data_splits(dataset_a, include_test=False)
            audit_b = experiment.audit_data_splits(dataset_b, include_test=False)
        # 顶层审计仍只含 train/val。
        self.assertEqual(sorted(audit_a["splits"]), ["train", "val"])
        # data_processing 内嵌的代表性段同样只统计 train/val。
        rep_a = audit_a["data_processing"]["split_representativeness"]
        rep_b = audit_b["data_processing"]["split_representativeness"]
        self.assertEqual(set(rep_a["results"]), {"val"})
        self.assertEqual(set(rep_b["results"]), {"val"})
        # 只改 test 字节不应改变训练期 data_processing 的代表性统计。
        self.assertEqual(rep_a, rep_b)

    def test_build_data_processing_record_and_section_honour_include_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, _dataset_b = self._datasets(tmp)
            sealed = experiment.build_data_processing_record(dataset)
            self.assertNotIn("test", sealed["split_representativeness"]["results"])
            self.assertIn("val", sealed["split_representativeness"]["results"])

            unsealed = experiment.build_data_processing_record(dataset, include_test=True)
            self.assertIn("test", unsealed["split_representativeness"]["results"])
            self.assertIn("val", unsealed["split_representativeness"]["results"])

            section_default = experiment._build_split_representativeness_section(dataset)
            self.assertNotIn("test", section_default["results"])
            section_unsealed = experiment._build_split_representativeness_section(
                dataset, include_test=True
            )
            self.assertIn("test", section_unsealed["results"])

    def test_unsealed_audit_includes_test_and_matches_direct_assessment(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, _dataset_b = self._datasets(tmp)
            audit = experiment.audit_data_splits(dataset, include_test=True)
            direct = assess_split_representativeness(dataset, include_test=True)
        results = audit["data_processing"]["split_representativeness"]["results"]
        self.assertIn("test", results)
        self.assertEqual(results["test"], direct["results"]["test"])
        # 解封审计的顶层 splits 也包含 test（原有契约不回归）。
        self.assertIn("test", audit["splits"])


class Round4ScorecardTrainNearDuplicateTests(unittest.TestCase):
    """T4-F2：评分卡重复维度必须纳入训练侧 near_duplicates。"""

    @staticmethod
    def _report() -> dict:
        return {
            "splits": {
                "train": {
                    "bytes": 10000,
                    "fraction": 0.8,
                    "nominal_fraction": 0.8,
                    "invalid_tokens": 0,
                    "utf8_replacements": 0,
                    "nul_bytes": 0,
                    "top_bytes": [[0, 0.05]],
                },
                "val": {
                    "bytes": 2000,
                    "fraction": 0.2,
                    "nominal_fraction": 0.2,
                    "invalid_tokens": 0,
                    "utf8_replacements": 0,
                    "nul_bytes": 0,
                    "top_bytes": [[0, 0.05]],
                },
            },
            "distribution_shift": {"train_val": 0.02},
            "distribution_shift_bigram": {"train_val": 0.02},
            "distribution_shift_conditional": {"train_val": 0.02},
            "temporal_boundary_shift": {"pairs": {}},
            "unseen_transition_share": {"train_val": 0.0},
            "leakage_scan_coverage": {"exhaustive": True},
            "content_chunks": {"cross_split": {}},
            "near_duplicates": {"groups_flagged": 0, "include_test": False},
            "evaluation_near_duplicates": {"per_split": {}, "cross_split": {}},
            "degenerate_runs": {"runs": 0, "degenerate_bytes": 0},
            "val_label_noise": {"has_label_noise": False},
            "groups": {"content_health": {"degenerate_groups": 0}},
            "warnings": [],
            "violations": [],
            "leakage_violations": [],
            "evaluation_violations": [],
        }

    def test_clean_report_with_zero_near_duplicate_flags_still_passes(self):
        card = experiment.build_data_quality_scorecard(self._report())
        duplication = next(d for d in card["dimensions"] if d["name"] == "duplication")
        self.assertTrue(duplication["passed"])
        self.assertEqual(duplication["score"], 100.0)
        self.assertTrue(card["overall_passed"])
        self.assertTrue(experiment.scorecard_verdict(card)[0])

    def test_train_near_duplicate_flags_fail_duplication_and_overall(self):
        report = self._report()
        report["near_duplicates"] = {
            "groups_flagged": 2,
            "flagged_duplicate_of": {"val": 1, "test": 0, "train": 1},
        }
        card = experiment.build_data_quality_scorecard(report)
        duplication = next(d for d in card["dimensions"] if d["name"] == "duplication")
        self.assertFalse(duplication["passed"])
        self.assertLess(duplication["score"], 100.0)
        joined = " ".join(duplication["reasons"])
        self.assertIn("训练集近重复", joined)
        self.assertIn("val=1", joined)
        self.assertIn("train=1", joined)
        self.assertFalse(card["overall_passed"])
        self.assertLess(card["overall_score"], 100.0)
        # 近重复是提示性证据（非硬门违规）：hard_gate_violations 保持 0，
        # 但 overall_passed/verdict 仍必须因维度未通过而不通过。
        self.assertEqual(card["hard_gate_violations"], 0)
        passed, text = experiment.scorecard_verdict(card)
        self.assertFalse(passed)
        self.assertNotIn("所有子维度达标", text)
        self.assertTrue(any("重复" in item for item in card["recommendations"]))

    def test_real_audit_near_duplicate_is_not_reported_as_passing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _corpus_with_near_duplicate(tmp)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.16,
                test_fraction=0.08,
                group_separator=b"\n",
                near_duplicate_audit=True,
                near_duplicate_threshold=0.4,
                near_duplicate_shingle_bytes=6,
            )
            audit = experiment.audit_data_splits(dataset, include_test=False)
        self.assertGreaterEqual(audit["near_duplicates"]["groups_flagged"], 1)
        self.assertEqual(audit["leakage_violations"], [])
        self.assertEqual(audit["evaluation_violations"], [])
        card = audit["data_quality_scorecard"]
        duplication = next(d for d in card["dimensions"] if d["name"] == "duplication")
        self.assertFalse(duplication["passed"])
        self.assertTrue(any("训练集近重复" in reason for reason in duplication["reasons"]))
        self.assertFalse(card["overall_passed"])
        self.assertFalse(experiment.scorecard_verdict(card)[0])
        # 审计 warnings 与评分卡理由一致（不再出现「有 warning 但 100 分通过」）。
        self.assertTrue(any("近重复" in item for item in audit["warnings"]))


class Round4ResplitAllDiscardedTests(unittest.TestCase):
    """T4-F3：全部重切分被丢弃时不可报 available=True + 空 summary。"""

    @staticmethod
    def _discard_corpus(tmp: str) -> Path:
        rng = random.Random(1)
        docs = [bytes(rng.randrange(97, 123) for _ in range(size)) for size in (200, 100, 100, 100)]
        path = Path(tmp) / "discard_resplit.bin"
        path.write_bytes(b"\n".join(docs) + b"\n")
        return path

    def test_all_discarded_is_unavailable_with_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._discard_corpus(tmp)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.05,
                test_fraction=0.05,
                group_separator=b"\n",
            )
            section = experiment.build_resplit_sensitivity(dataset, count=12, seed=7)
        self.assertFalse(section["available"])
        self.assertEqual(section["count_requested"], 12)
        self.assertEqual(section["count_used"], 0)
        self.assertEqual(section["discarded"], 12)
        self.assertIn("reason", section)
        self.assertIn("丢弃", section["reason"])
        self.assertTrue(section["warnings"])
        # 不应留下 available=True + 空 summary 的旧口径。
        self.assertNotIn("summary", section)
        self.assertNotIn("resplits", section)
        json.dumps(section, ensure_ascii=False)

    def test_audit_propagates_unavailable_resplit_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._discard_corpus(tmp)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.05,
                test_fraction=0.05,
                group_separator=b"\n",
            )
            audit = experiment.audit_data_splits(
                dataset,
                resplit_count=4,
                resplit_seed=7,
            )
        section = audit["resplit_sensitivity"]
        self.assertFalse(section["available"])
        self.assertIn("reason", section)
        self.assertEqual(section["count_used"], 0)
        self.assertTrue(
            any("重切分敏感性审计不可用" in item for item in audit["warnings"]),
            audit["warnings"],
        )

    def test_usable_corpus_still_available_with_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs = [_iid(500 + index, 300) for index in range(24)]
            path = Path(tmp) / "usable_resplit.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
            )
            section = experiment.build_resplit_sensitivity(dataset, count=5, seed=7)
        self.assertTrue(section["available"])
        self.assertGreater(section["count_used"], 0)
        self.assertIn("train_val_unigram_js", section["summary"])
        self.assertTrue(section["resplits"])


if __name__ == "__main__":
    unittest.main()
