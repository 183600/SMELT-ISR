"""数据质量评分卡（part_079）回归测试。"""

from tests._core_support import *
from tests._core_support import _load_experiment

import argparse
import hashlib
import tempfile
import unittest
from pathlib import Path


experiment = _load_experiment()


def _printable(tag: str, size: int) -> bytes:
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        out.extend(32 + (value % 95) for value in raw)
        counter += 1
    return bytes(out[:size])


def _clean_report() -> dict:
    """无任何问题的干净审计报告。"""
    return {
        "splits": {
            "train": {
                "bytes": 10000,
                "effective_bytes": 10000,
                "fraction": 0.8,
                "nominal_fraction": 0.8,
                "invalid_tokens": 0,
                "utf8_replacements": 0,
                "nul_bytes": 0,
                "top_bytes": [[0, 0.05]],
            },
            "val": {
                "bytes": 2000,
                "effective_bytes": 2000,
                "fraction": 0.2,
                "nominal_fraction": 0.2,
                "invalid_tokens": 0,
                "utf8_replacements": 0,
                "nul_bytes": 0,
                "top_bytes": [[0, 0.05]],
            },
        },
        "distribution_shift": {"train_val": 0.02, "train_test": 0.03, "val_test": 0.01},
        "distribution_shift_bigram": {"train_val": 0.03, "train_test": 0.04, "val_test": 0.02},
        "distribution_shift_conditional": {"train_val": 0.02, "train_test": 0.03, "val_test": 0.01},
        "temporal_boundary_shift": {"pairs": {"train_tail_val_head": {"js": 0.05}}},
        "unseen_transition_share": {"train_val": 0.0, "train_test": 0.0, "val_test": 0.0},
        "duplicate_windows": {},
        "leakage_scan_coverage": {"exhaustive": True, "per_split": {}},
        "content_chunks": {"cross_split": {}},
        "near_duplicates": {"groups_flagged": 0, "include_test": False},
        "evaluation_near_duplicates": {
            "per_split": {"val": {"within_pairs": 0}},
            "cross_split": {},
        },
        "degenerate_runs": {"runs": 0, "degenerate_bytes": 0},
        "val_label_noise": {"has_label_noise": False},
        "groups": {"content_health": {"degenerate_groups": 0}},
        "warnings": [],
        "violations": [],
        "leakage_violations": [],
        "evaluation_violations": [],
    }


class DataQualityScorecardUnitTests(unittest.TestCase):
    """build_data_quality_scorecard 与 scorecard_verdict 的单元测试。"""

    def test_clean_report_full_score(self):
        report = _clean_report()
        card = experiment.build_data_quality_scorecard(report)
        self.assertEqual(card["schema"], "smelt-isr/data-quality-scorecard/v1")
        self.assertEqual(card["version"], 1)
        self.assertEqual(card["overall_score"], 100.0)
        self.assertTrue(card["overall_passed"])
        self.assertEqual(card["hard_gate_violations"], 0)
        for dim in card["dimensions"]:
            self.assertTrue(dim["passed"], f"{dim['name']} 应通过: {dim['reasons']}")
            self.assertEqual(dim["score"], 100.0)
        self.assertEqual(card["recommendations"], [])
        self.assertEqual(card["warnings"], [])

    def test_dimension_weights_sum_to_one(self):
        report = _clean_report()
        card = experiment.build_data_quality_scorecard(report)
        total = sum(d["weight"] for d in card["dimensions"])
        self.assertAlmostEqual(total, 1.0, places=6)
        names = {d["name"] for d in card["dimensions"]}
        self.assertEqual(
            names,
            {
                "leakage",
                "label_noise",
                "distribution_shift",
                "cleaning_impact",
                "duplication",
                "split_drift",
                "temporal_drift",
                "degeneracy",
            },
        )

    def test_leakage_violation_zeroes_dimension(self):
        report = _clean_report()
        report["leakage_violations"] = ["train_val: 检测到 5 个重复窗口内容（跨 split 泄露风险）"]
        report["violations"] = list(report["leakage_violations"])
        card = experiment.build_data_quality_scorecard(report)
        leakage = next(d for d in card["dimensions"] if d["name"] == "leakage")
        self.assertFalse(leakage["passed"])
        self.assertEqual(card["hard_gate_violations"], 1)
        self.assertLess(card["overall_score"], 100.0)
        self.assertFalse(card["overall_passed"])

    def test_label_noise_val(self):
        report = _clean_report()
        report["val_label_noise"] = {
            "has_label_noise": True,
            "invalid_tokens": 3,
            "utf8_replacements": 0,
            "nul_bytes": 0,
        }
        report["splits"]["val"]["invalid_tokens"] = 3
        report["violations"].append("val: 检测到 3 个越界 token")
        card = experiment.build_data_quality_scorecard(report)
        label = next(d for d in card["dimensions"] if d["name"] == "label_noise")
        self.assertFalse(label["passed"])
        self.assertFalse(card["overall_passed"])

    def test_distribution_shift_high(self):
        report = _clean_report()
        report["distribution_shift"] = {
            "train_val": 0.25,
            "train_test": 0.30,
            "val_test": 0.10,
        }
        report["warnings"].append("train_val: 字节分布偏移较大（JS 距离 0.2500）")
        card = experiment.build_data_quality_scorecard(report)
        shift = next(d for d in card["dimensions"] if d["name"] == "distribution_shift")
        self.assertFalse(shift["passed"])
        self.assertLess(card["overall_score"], 100.0)

    def test_cleaning_impact_high_drop(self):
        report = _clean_report()
        card = experiment.build_data_quality_scorecard(
            report,
            train_cleaning={
                "deletion_bias": {
                    "drop_fraction": 0.35,
                    "byte_js": 0.05,
                    "bigram_js": 0.05,
                    "dropped_bytes": 3500,
                }
            },
        )
        cleaning = next(d for d in card["dimensions"] if d["name"] == "cleaning_impact")
        self.assertFalse(cleaning["passed"])
        self.assertIn("清洗删除了 35.0%", " ".join(cleaning["reasons"]))

    def test_degeneracy_runs(self):
        report = _clean_report()
        report["degenerate_runs"] = {"runs": 3, "degenerate_bytes": 192}
        report["warnings"].append("train: 检测到 3 个低信息/退化连续段")
        card = experiment.build_data_quality_scorecard(report)
        degen = next(d for d in card["dimensions"] if d["name"] == "degeneracy")
        self.assertFalse(degen["passed"])

    def test_split_drift(self):
        report = _clean_report()
        report["splits"]["val"]["fraction"] = 0.35
        report["splits"]["val"]["nominal_fraction"] = 0.20
        report["warnings"].append("val: 实际占比 0.3500 偏离名义值 0.2000")
        card = experiment.build_data_quality_scorecard(report)
        split = next(d for d in card["dimensions"] if d["name"] == "split_drift")
        self.assertFalse(split["passed"])

    def test_temporal_drift(self):
        report = _clean_report()
        report["temporal_boundary_shift"] = {
            "pairs": {"train_tail_val_head": {"js": 0.25}},
        }
        report["warnings"].append("train_tail_val_head: 时间边界字节分布偏移较大")
        card = experiment.build_data_quality_scorecard(report)
        temporal = next(d for d in card["dimensions"] if d["name"] == "temporal_drift")
        self.assertFalse(temporal["passed"])

    def test_missing_section_degrades_to_100(self):
        """缺失段按「无证据」降级为 100 分，不虚假扣分。"""
        report = {
            "splits": {
                "train": {
                    "fraction": 0.8,
                    "nominal_fraction": 0.8,
                    "invalid_tokens": 0,
                    "utf8_replacements": 0,
                    "nul_bytes": 0,
                    "top_bytes": [[0, 0.05]],
                },
                "val": {
                    "fraction": 0.2,
                    "nominal_fraction": 0.2,
                    "invalid_tokens": 0,
                    "utf8_replacements": 0,
                    "nul_bytes": 0,
                    "top_bytes": [[0, 0.05]],
                },
            },
            "warnings": [],
            "violations": [],
            "leakage_violations": [],
            "evaluation_violations": [],
        }
        card = experiment.build_data_quality_scorecard(report)
        self.assertEqual(card["overall_score"], 100.0)
        self.assertTrue(card["overall_passed"])

    def test_scorecard_verdict_pass(self):
        card = {
            "overall_score": 85.0,
            "dimensions": [
                {"name": "leakage", "passed": True},
                {"name": "label_noise", "passed": True},
            ],
        }
        passed, text = experiment.scorecard_verdict(card)
        self.assertTrue(passed)
        self.assertIn("通过", text)

    def test_scorecard_verdict_fail_leakage(self):
        card = {
            "overall_score": 95.0,
            "dimensions": [
                {"name": "leakage", "passed": False},
                {"name": "label_noise", "passed": True},
            ],
        }
        passed, text = experiment.scorecard_verdict(card)
        self.assertFalse(passed)
        self.assertIn("泄露", text)

    def test_scorecard_verdict_fail_low_score(self):
        card = {
            "overall_score": 50.0,
            "dimensions": [
                {"name": "leakage", "passed": True},
                {"name": "label_noise", "passed": True},
            ],
        }
        passed, text = experiment.scorecard_verdict(card, min_score=70.0)
        self.assertFalse(passed)
        self.assertIn("50.0", text)


class DataQualityScorecardIntegrationTests(unittest.TestCase):
    """评分卡注入 audit_data_splits 的集成测试。"""

    @classmethod
    def _dataset(cls, tmp: str):
        path = Path(tmp) / "corpus.bin"
        part_a = bytes([97]) * 20000 + bytes(range(97, 123)) * 300
        part_b = bytes([65]) * 2000 + bytes(range(65, 91)) * 200
        path.write_bytes(part_a + part_b)
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=0.2,
            test_fraction=0.0,
        )

    def test_scorecard_injected_into_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            audit = experiment.audit_data_splits(dataset)
            self.assertIn("data_quality_scorecard", audit)
            card = audit["data_quality_scorecard"]
            self.assertEqual(card["schema"], "smelt-isr/data-quality-scorecard/v1")
            self.assertIsInstance(card["overall_score"], float)
            self.assertIsInstance(card["overall_passed"], bool)
            self.assertGreaterEqual(len(card["dimensions"]), 1)

    def test_scorecard_warnings_propagate(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            audit = experiment.audit_data_splits(dataset)
            card = audit["data_quality_scorecard"]
            # 评分卡自身的 warnings 应并入 audit 的 warnings
            audit_warnings = audit.get("warnings", [])
            for w in card.get("warnings", []):
                self.assertIn(w, audit_warnings)
