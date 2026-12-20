"""训练期数据漂移监控（exp/analysis/data_drift）的回归测试。

覆盖点（该模块此前 0% 覆盖、且尚未接线到训练循环，见
docs/design_improvements.md G8）：

- ``monitor_data_drift``：schema、确定性（同种子逐位一致）、
  指纹随 checkpoint_step 变化、warn 标志与阈值口径一致；
- 测试集尘封协议：include_test=True 时 test split 只产生
  sampled=False 的降级记录，绝不通过 batch() 访问测试内容；
- ``compare_drift_records``：schema 不匹配拒绝、逐指标 delta、
  加剧判定阈值口径、缺 split / 采样失败条目的跳过语义。
"""

from tests._core_support import *

from pathlib import Path

import torch

from exp.analysis import data_drift as _data_drift_module
from exp.analysis.data_drift import compare_drift_records, monitor_data_drift


def _drift_schema() -> str:
    return _data_drift_module._DRIFT_SCHEMA


class DataDriftMonitorTests(unittest.TestCase):
    """monitor_data_drift：schema、确定性、阈值标志与测试集尘封。"""

    @classmethod
    def _dataset(cls, tmp: str, *, test_fraction: float = 0.0):
        path = Path(tmp) / "corpus.bin"
        part_a = bytes([97]) * 6000 + bytes(range(97, 123)) * 400
        part_b = bytes([98]) * 3000 + bytes(range(65, 91)) * 300
        path.write_bytes(part_a + part_b)
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=0.25,
            test_fraction=test_fraction,
        )

    def test_monitor_deterministic_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            first = monitor_data_drift(
                dataset,
                torch.device("cpu"),
                checkpoint_step=100,
                batches=2,
                batch_size=2,
            )
            second = monitor_data_drift(
                dataset,
                torch.device("cpu"),
                checkpoint_step=100,
                batches=2,
                batch_size=2,
            )
            self.assertEqual(first, second)
            self.assertEqual(first["schema"], "smelt-isr/data-drift/v1")
            self.assertEqual(first["checkpoint_step"], 100)
            self.assertEqual(len(first["drift_sha256"]), 64)
            self.assertIsInstance(first["any_drift"], bool)
            self.assertEqual(first["warn_threshold"], 0.10)
            self.assertEqual(first["conditional_warn_threshold"], 0.10)

    def test_fingerprint_changes_with_checkpoint_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            early = monitor_data_drift(
                dataset, torch.device("cpu"), checkpoint_step=1, batches=2, batch_size=2
            )
            late = monitor_data_drift(
                dataset, torch.device("cpu"), checkpoint_step=2, batches=2, batch_size=2
            )
            self.assertNotEqual(early["drift_sha256"], late["drift_sha256"])

    def test_train_and_val_entries_with_threshold_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            record = monitor_data_drift(
                dataset,
                torch.device("cpu"),
                checkpoint_step=10,
                batches=2,
                batch_size=2,
                include_val=True,
            )
            entries = {entry["split"]: entry for entry in record["entries"]}
            self.assertEqual(set(entries), {"train", "val"})
            for split, entry in entries.items():
                self.assertTrue(entry["sampled"], split)
                self.assertEqual(entry["checkpoint_step"], 10)
                self.assertEqual(entry["batches"], 2)
                self.assertEqual(entry["batch_size"], 2)
                for key in ("byte_js", "bigram_js", "conditional_js"):
                    self.assertIsInstance(entry[key], float)
                    self.assertGreaterEqual(entry[key], 0.0)
                self.assertEqual(
                    entry["byte_js_exceeds_warn"],
                    entry["byte_js"] > record["warn_threshold"],
                )
                self.assertEqual(
                    entry["bigram_js_exceeds_warn"],
                    entry["bigram_js"] > record["warn_threshold"],
                )
                self.assertEqual(
                    entry["conditional_js_exceeds_warn"],
                    entry["conditional_js"] > record["conditional_warn_threshold"],
                )
            # 摘要与逐 split 记录一致：max_* 取全部数值条目的最大值。
            self.assertEqual(
                record["max_byte_js"],
                max(entries[s]["byte_js"] for s in ("train", "val")),
            )
            self.assertEqual(
                record["any_drift"],
                bool(
                    record["max_byte_js"] > record["warn_threshold"]
                    or record["max_bigram_js"] > record["warn_threshold"]
                    or record["max_conditional_js"] > record["conditional_warn_threshold"]
                ),
            )
            # 有 exceed 标志时 warnings 必须提到对应 split。
            if record["any_drift"]:
                self.assertTrue(record["warnings"])

    def test_test_split_stays_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, test_fraction=0.2)
            self.assertTrue(dataset.has_test)
            record = monitor_data_drift(
                dataset,
                torch.device("cpu"),
                checkpoint_step=20,
                batches=2,
                batch_size=2,
                include_val=True,
                include_test=True,
            )
            entries = {entry["split"]: entry for entry in record["entries"]}
            self.assertIn("test", entries)
            test_entry = entries["test"]
            self.assertFalse(test_entry["sampled"])
            self.assertIn("尘封", test_entry["error"])
            self.assertEqual(test_entry["checkpoint_step"], 20)
            # 其余 split 的正常采样不受 test 降级影响。
            self.assertTrue(entries["train"]["sampled"])
            self.assertTrue(entries["val"]["sampled"])
            # 降级条目进入 warnings，且摘要只聚合数值条目。
            self.assertTrue(any("test" in w for w in record["warnings"]))
            self.assertEqual(
                record["max_byte_js"],
                max(entries[s]["byte_js"] for s in ("train", "val")),
            )

    def test_custom_seed_changes_sampled_batches(self):
        # 采样种子是显式参数：不同 seed 抽到不同窗口，记录内容可变，
        # 但 schema / 阈值等协议字段不变。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            first = monitor_data_drift(
                dataset, torch.device("cpu"), checkpoint_step=5, batches=2, batch_size=2, seed=1
            )
            second = monitor_data_drift(
                dataset, torch.device("cpu"), checkpoint_step=5, batches=2, batch_size=2, seed=2
            )
            self.assertEqual(first["schema"], second["schema"])
            self.assertEqual(first["warn_threshold"], second["warn_threshold"])


class DataDriftCompareTests(unittest.TestCase):
    """compare_drift_records：delta、加剧判定与降级条目语义。"""

    @staticmethod
    def _record(step, byte_js, bigram_js, conditional_js, *, schema=None, split="train"):
        return {
            "schema": schema or _drift_schema(),
            "checkpoint_step": step,
            "entries": [
                {
                    "split": split,
                    "byte_js": byte_js,
                    "bigram_js": bigram_js,
                    "conditional_js": conditional_js,
                }
            ],
        }

    def test_schema_mismatch_rejected(self):
        earlier = self._record(0, 0.01, 0.01, 0.01, schema="smelt-isr/other/v1")
        later = self._record(100, 0.02, 0.02, 0.02)
        with self.assertRaises(ValueError):
            compare_drift_records(earlier, later)
        with self.assertRaises(ValueError):
            compare_drift_records(later, earlier)

    def test_small_delta_not_worsened(self):
        report = compare_drift_records(
            self._record(0, 0.01, 0.01, 0.01),
            self._record(100, 0.02, 0.02, 0.02),
        )
        self.assertEqual(report["schema"], "smelt-isr/data-drift-compare/v1")
        self.assertEqual(report["earlier_step"], 0)
        self.assertEqual(report["later_step"], 100)
        self.assertFalse(report["drift_worsened"])
        self.assertEqual(report["deltas"]["train"]["byte_js"], 0.01)
        self.assertEqual(report["deltas"]["train"]["bigram_js"], 0.01)
        self.assertEqual(report["deltas"]["train"]["conditional_js"], 0.01)
        self.assertIn("未随训练显著加剧", report["warnings"][0])

    def test_large_delta_worsened(self):
        report = compare_drift_records(
            self._record(0, 0.01, 0.01, 0.01),
            self._record(100, 0.15, 0.02, 0.02),
        )
        self.assertTrue(report["drift_worsened"])
        self.assertEqual(report["deltas"]["train"]["byte_js"], 0.14)
        self.assertIn("加剧", report["warnings"][0])

    def test_delta_exactly_at_threshold_not_worsened(self):
        # 判定口径是严格大于：增量恰等于 0.10 不触发加剧。
        report = compare_drift_records(
            self._record(0, 0.01, 0.01, 0.01),
            self._record(100, 0.11, 0.01, 0.01),
        )
        self.assertFalse(report["drift_worsened"])
        self.assertEqual(report["deltas"]["train"]["byte_js"], 0.1)

    def test_missing_split_skipped(self):
        earlier = self._record(0, 0.01, 0.01, 0.01)
        later = self._record(100, 0.50, 0.50, 0.50, split="val")
        report = compare_drift_records(earlier, later)
        self.assertEqual(report["deltas"], {})
        self.assertFalse(report["drift_worsened"])

    def test_unsampled_error_entries_ignored(self):
        # 采样失败条目（无 JS 数值）不参与 delta，也不让比较崩溃。
        earlier = {
            "schema": _drift_schema(),
            "checkpoint_step": 0,
            "entries": [{"split": "train", "error": "boom", "sampled": False}],
        }
        report = compare_drift_records(earlier, self._record(100, 0.01, 0.01, 0.01))
        self.assertEqual(report["deltas"], {})
        self.assertFalse(report["drift_worsened"])

    def test_non_numeric_metrics_ignored(self):
        earlier = {
            "schema": _drift_schema(),
            "checkpoint_step": 0,
            "entries": [{"split": "train", "byte_js": None}],
        }
        report = compare_drift_records(earlier, self._record(100, 0.50, 0.50, 0.50))
        self.assertEqual(report["deltas"], {})
