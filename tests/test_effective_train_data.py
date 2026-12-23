"""train 有效唯一数据量推导（exp.analysis.effective_data）的回归测试。

覆盖：
- 分块 / 群组 / 窗口三口径的提取与优先级（穷尽度选择主口径）；
- 重复因子、MDE 膨胀与同功效种子数补偿的公式一致性；
- 评估 split 重复的偏窄区间提示与抽样口径的残余风险提示；
- 段缺失时的优雅降级与参数校验；
- 与真实数据管线联动：audit_data_splits 产出的 data_audit 直接
  可推导（钉住字段形状，防止审计重构后静默漂移）。
"""

from tests._core_support import *
from tests._core_support import _load_experiment

import math

from exp.analysis.effective_data import (
    EFFECTIVE_DATA_SCHEMA,
    derive_effective_train_data,
    format_effective_train_data_summary,
)


def _audit_with(
    *,
    chunks: dict[str, object] | None = None,
    groups: dict[str, object] | None = None,
    windows: dict[str, object] | None = None,
) -> dict[str, object]:
    """按真实 data_audit 字段形状构造输入（缺段时省键）。"""
    audit: dict[str, object] = {}
    if chunks is not None:
        audit["content_chunks"] = {"per_split": chunks}
    if groups is not None:
        audit["groups"] = {"content_duplicates": {"per_split": groups}}
    if windows is not None:
        audit["duplicate_windows"] = windows
    return audit


class EffectiveDataDerivationTests(unittest.TestCase):
    """三口径提取、优先级与派生量。"""

    def test_chunk_source_is_primary_and_formulas_consistent(self):
        audit = _audit_with(
            chunks={
                "train": {
                    "content_bytes": 10_000,
                    "chunks": 400,
                    "unique_chunks": 360,
                    "within_split_duplicates": 40,
                    "chunk_bytes": 9_000,
                }
            }
        )
        report = derive_effective_train_data(audit)
        self.assertTrue(report["available"])
        self.assertEqual(report["primary_source"], "content_chunks")
        self.assertAlmostEqual(report["effective_unique_fraction"], 360 / 400, places=10)
        self.assertAlmostEqual(report["repetition_factor"], round(400 / 360, 6), places=6)
        expected_inflation = round(1.0 / math.sqrt(360 / 400), 6)
        self.assertAlmostEqual(report["mde_inflation_relative"], expected_inflation, places=6)

    def test_group_source_used_when_chunks_missing(self):
        audit = _audit_with(
            groups={
                "train": {
                    "groups": 100,
                    "unique_groups": 97,
                    "within_split_duplicates": 3,
                }
            }
        )
        report = derive_effective_train_data(audit)
        self.assertEqual(report["primary_source"], "groups")
        self.assertAlmostEqual(report["effective_unique_fraction"], 0.97, places=10)
        self.assertTrue(any("群组口径" in note for note in report["notes"]))

    def test_window_source_used_last_and_flags_sampling(self):
        # 按真实审计记录的形状：sampled 是实际扫描的窗口数（窗口总数
        # 超过上限时按 stride 等间距抽样），within_duplicates 只在
        # 这些窗口内计数，占比 = (sampled - within) / sampled。
        audit = _audit_with(
            windows={
                "train": {
                    "sampled": 250,
                    "total": 1000,
                    "stride": 4,
                    "within_duplicates": 50,
                }
            }
        )
        report = derive_effective_train_data(audit)
        self.assertEqual(report["primary_source"], "windows")
        self.assertAlmostEqual(report["effective_unique_fraction"], 0.8, places=10)
        windows = report["sources"]["windows"]
        self.assertEqual(windows["unique"], 200)
        self.assertEqual(windows["sampled"], 250)
        self.assertEqual(windows["total"], 1000)
        self.assertFalse(windows["exhaustive"])
        self.assertTrue(any("stride 抽样" in note for note in report["notes"]))

    def test_no_sources_available_degrades(self):
        report = derive_effective_train_data({})
        self.assertFalse(report["available"])
        self.assertIsNone(report["effective_unique_fraction"])
        self.assertIsNone(report["repetition_factor"])
        self.assertTrue(any("没有可用" in note for note in report["notes"]))

    def test_low_train_fraction_triggers_repetition_note(self):
        audit = _audit_with(
            chunks={
                "train": {
                    "chunks": 100,
                    "unique_chunks": 50,
                    "within_split_duplicates": 50,
                }
            }
        )
        report = derive_effective_train_data(audit)
        self.assertAlmostEqual(report["effective_unique_fraction"], 0.5, places=10)
        self.assertAlmostEqual(report["repetition_factor"], 2.0, places=6)
        self.assertTrue(any("边际收益递减" in note for note in report["notes"]))

    def test_eval_duplicate_triggers_ci_note(self):
        audit = _audit_with(
            chunks={
                "train": {
                    "chunks": 1000,
                    "unique_chunks": 999,
                    "within_split_duplicates": 1,
                },
                "val": {
                    "chunks": 100,
                    "unique_chunks": 90,
                    "within_split_duplicates": 10,
                },
            }
        )
        report = derive_effective_train_data(audit)
        val = report["eval_splits"]["val"]["content_chunks"]
        self.assertAlmostEqual(val["effective_unique_fraction"], 0.9, places=10)
        self.assertTrue(any("val" in note and "偏窄" in note for note in report["notes"]))

    def test_seed_compensation_matches_inverse_fraction(self):
        audit = _audit_with(
            chunks={
                "train": {
                    "chunks": 100,
                    "unique_chunks": 50,
                    "within_split_duplicates": 50,
                }
            }
        )
        report = derive_effective_train_data(audit, current_seeds=6)
        self.assertEqual(report["seeds_needed_same_power"], 12)
        report_full = derive_effective_train_data(audit, current_seeds=7)
        self.assertEqual(report_full["seeds_needed_same_power"], 14)


class EffectiveDataValidationTests(unittest.TestCase):
    """输入校验与摘要渲染。"""

    def test_rejects_non_dict_audit(self):
        with self.assertRaises(ValueError):
            derive_effective_train_data(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_rejects_bad_seeds(self):
        audit = _audit_with(chunks={"train": {"chunks": 10, "unique_chunks": 10}})
        with self.assertRaises(ValueError):
            derive_effective_train_data(audit, current_seeds=0)
        with self.assertRaises(ValueError):
            derive_effective_train_data(audit, current_seeds=True)

    def test_schema_and_summary_lines(self):
        audit = _audit_with(
            chunks={
                "train": {
                    "chunks": 100,
                    "unique_chunks": 95,
                    "within_split_duplicates": 5,
                }
            }
        )
        report = derive_effective_train_data(audit, current_seeds=4)
        self.assertEqual(report["schema"], EFFECTIVE_DATA_SCHEMA)
        lines = format_effective_train_data_summary(report, label="run_a")
        self.assertTrue(any("run_a" in line for line in lines))
        self.assertTrue(any("主口径=content_chunks" in line for line in lines))
        self.assertTrue(any("所需种子数" in line for line in lines))
        unavailable = format_effective_train_data_summary(derive_effective_train_data({}))
        self.assertTrue(any("不可用" in line for line in unavailable))

    def test_zero_unique_fraction_does_not_divide_by_zero(self):
        audit = _audit_with(
            chunks={
                "train": {
                    "chunks": 10,
                    "unique_chunks": 0,
                    "within_split_duplicates": 10,
                }
            }
        )
        report = derive_effective_train_data(audit)
        self.assertEqual(report["effective_unique_fraction"], 0.0)
        self.assertIsNone(report["repetition_factor"])
        self.assertIsNone(report["mde_inflation_relative"])
        self.assertIsNone(report["seeds_needed_same_power"])


class EffectiveDataRealPipelineTests(unittest.TestCase):
    """与真实数据管线联动：audit_data_splits → derive 一体可用。"""

    def test_derives_from_real_audit_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            separator = b"\n\n"
            unique_a = _pseudo_text("doc-a", 3_000, "abcdefghij")
            unique_b = _pseudo_text("doc-b", 3_000, "klmnopqrst")
            duplicated = _pseudo_text("doc-dup", 3_000, "wxyz012345")
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_bytes(separator.join([duplicated, duplicated, unique_a, unique_b]))
            dataset = experiment.ByteDataset(
                str(corpus),
                seq_len=64,
                val_fraction=0.15,
                test_fraction=0.0,
                group_separator=separator,
            )
            audit = experiment.audit_data_splits(dataset, include_test=True)
            report = derive_effective_train_data(audit, current_seeds=6)
            self.assertTrue(report["available"])
            self.assertEqual(report["primary_source"], "content_chunks")
            chunks = audit["content_chunks"]["per_split"]["train"]
            self.assertGreater(chunks["chunks"], 0)
            self.assertAlmostEqual(
                report["effective_unique_fraction"],
                chunks["unique_chunks"] / chunks["chunks"],
                places=10,
            )
            # 群组记录与审计自身的群组计数一致（不假设吸附细节）。
            group_record = report["sources"].get("groups")
            if group_record is not None:
                group_stats = audit["groups"]["content_duplicates"]["per_split"]["train"]
                self.assertAlmostEqual(
                    group_record["effective_unique_fraction"],
                    group_stats["unique_groups"] / group_stats["groups"],
                    places=10,
                )
            lines = format_effective_train_data_summary(report)
            self.assertTrue(lines)


def _pseudo_text(tag: str, size: int, alphabet: str) -> bytes:
    """与 test_data_contamination 相同口径的确定性伪随机文本。"""
    import hashlib

    out = bytearray()
    counter = 0
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        for value in raw:
            out.append(ord(alphabet[value % len(alphabet)]))
        counter += 1
    return bytes(out[:size])


if __name__ == "__main__":
    unittest.main()
