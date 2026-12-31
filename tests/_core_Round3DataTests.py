"""Round 3 数据管线审计（2026-12-31）确认缺陷的回归测试。

覆盖 T2 数据审计报告的六项发现：

- T2-F1：``--near-duplicate-threshold`` 取 (0, 0.01) 时近重复敏感性/
  包含度审计不得因 ``score_floor > threshold`` 崩溃；
- T2-F2：重切分敏感性审计只重划观测 train/val 区域，不读取原始 test
  字节，重切分记录与汇总不依赖 test 内容；
- T2-F3：``group_length_diagnostics`` 的 train 统计扣除清洗剔除群组，
  按有效训练字节口径报告，不再基于已删除群组给出失衡告警；
- T2-F4：``group_length_diagnostics`` 遵守 ``include_test``，训练期
  ``include_test=False`` 时不暴露 test 群组长度统计；
- T2-F5：``summarize_effective_train_data.py`` 的 entry.available 与
  推导报告一致、``n_available`` 只计真实可用运行、无可用运行/无法
  核对阈值时不得静默通过；
- T2-F6：``scorecard_verdict`` 尊重 ``overall_passed`` /
  ``hard_gate_violations`` 与失败维度，不把硬门违规卡判成「所有子维度
  达标」。
"""

import contextlib
import hashlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _core_support import *

import scripts.summarize_effective_train_data as effective_data_script


def _printable(tag: str, size: int = 200) -> bytes:
    rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big"))
    return (tag + " ").encode("utf-8") + bytes(
        rng.choice(b"abcdefghijklmnopqrstuvwxyz ") for _ in range(size)
    )


def _grouped_corpus(tmp: str, docs: list[bytes], name: str = "corpus.bin") -> Path:
    path = Path(tmp) / name
    path.write_bytes(b"\n".join(docs) + b"\n")
    return path


class Round3NearDuplicateThresholdTests(unittest.TestCase):
    """T2-F1：近重复阈值 <0.01 时审计不得崩溃，且阈值口径保持。"""

    @classmethod
    def _dataset(cls, tmp: str, threshold: float):
        docs = [_printable(f"doc-{index}", 200) for index in range(30)]
        path = _grouped_corpus(tmp, docs)
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=0.2,
            test_fraction=0.0,
            group_separator=b"\n",
            near_duplicate_threshold=threshold,
        )

    def test_audit_data_splits_runs_with_threshold_below_001(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, 0.005)
            audit = experiment.audit_data_splits(
                dataset,
                near_dup_sensitivity=True,
                near_dup_containment=True,
            )
        sensitivity = audit["near_dup_threshold_sensitivity"]
        containment = audit["near_dup_containment"]
        self.assertEqual(sensitivity["schema"], "smelt-isr/near-dup-sensitivity/v1")
        self.assertEqual(containment["schema"], "smelt-isr/near-dup-containment/v1")
        self.assertEqual(sensitivity["threshold"], 0.005)
        self.assertEqual(containment["threshold"], 0.005)
        self.assertIsNotNone(sensitivity["score_floor"])
        self.assertLessEqual(float(sensitivity["score_floor"]), 0.005)
        json.dumps(sensitivity, ensure_ascii=False)
        json.dumps(containment, ensure_ascii=False)

    def test_threshold_semantics_unchanged_for_thresholds_at_least_001(self):
        # 旧公式 score_floor = min(0.5, max(0.01, threshold - margin))；
        # 阈值 >= 0.01 时新实现必须逐位保持该结果。
        for threshold in (0.05, 0.8):
            with self.subTest(threshold=threshold), tempfile.TemporaryDirectory() as tmp:
                dataset = self._dataset(tmp, threshold)
                audit = experiment.audit_data_splits(
                    dataset,
                    near_dup_sensitivity=True,
                    near_dup_sensitivity_margin=0.1,
                )
                section = audit["near_dup_threshold_sensitivity"]
                expected = min(0.5, max(0.01, threshold - 0.1))
                self.assertAlmostEqual(float(section["score_floor"]), expected, places=12)

    def test_pair_score_collection_accepts_floor_equal_to_threshold(self):
        separator = b"\n"
        docs = [_printable("a", 300), _printable("b", 300)]
        raw = bytearray(separator.join(docs))
        train_end = len(docs[0]) + len(separator)
        collected = experiment.collect_near_duplicate_pair_scores(
            raw,
            separator,
            train_end,
            {"val": (train_end, len(raw))},
            [],
            threshold=0.005,
            shingle_bytes=8,
            score_floor=0.005,
        )
        self.assertEqual(collected["score_floor"], 0.005)
        self.assertIn("pairs", collected)
        json.dumps(collected, ensure_ascii=False)


class Round3ResplitTestRegionTests(unittest.TestCase):
    """T2-F2：重切分只使用观测 train/val 区域，不读取原始 test 字节。"""

    @staticmethod
    def _two_corpora(tmp: str):
        rng = random.Random(42)
        docs = [bytes(rng.randrange(256) for _ in range(100)) for _ in range(120)]
        base = b"\n".join(docs) + b"\n"
        variant = bytearray(base)
        for index in range(int(len(variant) * 0.95), len(variant)):
            variant[index] ^= 0x5A
        path_a = Path(tmp) / "a.bin"
        path_b = Path(tmp) / "b.bin"
        path_a.write_bytes(base)
        path_b.write_bytes(bytes(variant))
        kwargs = {
            "seq_len": 16,
            "val_fraction": 0.05,
            "test_fraction": 0.05,
            "group_separator": b"\n",
        }
        return (
            experiment.ByteDataset(str(path_a), **kwargs),
            experiment.ByteDataset(str(path_b), **kwargs),
            base,
            bytes(variant),
        )

    def test_resplit_never_crosses_observed_test_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_a, _dataset_b, base, variant = self._two_corpora(tmp)
            test_start = int(dataset_a.split_bounds["test"][0])
            # 两份语料只在原始 test 区域不同。
            self.assertEqual(base[:test_start], variant[:test_start])
            self.assertNotEqual(base[test_start:], variant[test_start:])
            section = experiment.build_resplit_sensitivity(
                dataset_a,
                count=12,
                seed=20261203,
            )
        self.assertTrue(section["available"])
        self.assertEqual(section["count_used"], 12)
        for record in section["resplits"]:
            self.assertLess(record["train_end"], record["val_end"])
            self.assertLessEqual(record["val_end"], test_start)
        region = section["resplit_region"]
        self.assertTrue(region["original_test_region_excluded"])
        self.assertEqual(region["end"], test_start)
        self.assertEqual(region["original_test_start"], test_start)
        self.assertEqual(region["num_bytes"], dataset_a.num_bytes)
        # jitter_policy / note 必须显式披露重切分不使用原始 test 区域。
        self.assertIn("原始 test", section["jitter_policy"])
        self.assertIn("不参与重切分", section["jitter_policy"])
        self.assertIn("不读取原始 test", section["note"])

    def test_resplit_result_independent_of_original_test_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_a, dataset_b, _base, _variant = self._two_corpora(tmp)
            self.assertEqual(dataset_a.split_bounds, dataset_b.split_bounds)
            section_a = experiment.build_resplit_sensitivity(
                dataset_a,
                count=12,
                seed=20261203,
            )
            section_b = experiment.build_resplit_sensitivity(
                dataset_b,
                count=12,
                seed=20261203,
            )
        self.assertEqual(section_a["resplits"], section_b["resplits"])
        self.assertEqual(section_a["summary"], section_b["summary"])
        self.assertEqual(section_a["discarded"], section_b["discarded"])
        self.assertEqual(section_a["warnings"], section_b["warnings"])

    def test_no_test_split_keeps_legacy_region_and_discloses(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs = [_printable(f"resplit-{index}", 240) for index in range(60)]
            path = _grouped_corpus(tmp, docs)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=b"\n",
            )
            section = experiment.build_resplit_sensitivity(
                dataset,
                count=4,
                seed=7,
            )
        self.assertTrue(section["available"])
        self.assertFalse(section["resplit_region"]["original_test_region_excluded"])
        self.assertIsNone(section["resplit_region"]["original_test_start"])
        self.assertEqual(section["resplit_region"]["end"], dataset.num_bytes)
        self.assertGreater(len(section["resplits"]), 0)


class Round3GroupLengthCleaningTests(unittest.TestCase):
    """T2-F3：train 群组长度统计扣除清洗剔除区间并按有效字节报告。"""

    @staticmethod
    def _dataset(tmp: str):
        docs = [bytes(65 + (index % 26) for _ in range(60)) for index in range(30)]
        docs.insert(3, b"H" * 20000 + b"\x00")
        docs += [bytes(97 + (index % 26) for _ in range(60)) for index in range(5)]
        path = _grouped_corpus(tmp, docs)
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=0.15,
            test_fraction=0.0,
            group_separator=b"\n",
            drop_train_corrupt_groups=True,
        )

    def test_cleaned_corrupt_group_excluded_from_train_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            self.assertTrue(dataset.train_excluded_spans)
            section = experiment.build_group_length_diagnostics(dataset)
            effective_health = experiment._train_group_health_audit(dataset)
        train = section["splits"]["train"]
        self.assertEqual(train["groups"], 3)
        self.assertEqual(train["min"], 60)
        self.assertEqual(train["max"], 60)
        self.assertEqual(train["median"], 60.0)
        self.assertEqual(train["max_over_median"], 1.0)
        self.assertEqual(train["bytes"], dataset.effective_train_bytes)
        self.assertEqual(
            train["raw_bytes"],
            dataset.split_bounds["train"][1] - dataset.split_bounds["train"][0],
        )
        self.assertGreater(train["raw_bytes"], train["bytes"])
        # 清洗后 train 不再有超长群组；val 为等长短群组，整段无失衡告警。
        self.assertEqual(effective_health["groups_checked"], 3)
        self.assertEqual(effective_health["long_groups_checked"], 0)
        self.assertEqual(section["warnings"], [])
        self.assertEqual(
            experiment._data_card_auto_hints({"group_length_diagnostics": section}),
            [],
        )

    def test_train_length_stats_match_corpus_without_corrupt_group(self):
        # 清洗掉损坏群组后，train 的长度统计应与一份从一开始就没有该
        # 群组的干净语料一致（干净语料 val 比例调到同样的 3/32 训练/
        # 验证群组数）。
        with tempfile.TemporaryDirectory() as tmp:
            corrupted = self._dataset(tmp)
            cleaned = experiment.build_group_length_diagnostics(corrupted)["splits"]["train"]
            clean_docs = [bytes(65 + (index % 26) for _ in range(60)) for index in range(30)] + [
                bytes(97 + (index % 26) for _ in range(60)) for index in range(5)
            ]
            clean_path = _grouped_corpus(tmp, clean_docs, name="clean.bin")
            clean_dataset = experiment.ByteDataset(
                str(clean_path),
                seq_len=16,
                val_fraction=32.0 / 35.0,
                test_fraction=0.0,
                group_separator=b"\n",
            )
            clean = experiment.build_group_length_diagnostics(clean_dataset)["splits"]["train"]
        for key in ("groups", "min", "median", "max", "max_over_median", "top_decile_byte_share"):
            self.assertEqual(cleaned[key], clean[key], key)


class Round3GroupLengthIncludeTestTests(unittest.TestCase):
    """T2-F4：group_length_diagnostics 遵守 include_test 口径。"""

    @staticmethod
    def _dataset(tmp: str):
        rng = random.Random(7)
        docs = [bytes(65 + rng.randrange(26) for _ in range(100)) for _ in range(20)]
        docs[-1] = b"T" * 30000
        path = _grouped_corpus(tmp, docs)
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=0.2,
            test_fraction=0.1,
            group_separator=b"\n",
        )

    def test_direct_call_default_keeps_legacy_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            default = experiment.build_group_length_diagnostics(dataset)
            excluded = experiment.build_group_length_diagnostics(dataset, include_test=False)
            included = experiment.build_group_length_diagnostics(dataset, include_test=True)
        self.assertIn("test", default["splits"])
        self.assertNotIn("test", excluded["splits"])
        self.assertIn("test", included["splits"])
        self.assertEqual(default["splits"]["train"], excluded["splits"]["train"])
        self.assertEqual(default["splits"]["val"], excluded["splits"]["val"])
        self.assertEqual(included["splits"]["test"], default["splits"]["test"])

    def test_audit_data_splits_respects_include_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            audit = experiment.audit_data_splits(
                dataset,
                include_test=False,
                group_length_diagnostics=True,
            )
            audit_unsealed = experiment.audit_data_splits(
                dataset,
                include_test=True,
                group_length_diagnostics=True,
            )
        lengths = audit["group_length_diagnostics"]
        self.assertEqual(set(audit["splits"]), {"train", "val"})
        self.assertNotIn("test", lengths["splits"])
        unsealed_lengths = audit_unsealed["group_length_diagnostics"]
        self.assertIn("test", unsealed_lengths["splits"])
        self.assertEqual(
            lengths["splits"]["train"],
            unsealed_lengths["splits"]["train"],
        )
        self.assertEqual(
            lengths["splits"]["val"],
            unsealed_lengths["splits"]["val"],
        )
        json.dumps(lengths, ensure_ascii=False)
        json.dumps(unsealed_lengths, ensure_ascii=False)


class Round3SummarizeEffectiveScriptTests(unittest.TestCase):
    """T2-F5：有效数据量汇总脚本的可用性/退出码/阈值门口径。"""

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(
                sys,
                "argv",
                ["summarize_effective_train_data.py", *argv],
            ),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = effective_data_script.main()
        return code, stdout.getvalue(), stderr.getvalue()

    @staticmethod
    def _write_run(tmp: str, name: str, data_audit: object) -> Path:
        run_dir = Path(tmp) / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps({"data_audit": data_audit}),
            encoding="utf-8",
        )
        return run_dir

    def test_unusable_data_audit_is_not_available_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_run(
                tmp,
                "unusable",
                {"warnings": [], "violations": []},
            )
            out_path = Path(tmp) / "effective.json"
            code, stdout, stderr = self._run([str(run_dir), "--out", str(out_path)])
            payload = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertEqual(payload["n_available"], 0)
        entry = payload["runs"][0]
        self.assertFalse(entry["available"])
        self.assertFalse(entry["report"]["available"])
        self.assertTrue(entry.get("reason"))
        self.assertIn("不可用", stdout)
        self.assertIn("没有可用运行", stderr)

    def test_threshold_gate_does_not_silently_pass_without_available_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_run(tmp, "unusable", {})
            out_path = Path(tmp) / "effective.json"
            code, _stdout, stderr = self._run(
                [
                    str(run_dir),
                    "--out",
                    str(out_path),
                    "--fail-below-unique-fraction",
                    "0.9",
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("没有可用运行", stderr)

    def test_mixed_runs_count_only_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            usable = self._write_run(
                tmp,
                "usable",
                {
                    "content_chunks": {
                        "per_split": {
                            "train": {"chunks": 100, "unique_chunks": 80},
                        }
                    }
                },
            )
            unusable = self._write_run(tmp, "unusable", {"warnings": []})
            out_path = Path(tmp) / "effective.json"
            code, _stdout, stderr = self._run([str(usable), str(unusable), "--out", str(out_path)])
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            # 阈值门只检查可用运行：0.8 高于 0.9 才失败；不可用运行不
            # 计入 n_available，也不被当作占比 1.0 或 0.0。
            gate_out = Path(tmp) / "effective-gate.json"
            gate_code, _gate_stdout, gate_stderr = self._run(
                [
                    str(usable),
                    str(unusable),
                    "--out",
                    str(gate_out),
                    "--fail-below-unique-fraction",
                    "0.9",
                ]
            )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(payload["n_runs"], 2)
        self.assertEqual(payload["n_available"], 1)
        by_name = {Path(entry["run"]).name: entry for entry in payload["runs"]}
        self.assertTrue(by_name["usable"]["available"])
        self.assertTrue(by_name["usable"]["report"]["available"])
        self.assertFalse(by_name["unusable"]["available"])
        self.assertTrue(by_name["unusable"].get("reason"))
        self.assertEqual(gate_code, 1)
        self.assertIn("0.8", gate_stderr)
        self.assertIn("0.9", gate_stderr)

    def test_missing_effective_fraction_is_not_treated_as_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_run(tmp, "run", {})
            out_path = Path(tmp) / "effective.json"
            fake_report = {
                "available": True,
                "effective_unique_fraction": None,
                "notes": [],
            }
            with mock.patch.object(
                effective_data_script,
                "derive_effective_train_data",
                return_value=fake_report,
            ):
                code, _stdout, stderr = self._run(
                    [
                        str(run_dir),
                        "--out",
                        str(out_path),
                        "--fail-below-unique-fraction",
                        "0.9",
                    ]
                )
        self.assertEqual(code, 1)
        self.assertIn("无法核对", stderr)
        self.assertIn("effective_unique_fraction", stderr)


class Round3ScorecardVerdictTests(unittest.TestCase):
    """T2-F6：scorecard_verdict 尊重硬门/overall_passed/失败维度。"""

    @staticmethod
    def _card(
        *,
        overall_score: float = 95.0,
        dimensions: list[dict[str, object]] | None = None,
        **extra: object,
    ) -> dict[str, object]:
        card: dict[str, object] = {
            "overall_score": overall_score,
            "dimensions": (
                dimensions
                if dimensions is not None
                else [
                    {"name": "leakage", "passed": True},
                    {"name": "label_noise", "passed": True},
                ]
            ),
        }
        card.update(extra)
        return card

    def test_minimal_passing_card_still_passes(self):
        passed, text = experiment.scorecard_verdict(self._card(overall_score=85.0))
        self.assertTrue(passed)
        self.assertIn("通过", text)

    def test_failed_dimension_blocks_and_is_listed(self):
        card = self._card(
            overall_score=99.0,
            dimensions=[
                {"name": "leakage", "passed": True},
                {"name": "label_noise", "passed": True},
                {"name": "distribution_shift", "passed": False},
            ],
        )
        passed, text = experiment.scorecard_verdict(card, min_score=0.0)
        self.assertFalse(passed)
        self.assertIn("distribution_shift", text)
        self.assertNotIn("所有子维度达标", text)

    def test_overall_passed_false_blocks_verdict(self):
        card = self._card(
            overall_score=100.0,
            overall_passed=False,
            hard_gate_violations=0,
            dimensions=[
                {"name": "leakage", "passed": True},
                {"name": "label_noise", "passed": True},
            ],
        )
        passed, text = experiment.scorecard_verdict(card, min_score=0.0)
        self.assertFalse(passed)
        self.assertNotIn("所有子维度达标", text)

    def test_hard_gate_violations_block_verdict(self):
        card = self._card(
            overall_score=100.0,
            overall_passed=True,
            hard_gate_violations=2,
            dimensions=[
                {"name": "leakage", "passed": True},
                {"name": "label_noise", "passed": True},
            ],
        )
        passed, text = experiment.scorecard_verdict(card, min_score=0.0)
        self.assertFalse(passed)
        self.assertIn("硬门违规", text)
        self.assertNotIn("所有子维度达标", text)

    def test_real_audit_with_clean_train_against_test_is_not_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.bin"
            docs = [_printable(f"doc{index}", 240) for index in range(12)]
            docs_all = [*docs[:8], _printable("val0", 240), docs[0], _printable("test1", 240)]
            path.write_bytes(b"\n".join(docs_all) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.1,
                test_fraction=0.1,
                group_separator=b"\n",
                deduplicate_train_groups=True,
                clean_train_against_test=True,
            )
            audit = experiment.audit_data_splits(dataset, include_test=False)
            card = audit["data_quality_scorecard"]
            passed, text = experiment.scorecard_verdict(card)
        self.assertFalse(card["overall_passed"])
        self.assertGreater(card["hard_gate_violations"], 0)
        failed = [dimension["name"] for dimension in card["dimensions"] if not dimension["passed"]]
        self.assertTrue(failed)
        self.assertGreaterEqual(card["overall_score"], 70.0)
        self.assertFalse(passed)
        self.assertIn("不通过", text)
        self.assertNotIn("所有子维度达标", text)
        json.dumps(card, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
