"""Audit (data pipeline/cleaning/audit) regression tests.

Covers three confirmed defects and one accounting consistency fix:

- ``build_byte_dataset`` rejected doc-weight manifests whose only
  ``violations`` entries were warning-only unused fields (``ok=True``);
- ``collect_near_duplicate_pair_scores`` missed containment candidates
  when the train group was shorter than the eval group, or when an eval
  group shared shingles with an earlier-listed eval group;
- the data-quality scorecard ignored exact duplicate eval groups and let
  ``overall_passed`` be True while hard-gate violations existed;
- split-representativeness length TV included cleaned-out train groups.
"""

from tests._core_support import *

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from exp.analysis.split_representativeness import (
    _group_length_distribution,
    _length_distribution_tv,
    assess_split_representativeness,
)


def _printable(tag: str, size: int) -> bytes:
    """Deterministic printable pseudo-text (stable across runs)."""
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        out.extend(32 + (value % 95) for value in raw)
        counter += 1
    return bytes(out[:size])


class AuditDataDocWeightManifestWarningTests(unittest.TestCase):
    """--doc-weights 清单：未使用字段只是告警，不能拒绝合法清单。"""

    @classmethod
    def _corpus(cls, root: Path) -> tuple[Path, int]:
        docs = [_printable(f"weight-doc-{index}", 300) for index in range(6)]
        path = root / "corpus.txt"
        path.write_bytes(b"\n".join(docs) + b"\n")
        groups = sum(
            1
            for _ in experiment._iter_group_spans(
                bytearray(path.read_bytes()),
                b"\n",
                0,
                path.stat().st_size,
            )
        )
        return path, groups

    @classmethod
    def _args(cls, corpus: Path, manifest: Path) -> argparse.Namespace:
        return argparse.Namespace(
            data=str(corpus),
            val_fraction=0.2,
            test_fraction=0.0,
            deduplicate_train_groups=False,
            drop_train_shared_chunks=False,
            drop_train_near_duplicate_groups=False,
            near_duplicate_audit=False,
            near_duplicate_threshold=0.8,
            near_duplicate_shingle_bytes=8,
            drop_train_corrupt_groups=False,
            drop_train_corrupt_bytes=False,
            drop_train_degenerate_groups=False,
            drop_train_degenerate_runs=False,
            clean_train_against_test=False,
            allow_eval_content_for_cleaning=False,
            doc_weights=str(manifest),
            mixture_spec=None,
            domain_manifest=None,
            train_scale=None,
        )

    def test_extra_manifest_fields_are_warning_only_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus, groups = self._corpus(root)
            manifest = root / "weights.jsonl"
            manifest.write_text(
                "".join(
                    json.dumps({"group_id": index, "weight": 1.0, "note": "comment"}) + "\n"
                    for index in range(groups)
                ),
                encoding="utf-8",
            )
            payload = experiment.read_doc_weight_manifest(str(manifest))
            self.assertTrue(payload["ok"])
            self.assertTrue(any("未使用字段" in item for item in payload["violations"]))

            dataset = experiment.build_byte_dataset(
                self._args(corpus, manifest),
                8,
                b"\n",
                device=None,
            )
            self.assertEqual(dataset.doc_weights, [1.0] * groups)
            self.assertIsNotNone(dataset.doc_weighting)

    def test_blocking_manifest_violation_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus, groups = self._corpus(root)
            manifest = root / "duplicate.jsonl"
            # 重复 group_id 是阻断性违规（ok=False），必须继续拒绝。
            lines = []
            for index in range(groups):
                line_index = 0 if index == 1 else index
                lines.append(json.dumps({"group_id": line_index, "weight": 1.0}))
            manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                experiment.build_byte_dataset(
                    self._args(corpus, manifest),
                    8,
                    b"\n",
                    device=None,
                )
            self.assertIn("--doc-weights 无效", str(ctx.exception))


class AuditDataNearDupContainmentCandidateTests(unittest.TestCase):
    """包含度候选生成：分母取较小一侧且统计所有评估群组的共享 shingle。"""

    def test_short_train_excerpt_found_at_default_audit_floor(self):
        long_doc = _printable("audit-long-source", 2048)
        embedded = long_doc[512:912]
        fillers = [_printable(f"audit-filler-{index}", 600) for index in range(3)]
        docs = [embedded, fillers[0], fillers[1], long_doc, fillers[2]]
        separator = b"\n\n"
        raw = bytearray(separator.join(docs))
        train_end = (
            len(embedded) + 2 * len(separator) + len(fillers[0]) + len(separator) + len(fillers[1])
        )
        for floor in (0.1, 0.5):
            collected = experiment.collect_near_duplicate_pair_scores(
                raw,
                separator,
                train_end,
                {"val": (train_end, len(raw))},
                [],
                threshold=0.8,
                shingle_bytes=8,
                score_floor=floor,
            )
            self.assertEqual(collected["candidate_generation"], "exact_containment")
            pairs = collected["pairs"]
            hits = [pair for pair in pairs if pair["containment"] >= 0.8 and pair["jaccard"] < 0.8]
            self.assertEqual(len(hits), 1, f"floor={floor}: {pairs}")
            self.assertEqual(hits[0]["eval_split"], "val")
            # 默认审计口径 floor=min(0.5, max(0.01, 0.8-0.1))=0.5 不得漏检。
            self.assertTrue(pairs, f"floor={floor} 无候选")

    def test_every_eval_group_sharing_shingles_is_candidate(self):
        shared = _printable("audit-shared-train", 600)
        filler = _printable("audit-superset-filler", 800)
        superset = shared + filler
        separator = b"\n\n"
        raw = bytearray(separator.join([shared, superset, shared]))
        train_end = len(shared) + len(separator)
        collected = experiment.collect_near_duplicate_pair_scores(
            raw,
            separator,
            train_end,
            {"val": (train_end, len(raw))},
            [],
            threshold=0.8,
            shingle_bytes=8,
            score_floor=0.5,
        )
        pairs = collected["pairs"]
        eval_spans = [tuple(pair["eval_group"][:2]) for pair in pairs]
        e1_start = train_end
        e1_end = e1_start + len(superset)
        e2_start = e1_end + len(separator)
        e2_end = e2_start + len(shared)
        self.assertEqual(len(pairs), 2, eval_spans)
        self.assertIn((e1_start, e1_end), eval_spans)
        self.assertIn((e2_start, e2_end), eval_spans)
        exact = next(pair for pair in pairs if tuple(pair["eval_group"][:2]) == (e2_start, e2_end))
        self.assertGreaterEqual(exact["jaccard"], 0.999)
        self.assertGreaterEqual(exact["containment"], 0.999)


class AuditDataScorecardExactDuplicateTests(unittest.TestCase):
    """评分卡：精确重复评估群组与硬门违规必须反映到重复维度/整体通过。"""

    @staticmethod
    def _report() -> dict:
        return {
            "splits": {
                "train": {"fraction": 0.8, "nominal_fraction": 0.8},
                "val": {"fraction": 0.2, "nominal_fraction": 0.2},
            },
            "violations": [],
            "leakage_violations": [],
            "evaluation_violations": [],
        }

    def test_exact_duplicate_eval_groups_fail_duplication_dimension(self):
        report = self._report()
        report["evaluation_violations"] = ["val: 检测到 1 个完全重复的群组（重复样本/标签噪声）"]
        report["groups"] = {
            "content_duplicates": {
                "per_split": {
                    "train": {"groups": 6, "unique_groups": 6, "within_split_duplicates": 0},
                    "val": {"groups": 2, "unique_groups": 1, "within_split_duplicates": 1},
                },
                "cross_split": {},
            }
        }
        card = experiment.build_data_quality_scorecard(report)
        duplication = next(entry for entry in card["dimensions"] if entry["name"] == "duplication")
        self.assertFalse(duplication["passed"])
        self.assertLess(duplication["score"], 100.0)
        self.assertTrue(any("完全重复" in item for item in duplication["reasons"]))
        self.assertEqual(card["hard_gate_violations"], 1)
        self.assertFalse(card["overall_passed"])
        self.assertTrue(any("重复" in item for item in card["recommendations"]))

    def test_evaluation_violations_without_groups_detail_still_fail(self):
        report = self._report()
        report["evaluation_violations"] = ["val: 检测到 2 个完全重复的群组（重复样本/标签噪声）"]
        card = experiment.build_data_quality_scorecard(report)
        duplication = next(entry for entry in card["dimensions"] if entry["name"] == "duplication")
        self.assertFalse(duplication["passed"])
        self.assertLess(duplication["score"], 100.0)
        self.assertFalse(card["overall_passed"])

    def test_hard_gate_violations_block_overall_passed(self):
        report = self._report()
        report["violations"] = [
            "train: 训练集清洗对照了 test 内容（显式开启 --clean-train-against-test）"
        ]
        card = experiment.build_data_quality_scorecard(report)
        self.assertEqual(card["hard_gate_violations"], 1)
        self.assertTrue(all(entry["passed"] for entry in card["dimensions"]))
        # docstring 口径：overall_passed = 全部子维度通过且无硬门违规。
        self.assertFalse(card["overall_passed"])

    def test_real_audit_with_duplicate_val_groups_not_reported_as_passing(self):
        separator = b"\n"
        docs = [_printable(f"scorecard-doc-{index}", 800) for index in range(8)]
        docs[7] = docs[6]  # 两个相同群组落在 val
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_bytes(separator.join(docs) + separator)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.25,
                test_fraction=0.0,
                group_separator=separator,
            )
            self.assertEqual(dataset.groups_per_split["val"], 2)
            audit = experiment.audit_data_splits(dataset)
            self.assertTrue(audit["evaluation_violations"])
            card = audit["data_quality_scorecard"]
            duplication = next(
                entry for entry in card["dimensions"] if entry["name"] == "duplication"
            )
            self.assertFalse(duplication["passed"])
            self.assertGreaterEqual(card["hard_gate_violations"], 1)
            self.assertFalse(card["overall_passed"])


class AuditDataSplitRepresentativenessExclusionTests(unittest.TestCase):
    """切分代表性：train 群组长度分布必须扣除训练清洗剔除的群组。"""

    def test_length_tv_uses_effective_train_groups(self):
        separator = b"\n"
        train_lengths = [200, 200, 200, 200, 200, 200, 4000, 4000]
        val_lengths = [200, 200, 4000, 4000, 500, 500, 500, 500]
        train_docs = [
            _printable(f"rep-train-{index}", length) for index, length in enumerate(train_lengths)
        ]
        train_docs[7] = train_docs[6]  # 重复的 4000B 群组会被去重清洗剔除
        val_docs = [
            _printable(f"rep-val-{index}", length) for index, length in enumerate(val_lengths)
        ]
        raw = separator.join(train_docs + val_docs) + separator
        train_total = sum(train_lengths) + len(train_lengths)
        val_fraction = (len(raw) - train_total) / len(raw)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_bytes(raw)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=val_fraction,
                test_fraction=0.0,
                group_separator=separator,
                deduplicate_train_groups=True,
            )
            self.assertTrue(dataset.train_excluded_spans)
            raw_train_lengths = _group_length_distribution(dataset, "train")
            effective_train_lengths = _group_length_distribution(
                dataset, "train", dataset.train_excluded_spans
            )
            self.assertEqual(len(raw_train_lengths), 8)
            self.assertEqual(len(effective_train_lengths), 7)
            self.assertEqual(sorted(effective_train_lengths), [200] * 6 + [4000])

            report = assess_split_representativeness(dataset)
            entry = report["results"]["val"]
            self.assertFalse(entry.get("skipped", False))
            self.assertGreaterEqual(entry["bytes"], 4096)
            val_lengths_actual = _group_length_distribution(dataset, "val")
            expected_tv = _length_distribution_tv(effective_train_lengths, val_lengths_actual)
            raw_tv = _length_distribution_tv(raw_train_lengths, val_lengths_actual)
            self.assertEqual(entry["length_tv"], expected_tv)
            self.assertNotEqual(entry["length_tv"], raw_tv)
            self.assertTrue(entry["length_tv_exceeds_warn"])
