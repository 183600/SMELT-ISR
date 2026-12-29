"""A2 数据管线审计（2026-12-29）确认缺陷的回归测试。

每个测试类对应 report ``audit_20261229/A2-data.md`` 中的一个已复现并修复
的问题：

- 群组分隔符中的 NUL / 非 UTF-8 字节被误报为文本损坏并推荐删 0 字节清洗；
- 文档加权采样的均匀基线/TV 把清洗、train_scale 剔除的起点算进去；
- 渐进清洗快照的按原因归因与真实组合 ``ByteDataset`` 不一致；
- ``solve_mixture_weights`` 接受训练集内无任何可采样起点的目标领域；
- 重切分候选切分点取群组内容末端（分隔符之前）而非主协议群组起点；
- 数据血缘把 eval 输入边挂到 corrupt/degenerate 等非 eval 依赖清洗阶段；
- ``audit_data_splits`` 内嵌 processing 记录不读取预注册来源元数据。
"""

import hashlib
import json
import random
import tempfile
import types
import unittest
from pathlib import Path

from _core_support import *


def _text(tag: str, size: int = 160) -> bytes:
    """确定性可打印文本（不含分隔符/NUL）。"""
    rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big"))
    return (tag + " ").encode() + bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz ") for _ in range(size))


class TrainTextIntegritySeparatorTests(unittest.TestCase):
    """NUL / 非 UTF-8 群组分隔符不能算作文本损坏（A2 发现 2）。"""

    @staticmethod
    def _valid_group_corpus(separator: bytes, groups: int = 12) -> bytes:
        docs = [(f"document {i} lorem ipsum dolor sit amet " * 12).encode("utf-8") for i in range(groups)]
        return separator.join(docs) + separator

    def test_nul_and_non_utf8_separators_are_not_corruption(self):
        for separator in (b"\x00", b"\xff"):
            with self.subTest(separator=separator), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "separator.bin"
                path.write_bytes(self._valid_group_corpus(separator))
                dataset = experiment.ByteDataset(
                    str(path),
                    seq_len=16,
                    val_fraction=0.2,
                    test_fraction=0.2,
                    group_separator=separator,
                )
                record = experiment.build_data_processing_record(dataset)
                self.assertEqual(
                    record["text_integrity"],
                    {"utf8_replacements": 0, "nul_bytes": 0},
                )
                issues = [
                    item
                    for item in experiment.recommend_cleaning(dataset)["recommendations"]
                    if item["issue"] == "text_integrity"
                ]
                self.assertEqual(issues, [])
                self.assertNotIn(
                    "drop_train_corrupt_groups",
                    experiment._progressive_default_steps(dataset),
                )
                # 自动渐进工作流不应选中「删 0 字节」的损坏清洗步骤。
                self.assertEqual(experiment.progressive_cleaning_workflow(dataset), [])

    def test_real_corruption_in_group_still_detected(self):
        # 未排除分隔符后，真正的损坏字节仍必须被报出并推荐整组清洗。
        docs = [(f"clean document {i} " * 20).encode("utf-8") for i in range(12)]
        docs[3] = b"corrupt group ->\x00<- " + b"lorem ipsum " * 20
        path_data = b"\n".join(docs) + b"\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.bin"
            path.write_bytes(path_data)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
            )
            record = experiment.build_data_processing_record(dataset)
            self.assertGreater(record["text_integrity"]["nul_bytes"], 0)
            issues = [
                item
                for item in experiment.recommend_cleaning(dataset)["recommendations"]
                if item["issue"] == "text_integrity"
            ]
            self.assertEqual(len(issues), 1)
            self.assertEqual(
                issues[0]["recommended_flags"],
                ["drop_train_corrupt_groups (estimated groups: 1)"],
            )

    def test_cleaned_corrupt_groups_are_excluded_from_text_integrity(self):
        # 与 audit_data_splits 同口径：已被清洗剔除的群组不再计入
        # data_processing.text_integrity，否则清洗后的记录仍报损坏。
        docs = [(f"clean document {i} " * 20).encode("utf-8") for i in range(12)]
        docs[3] = b"corrupt group ->\x00<- " + b"lorem ipsum " * 20
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
                drop_train_corrupt_groups=True,
            )
            self.assertGreater(dataset.train_cleaning["groups_dropped"], 0)
            record = experiment.build_data_processing_record(dataset)
            self.assertEqual(
                record["text_integrity"],
                {"utf8_replacements": 0, "nul_bytes": 0},
            )
            self.assertEqual(
                [
                    item
                    for item in experiment.recommend_cleaning(dataset)["recommendations"]
                    if item["issue"] == "text_integrity"
                ],
                [],
            )


class DocWeightingEffectiveSupportTests(unittest.TestCase):
    """doc-weights 的均匀基线/TV 必须以有效支持为口径（A2 发现 1）。"""

    @staticmethod
    def _write_corpus(tmp: str) -> Path:
        rng = random.Random(1)
        docs = [
            f"doc{index} ".encode() + bytes(rng.choice(b"abcdefghij") for _ in range(150))
            for index in range(8)
        ]
        docs.insert(3, docs[1])  # 与群组 1 完全重复，会被 dedup 剔除
        docs.insert(6, docs[2])
        docs += [
            f"valdoc{index} ".encode() + bytes(rng.choice(b"klmnopqrst") for _ in range(200))
            for index in range(3)
        ]
        path = Path(tmp) / "corpus.bin"
        path.write_bytes(b"\n".join(docs) + b"\n")
        return path

    def test_equal_weights_with_cleaning_report_zero_tv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.0,
                "group_separator": b"\n",
                "deduplicate_train_groups": True,
            }
            base = experiment.ByteDataset(str(path), **common)
            self.assertGreater(base.train_cleaning["groups_dropped"], 0)
            weights = [1.0] * sum(base.groups_per_split.values())
            weighted = experiment.ByteDataset(
                str(path),
                **common,
                doc_weights=weights,
                doc_weights_manifest_sha256="x",
            )
            payload = weighted.doc_weighting
            # 全等权重不改变相对分布；相对实际无加权采样口径 TV 应为 0。
            self.assertAlmostEqual(payload["group_mass_total_variation"], 0.0, places=9)
            self.assertAlmostEqual(
                payload["unweighted_top_group_share"],
                payload["weighted_top_group_share"],
                places=9,
            )

    def test_train_scale_does_not_mark_positive_weights_as_zero_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.0,
                "group_separator": b"\n",
                "train_scale": 0.5,
            }
            base = experiment.ByteDataset(str(path), **common)
            weights = [1.0] * sum(base.groups_per_split.values())
            dataset = experiment.ByteDataset(
                str(path),
                **common,
                doc_weights=weights,
                doc_weights_manifest_sha256="x",
            )
            payload = dataset.doc_weighting
            self.assertAlmostEqual(payload["group_mass_total_variation"], 0.0, places=9)
            self.assertEqual(payload["train_groups_with_zero_weight"], 0)

    def test_weighting_shift_remains_nonzero_with_non_equal_weights(self):
        # 修正基线口径不能把真正的权重效应也抹成 0。
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.0,
                "group_separator": b"\n",
            }
            base = experiment.ByteDataset(str(path), **common)
            weights = [10.0] + [1.0] * (sum(base.groups_per_split.values()) - 1)
            dataset = experiment.ByteDataset(
                str(path),
                **common,
                doc_weights=weights,
                doc_weights_manifest_sha256="x",
            )
            self.assertGreater(dataset.doc_weighting["group_mass_total_variation"], 0.03)


class ProgressiveCleaningAttributionTests(unittest.TestCase):
    """渐进清洗快照的按原因归因按 ByteDataset 固定顺序重算（A2 发现 3）。"""

    @staticmethod
    def _overlap_corpus(tmp: str) -> Path:
        docs = [_text(f"train doc {index}", 200) for index in range(10)]
        valdoc = _text("shared val document content", 400)
        # train 群组：既是 val 的近重复，又含一个非法 UTF-8 字节，
        # 同时命中 corrupt / near_duplicate（与 shared_chunks）。
        docs[2] = valdoc[:200] + b"\xff" + valdoc[201:]
        docs += [valdoc, _text("val doc 2", 300), _text("test doc 1", 300)]
        path = Path(tmp) / "overlap.bin"
        path.write_bytes(b"\n".join(docs) + b"\n")
        return path

    def test_default_auto_steps_match_combined_byteset_reason_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._overlap_corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.15,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            base = experiment.ByteDataset(str(path), **common)
            reports = experiment.progressive_cleaning_workflow(base)
            steps = [report["enabled_flags"][0] for report in reports]
            self.assertGreaterEqual(len(steps), 2)
            self.assertIn("drop_train_corrupt_groups", steps)
            self.assertIn("drop_train_near_duplicate_groups", steps)
            snapshot = reports[-1]["protocol"]
            real = experiment.ByteDataset(
                str(path),
                **common,
                **dict.fromkeys(steps, True),
            )
            actual = experiment.build_data_processing_record(real)
            self.assertEqual(snapshot["cleaning_kinds"], actual["cleaning_kinds"])
            self.assertEqual(snapshot["dropped_bytes_by_reason"], actual["dropped_bytes_by_reason"])
            self.assertEqual(snapshot["protocol"], actual["protocol"])
            self.assertEqual(snapshot["protocol_sha256"], actual["protocol_sha256"])
            self.assertEqual(
                snapshot["protocol"]["effective_train_sha256"],
                actual["protocol"]["effective_train_sha256"],
            )

    def test_explicit_noncanonical_order_still_matches_combined_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._overlap_corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.15,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            base = experiment.ByteDataset(str(path), **common)
            reports = experiment.progressive_cleaning_workflow(
                base,
                steps=["drop_train_corrupt_groups", "drop_train_near_duplicate_groups"],
            )
            snapshot = reports[-1]["protocol"]
            real = experiment.ByteDataset(
                str(path),
                **common,
                drop_train_corrupt_groups=True,
                drop_train_near_duplicate_groups=True,
            )
            actual = experiment.build_data_processing_record(real)
            self.assertEqual(snapshot["dropped_bytes_by_reason"], actual["dropped_bytes_by_reason"])
            self.assertEqual(snapshot["protocol_sha256"], actual["protocol_sha256"])


class MixtureUnachievableTargetTests(unittest.TestCase):
    """目标领域在训练集内无任何可采样起点时必须拒绝（A2 发现 7）。"""

    def test_solver_rejects_target_domain_with_zero_train_starts(self):
        solved = experiment.solve_mixture_weights(
            {"news": 0.5, "wiki": 0.5},
            ["news", "wiki"],
            [0, 10],
        )
        self.assertFalse(solved["ok"])
        self.assertEqual(len(solved["violations"]), 1)
        self.assertIn("news", solved["violations"][0])
        self.assertIn("没有可采样", solved["violations"][0])

    def test_dataset_construction_rejects_unattainable_mixture(self):
        docs = [
            f"A doc {index} ".encode() + b"alpha beta gamma delta " * 20 for index in range(8)
        ]
        docs += [b"B"] * 4  # 1 字节群组：任何 split 都没有完整窗口起点
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
            with self.assertRaises(ValueError) as ctx:
                experiment.ByteDataset(
                    str(path),
                    seq_len=16,
                    val_fraction=0.2,
                    test_fraction=0.0,
                    group_separator=b"\n",
                    mixture_spec=spec,
                    mixture_domains=["A"] * 8 + ["B"] * 4,
                )
            self.assertIn("不可达成", str(ctx.exception))
            self.assertIn("B", str(ctx.exception))

    def test_achievable_target_still_solves_to_target_shares(self):
        solved = experiment.solve_mixture_weights(
            {"news": 0.5, "wiki": 0.5},
            ["news", "wiki", "news", "wiki"],
            [10, 10, 10, 10],
        )
        self.assertTrue(solved["ok"])
        self.assertAlmostEqual(solved["achieved_proportions"]["news"], 0.5, places=9)
        self.assertAlmostEqual(solved["achieved_proportions"]["wiki"], 0.5, places=9)


class ResplitGroupCutCandidateTests(unittest.TestCase):
    """重切分候选切分点使用主协议的群组起点口径（A2 发现 4）。"""

    def test_candidates_are_group_starts_and_include_observed_cuts(self):
        separator = b"<!--SEP-->"
        data = separator.join(
            f"doc{index} ".encode() + b"abcdefghij " * 30 for index in range(6)
        ) + separator
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(data)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.2,
                group_separator=separator,
            )
            cuts = experiment._resplit_cut_candidates(dataset)
            self.assertIsInstance(cuts, list)
            self.assertEqual(cuts, sorted(set(cuts)))
            self.assertTrue(all(0 < cut < dataset.num_bytes for cut in cuts))
            # 候选点都是分隔符之后的群组起点（与 _snap_group_split 一致）。
            for cut in cuts:
                self.assertEqual(
                    bytes(dataset._raw[cut - len(separator) : cut]),
                    separator,
                )
            # 观测切分点必须落在同一候选空间内，避免 observed_z 口径错位。
            self.assertIn(dataset.group_cuts["train"], cuts)
            self.assertIn(dataset.group_cuts["val"], cuts)


class DataLineageEvalDependencyTests(unittest.TestCase):
    """数据血缘只给 eval 依赖清洗种类添加 eval 输入边（A2 发现 5）。"""

    def test_corrupt_stage_does_not_consume_eval_content(self):
        rng = random.Random(77)
        docs = [
            f"doc{index} ".encode() + bytes(rng.choice(b"abcdef") for _ in range(150))
            for index in range(10)
        ]
        docs.insert(4, b"bad " + bytes(rng.choice(b"abcdef") for _ in range(140)) + b"\xff")
        docs.insert(6, docs[0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lineage.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.15,
                test_fraction=0.0,
                group_separator=b"\n",
                deduplicate_train_groups=True,
                drop_train_corrupt_groups=True,
            )
            args = types.SimpleNamespace(
                split_policy="contiguous",
                data=str(path),
                data_sha256=dataset.data_sha256,
                time_order_evidence=None,
                mode="smoke",
                seed=1,
            )
            lineage = experiment.build_data_lineage(dataset, args)
            nodes = {node["id"]: node for node in lineage["nodes"]}
            edges = {(edge["from"], edge["to"]) for edge in lineage["edges"]}
            self.assertEqual(lineage["cleaning_kinds"], ["duplicate", "corrupt"])
            self.assertIn("val_raw", nodes["clean_duplicate"]["inputs"])
            self.assertNotIn("val_raw", nodes["clean_corrupt"]["inputs"])
            self.assertNotIn(("val_raw", "clean_corrupt"), edges)
            self.assertIn(("val_raw", "clean_duplicate"), edges)


class AuditProvenanceArgsTests(unittest.TestCase):
    """audit_data_splits 内嵌 processing 记录透传 args 读取来源元数据（A2 发现 6）。"""

    @staticmethod
    def _prereg(tmp: str) -> Path:
        path = Path(tmp) / "prereg.json"
        path.write_text(
            json.dumps(
                {
                    "metadata": {
                        "source_url": "https://example.org/corpus",
                        "source_license": "CC-BY-4.0",
                        "collection_method": "crawl",
                    }
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_audit_processing_provenance_uses_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.bin"
            path.write_bytes(b"\n".join(_text(f"doc{index}", 150) for index in range(10)) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.2,
                group_separator=b"\n",
            )
            args = types.SimpleNamespace(preregistration=str(self._prereg(tmp)), data_provenance=None)
            audit = experiment.audit_data_splits(dataset, args=args)
            provenance = audit["data_processing"]["data_provenance"]
            self.assertEqual(provenance["metadata"]["source_url"], "https://example.org/corpus")
            self.assertEqual(provenance["metadata"]["source_license"], "CC-BY-4.0")
            self.assertEqual(provenance["metadata"]["collection_method"], "crawl")
            self.assertEqual(provenance["warnings"], [])

            # 不传 args 时保持旧口径（undeclared），但协议指纹不变。
            bare = experiment.audit_data_splits(dataset)
            self.assertEqual(
                bare["data_processing"]["data_provenance"]["metadata"]["source_url"],
                "undeclared",
            )
            self.assertEqual(
                audit["data_processing"]["protocol_sha256"],
                bare["data_processing"]["protocol_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
