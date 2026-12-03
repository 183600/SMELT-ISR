"""数据处理科研方法改进批次（2026-12-03）的回归测试。

覆盖：
- 领域清单接线（--domain-manifest → 子群体偏移审计真实运行）；
- 种子化重切分敏感性审计（part_066 + audit_data_splits 扩展段 +
  生效设置/kwargs/预注册冻结链）；
- 数据卡与数据血缘的接线（构建、导出、提示生成）；
- 渐进清洗工作流修复（快照、步骤标签、只读、确定性）；
- 数据清单写入/核对（part_067 + schema 合法性）。
"""

from _core_support import *
from _core_support import _load_experiment

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path


def _args(**overrides):
    values = {
        "data_methodology_audit": False,
        "shift_null_permutations": None,
        "shift_null_seed": 20261129,
        "train_drift_blocks": None,
        "group_length_diagnostics": False,
        "near_dup_threshold_sensitivity": False,
        "near_dup_containment_audit": False,
        "near_dup_sensitivity_margin": 0.1,
        "subpopulation_shift_audit": False,
        "resplit_sensitivity_audit": False,
        "resplit_count": None,
        "resplit_seed": 20261203,
        "time_order_evidence": None,
        "domain_manifest_evidence": None,
        "domain_manifest_sha256": None,
        "domain_manifest": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _printable(tag: str, size: int) -> bytes:
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        out.extend(32 + (value % 95) for value in raw)
        counter += 1
    return bytes(out[:size])


class DomainManifestWiringTests(unittest.TestCase):
    """--domain-manifest 从「解析后即忽略」到子群体审计真实运行。"""

    def test_data_protocol_cli_setup_parses_domain_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "domains.jsonl"
            path.write_text(
                '{"group_id": 0, "domain": "a"}\n'
                '{"group_id": 1, "domain": "b"}\n',
                encoding="utf-8",
            )
            args = _args(
                group_separator="\\n",
                deduplicate_train_groups=False,
                drop_train_shared_chunks=False,
                drop_train_near_duplicate_groups=False,
                near_duplicate_audit=False,
                near_duplicate_threshold=0.8,
                near_duplicate_shingle_bytes=8,
                clean_train_against_test=False,
                drop_train_corrupt_groups=False,
                drop_train_corrupt_bytes=False,
                drop_train_degenerate_groups=False,
                drop_train_degenerate_runs=False,
                domain_justification=None,
                split_policy="contiguous",
                time_order_manifest=None,
                domain_manifest=str(path),
            )
            _, time_evidence = experiment.data_protocol_cli_setup(args)
            self.assertIsNone(time_evidence)
            evidence = args.domain_manifest_evidence
            self.assertIsNotNone(evidence)
            self.assertEqual(evidence["schema"], "smelt-isr/domain-manifest/v1")
            self.assertEqual(evidence["records"], 2)
            self.assertEqual(evidence["domains"], ["a", "b"])
            self.assertTrue(evidence["ok"])
            self.assertEqual(
                args.domain_manifest_sha256,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )

    def test_invalid_domain_manifest_fails_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"group_id": "x", "domain": "a"}\n', encoding="utf-8")
            args = _args(
                group_separator="\\n",
                deduplicate_train_groups=False,
                drop_train_shared_chunks=False,
                drop_train_near_duplicate_groups=False,
                near_duplicate_audit=False,
                near_duplicate_threshold=0.8,
                near_duplicate_shingle_bytes=8,
                clean_train_against_test=False,
                drop_train_corrupt_groups=False,
                drop_train_corrupt_bytes=False,
                drop_train_degenerate_groups=False,
                drop_train_degenerate_runs=False,
                domain_justification=None,
                split_policy="contiguous",
                time_order_manifest=None,
                domain_manifest=str(path),
            )
            with self.assertRaises(ValueError) as ctx:
                experiment.data_protocol_cli_setup(args)
            self.assertIn("--domain-manifest", str(ctx.exception))
            self.assertIsNone(args.domain_manifest_evidence)

    def test_subpopulation_shift_runs_end_to_end(self):
        separator = b"\n"
        docs = [
            _printable(f"wired-{index}", 300) for index in range(12)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_bytes(separator.join(docs) + separator)
            manifest_path = Path(tmp) / "domains.jsonl"
            lines = []
            for index in range(len(docs)):
                domain = "news" if index % 3 == 0 else "wiki"
                lines.append(
                    json.dumps(
                        {"group_id": index, "domain": domain}
                    )
                )
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            args = _args(
                data=str(corpus),
                seq_len=16,
                val_fraction=0.25,
                test_fraction=0.0,
                group_separator="\\n",
                deduplicate_train_groups=False,
                drop_train_shared_chunks=False,
                drop_train_near_duplicate_groups=False,
                near_duplicate_audit=False,
                near_duplicate_threshold=0.8,
                near_duplicate_shingle_bytes=8,
                clean_train_against_test=False,
                drop_train_corrupt_groups=False,
                drop_train_corrupt_bytes=False,
                drop_train_degenerate_groups=False,
                drop_train_degenerate_runs=False,
                domain_justification=None,
                split_policy="contiguous",
                time_order_manifest=None,
                domain_manifest=str(manifest_path),
                subpopulation_shift_audit=True,
            )
            separator_bytes = b"\n"
            experiment.data_protocol_cli_setup(args)
            kwargs = experiment.data_methodology_audit_kwargs(args)
            self.assertIn("domain_manifest", kwargs)
            dataset = experiment.ByteDataset(
                str(corpus),
                seq_len=16,
                val_fraction=0.25,
                test_fraction=0.0,
                group_separator=separator_bytes,
            )
            audit = experiment.audit_data_splits(dataset, **kwargs)
            section = audit.get("subpopulation_shift")
            self.assertIsNotNone(section)
            self.assertTrue(section["available"])
            self.assertEqual(section["domain_count"], 2)
            self.assertIn("news", section["domains"])
            self.assertIn("wiki", section["domains"])
            self.assertIn("manifest_sha256", section)


class ResplitSensitivityTests(unittest.TestCase):
    """种子化重切分敏感性审计：统计、确定性与接线。"""

    @classmethod
    def _dataset(cls, tmp: str, *, separator=None, val=0.2, test=0.0):
        path = Path(tmp) / "corpus.bin"
        if separator is None:
            part_a = bytes([97]) * 20000 + bytes(range(97, 123)) * 300
            part_b = bytes([65]) * 2000 + bytes(range(65, 91)) * 200
            path.write_bytes(part_a + part_b)
        else:
            docs = [_printable(f"resplit-{i}", 240) for i in range(60)]
            path.write_bytes(separator.join(docs) + separator)
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=val,
            test_fraction=test,
            group_separator=separator,
        )

    def test_section_available_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            first = experiment.build_resplit_sensitivity(
                dataset, count=5, seed=20261203
            )
            second = experiment.build_resplit_sensitivity(
                dataset, count=5, seed=20261203
            )
            self.assertTrue(first["available"])
            self.assertEqual(first["count_used"], 5)
            self.assertEqual(first, second)
            summary = first["summary"]
            self.assertIn("train_val_unigram_js", summary)
            self.assertIn("train_val_bigram_js", summary)
            unigram_summary = summary["train_val_unigram_js"]
            self.assertIn("mean", unigram_summary)
            self.assertIn("sd", unigram_summary)
            self.assertIn("observed", unigram_summary)
            self.assertIn("observed_z", unigram_summary)
            # 逐重切分记录包含切分点与比例
            for record in first["resplits"]:
                self.assertIn("train_end", record)
                self.assertIn("val_end", record)
                self.assertLess(record["train_end"], record["val_end"])
                self.assertGreater(record["val_fraction"], 0.0)
            payload = json.dumps(first, ensure_ascii=False)
            self.assertIn("resplit-sensitivity", payload)

    def test_different_seed_gives_different_resplits(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            first = experiment.build_resplit_sensitivity(
                dataset, count=4, seed=1
            )
            second = experiment.build_resplit_sensitivity(
                dataset, count=4, seed=2
            )
            first_bounds = [
                (r["train_end"], r["val_end"]) for r in first["resplits"]
            ]
            second_bounds = [
                (r["train_end"], r["val_end"]) for r in second["resplits"]
            ]
            self.assertNotEqual(first_bounds, second_bounds)

    def test_invalid_parameters_degrade_with_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            for bad in (0, 1, 65, "x", True):
                section = experiment.build_resplit_sensitivity(
                    dataset, count=bad
                )
                self.assertFalse(section["available"])
                self.assertIn("reason", section)

    def test_protocol_fractions_respected_without_discards(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(
                tmp, separator=b"\n", val=0.05, test=0.05
            )
            section = experiment.build_resplit_sensitivity(
                dataset, count=8, seed=20261203
            )
            self.assertTrue(section["available"])
            # 抖动边界交叉的重切分按顺序约束重选，不应成片丢弃。
            self.assertEqual(section["count_used"], 8)
            self.assertEqual(section["discarded"], 0)
            for record in section["resplits"]:
                self.assertGreaterEqual(record["val_fraction"], 0.02)
                self.assertLess(record["val_fraction"], 0.15)

    def test_cleaned_train_content_excluded_from_observed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.bin"
            docs = []
            for index in range(60):
                if index % 9 == 0:
                    docs.append(b"\x00" * 240)
                else:
                    docs.append(_printable(f"clean-{index}", 240))
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=b"\n",
                drop_train_degenerate_groups=True,
            )
            self.assertTrue(dataset.train_excluded_spans)
            section = experiment.build_resplit_sensitivity(
                dataset, count=3, seed=7
            )
            self.assertTrue(section["available"])

    def test_audit_data_splits_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            audit = experiment.audit_data_splits(
                dataset,
                resplit_count=4,
                resplit_seed=11,
            )
            section = audit.get("resplit_sensitivity")
            self.assertIsNotNone(section)
            self.assertTrue(section["available"])
            self.assertEqual(section["count_used"], 4)

    def test_section_absent_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            audit = experiment.audit_data_splits(dataset)
            self.assertNotIn("resplit_sensitivity", audit)

    # ------------------------------------------------------------------
    # 生效设置 / kwargs / 预注册冻结
    # ------------------------------------------------------------------
    def test_flag_enables_default_count(self):
        settings = experiment.data_methodology_effective_settings(
            _args(resplit_sensitivity_audit=True)
        )
        self.assertTrue(settings["resplit_sensitivity_audit"])
        self.assertEqual(settings["resplit_count"], 12)
        kwargs = experiment.data_methodology_audit_kwargs(
            _args(resplit_sensitivity_audit=True)
        )
        self.assertEqual(kwargs["resplit_count"], 12)
        self.assertEqual(kwargs["resplit_seed"], 20261203)

    def test_master_switch_does_not_enable_resplit(self):
        settings = experiment.data_methodology_effective_settings(
            _args(data_methodology_audit=True)
        )
        self.assertFalse(settings["resplit_sensitivity_audit"])
        self.assertEqual(settings["resplit_count"], 0)
        self.assertNotIn(
            "resplit_count",
            experiment.data_methodology_audit_kwargs(
                _args(data_methodology_audit=True)
            ),
        )

    def test_explicit_count_overrides(self):
        settings = experiment.data_methodology_effective_settings(
            _args(resplit_count=6)
        )
        self.assertEqual(settings["resplit_count"], 6)
        with self.assertRaises(ValueError):
            experiment.data_methodology_effective_settings(
                _args(resplit_count=1)
            )
        with self.assertRaises(ValueError):
            experiment.data_methodology_effective_settings(
                _args(resplit_count=65)
            )
        self.assertEqual(
            experiment.data_methodology_effective_settings(
                _args(resplit_count=0)
            )["resplit_count"],
            0,
        )

    def test_preregistration_freeze_chain(self):
        enabled = _args(resplit_sensitivity_audit=True)
        error = experiment.preregistration_methodology_extensions_error(
            {}, enabled
        )
        self.assertIsNotNone(error)
        error = experiment.preregistration_methodology_extensions_error(
            {
                "resplit_sensitivity_audit": True,
                "resplit_count": 12,
                "resplit_seed": 20261203,
            },
            enabled,
        )
        self.assertIsNone(error)
        # 关闭时种子不参与核对（与 shift_null_seed 同一口径）。
        error = experiment.preregistration_methodology_extensions_error(
            {"resplit_seed": 1}, _args()
        )
        self.assertIsNone(error)
        # 预注册声明与运行时不一致会被拒绝。
        error = experiment.preregistration_methodology_extensions_error(
            {
                "resplit_sensitivity_audit": True,
                "resplit_count": 5,
            },
            _args(resplit_count=6),
        )
        self.assertIsNotNone(error)


class DataCardWiringTests(unittest.TestCase):
    """数据卡构建与 auto_hints 机械翻译。"""

    def test_build_data_card_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            separator = b"\n"
            docs = [_printable(f"card-{i}", 240) for i in range(30)]
            corpus.write_bytes(separator.join(docs) + separator)
            dataset = experiment.ByteDataset(
                str(corpus),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=separator,
            )
            args = _args(
                data=str(corpus),
                seq_len=16,
                data_sha256=dataset.data_sha256,
                data_bytes=dataset.num_bytes,
                domain_manifest_sha256="ab" * 32,
                domain_manifest_evidence={"ok": True, "sha256": "ab" * 32},
                deduplicate_train_groups=False,
                drop_train_shared_chunks=False,
                drop_train_near_duplicate_groups=False,
                drop_train_corrupt_groups=False,
                drop_train_corrupt_bytes=False,
                drop_train_degenerate_groups=False,
                drop_train_degenerate_runs=False,
                clean_train_against_test=False,
                near_duplicate_audit=False,
                cleaning_domain_justification=None,
                split_policy="contiguous",
                time_order_evidence=None,
            )
            card = experiment.build_data_card(dataset, args)
            self.assertEqual(card["schema"], "smelt-isr/data-card/v1")
            self.assertEqual(
                card["provenance"]["data_sha256"], dataset.data_sha256
            )
            self.assertTrue(card["provenance"]["domain_manifest_used"])
            self.assertEqual(
                card["provenance"]["domain_manifest_sha256"], "ab" * 32
            )
            self.assertEqual(
                card["composition"]["total_bytes"], dataset.num_bytes
            )
            self.assertEqual(
                card["composition"]["tokenization"], "byte-level (0..255)"
            )
            self.assertEqual(card["preprocessing"]["cleaning_kinds"], [])
            self.assertEqual(
                card["preprocessing"]["effective_train_sha256"],
                dataset.effective_train_sha256,
            )
            self.assertEqual(card["limitations"]["auto_hints"], [])
            lines = experiment.print_data_card_summary(card)
            self.assertTrue(any("数据卡" in line for line in lines))

    def test_auto_hints_translate_audit_evidence(self):
        audit = {
            "train_drift": {
                "available": True,
                "exceeds_threshold_pairs": 2,
            },
            "subpopulation_shift": {
                "available": True,
                "warnings": ["domain=x: val 占比 10%"],
            },
        }
        hints = experiment._data_card_auto_hints(audit)
        self.assertEqual(len(hints), 2)
        self.assertTrue(
            any("单一分布训练集" in hint for hint in hints)
        )
        self.assertTrue(any("子群体" in hint for hint in hints))


class DataLineageWiringTests(unittest.TestCase):
    """数据血缘构建与 DOT/Mermaid 导出。"""

    def test_build_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            separator = b"\n"
            docs = [_printable(f"lineage-{i}", 240) for i in range(30)]
            corpus.write_bytes(separator.join(docs) + separator)
            dataset = experiment.ByteDataset(
                str(corpus),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=separator,
            )
            args = _args(
                data=str(corpus),
                seq_len=16,
                data_sha256=dataset.data_sha256,
                mode="B",
                seed=42,
                split_policy="contiguous",
                time_order_evidence=None,
            )
            lineage = experiment.build_data_lineage(dataset, args)
            self.assertEqual(lineage["schema"], "smelt-isr/data-lineage/v1")
            node_ids = {node["id"] for node in lineage["nodes"]}
            self.assertIn("raw", node_ids)
            self.assertIn("split", node_ids)
            self.assertIn("effective_train", node_ids)
            self.assertIn("reference_baselines", node_ids)
            self.assertIn("model_training", node_ids)
            edge_pairs = {
                (edge["from"], edge["to"]) for edge in lineage["edges"]
            }
            self.assertIn(("raw", "split"), edge_pairs)
            self.assertIn(("effective_train", "model_training"), edge_pairs)

            json_path = Path(tmp) / "lineage.json"
            dot_path = Path(tmp) / "lineage.dot"
            mermaid_path = Path(tmp) / "lineage.mmd"
            written = experiment.export_data_lineage_all(
                lineage, str(json_path), str(dot_path), str(mermaid_path)
            )
            self.assertEqual(len(written), 3)
            reloaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(
                reloaded["manifest_version"]
                if "manifest_version" in reloaded
                else reloaded["schema"],
                "smelt-isr/data-lineage/v1",
            )
            dot_text = dot_path.read_text(encoding="utf-8")
            self.assertTrue(dot_text.startswith("digraph data_lineage"))
            self.assertIn("->", dot_text)
            mermaid_text = mermaid_path.read_text(encoding="utf-8")
            self.assertTrue(mermaid_text.startswith("flowchart LR"))
            self.assertIn("-->", mermaid_text)

    def test_eval_side_edge_disclosed_for_eval_dependent_cleaning(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            separator = b"\n"
            base = _printable("eval-dep-base", 480)
            variant = base.replace(b"a", b"b", 1)
            docs = [
                base,
                _printable("eval-dep-mid", 480),
                variant,
                _printable("eval-dep-val", 480),
            ]
            corpus.write_bytes(separator.join(docs) + separator)
            dataset = experiment.ByteDataset(
                str(corpus),
                seq_len=16,
                val_fraction=0.25,
                test_fraction=0.0,
                group_separator=separator,
                deduplicate_train_groups=True,
            )
            self.assertIn("duplicate", dataset.train_cleaning["cleaning_kinds"])
            args = _args(
                data=str(corpus),
                seq_len=16,
                data_sha256=dataset.data_sha256,
                mode="B",
                seed=42,
                split_policy="contiguous",
                time_order_evidence=None,
            )
            lineage = experiment.build_data_lineage(dataset, args)
            self.assertEqual(
                lineage["eval_splits_used_for_cleaning"], ["val"]
            )


class ProgressiveCleaningWorkflowTests(unittest.TestCase):
    """渐进清洗工作流修复后的行为契约。"""

    @classmethod
    def _dataset(cls, tmp: str, *, separator=None, corrupt=True):
        path = Path(tmp) / "corpus.bin"
        if separator is None:
            body = b"".join(_printable(f"pg-{i}", 240) for i in range(40))
            if corrupt:
                body = body[:2000] + b"\x00\xff" + body[2002:]
            path.write_bytes(body)
        else:
            docs = []
            for index in range(40):
                if index % 8 == 0 and corrupt:
                    docs.append(b"\x00" + _printable(f"pg-{index}", 239))
                else:
                    docs.append(_printable(f"pg-{index}", 240))
            path.write_bytes(b"\n".join(docs) + b"\n")
        return experiment.ByteDataset(
            str(path),
            seq_len=16,
            val_fraction=0.2,
            test_fraction=0.0,
            group_separator=separator,
        )

    def test_explicit_steps_label_kinds_and_freeze_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, separator=b"\n")
            reports = experiment.progressive_cleaning_workflow(
                dataset,
                steps=["drop_train_corrupt_groups"],
            )
            self.assertEqual(len(reports), 1)
            report = reports[0]
            self.assertEqual(report["cleaning_kinds"], ["corrupt"])
            self.assertGreater(report["dropped_bytes"], 0)
            self.assertEqual(
                report["protocol"]["schema"],
                "smelt-isr/data-processing/v1",
            )
            self.assertEqual(
                report["protocol"]["cleaning_kinds"], ["corrupt"]
            )
            self.assertIn("protocol_sha256", report["protocol"])
            self.assertEqual(
                report["retained_train_bytes"],
                dataset.split_bounds["train"][1] - report["dropped_bytes"],
            )

    def test_auto_steps_from_recommendations(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, separator=b"\n")
            reports = experiment.progressive_cleaning_workflow(dataset)
            self.assertTrue(reports)
            for report in reports:
                self.assertTrue(report["cleaning_kinds"])
                self.assertIn("step_stats", report)

    def test_unknown_step_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, separator=b"\n")
            with self.assertRaises(ValueError) as ctx:
                experiment.progressive_cleaning_workflow(
                    dataset, steps=["drop_nonexistent"]
                )
            self.assertIn("未知的清洗步骤", str(ctx.exception))

    def test_workflow_is_read_only_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, separator=b"\n")
            before = (
                dataset.train_cleaning,
                list(dataset.train_excluded_spans),
                dataset.effective_train_sha256,
                dict(dataset.split_sha256),
            )
            first = experiment.progressive_cleaning_workflow(
                dataset, steps=["drop_train_corrupt_groups"]
            )
            second = experiment.progressive_cleaning_workflow(
                dataset, steps=["drop_train_corrupt_groups"]
            )
            self.assertEqual(first, second)
            after = (
                dataset.train_cleaning,
                list(dataset.train_excluded_spans),
                dataset.effective_train_sha256,
                dict(dataset.split_sha256),
            )
            self.assertEqual(before, after)

    def test_separator_less_corpus_uses_byte_level_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, separator=None)
            reports = experiment.progressive_cleaning_workflow(
                dataset, steps=["drop_train_corrupt_bytes"]
            )
            self.assertEqual(reports[0]["cleaning_kinds"], ["corrupt_bytes"])
            self.assertGreater(reports[0]["dropped_bytes"], 0)
            # 自动路径不会在无分隔符时调用近重复规划器（此前会
            # ValueError）。
            auto = experiment.progressive_cleaning_workflow(dataset)
            for report in auto:
                self.assertNotIn(
                    "near_duplicate", report["cleaning_kinds"]
                )

    def test_clean_corpus_without_recommendations_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clean.bin"
            path.write_bytes(
                b"".join(_printable(f"cc-{i}", 240) for i in range(40))
            )
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.2, test_fraction=0.0
            )
            reports = experiment.progressive_cleaning_workflow(
                dataset, steps=[]
            )
            self.assertEqual(reports, [])


class DataManifestTests(unittest.TestCase):
    """数据清单：构建、冻结写入、核对与模式互斥。"""

    @classmethod
    def _dataset(cls, corpus: Path):
        return experiment.ByteDataset(
            str(corpus),
            seq_len=16,
            val_fraction=0.2,
            test_fraction=0.1,
            group_separator=b"\n",
        )

    @classmethod
    def _args_for(cls, corpus: Path):
        return _args(data=str(corpus), seq_len=16)

    def test_manifest_builds_and_validates_against_schema(self):
        schema_path = (
            Path(__file__).resolve().parents[1]
            / "schemas"
            / "data_manifest_schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            docs = [_printable(f"dm-{i}", 150) for i in range(40)]
            corpus.write_bytes(b"\n".join(docs) + b"\n")
            manifest = experiment.build_data_manifest(
                self._dataset(corpus), self._args_for(corpus)
            )
            self.assertEqual(
                manifest["manifest_version"],
                "smelt-isr/data-manifest/v1",
            )
            self.assertEqual(
                manifest["manifest_id"],
                experiment.data_manifest_id(manifest),
            )
            self.assertEqual(
                set(manifest["splits"]), {"train", "val", "test"}
            )
            self.assertEqual(
                manifest["total_windows"],
                sum(
                    split["window_count"]
                    for split in manifest["splits"].values()
                ),
            )
            try:
                import jsonschema
            except ImportError:
                self.skipTest("jsonschema not installed")
            jsonschema.validate(manifest, schema)

    def test_write_load_check_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            docs = [_printable(f"rt-{i}", 150) for i in range(40)]
            corpus.write_bytes(b"\n".join(docs) + b"\n")
            manifest = experiment.build_data_manifest(
                self._dataset(corpus), self._args_for(corpus)
            )
            out = Path(tmp) / "data_manifest.json"
            written = experiment.write_data_manifest(out, manifest)
            self.assertTrue(written["written"])
            # 同一清单重复生成：不改写已冻结文件
            again = experiment.write_data_manifest(out, manifest)
            self.assertFalse(again["written"])
            # 另一份清单拒绝覆盖
            other = dict(manifest)
            other["total_windows"] = manifest["total_windows"] + 1
            other["manifest_id"] = experiment.data_manifest_id(other)
            with self.assertRaises(ValueError):
                experiment.write_data_manifest(out, other)
            # 读取 + 一致性核对
            loaded = experiment.load_data_manifest(out)
            current = experiment.build_data_manifest(
                self._dataset(corpus), self._args_for(corpus)
            )
            self.assertEqual(
                experiment.data_manifest_differences(loaded, current), []
            )
            # 被改写的清单拒绝读取
            tampered = dict(loaded)
            tampered["total_windows"] += 3
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                experiment.load_data_manifest(bad)

    def test_differences_report_split_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            docs = [_printable(f"df-{i}", 150) for i in range(40)]
            corpus.write_bytes(b"\n".join(docs) + b"\n")
            manifest = experiment.build_data_manifest(
                self._dataset(corpus), self._args_for(corpus)
            )
            shifted = experiment.ByteDataset(
                str(corpus),
                seq_len=16,
                val_fraction=0.3,
                test_fraction=0.1,
                group_separator=b"\n",
            )
            current = experiment.build_data_manifest(
                shifted, self._args_for(corpus)
            )
            fields = {
                d["field"]
                for d in experiment.data_manifest_differences(
                    manifest, current
                )
            }
            self.assertIn("splits.train.end_byte", fields)
            self.assertIn("splits.train.window_count", fields)
            self.assertIn("splits.val.split_sha256", fields)

    def test_mode_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_bytes(b"\n".join(
                _printable(f"me-{i}", 150) for i in range(40)
            ) + b"\n")
            base = {
                "data": str(corpus),
                "seq_len": 16,
                "compare": None,
                "final_test_comparison": None,
                "evaluate_test": False,
                "resume": None,
                "statistical_baseline": False,
                "write_data_plan": None,
                "check_data_plan": None,
                "data_plan": None,
                "write_manifest": None,
                "verify_manifest": None,
                "export_repro_package": None,
                "preregistration": None,
                "seeds": None,
                "suite_modes": None,
            }
            args = argparse.Namespace(
                write_data_manifest=str(Path(tmp) / "m.json"),
                data_manifest=None,
                **base,
            )
            self.assertIsNone(experiment.data_manifest_mode_error(args))
            args.compare = ["some_dir"]
            error = experiment.data_manifest_mode_error(args)
            self.assertIsNotNone(error)
            self.assertIn("--compare", error)
            args.compare = None
            args.data = None
            error = experiment.data_manifest_mode_error(args)
            self.assertIsNotNone(error)
            self.assertIn("--data", error)
            args.data = str(corpus)
            args.data_manifest = str(Path(tmp) / "m.json")
            error = experiment.data_manifest_mode_error(args)
            self.assertIsNotNone(error)
            self.assertIn("不能同时", error)
