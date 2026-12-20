from tests._core_support import *
from tests._core_support import _load_experiment, _tiny_config

# Reproducibility: Set random seeds
import argparse
import bisect
import hashlib
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass


class DocWeightingTests(unittest.TestCase):
    """文档级加权采样（--doc-weights）：清单校验、采样语义与协议记录。"""

    maxDiff = None

    @staticmethod
    def _printable(tag: str, size: int) -> bytes:
        raw = hashlib.sha256(tag.encode("utf-8")).digest()
        out = bytearray()
        counter = 0
        while len(out) < size:
            raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
            out.extend(32 + (value % 95) for value in raw)
            counter += 1
        return bytes(out[:size])

    @classmethod
    def _write_corpus(
        cls,
        root: Path,
        *,
        groups: int = 8,
        group_bytes: int = 128,
        separator: bytes = b"\n\n",
        clone: int | None = None,
        clone_into: int | None = None,
    ) -> Path:
        docs = [cls._printable(f"dw-doc-{index}", group_bytes) for index in range(groups)]
        if clone is not None and clone_into is not None:
            docs[clone_into] = docs[clone]
        path = root / "corpus.txt"
        path.write_bytes(separator.join(docs))
        return path

    @staticmethod
    def _write_weights(
        root: Path,
        groups: int,
        weights: list[float] | None = None,
        name: str = "weights.jsonl",
    ) -> Path:
        path = root / name
        values = weights if weights is not None else [1.0] * groups
        with path.open("w", encoding="utf-8") as handle:
            for group_id, weight in enumerate(values):
                handle.write(json.dumps({"group_id": group_id, "weight": weight}) + "\n")
        return path

    def _args(self, corpus: Path, weights: Path | None, **overrides) -> argparse.Namespace:
        values = {
            "data": str(corpus),
            "seq_len": 16,
            "val_fraction": 0.2,
            "test_fraction": 0.2,
            "group_separator": "\\n\\n",
            "doc_weights": str(weights) if weights is not None else None,
            "split_policy": "contiguous",
            "time_order_manifest": None,
            "entity_manifest": None,
            "deduplicate_train_groups": False,
            "drop_train_shared_chunks": False,
            "drop_train_near_duplicate_groups": False,
            "near_duplicate_audit": False,
            "near_duplicate_threshold": 0.8,
            "near_duplicate_shingle_bytes": 8,
            "drop_train_corrupt_groups": False,
            "drop_train_corrupt_bytes": False,
            "drop_train_degenerate_groups": False,
            "drop_train_degenerate_runs": False,
            "clean_train_against_test": False,
            "allow_eval_content_for_cleaning": False,
            "domain_justification": None,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    # ---- 清单读取与校验 ----

    def test_read_manifest_valid_full_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._write_weights(root, 6, [0.0, 1.0, 2.5, 0.5, 1.0, 3.0])
            payload = experiment.read_doc_weight_manifest(str(manifest), expected_groups=6)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["records"], 6)
            self.assertEqual(len(payload["sha256"]), 64)
            self.assertEqual(payload["weights"], [0.0, 1.0, 2.5, 0.5, 1.0, 3.0])

    def test_read_manifest_rejects_duplicates_and_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "bad.jsonl"
            path.write_text(
                json.dumps({"group_id": 0, "weight": 1.0})
                + "\n"
                + json.dumps({"group_id": 0, "weight": 2.0})
                + "\n",
                encoding="utf-8",
            )
            payload = experiment.read_doc_weight_manifest(str(path))
            self.assertFalse(payload["ok"])
            self.assertTrue(any("重复" in violation for violation in payload["violations"]))

            path.write_text(
                json.dumps({"group_id": 0, "weight": 1.0})
                + "\n"
                + json.dumps({"group_id": 2, "weight": 2.0})
                + "\n",
                encoding="utf-8",
            )
            payload = experiment.read_doc_weight_manifest(str(path))
            self.assertFalse(payload["ok"])
            self.assertTrue(any("缺失" in violation for violation in payload["violations"]))

    def test_read_manifest_rejects_invalid_weights_and_all_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "bad.jsonl"
            path.write_text(
                "".join(
                    json.dumps({"group_id": index, "weight": -1.0}) + "\n" for index in range(4)
                ),
                encoding="utf-8",
            )
            payload = experiment.read_doc_weight_manifest(str(path))
            self.assertFalse(payload["ok"])
            self.assertTrue(any("有限非负" in violation for violation in payload["violations"]))

            path.write_text(
                "".join(
                    json.dumps({"group_id": index, "weight": 0.0}) + "\n" for index in range(4)
                ),
                encoding="utf-8",
            )
            payload = experiment.read_doc_weight_manifest(str(path))
            self.assertFalse(payload["ok"])
            self.assertTrue(any("权重都是 0" in violation for violation in payload["violations"]))

    def test_read_manifest_extra_fields_are_warning_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "extra.jsonl"
            path.write_text(
                "".join(
                    json.dumps({"group_id": index, "weight": 1.0, "note": "x"}) + "\n"
                    for index in range(4)
                ),
                encoding="utf-8",
            )
            payload = experiment.read_doc_weight_manifest(str(path))
            self.assertTrue(payload["ok"])
            self.assertTrue(any("未使用字段" in violation for violation in payload["violations"]))

    def test_read_manifest_group_count_must_match_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._write_weights(root, 5)
            payload = experiment.read_doc_weight_manifest(str(manifest), expected_groups=6)
            self.assertFalse(payload["ok"])
            self.assertTrue(any("不一致" in violation for violation in payload["violations"]))

    def test_missing_manifest_file_reports_violation(self):
        payload = experiment.read_doc_weight_manifest(str(Path("does-not-exist weights.jsonl")))
        self.assertFalse(payload["ok"])
        self.assertTrue(any("无法读取" in violation for violation in payload["violations"]))

    # ---- CLI/构造入口校验 ----

    def test_cli_error_requires_group_separator(self):
        args = argparse.Namespace(doc_weights="weights.jsonl", group_separator=None)
        self.assertIsNotNone(experiment.doc_weighting_cli_error(args))
        args = argparse.Namespace(doc_weights="weights.jsonl", group_separator="\\n\\n")
        self.assertIsNone(experiment.doc_weighting_cli_error(args))
        args = argparse.Namespace(doc_weights=None, group_separator=None)
        self.assertIsNone(experiment.doc_weighting_cli_error(args))

    def test_dataset_requires_group_separator_for_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root)
            weights = self._write_weights(root, 8)
            args = self._args(corpus, weights, group_separator=None)
            with self.assertRaises(ValueError):
                experiment.build_byte_dataset(args, 16, None, device=None)

    def test_build_byte_dataset_rejects_bad_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root, groups=8)
            weights = self._write_weights(root, 8)
            # 全零权重
            zero = self._write_weights(root, 8, [0.0] * 8, name="zero.jsonl")
            with self.assertRaises(ValueError):
                experiment.build_byte_dataset(self._args(corpus, zero), 16, b"\n\n", device=None)
            # 群组数不符
            short = self._write_weights(root, 4, name="short.jsonl")
            with self.assertRaises(ValueError):
                experiment.build_byte_dataset(self._args(corpus, short), 16, b"\n\n", device=None)
            _ = weights

    # ---- 采样语义 ----

    def test_weighted_sampling_distribution_matches_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root, groups=6, group_bytes=256)
            weights = self._write_weights(root, 6, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            dataset = experiment.build_byte_dataset(
                self._args(corpus, weights), 32, b"\n\n", device=None
            )
            self.assertIsNotNone(dataset.doc_weighting)
            generator = torch.Generator().manual_seed(2026)
            starts = torch.cat([dataset._sample_train_starts(400, generator) for _ in range(30)])
            total_starts = len(dataset.train) - 32
            self.assertTrue(int(starts.min()) >= 0)
            self.assertTrue(int(starts.max()) < total_starts)

            train_begin, train_end = dataset.split_bounds["train"]
            group_starts = sorted(
                {
                    span_start - train_begin
                    for span_start, _span_end in experiment._iter_group_spans(
                        dataset._raw_buffer,
                        b"\n\n",
                        train_begin,
                        train_end,
                    )
                }
            )
            observed = [0] * len(group_starts)
            for start in starts.tolist():
                position = bisect.bisect_right(group_starts, start) - 1
                self.assertGreaterEqual(position, 0)
                observed[position] += 1
            total = sum(observed)
            # 独立复算每群组合法起点数（train 内且 < total_starts），
            # 期望份额 = w_g × n_g / Σ w_g n_g（与实现同一语义，
            # 但由测试独立重算，不读实现的权重表）。
            manifest_weights = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
            valid_counts = []
            for index, group_start in enumerate(group_starts):
                group_end = (
                    group_starts[index + 1] if index + 1 < len(group_starts) else len(dataset.train)
                )
                valid_counts.append(max(0, min(group_end, total_starts) - group_start))
            masses = [
                weight * count
                for weight, count in zip(
                    manifest_weights[: len(group_starts)],
                    valid_counts,
                    strict=True,
                )
            ]
            mass_total = sum(masses)
            # 群组 0 权重为 0：绝不出现
            self.assertEqual(observed[0], 0)
            self.assertGreater(mass_total, 0.0)
            for index in range(len(group_starts)):
                expected = masses[index] / mass_total
                actual = observed[index] / total
                self.assertLess(abs(actual - expected), 0.03)

    def test_weighted_sampling_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root)
            weights = self._write_weights(root, 8, [1.0, 0.5, 2.0, 1.0, 0.0, 3.0, 1.5, 1.0])
            dataset = experiment.build_byte_dataset(
                self._args(corpus, weights), 16, b"\n\n", device=None
            )
            first = dataset._sample_train_starts(128, torch.Generator().manual_seed(11))
            second = dataset._sample_train_starts(128, torch.Generator().manual_seed(11))
            self.assertTrue(torch.equal(first, second))

    def test_weighted_sampling_respects_cleaning_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 群组 0 与群组 2 内容完全相同（都在 train 前段）→
            # 去重剔除后出现的群组 2；它带着最大权重 9.0
            corpus = self._write_corpus(root, groups=6, clone=0, clone_into=2)
            weights = self._write_weights(root, 6, [1.0, 1.0, 9.0, 1.0, 1.0, 1.0])
            args = self._args(corpus, weights, deduplicate_train_groups=True)
            dataset = experiment.build_byte_dataset(args, 16, b"\n\n", device=None)
            self.assertTrue(dataset.train_excluded_spans)
            generator = torch.Generator().manual_seed(3)
            starts = torch.cat([dataset._sample_train_starts(500, generator) for _ in range(10)])
            valid = torch.zeros(len(starts), dtype=torch.bool)
            lows = dataset._train_interval_lows.tolist()
            highs = (dataset._train_interval_lows + dataset._train_interval_lengths - 1).tolist()
            for low, high in zip(lows, highs, strict=True):
                valid |= (starts >= low) & (starts <= high)
            self.assertTrue(bool(valid.all()))
            # 被剔除群组的权重是 5（最大），若清洗区间未把它的
            # 起点权重置 0，采样会大量落入非法区间——上面的
            # 全部合法断言已覆盖；这里再核对有效起点数下降。
            self.assertEqual(
                dataset.doc_weighting["effective_window_starts"],
                dataset.train_num_valid_starts,
            )

    # ---- 协议记录与指纹 ----

    def test_protocol_record_contains_doc_weighting_only_when_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root)
            weights = self._write_weights(root, 8)
            weighted = experiment.build_byte_dataset(
                self._args(corpus, weights), 16, b"\n\n", device=None
            )
            record = experiment.build_data_processing_record(weighted)
            self.assertIn("doc_weighting", record["protocol"])
            payload = record["protocol"]["doc_weighting"]
            self.assertEqual(payload["schema"], "smelt-isr/doc-weighting/v1")
            self.assertEqual(payload["mode"], "document_weighted_window_sampling")
            self.assertEqual(len(payload["manifest_sha256"]), 64)
            self.assertEqual(len(payload["effective_weights_sha256"]), 64)
            self.assertGreater(payload["effective_window_starts"], 0)

            uniform = experiment.build_byte_dataset(
                self._args(corpus, None), 16, b"\n\n", device=None
            )
            uniform_record = experiment.build_data_processing_record(uniform)
            self.assertNotIn("doc_weighting", uniform_record["protocol"])

    def test_doc_weighting_record_quantifies_distribution_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root, groups=6, group_bytes=256)
            weights = self._write_weights(root, 6, [100.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            dataset = experiment.build_byte_dataset(
                self._args(corpus, weights), 32, b"\n\n", device=None
            )
            payload = dataset.doc_weighting
            # 极端权重下 TV 偏移应显著大于 0，且最大群组份额上升
            self.assertGreater(payload["group_mass_total_variation"], 0.1)
            self.assertGreater(
                payload["weighted_top_group_share"],
                payload["unweighted_top_group_share"],
            )

    def test_weight_fingerprint_changes_with_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._write_corpus(root)
            first = self._write_weights(root, 8, [1.0] * 8)
            dataset_a = experiment.build_byte_dataset(
                self._args(corpus, first), 16, b"\n\n", device=None
            )
            second = self._write_weights(root, 8, [2.0] * 8, name="w2.jsonl")
            dataset_b = experiment.build_byte_dataset(
                self._args(corpus, second), 16, b"\n\n", device=None
            )
            self.assertNotEqual(
                dataset_a.doc_weighting["effective_weights_sha256"],
                dataset_b.doc_weighting["effective_weights_sha256"],
            )

    # ---- resume 与 --compare 核对 ----

    def test_resume_doc_weighting_change_error_semantics(self):
        resume = experiment.resume_doc_weighting_change_error
        # 检查点未启用加权：无论当前是否启用都不拦（旧检查点兼容）
        self.assertIsNone(resume(None, None))
        self.assertIsNone(resume(None, "abc"))
        self.assertIsNone(resume("", "abc"))
        # 检查点有指纹、当前没启用 → 拒绝（采样分布被关闭）
        self.assertIsNotNone(resume("abc", None))
        self.assertIsNotNone(resume("abc", ""))
        # 指纹一致 → 放行；不一致 → 拒绝
        self.assertIsNone(resume("abc", "abc"))
        message = resume("a" * 64, "b" * 64)
        self.assertIsNotNone(message)
        self.assertIn("文档加权采样指纹已变化", message)
        # 记录损坏
        self.assertIsNotNone(resume(123, "abc"))
        self.assertIsNotNone(resume("abc", 123))

    def test_comparison_protocol_carries_doc_weighting_sha(self):
        cfg = _tiny_config()
        args = argparse.Namespace(
            seed=42,
            lr=0.001,
            steps=10,
            batch_size=2,
            grad_clip=1.0,
            warmup_steps=0,
            weight_decay=0.0,
            data_sha256="a" * 64,
            data_split_sha256={"train": "t", "val": "v", "test": "s"},
            data_effective_train_sha256="e" * 64,
            data_split_isolation={"ok": True},
            data_doc_weighting_sha256="d" * 64,
            periodic_auc=False,
            selection_metric="val_loss",
        )
        protocol = experiment.build_comparison_protocol(cfg, args)
        self.assertEqual(protocol["doc_weighting_sha256"], "d" * 64)
        args.data_doc_weighting_sha256 = None
        protocol = experiment.build_comparison_protocol(cfg, args)
        self.assertIsNone(protocol["doc_weighting_sha256"])

    def test_doc_weighting_sha_is_controlled_variable_and_factor(self):
        # 加权与未加权（或不同权重清单/配比）的运行看到的是不同
        # 训练分布：采样分布指纹必须既是受控变量（未声明因子时
        # 拦下混杂对比），又能显式声明为实验因子（配比实验的
        # 「单因子 = 采样分布」对比才成立）。
        self.assertIn(
            "doc_weighting_sha256",
            experiment.COMPARISON_PROTOCOL_KEYS,
        )
        self.assertEqual(
            ["doc_weighting_sha256"],
            experiment.parse_factor_spec("doc_weighting_sha256"),
        )

        def _row(name: str, sha: object) -> dict:
            protocol = {
                "comparison_family": "neural",
                "mode": "A",
                "doc_weighting_sha256": sha,
            }
            return {
                "run": name,
                "protocol": protocol,
                "protocol_recorded_keys": list(protocol),
            }

        # 未声明因子：指纹不同 → 违规，不能当单因子对比。
        report = experiment.check_controlled_variables(
            [_row("a", "d" * 64), _row("b", None)],
            ["mode"],
        )
        self.assertIn("doc_weighting_sha256", report["checked_keys"])
        self.assertTrue(
            any(v["key"] == "doc_weighting_sha256" for v in report["violations"]),
            report["violations"],
        )
        self.assertFalse(report["ok"])

        # 声明为因子（配比实验的处理本身就是采样分布）：允许不同。
        report = experiment.check_controlled_variables(
            [_row("a", "d" * 64), _row("b", None)],
            ["mode", "doc_weighting_sha256"],
        )
        self.assertFalse(
            any(v["key"] == "doc_weighting_sha256" for v in report["violations"]),
            report["violations"],
        )
        self.assertTrue(report["ok"])

        # 两条运行都缺记录：无法判定，列「未核对」而不是虚报一致。
        report = experiment.check_controlled_variables(
            [
                {
                    "run": "a",
                    "protocol": {"comparison_family": "neural"},
                    "protocol_recorded_keys": None,
                },
                {
                    "run": "b",
                    "protocol": {"comparison_family": "neural"},
                    "protocol_recorded_keys": None,
                },
            ],
            ["mode"],
        )
        self.assertIn("doc_weighting_sha256", report["unchecked_keys"])

    def test_protocol_fallback_backfills_doc_weighting_sha(self):
        # 旧运行没有 comparison_protocol 时，加权指纹从 args 存档
        # 或 data.processing.doc_weighting 回填；两者都缺时保持
        # None（检查器标为缺记录，不默认成「均匀采样」）。
        protocol = experiment.experiment_protocol_from_payload(
            {
                "config": {"mode": "A"},
                "args": {
                    "lr": 1e-3,
                    "data_doc_weighting_sha256": "d" * 64,
                },
            }
        )
        self.assertEqual(protocol["doc_weighting_sha256"], "d" * 64)

        protocol = experiment.experiment_protocol_from_payload(
            {
                "config": {"mode": "A"},
                "args": {"lr": 1e-3},
                "data": {
                    "processing": {
                        "doc_weighting": {
                            "effective_weights_sha256": "e" * 64,
                        },
                    },
                },
            }
        )
        self.assertEqual(protocol["doc_weighting_sha256"], "e" * 64)

        protocol = experiment.experiment_protocol_from_payload(
            {
                "config": {"mode": "A"},
                "args": {"lr": 1e-3},
            }
        )
        self.assertIsNone(protocol["doc_weighting_sha256"])

        # 损坏的 processing 字段不能让回填崩溃。
        protocol = experiment.experiment_protocol_from_payload(
            {
                "config": {"mode": "A"},
                "args": {"lr": 1e-3},
                "data": {"processing": "corrupt"},
            }
        )
        self.assertIsNone(protocol["doc_weighting_sha256"])


class TestLedgerEnvironmentTests(unittest.TestCase):
    """测试集访问账本的环境变量入口（SMELT_ISR_TEST_LEDGER）。"""

    def test_explicit_flag_wins_over_environment(self):
        args = argparse.Namespace(test_ledger="/tmp/explicit-ledger.jsonl")
        with mock.patch.dict(
            os.environ,
            {"SMELT_ISR_TEST_LEDGER": "/tmp/env-ledger.jsonl"},
        ):
            self.assertEqual(
                experiment.effective_test_ledger_path(args),
                "/tmp/explicit-ledger.jsonl",
            )

    def test_environment_var_used_when_flag_missing(self):
        args = argparse.Namespace(test_ledger=None)
        with mock.patch.dict(
            os.environ,
            {"SMELT_ISR_TEST_LEDGER": "/tmp/env-ledger.jsonl"},
        ):
            self.assertEqual(
                experiment.effective_test_ledger_path(args),
                "/tmp/env-ledger.jsonl",
            )
        # 环境变量缺失时回退 None（账本退化为输出目录内文件）
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(experiment.effective_test_ledger_path(args))

    def test_env_var_constant_name(self):
        self.assertEqual(experiment.TEST_LEDGER_ENV_VAR, "SMELT_ISR_TEST_LEDGER")
