from _core_support import *
from _core_support import _load_experiment, _tiny_config

# Reproducibility: Set random seeds
import hashlib
import os
import random
import tempfile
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


def _printable(tag: str, size: int) -> bytes:
    """与 NearDuplicateDataTests 相同口径的确定性伪随机文本。"""
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        out.extend(32 + (value % 95) for value in raw)
        counter += 1
    return bytes(out[:size])


class DataMethodologyTests(unittest.TestCase):
    """数据处理方法论扩展：零标定 / 漂移 / 长度 / 敏感性 / 包含度。"""

    def _dataset(
        self,
        docs,
        *,
        separator=b"\n\n",
        seq_len=64,
        val_fraction=0.25,
        test_fraction=0.0,
        tmp_dir=None,
    ):
        path = Path(tmp_dir) / "corpus.txt"
        with path.open("wb") as handle:
            handle.write(separator.join(docs))
        return experiment.ByteDataset(
            str(path),
            seq_len=seq_len,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            group_separator=separator if separator else None,
        )

    # ------------------------------------------------------------------
    # 线性分位数
    # ------------------------------------------------------------------

    def test_linear_quantile_interpolates_like_numpy(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(experiment._linear_quantile(values, 0.0), 1.0)
        self.assertEqual(experiment._linear_quantile(values, 1.0), 4.0)
        self.assertEqual(experiment._linear_quantile(values, 0.5), 2.5)
        self.assertAlmostEqual(experiment._linear_quantile(values, 0.25), 1.75)
        self.assertEqual(experiment._linear_quantile([], 0.5), 0.0)
        self.assertEqual(experiment._linear_quantile([7.0], 0.9), 7.0)

    # ------------------------------------------------------------------
    # 分布偏移零假设标定
    # ------------------------------------------------------------------

    def test_null_calibration_passes_homogeneous_and_flags_shift(self):
        # 同质语料（无分隔符，前缀切分；"ab" 模式保证 train/val
        # 字节构成严格成比例）：观测 JS 应为 0，落在零分布之内。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(
                [b"ab" * 2000],
                separator=b"",
                val_fraction=0.25,
                tmp_dir=tmp,
            )
            audit = experiment.audit_data_splits(
                dataset,
                shift_null_permutations=24,
            )
        section = audit["shift_null_calibration"]
        self.assertEqual(section["schema"], "smelt-isr/shift-null-calibration/v1")
        summary = section["pairs"]["train_val"]["unigram"]
        self.assertEqual(summary["observed"], 0.0)
        self.assertFalse(summary["exceeds_null_p95"])
        self.assertEqual(summary["p_value"], 1.0)

        # 偏移语料：train 全部是 ab，val 全部是 cd（前缀切分），
        # 观测 JS 应远超零分布。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(
                [b"ab" * 1500 + b"cd" * 500],
                separator=b"",
                val_fraction=0.25,
                tmp_dir=tmp,
            )
            audit = experiment.audit_data_splits(
                dataset,
                shift_null_permutations=24,
            )
        summary = audit["shift_null_calibration"]["pairs"]["train_val"]["unigram"]
        self.assertTrue(summary["exceeds_null_p99"])
        self.assertLessEqual(summary["p_value"], 0.05)
        self.assertTrue(audit["warnings"])

    def test_null_calibration_is_deterministic(self):
        same = b"alpha beta gamma delta epsilon " * 40
        other = b"omega psi chi phi upsilon tau " * 40
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset([same] * 6 + [other] * 2, tmp_dir=tmp)
            first = experiment.audit_data_splits(dataset, shift_null_permutations=12)
            second = experiment.audit_data_splits(dataset, shift_null_permutations=12)
        self.assertEqual(
            first["shift_null_calibration"]["pairs"],
            second["shift_null_calibration"]["pairs"],
        )

    def test_null_calibration_rejects_invalid_permutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset([_printable("doc", 600)] * 4, tmp_dir=tmp)
            for kwargs in (
                {"permutations": 0},
                {"permutations": -3},
                {"permutations": 100000},
            ):
                with self.assertRaises(ValueError):
                    experiment.build_shift_null_calibration(
                        dataset,
                        {"train_val": 0.1},
                        {"train_val": 0.1},
                        {"train_val": 0.1},
                        **kwargs,
                    )

    # ------------------------------------------------------------------
    # train 内部漂移扫描
    # ------------------------------------------------------------------

    def test_train_drift_detects_internal_nonstationarity(self):
        first_half = b"aaaaaaaaaa" * 200
        second_half = b"bbbbbbbbbb" * 200
        with tempfile.TemporaryDirectory() as tmp:
            # 前缀切分：train = a*2000 + b*1000，内部明显非平稳。
            dataset = self._dataset(
                [first_half, second_half],
                separator=b"",
                val_fraction=0.25,
                tmp_dir=tmp,
            )
            drift = experiment.build_train_drift_scan(dataset, n_blocks=4)
        self.assertTrue(drift["available"])
        self.assertFalse(drift["group_aligned"])
        self.assertGreater(drift["first_vs_last_js"], 0.5)
        self.assertGreater(drift["max_pairwise_js"], 0.5)

    def test_train_drift_homogeneous_corpus_stays_small(self):
        text = b"lorem ipsum dolor sit amet " * 400
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(
                [text],
                separator=b"",
                val_fraction=0.25,
                tmp_dir=tmp,
            )
            drift = experiment.build_train_drift_scan(dataset, n_blocks=4)
        self.assertTrue(drift["available"])
        self.assertLess(drift["max_pairwise_js"], 0.05)
        self.assertEqual(drift["exceeds_threshold_pairs"], 0)

    def test_train_drift_respects_cleaned_spans_and_validates_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            separator = b"\n\n"
            dup = b"lorem ipsum dolor sit amet " * 30
            unique = b"quasi totam nemo nam ipsa " * 30
            docs = [dup, unique, dup, unique, unique, unique]
            path = Path(tmp) / "corpus.txt"
            with path.open("wb") as handle:
                handle.write(separator.join(docs))
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=64,
                val_fraction=0.25,
                test_fraction=0.0,
                group_separator=separator,
                deduplicate_train_groups=True,
            )
            # 被剔除的重复群组不应进入块直方图：块字节数之和
            # 等于有效训练字节数。
            drift = experiment.build_train_drift_scan(dataset, n_blocks=2)
            self.assertTrue(drift["available"])
            self.assertEqual(
                sum(drift["block_bytes"]),
                dataset.effective_train_bytes,
            )
            with self.assertRaises(ValueError):
                experiment.build_train_drift_scan(dataset, n_blocks=1)
            with self.assertRaises(ValueError):
                experiment.build_train_drift_scan(dataset, n_blocks=100)

    # ------------------------------------------------------------------
    # 群组长度分布诊断
    # ------------------------------------------------------------------

    def test_group_length_diagnostics_reports_quantiles(self):
        docs = [
            _printable("short", 200),
            _printable("mid", 800),
            _printable("big", 3000),
            _printable("tail", 400),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(docs, tmp_dir=tmp)
            section = experiment.build_group_length_diagnostics(dataset)
        self.assertTrue(section["available"])
        train = section["splits"]["train"]
        # val_fraction=0.25 时 train 吸附为前 3 个群组，
        # 400 字节的尾群组进入 val。
        self.assertEqual(train["groups"], 3)
        self.assertEqual(train["min"], 200)
        self.assertEqual(train["max"], 3000)
        self.assertEqual(train["median"], 800.0)
        self.assertEqual(train["max_over_median"], 3.75)
        # p90=2560：>=p90 的群组只有 3000 字节的最大群组。
        self.assertEqual(train["top_decile_byte_share"], 0.75)

    def test_group_length_diagnostics_warns_on_extreme_imbalance(self):
        # 群组吸附的落点取决于名义比例；两个 60KB 群组保证
        # 「超长群组与微型群组同 split」在任一吸附结果下成立。
        docs = [
            _printable("tiny-1", 100),
            _printable("huge-1", 60000),
            _printable("tiny-2", 100),
            _printable("huge-2", 60000),
            _printable("tiny-3", 100),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(docs, tmp_dir=tmp, val_fraction=0.5)
            section = experiment.build_group_length_diagnostics(dataset)
        self.assertTrue(section["warnings"])
        worst = max(
            section["splits"][split]["max_over_median"] or 0.0
            for split in section["splits"]
            if section["splits"][split].get("groups")
        )
        self.assertGreater(
            worst,
            experiment._GROUP_LENGTH_IMBALANCE_WARN,
        )

    def test_group_length_diagnostics_unavailable_without_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(
                [_printable("doc", 2000)],
                separator=b"",
                tmp_dir=tmp,
            )
            section = experiment.build_group_length_diagnostics(dataset)
        self.assertFalse(section["available"])
        self.assertIn("分隔符", section["reason"])

    # ------------------------------------------------------------------
    # 近重复分数收集 / 包含度
    # ------------------------------------------------------------------

    def test_containment_catches_jaccard_blind_spot(self):
        long_doc = _printable("long-source", 2048)
        embedded = long_doc[512:912]
        fillers = [
            _printable("filler-1", 600),
            _printable("filler-2", 600),
            _printable("filler-3", 600),
        ]
        separator = b"\n\n"
        docs = [embedded, fillers[0], fillers[1], long_doc, fillers[2]]
        raw = bytearray(separator.join(docs))
        train_end = (
            len(embedded) + 2 * len(separator) + len(fillers[0]) + len(separator) + len(fillers[1])
        )
        eval_ranges = {"val": (train_end, len(raw))}

        collected = experiment.collect_near_duplicate_pair_scores(
            raw,
            separator,
            train_end,
            eval_ranges,
            [],
            threshold=0.8,
            shingle_bytes=8,
            score_floor=0.1,
        )
        pairs = collected["pairs"]
        self.assertTrue(pairs)
        hit = [pair for pair in pairs if pair["containment"] >= 0.8 and pair["jaccard"] < 0.8]
        self.assertEqual(len(hit), 1)
        self.assertEqual(hit[0]["eval_split"], "val")

        audit = experiment.build_near_dup_containment_audit({"pairs": pairs}, threshold=0.8)
        self.assertEqual(audit["containment_only_pairs"], 1)
        self.assertEqual(audit["counts_by_eval_split"], {"val": 1})
        self.assertTrue(audit["warnings"])

    def test_pair_scores_skip_excluded_groups(self):
        base = _printable("shared", 800)
        variant = base.replace(b"a", b"z", 20)
        separator = b"\n\n"
        docs = [variant, _printable("u1", 600), base]
        raw = bytearray(separator.join(docs))
        train_end = len(variant) + len(separator) + 600 + len(separator)

        collected = experiment.collect_near_duplicate_pair_scores(
            raw,
            separator,
            train_end,
            {"val": (train_end, len(raw))},
            [(0, len(variant) + len(separator))],
            threshold=0.8,
            score_floor=0.3,
        )
        # 被清洗剔除的训练群组不参与配对。
        self.assertEqual(
            [pair["train_group"][:2] for pair in collected["pairs"]],
            [],
        )

    # ------------------------------------------------------------------
    # 阈值敏感性
    # ------------------------------------------------------------------

    @staticmethod
    def _near_pair(core_bytes, filler_bytes):
        core = _printable("core", core_bytes)
        base = core + _printable("base-filler", filler_bytes)
        variant = core + _printable("variant-filler", filler_bytes)
        return base, variant

    def test_threshold_sensitivity_reports_near_miss_band(self):
        # jaccard = core/(core + 2*filler) = 1600/1880 ≈ 0.851。
        base, variant = self._near_pair(1600, 140)
        separator = b"\n\n"
        unrelated = _printable("unrelated", 800)
        raw = bytearray(separator.join([variant, unrelated, base]))
        train_end = len(variant) + len(separator) + len(unrelated)
        collected = experiment.collect_near_duplicate_pair_scores(
            raw,
            separator,
            train_end,
            {"val": (train_end, len(raw))},
            [],
            threshold=0.9,
            score_floor=0.5,
        )
        section = experiment.build_near_duplicate_threshold_sensitivity(
            collected, threshold=0.9, margin=0.1
        )
        self.assertEqual(section["schema"], "smelt-isr/near-dup-sensitivity/v1")
        self.assertEqual(section["flagged_by_jaccard"]["all"], 0)
        self.assertEqual(section["near_miss_band"]["pairs"], 1)
        self.assertEqual(section["near_miss_band"]["train_groups_affected"], 1)
        self.assertIsNotNone(section["max_jaccard_below_threshold"])
        self.assertGreaterEqual(section["max_jaccard_below_threshold"], 0.85)
        # 阈值降到 0.85 以下会翻转该配对。
        flips = {
            entry["threshold"]: entry["newly_flagged_pairs"] for entry in section["flip_table"]
        }
        self.assertEqual(flips[round(0.9 - 0.05, 6)], 1)
        self.assertTrue(section["warnings"])

    def test_threshold_sensitivity_stable_threshold_has_no_warnings(self):
        base, variant = self._near_pair(1600, 400)
        # jaccard = 1600/2400 ≈ 0.667：远离 0.9 阈值。
        separator = b"\n\n"
        raw = bytearray(separator.join([variant, base]))
        collected = experiment.collect_near_duplicate_pair_scores(
            raw,
            separator,
            len(variant),
            {"val": (len(variant), len(raw))},
            [],
            threshold=0.9,
            score_floor=0.5,
        )
        section = experiment.build_near_duplicate_threshold_sensitivity(collected, threshold=0.9)
        self.assertEqual(section["flagged_by_jaccard"]["all"], 0)
        self.assertEqual(section["near_miss_band"]["pairs"], 0)
        self.assertEqual(section["warnings"], [])

    def test_threshold_sensitivity_validates_parameters(self):
        for kwargs in (
            {"threshold": 0.0},
            {"threshold": 1.4},
            {"margin": 0.0},
            {"margin": 2.0},
        ):
            call = {"threshold": 0.8}
            call.update(kwargs)
            with self.assertRaises(ValueError):
                experiment.build_near_duplicate_threshold_sensitivity({"pairs": []}, **call)
        # score_floor 高于 threshold 时审计看不到阈值附近的行为，
        # 必须拒绝。
        with self.assertRaises(ValueError):
            experiment.collect_near_duplicate_pair_scores(
                bytearray(b"x"),
                b"",
                1,
                {"val": (0, 1)},
                [],
                threshold=0.8,
                score_floor=0.9,
            )
        with self.assertRaises(ValueError):
            experiment.collect_near_duplicate_pair_scores(
                bytearray(b"x"),
                b"",
                1,
                {"val": (0, 1)},
                [],
                threshold=0.8,
                score_floor=1.5,
            )

    # ------------------------------------------------------------------
    # 时间清单交叉核对
    # ------------------------------------------------------------------

    def test_manifest_crosscheck_aligned_and_mismatched(self):
        aligned = experiment.crosscheck_time_order_manifest(
            {"records": 8, "monotonic_non_decreasing": True}, 8
        )
        self.assertTrue(aligned["ok"])
        self.assertEqual(aligned["violations"], [])

        mismatched = experiment.crosscheck_time_order_manifest({"records": 5}, 8)
        self.assertFalse(mismatched["ok"])
        self.assertTrue(mismatched["violations"])
        self.assertIn("5", mismatched["violations"][0])
        self.assertIn("8", mismatched["violations"][0])

        no_groups = experiment.crosscheck_time_order_manifest({"records": 5}, None)
        self.assertIsNone(no_groups["ok"])
        self.assertEqual(no_groups["violations"], [])

        no_manifest = experiment.crosscheck_time_order_manifest(None, 8)
        self.assertIsNone(no_manifest["ok"])
        self.assertIn("未提供时间清单", no_manifest["note"])

    def test_audit_crosscheck_manifest_against_real_corpus(self):
        separator = b"\n\n"
        docs = [_printable(f"doc-{index}", 400) for index in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            with path.open("wb") as handle:
                handle.write(separator.join(docs))
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=64,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=separator,
            )
            with tempfile.TemporaryDirectory() as tmp2:
                manifest_path = Path(tmp2) / "times.txt"
                with manifest_path.open("w", encoding="utf-8") as handle:
                    handle.write("2026-01-01T00:00:00\n" * 5)
                manifest = experiment.read_time_order_manifest(manifest_path)
            aligned = experiment.audit_data_splits(dataset, time_order_manifest=manifest)
            truncated = experiment.audit_data_splits(
                dataset,
                time_order_manifest={"records": 3},
            )
        self.assertTrue(aligned["time_manifest_crosscheck"]["ok"])
        self.assertFalse(truncated["time_manifest_crosscheck"]["ok"])
        self.assertTrue(truncated["violations"])

    # ------------------------------------------------------------------
    # 审计接线：默认关闭 / 启用生效
    # ------------------------------------------------------------------

    def test_audit_default_has_no_methodology_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset([_printable("doc", 1200)] * 4, tmp_dir=tmp)
            audit = experiment.audit_data_splits(dataset)
        new_keys = (
            "shift_null_calibration",
            "train_drift",
            "group_length_diagnostics",
            "near_dup_threshold_sensitivity",
            "near_dup_containment",
            "time_manifest_crosscheck",
        )
        for key in new_keys:
            self.assertNotIn(key, audit)

    def test_audit_near_dup_sections_unavailable_without_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(
                [_printable("doc", 2000)],
                separator=b"",
                val_fraction=0.25,
                tmp_dir=tmp,
            )
            audit = experiment.audit_data_splits(
                dataset,
                near_dup_sensitivity=True,
                near_dup_containment=True,
            )
        self.assertFalse(audit["near_dup_threshold_sensitivity"]["available"])
        self.assertFalse(audit["near_dup_containment"]["available"])

    def test_audit_sections_append_only_and_read_only(self):
        # 启用扩展段不得改动既有键的数值：同一数据集两次审计
        # （默认 vs 全开）在共有键上必须逐项相等。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset([_printable("doc", 1200)] * 4, tmp_dir=tmp)
            baseline = experiment.audit_data_splits(dataset)
            extended = experiment.audit_data_splits(
                dataset,
                shift_null_permutations=8,
                train_drift_blocks=4,
                group_length_diagnostics=True,
                near_dup_sensitivity=True,
                near_dup_containment=True,
            )
        for key, value in baseline.items():
            self.assertEqual(value, extended[key])

    # ------------------------------------------------------------------
    # 置换零标定：下采样路径的比例保持
    # ------------------------------------------------------------------

    def test_permutation_null_keeps_split_ratio_when_subsampled(self):
        # 混合池超上限被下采样时，重分的两侧比例必须按原始
        # 规模计算；否则一侧被挤到 0，零分布坍缩成全 0，
        # 观测 JS 恒「超过 p99」（大型语料上的系统性假阳性）。
        generator = torch.Generator()
        generator.manual_seed(1234)
        left = torch.randint(0, 256, (600,), dtype=torch.int64)
        right = torch.randint(0, 256, (1200,), dtype=torch.int64)
        original_cap = experiment._SHIFT_NULL_MAX_POOLED
        experiment._SHIFT_NULL_MAX_POOLED = 700
        try:
            null_values, subsampled = (
                experiment._permutation_null_for_pair(
                    left,
                    right,
                    "unigram",
                    4,
                    generator,
                )
            )
        finally:
            experiment._SHIFT_NULL_MAX_POOLED = original_cap
        self.assertTrue(subsampled)
        self.assertEqual(len(null_values), 4)
        # 两侧都非空：零分布不应全部坍缩为 0（两侧同分布时
        # JS 会很小，但不会恒等于 0）。
        self.assertTrue(any(value > 0.0 for value in null_values))

    def test_permutation_null_both_sides_at_cap_not_collapsed(self):
        # 两侧各自超过上限（历史上会得到 n_left=total、另一侧
        # 为空 → 全 0 零分布）时，零分布必须仍然描述两侧。
        generator = torch.Generator()
        generator.manual_seed(4321)
        left = torch.randint(0, 256, (600,), dtype=torch.int64)
        right = torch.randint(0, 256, (600,), dtype=torch.int64)
        original_cap = experiment._SHIFT_NULL_MAX_POOLED
        experiment._SHIFT_NULL_MAX_POOLED = 500
        try:
            null_values, subsampled = (
                experiment._permutation_null_for_pair(
                    left,
                    right,
                    "unigram",
                    4,
                    generator,
                )
            )
        finally:
            experiment._SHIFT_NULL_MAX_POOLED = original_cap
        self.assertTrue(subsampled)
        self.assertEqual(len(null_values), 4)
        self.assertTrue(any(value > 0.0 for value in null_values))
