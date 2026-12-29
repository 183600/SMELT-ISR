"""Round 2 数据管线审计（2026-12-29）确认缺陷的回归测试。

覆盖：
- D1/D7 配比求解按有效支持（清洗 ∩ train_scale）计数，前导分隔符起点
  并入首个 train 群组；目标域被清洗/缩放清空时构造期拒绝；
- D2 渐进清洗快照按快照清洗区间重算 doc_weighting / train_scaling；
- D3 极端有限 doc-weights（1e308）溢出时同比例归一化，TV/权重统计有限；
- D4 doc-weight/domain manifest 超大 group_id 不物化缺失/权重列表；
- D6 渐进清洗拒绝与 --group-separator 互斥的字节级步骤；
- 群组健康审计扣除 already_excluded 群组。
"""

import hashlib
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from _core_support import *


def _text(tag: str, size: int = 200) -> bytes:
    rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big"))
    return (tag + " ").encode("utf-8") + bytes(
        rng.choice(b"abcdefghijklmnopqrstuvwxyz ") for _ in range(size)
    )


def _write_jsonl(path: Path, rows: list) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


class MixtureEffectiveSupportTests(unittest.TestCase):
    """D1/D7：配比求解必须按实际采样支持与采样器归属口径计数。"""

    def test_target_domain_cleared_by_cleaning_is_rejected(self):
        # 两个 B 群组位于 train 尾部且含 NUL：清洗后它们的有效起点为 0，
        # 目标配比 A=0.5/B=0.5 不可达成，必须在构造期拒绝。
        docs = [_text(f"A doc {i}") for i in range(6)]
        docs += [_text(f"B doc {i}") + b"\x00" for i in range(2)]
        docs += [_text(f"V doc {i}") for i in range(2)]
        domains = ["A"] * 6 + ["B"] * 2 + ["V"] * 2
        spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cleaned_zero.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            with self.assertRaises(ValueError) as ctx:
                experiment.ByteDataset(
                    str(path),
                    seq_len=16,
                    val_fraction=0.2,
                    test_fraction=0.0,
                    group_separator=b"\n",
                    drop_train_corrupt_groups=True,
                    mixture_spec=spec,
                    mixture_domains=domains,
                )
            message = str(ctx.exception)
            self.assertIn("不可达成", message)
            self.assertIn("B", message)

    def test_target_domain_cleared_by_train_scale_is_rejected(self):
        # B 群组全部落在 train 尾部；train_scale=0.45 截断后 B 无任何
        # 有效起点，目标配比不可达成。
        docs = [_text(f"A doc {i}") for i in range(8)]
        docs += [_text(f"B doc {i}") for i in range(4)]
        domains = ["A"] * 8 + ["B"] * 4
        spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scale_zero.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            with self.assertRaises(ValueError) as ctx:
                experiment.ByteDataset(
                    str(path),
                    seq_len=16,
                    val_fraction=0.2,
                    test_fraction=0.0,
                    group_separator=b"\n",
                    train_scale=0.45,
                    mixture_spec=spec,
                    mixture_domains=domains,
                )
            self.assertIn("不可达成", str(ctx.exception))
            self.assertIn("B", str(ctx.exception))

    def test_cleaning_but_representable_target_still_reaches_declared_shares(self):
        # B 群组在 train 内含 NUL 但尾部仍剩有效起点：按有效支持计数后
        # 求解仍应精确达成声明配比（修复前 achieved B 仅约 0.1%）。
        docs = [_text(f"A doc {i}") for i in range(8)]
        b_docs = [_text(f"B doc {i}") + b"\x00" for i in range(3)]
        all_docs = docs[:2] + b_docs + docs[2:] + [_text("val tail", 300)]
        domains = ["A"] * 2 + ["B"] * 3 + ["A"] * 6 + ["A"]
        spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cleaned_repr.bin"
            path.write_bytes(b"\n".join(all_docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=b"\n",
                drop_train_corrupt_groups=True,
                mixture_spec=spec,
                mixture_domains=domains,
            )
            mixture = dataset.doc_weighting["mixture"]
            self.assertAlmostEqual(mixture["achieved_proportions"]["A"], 0.5, places=9)
            self.assertAlmostEqual(mixture["achieved_proportions"]["B"], 0.5, places=9)

    def test_leading_separator_starts_belong_to_first_train_group(self):
        # 前导分隔符/空前导群组产生的起点由采样器 clamp 归入首个 train
        # 群组；配比求解必须同口径，否则目标 50/50 实际变成约 64/36。
        separator = b"<!--SEP-->"
        docs = [_text(f"A doc {i}") for i in range(5)] + [
            _text(f"B doc {i}") for i in range(5)
        ]
        domains = ["A"] * 5 + ["B"] * 5
        data = separator * 100 + separator.join(docs) + separator
        spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "leading_sep.bin"
            path.write_bytes(data)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=separator,
                mixture_spec=spec,
                mixture_domains=domains,
            )
            mixture = dataset.doc_weighting["mixture"]
            self.assertAlmostEqual(mixture["achieved_proportions"]["A"], 0.5, places=9)
            self.assertAlmostEqual(mixture["achieved_proportions"]["B"], 0.5, places=9)
            self.assertEqual(
                sum(mixture["window_starts_by_domain"].values()),
                len(dataset.train) - 16,
            )


class DocWeightOverflowTests(unittest.TestCase):
    """D3：极端但有限的 doc-weights 不得让 cumsum 溢出/采样坍缩。"""

    @staticmethod
    def _corpus(tmp: str) -> Path:
        path = Path(tmp) / "weights_overflow.bin"
        path.write_bytes(b"\n".join(_text(f"doc{i}", 220) for i in range(10)) + b"\n")
        return path

    def test_huge_equal_weights_are_rescaled_and_tv_is_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._corpus(tmp)
            base = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=b"\n",
            )
            groups = sum(base.groups_per_split.values())
            huge_weights = [1e308] * groups
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=b"\n",
                doc_weights=huge_weights,
                doc_weights_manifest_sha256="overflow",
            )
            payload = dataset.doc_weighting
            self.assertTrue(math.isfinite(dataset._doc_weight_total))
            self.assertGreater(dataset._doc_weight_total, 0.0)
            for key in ("weight_min", "weight_max", "weight_mean"):
                self.assertTrue(math.isfinite(payload[key]), key)
            for key in (
                "unweighted_top_group_share",
                "weighted_top_group_share",
                "group_mass_total_variation",
            ):
                self.assertTrue(math.isfinite(payload[key]), key)
            # 全等权重同比例缩放后仍应等于均匀支持：TV 为 0。
            self.assertAlmostEqual(payload["group_mass_total_variation"], 0.0, places=9)
            self.assertEqual(
                payload["effective_window_starts"],
                len(dataset.train) - 16,
            )
            generator = torch.Generator().manual_seed(7)
            starts = dataset._sample_train_starts(64, generator)
            total_starts = len(dataset.train) - 16
            self.assertTrue(bool(((starts >= 0) & (starts < total_starts)).all()))
            # 修复前 uniforms * inf 会让所有起点坍缩到 total_starts-1。
            self.assertGreater(int(torch.unique(starts).numel()), 1)
            self.assertNotEqual(int(starts[0]), total_starts - 1)


class ManifestGroupIdBoundsTests(unittest.TestCase):
    """D4：超大 group_id 不得触发无界 range/列表物化导致 OOM。"""

    HUGE_GROUP_ID = 1_500_000  # 高于物化安全上限，但旧实现不会在此测试中真 OOM

    def test_doc_weight_manifest_huge_group_id_reports_violation_without_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(
                Path(tmp) / "huge_weight.jsonl",
                [{"group_id": self.HUGE_GROUP_ID, "weight": 1.0}],
            )
            payload = experiment.read_doc_weight_manifest(str(path), expected_groups=10)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["weights"], [])
            self.assertEqual(payload["records"], 1)
            self.assertTrue(
                any("连续覆盖" in item or "缺失" in item for item in payload["violations"])
            )
            self.assertTrue(any("不一致" in item for item in payload["violations"]))

    def test_domain_manifest_huge_group_id_reports_violation_without_domains(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(
                Path(tmp) / "huge_domain.jsonl",
                [{"group_id": self.HUGE_GROUP_ID, "domain": "news"}],
            )
            payload = experiment.read_domain_manifest(str(path))
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["domains"], [])
            self.assertEqual(payload["records"], 1)
            self.assertTrue(
                any("连续覆盖" in item or "缺失" in item for item in payload["violations"])
            )

    def test_small_gap_still_materializes_zero_filled_entries(self):
        # 小规模缺口仍按序号逐位填充，避免修复把合法的小缺口清单
        # 变成空列表而破坏既有调用方。
        with tempfile.TemporaryDirectory() as tmp:
            weight_path = _write_jsonl(
                Path(tmp) / "gap_weight.jsonl",
                [{"group_id": 0, "weight": 1.0}, {"group_id": 2, "weight": 2.0}],
            )
            payload = experiment.read_doc_weight_manifest(str(weight_path))
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["weights"], [1.0, 0.0, 2.0])
            domain_path = _write_jsonl(
                Path(tmp) / "gap_domain.jsonl",
                [{"group_id": 0, "domain": "a"}, {"group_id": 2, "domain": "c"}],
            )
            domain_payload = experiment.read_domain_manifest(str(domain_path))
            self.assertFalse(domain_payload["ok"])
            self.assertEqual(domain_payload["domains"], ["a", "", "c"])


class ProgressiveSnapshotAndStepTests(unittest.TestCase):
    """D2/D6：渐进快照加权/缩放协议重算与非法字节级步骤拒绝。"""

    @staticmethod
    def _corpus(tmp: str, *, corrupt: bool = True) -> Path:
        docs = [_text(f"train doc {i}") for i in range(12)]
        if corrupt:
            docs[3] = _text("corrupt doc") + b"\x00"
        docs += [_text(f"val doc {i}", 300) for i in range(3)]
        path = Path(tmp) / "progressive.bin"
        path.write_bytes(b"\n".join(docs) + b"\n")
        return path

    def test_byte_level_steps_are_rejected_with_group_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._corpus(tmp, corrupt=False)
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.0,
                group_separator=b"\n",
            )
            for step in ("drop_train_corrupt_bytes", "drop_train_degenerate_runs"):
                with self.subTest(step=step), self.assertRaises(ValueError) as ctx:
                    experiment.progressive_cleaning_workflow(dataset, steps=[step])
                self.assertIn("仅用于无群组边界", str(ctx.exception))

    def test_snapshot_recomputes_doc_weighting_after_cleaning_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.0,
                "group_separator": b"\n",
            }
            base = experiment.ByteDataset(str(path), **common)
            groups = sum(base.groups_per_split.values())
            weights = [1.0 + (index % 3) for index in range(groups)]
            extra = {"doc_weights": weights, "doc_weights_manifest_sha256": "w"}
            uncleaned = experiment.ByteDataset(str(path), **common, **extra)
            report = experiment.progressive_cleaning_workflow(
                uncleaned,
                steps=["drop_train_corrupt_groups"],
            )[0]
            real = experiment.ByteDataset(
                str(path),
                **common,
                drop_train_corrupt_groups=True,
                **extra,
            )
            actual = experiment.build_data_processing_record(real)
            snapshot = report["protocol"]
            self.assertGreater(report["dropped_bytes"], 0)
            self.assertEqual(snapshot["protocol"], actual["protocol"])
            self.assertEqual(snapshot["protocol_sha256"], actual["protocol_sha256"])
            self.assertEqual(
                snapshot["protocol"]["doc_weighting"]["effective_window_starts"],
                actual["protocol"]["doc_weighting"]["effective_window_starts"],
            )

    def test_snapshot_recomputes_train_scaling_after_cleaning_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._corpus(tmp)
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.0,
                "group_separator": b"\n",
                "train_scale": 0.5,
            }
            uncleaned = experiment.ByteDataset(str(path), **common)
            report = experiment.progressive_cleaning_workflow(
                uncleaned,
                steps=["drop_train_corrupt_groups"],
            )[0]
            real = experiment.ByteDataset(
                str(path),
                drop_train_corrupt_groups=True,
                **common,
            )
            actual = experiment.build_data_processing_record(real)
            snapshot = report["protocol"]
            self.assertGreater(report["dropped_bytes"], 0)
            self.assertEqual(snapshot["protocol"], actual["protocol"])
            self.assertEqual(snapshot["protocol_sha256"], actual["protocol_sha256"])
            self.assertEqual(
                snapshot["protocol"]["train_scaling"],
                actual["protocol"]["train_scaling"],
            )

    def test_snapshot_recomputes_mixture_after_cleaning_deletion(self):
        # base 用 --mixture-spec 求解权重时，快照必须按本步清洗后的
        # 有效支持重解权重并重算达成配比，而不是沿用 base 的旧求解。
        docs = [_text(f"A doc {i}") for i in range(6)]
        docs[2] = _text("A corrupt") + b"\x00"
        docs += [_text(f"B doc {i}") for i in range(2)]
        docs += [_text(f"V doc {i}") for i in range(2)]
        domains = ["A"] * 6 + ["B"] * 2 + ["V"] * 2
        spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progressive_mixture.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.0,
                "group_separator": b"\n",
                "mixture_spec": spec,
                "mixture_domains": domains,
            }
            base = experiment.ByteDataset(str(path), **common)
            report = experiment.progressive_cleaning_workflow(
                base,
                steps=["drop_train_corrupt_groups"],
            )[0]
            real = experiment.ByteDataset(
                str(path),
                **common,
                drop_train_corrupt_groups=True,
            )
            actual = experiment.build_data_processing_record(real)
            snapshot = report["protocol"]
            self.assertGreater(report["dropped_bytes"], 0)
            self.assertEqual(snapshot["protocol"], actual["protocol"])
            self.assertEqual(snapshot["protocol_sha256"], actual["protocol_sha256"])
            achieved = snapshot["protocol"]["doc_weighting"]["mixture"]["achieved_proportions"]
            self.assertAlmostEqual(achieved["A"], 0.5, places=9)
            self.assertAlmostEqual(achieved["B"], 0.5, places=9)


class GroupHealthExcludedTests(unittest.TestCase):
    """群组健康审计的 already_excluded 必须同时作用于长度统计。"""

    def test_excluded_groups_do_not_enter_length_summary(self):
        data = b"A" * 300 + b"\n" + b"B" * 100 + b"\n" + b"C" * 50 + b"\n"
        raw = bytearray(data)
        spans = list(experiment._iter_group_spans(raw, b"\n", 0, len(data)))
        stats = experiment._plan_train_group_health_audit(
            raw,
            b"\n",
            len(data),
            [spans[0]],
        )
        self.assertEqual(stats["groups_total"], 3)
        self.assertEqual(stats["groups_scanned"], 2)
        self.assertEqual(stats["groups_already_excluded"], 1)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["min"], 50)
        self.assertEqual(stats["max"], 100)
        self.assertEqual(stats["median"], 75)


if __name__ == "__main__":
    unittest.main()
