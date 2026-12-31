"""数据链路复审（2026-12）确认缺陷的回归测试。

覆盖本轮代码审查定位并修复的数据处理缺陷，防止同类问题回归：

- 切分代表性审计用绝对偏移切 split 相对张量（val/test 恒为
  「最大差异」）与未见标签计数的浮点截断；
- 数据处理位级复现性检查比较两个恒为 None 的顶层键；
- 「先划分再处理」自检的放行开关读自数据集自身记录；
- 渐进清洗工作流在含 test split 的数据集上崩溃、快照口径与
  ByteDataset 不一致；
- ``recommend_cleaning`` 传空评估区间，近重复/共享块永不被推荐；
- 数据质量评分卡拿不到三个方法论段；
- ``exp/analysis/data_quality`` 的推荐权重只覆盖 train 群组、
  群组内自我重复阈值方向用反；
- 清洗消融套件未剥离 ``--allow-eval-content-for-cleaning`` 别名；
- 数据管线与数据集中的死局部变量。
"""

from tests._core_support import *

import ast
import itertools
import random
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import torch

from exp.analysis.split_representativeness import (
    _split_bigram_distribution,
    _split_byte_distribution,
    assess_split_representativeness,
)


def _iid_bytes(rng: random.Random, size: int, alphabet: bytes = b"abcd") -> bytes:
    """从固定字母表独立均匀抽样（低熵、易复现的同分布语料）。"""
    return bytes(alphabet[rng.randrange(len(alphabet))] for _ in range(size))


class ReviewFixDataTests(unittest.TestCase):
    """数据链路复审缺陷的回归测试（每条对应一个已确认缺陷）。"""

    # ---------------------------------------------------------------
    # 1. 切分代表性审计
    # ---------------------------------------------------------------

    def test_split_representativeness_same_distribution_split_is_representative(self):
        # val/test 与 train 同分布：JS 必须很小，且字节数等于实际
        # 计入的 token 数。此前用绝对偏移切 split 相对的张量，
        # val/test 切片恒为空，JS 恒为 sqrt(0.5)=0.707107，
        # bytes 却按区间长度虚报。
        rng = random.Random(5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "iid.bin"
            path.write_bytes(_iid_bytes(rng, 600_000))
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.2, test_fraction=0.1
            )
            report = assess_split_representativeness(dataset, include_test=True)
            for split in ("val", "test"):
                entry = report["results"][split]
                self.assertFalse(entry.get("skipped", False))
                tokens = getattr(dataset, split)
                begin, end = dataset.split_bounds[split]
                self.assertEqual(entry["bytes"], end - begin)
                self.assertEqual(entry["bytes"], int(tokens.numel()))
                self.assertEqual(entry["bigram_pairs"], int(tokens.numel()) - 1)
                self.assertLess(entry["byte_js"], 0.05)
                self.assertLess(entry["bigram_js"], 0.1)
                self.assertLess(entry["conditional_js"], 0.1)
            self.assertEqual(report["warnings"], [])
            self.assertFalse(report["any_nonrepresentative"])

    def test_split_representativeness_flags_genuinely_different_val(self):
        rng = random.Random(6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shift.bin"
            path.write_bytes(_iid_bytes(rng, 42_000) + b"d" * 12_000 + _iid_bytes(rng, 6_000))
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.2, test_fraction=0.1
            )
            report = assess_split_representativeness(dataset, include_test=True)
            val_entry = report["results"]["val"]
            self.assertGreater(val_entry["byte_js"], 0.5)
            self.assertTrue(val_entry["byte_js_exceeds_warn"])
            self.assertTrue(
                any(
                    warning.startswith("val 字节分布与 train 差异较大")
                    for warning in report["warnings"]
                )
            )
            # test 段仍是同分布，不应被 val 的偏移牵连。
            self.assertLess(report["results"]["test"]["byte_js"], 0.05)

    def test_split_representativeness_honours_train_excluded_spans(self):
        rng = random.Random(7)
        duplicate = _iid_bytes(rng, 400)  # 同字母表：群组内不会混入分隔符
        docs = [duplicate if index % 7 == 0 else _iid_bytes(rng, 300) for index in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
                deduplicate_train_groups=True,
            )
            self.assertTrue(dataset.train_excluded_spans)
            dist, used = _split_byte_distribution(dataset, "train", dataset.train_excluded_spans)
            self.assertEqual(used, dataset.effective_train_bytes)
            exact = torch.bincount(dataset.train.to(torch.int64), minlength=256)
            for start, end in dataset.train_excluded_spans:
                exact -= torch.bincount(dataset.train[start:end].to(torch.int64), minlength=256)
            torch.testing.assert_close(dist, exact.to(torch.float64) / used)
            bigram_dist, bigram_pairs = _split_bigram_distribution(
                dataset, "train", dataset.train_excluded_spans
            )
            self.assertGreater(bigram_pairs, 0)
            self.assertLess(bigram_pairs, used)
            # 被清洗区间两侧的字节不得组成跨越清洗内容的虚假二元组。
            train_bytes = bytes(dataset.train.tolist())
            exact_pairs: list[int] = []
            cursor = 0
            edges = [*dataset.train_excluded_spans, (len(train_bytes), len(train_bytes))]
            for start, end in edges:
                block = train_bytes[cursor:start]
                exact_pairs.extend(left * 256 + right for left, right in itertools.pairwise(block))
                cursor = end
            exact_bigram = torch.bincount(
                torch.tensor(exact_pairs, dtype=torch.int64), minlength=256 * 256
            ).to(torch.float64)
            self.assertEqual(len(exact_pairs), bigram_pairs)
            torch.testing.assert_close(bigram_dist, exact_bigram / bigram_pairs)

    def test_split_representativeness_unseen_label_share_counts_every_byte(self):
        # 4231 字节的 val 里恰有 1 个 train 未出现的字节：占比
        # 1/4231 > 1e-4 阈值。由归一化分布 × 字节数反推计数时
        # 该字节的计数是 0.999…，此前 int() 截断为 0 → 漏报。
        rng = random.Random(8)
        n_val = 4231
        seen = list(range(1, 256))  # 0 号字节仅出现在 val
        train = torch.tensor([rng.choice(seen) for _ in range(20_000)], dtype=torch.uint8)
        val_bytes = [rng.choice(seen) for _ in range(n_val - 1)] + [0]
        rng.shuffle(val_bytes)
        val = torch.tensor(val_bytes, dtype=torch.uint8)
        test = torch.tensor([rng.choice(seen) for _ in range(5000)], dtype=torch.uint8)
        fake = types.SimpleNamespace(
            train=train,
            val=val,
            test=test,
            seq_len=16,
            group_separator=None,
            split_bounds={
                "train": (0, len(train)),
                "val": (len(train), len(train) + len(val)),
                "test": (len(train) + len(val), len(train) + len(val) + len(test)),
            },
            train_excluded_spans=[],
            has_test=True,
            test_fraction=0.2,
        )
        report = assess_split_representativeness(fake, include_test=True)
        val_entry = report["results"]["val"]
        self.assertEqual(val_entry["unseen_label_share"], round(1 / n_val, 6))
        self.assertTrue(val_entry["unseen_label_exceeds_warn"])
        self.assertTrue(any("val 未见标签占比" in warning for warning in report["warnings"]))
        # test 段没有未见字节。
        self.assertEqual(report["results"]["test"]["unseen_label_share"], 0.0)

    # ---------------------------------------------------------------
    # 4. 渐进清洗工作流
    # ---------------------------------------------------------------

    @staticmethod
    def _grouped_corpus(path: Path, *, corrupt: bool = True) -> bytes:
        """40 个 240B 群组，每 8 个一组带损坏字节（可选）。"""
        docs = []
        for index in range(40):
            if corrupt and index % 8 == 0:
                docs.append(b"\x00" + _iid_bytes(random.Random(100 + index), 239))
            else:
                docs.append(_iid_bytes(random.Random(100 + index), 240))
        return b"\n".join(docs) + b"\n"

    def test_progressive_workflow_handles_dataset_with_test_split(self):
        # 快照缺 test_fraction / test 属性：任何非空 test split 的
        # 数据集在第一步的协议快照处 AttributeError。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(self._grouped_corpus(path))
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
            )
            self.assertTrue(dataset.has_test)
            steps = ["drop_train_corrupt_groups", "drop_train_degenerate_groups"]
            reports = experiment.progressive_cleaning_workflow(dataset, steps=steps)
            self.assertEqual(
                [report["enabled_flags"] for report in reports],
                [[step] for step in steps],
            )
            for report in reports:
                # 默认（训练期）口径：split_representativeness 只统计
                # train/val，test 保持尘封；此前这里曾无条件纳入 test。
                results = report["protocol"]["split_representativeness"]["results"]
                self.assertIn("val", results)
                self.assertNotIn("test", results)
                self.assertEqual(
                    report["protocol"]["data_provenance"]["split_fractions"],
                    dataset.split_fractions,
                )
            # 与「同开关真实构建」的记录一致（两者都走训练期默认口径）。
            real = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
                drop_train_corrupt_groups=True,
            )
            self.assertEqual(
                reports[0]["protocol"]["split_representativeness"],
                experiment.build_data_processing_record(real)["split_representativeness"],
            )
            # 只有显式 include_test=True（最终解封/记录 test）才纳入 test。
            unsealed = experiment.build_data_processing_record(real, include_test=True)
            self.assertIn("test", unsealed["split_representativeness"]["results"])
            self.assertIn(
                "val",
                unsealed["split_representativeness"]["results"],
            )

    def test_progressive_snapshot_keeps_weighting_and_scaling_protocol(self):
        # 协议构建器用 getattr(..., None) 读取加权/缩放子记录：快照
        # 缺这些属性不报错，却静默丢掉 doc_weighting / train_scaling，
        # protocol_sha256 与「同开关真实构建」的记录对不上。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            # 无损坏字节的语料：该步不删除任何群组，快照与真实
            # 记录的加权/缩放子记录都建立在同一份采样表上。
            path.write_bytes(self._grouped_corpus(path, corrupt=False))
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            plain = experiment.ByteDataset(str(path), **common)
            weights = [1.0] * sum(plain.groups_per_split.values())
            for extra in ({"doc_weights": weights}, {"train_scale": 0.5}):
                with self.subTest(extra=tuple(extra)):
                    uncleaned = experiment.ByteDataset(str(path), **common, **extra)
                    report = experiment.progressive_cleaning_workflow(
                        uncleaned, steps=["drop_train_corrupt_groups"]
                    )[0]
                    real = experiment.build_data_processing_record(
                        experiment.ByteDataset(
                            str(path),
                            **common,
                            drop_train_corrupt_groups=True,
                            **extra,
                        )
                    )
                    self.assertEqual(report["protocol"]["protocol"], real["protocol"])
                    self.assertEqual(report["protocol"]["protocol_sha256"], real["protocol_sha256"])

    def test_progressive_steps_mirror_bytedataset_single_flag(self):
        # 每个清洗步骤都按「只开这一个开关真实构建 ByteDataset」的
        # 同一口径规划：本步删除字节与协议快照逐项相等。此前近重复
        # 与共享块两步传空对照区间（近重复还是只读审计），任何
        # 语料上都删 0 字节，快照里的有效训练集指纹随之失真。
        grouped_steps = (
            "drop_train_corrupt_groups",
            "drop_train_degenerate_groups",
            "drop_train_near_duplicate_groups",
            "drop_train_shared_chunks",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(self._overlap_corpus())
            for seq_len in (16, 64):
                common = {
                    "seq_len": seq_len,
                    "val_fraction": 0.2,
                    "test_fraction": 0.1,
                    "group_separator": b"\n",
                    "near_duplicate_threshold": 0.9,
                    "near_duplicate_shingle_bytes": 12,
                }
                base = experiment.ByteDataset(str(path), **common)
                for step in grouped_steps:
                    with self.subTest(seq_len=seq_len, step=step):
                        report = experiment.progressive_cleaning_workflow(base, steps=[step])[0]
                        real = experiment.ByteDataset(str(path), **common, **{step: True})
                        real_record = experiment.build_data_processing_record(real)
                        real_dropped = real.train_cleaning["dropped_bytes"]
                        self.assertEqual(report["dropped_bytes"], real_dropped)
                        self.assertEqual(report["dropped_bytes_total"], real_dropped)
                        self.assertEqual(report["retained_train_bytes"], real.effective_train_bytes)
                        snapshot = report["protocol"]
                        self.assertEqual(
                            snapshot["protocol_sha256"], real_record["protocol_sha256"]
                        )
                        self.assertEqual(snapshot["protocol"], real_record["protocol"])
                        self.assertEqual(snapshot["deletion_bias"], real_record["deletion_bias"])
                        self.assertEqual(
                            snapshot["split_representativeness"],
                            real_record["split_representativeness"],
                        )
                        if step in ("drop_train_near_duplicate_groups", "drop_train_shared_chunks"):
                            self.assertGreater(real_dropped, 0)
                            # 参数取数据集自己的口径，而不是写死的 32B / 8。
                            expected = (
                                max(experiment._AUDIT_CHUNK_MIN_BYTES, seq_len + 1)
                                if "shared" in step
                                else 12
                            )
                            stats_key = "min_chunk_bytes" if "shared" in step else "shingle_bytes"
                            self.assertEqual(report["step_stats"][stats_key], expected)

    def test_progressive_cross_split_steps_follow_cleaning_scope(self):
        # 与 ByteDataset.__init__ 的 cleaning_eval_ranges 同一规则：
        # 默认只对照 val；数据集显式放行 test 内容参与清洗时才纳入。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(self._overlap_corpus(test_only_chunk=True))
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            val_only = experiment.ByteDataset(str(path), **common)
            report = experiment.progressive_cleaning_workflow(
                val_only, steps=["drop_train_shared_chunks"]
            )[0]
            self.assertEqual(report["dropped_bytes"], 0)
            # 放行 test 内容参与清洗需要同时启用一种跨 split 清洗。
            allowed = experiment.ByteDataset(
                str(path),
                deduplicate_train_groups=True,
                clean_train_against_test=True,
                **common,
            )
            report = experiment.progressive_cleaning_workflow(
                allowed, steps=["drop_train_shared_chunks"]
            )[0]
            real = experiment.ByteDataset(
                str(path), drop_train_shared_chunks=True, clean_train_against_test=True, **common
            )
            self.assertGreater(report["dropped_bytes"], 0)
            self.assertEqual(report["dropped_bytes"], real.train_cleaning["dropped_bytes"])

    # ---------------------------------------------------------------
    # 6. 数据质量评分卡拿到的方法论段
    # ---------------------------------------------------------------

    def test_scorecard_sees_reproducibility_and_split_first_sections(self):
        # 三个方法论段此前只进 methodology_sections，没有进交给评分卡
        # 的报告：非位级复现 / 先划分再处理未通过这两条告警产不出来。
        rng = random.Random(13)
        duplicate = _iid_bytes(rng, 400)
        docs = [duplicate if index % 7 == 0 else _iid_bytes(rng, 300) for index in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
                "deduplicate_train_groups": True,
            }
            tampered = experiment.ByteDataset(str(path), **common)
            tampered.effective_train_sha256 = "0" * 64
            audit = experiment.audit_data_splits(tampered)
            self.assertFalse(audit["data_processing_reproducibility"]["reproducible"])
            self.assertTrue(
                any("数据处理流程非位级复现" in warning for warning in audit["warnings"])
            )

            against_test = experiment.ByteDataset(
                str(path), clean_train_against_test=True, **common
            )
            audit = experiment.audit_data_splits(against_test)
            self.assertFalse(audit["split_first_then_process"]["compliant"])
            self.assertTrue(
                any("先划分再处理原则未通过" in warning for warning in audit["warnings"])
            )

            # 返回结构不变：合规运行三段照常在报告顶层各出现一次，
            # 评分卡载荷里不重复这些段。
            audit = experiment.audit_data_splits(experiment.ByteDataset(str(path), **common))
            self.assertTrue(audit["data_processing_reproducibility"]["reproducible"])
            self.assertTrue(audit["split_first_then_process"]["compliant"])
            self.assertIn("cleaning_statistical_impact", audit)
            for key in (
                "cleaning_statistical_impact",
                "data_processing_reproducibility",
                "split_first_then_process",
            ):
                self.assertNotIn(key, audit["data_quality_scorecard"])
            self.assertEqual(
                audit["warnings"].count(
                    next(
                        warning
                        for warning in audit["warnings"]
                        if "先划分再处理原则通过" in warning
                    )
                ),
                1,
            )

    def test_scorecard_reports_mde_inflation_from_cleaning_section(self):
        # 训练集约 19% 的字节被去重删除：MDE 膨胀 1/sqrt(0.81) > 1.10，
        # 清洗影响维度应据此扣分并点名理由（此前该维度恒 100 分）。
        rng = random.Random(14)
        originals = [_iid_bytes(rng, 300) for _ in range(8)]
        docs = [_iid_bytes(rng, 300) for _ in range(60)]
        for index in range(8):
            docs[20 + index] = originals[index]
        docs[0:8] = originals
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
                deduplicate_train_groups=True,
            )
            impact = experiment.audit_data_splits(dataset)["cleaning_statistical_impact"]
            drop_fraction = impact["cleaning"]["drop_fraction"]
            self.assertGreater(drop_fraction, 0.174)
            self.assertLess(drop_fraction, 0.20)
            self.assertGreater(impact["mde_inflation_factor"], 1.10)
            scorecard = experiment.audit_data_splits(dataset)["data_quality_scorecard"]
            dimension = next(
                entry for entry in scorecard["dimensions"] if entry["name"] == "cleaning_impact"
            )
            self.assertFalse(dimension["passed"])
            self.assertLess(dimension["score"], 100.0)
            self.assertTrue(any("MDE 膨胀" in reason for reason in dimension["reasons"]))
            self.assertTrue(any("清洗影响显著" in item for item in scorecard["recommendations"]))

    # ---------------------------------------------------------------
    # 7. exp/analysis/data_quality
    # ---------------------------------------------------------------

    @staticmethod
    def _prose(rng: random.Random, size: int) -> bytes:
        """类自然文本：固定词表按词随机拼接（低字节熵、二元组集中，
        但具体 6 字节片段几乎不重复）。"""
        syllables = [consonant + vowel for consonant in "bdfgklmnprstvz" for vowel in "aeiou"]
        # 音节两两组合出数千个「词」，词间 6 字节片段的复现率接近
        # 自然语言（远低于告警线）；只用几十个词会让独立文本之间
        # 的片段重叠虚高到 30%。
        words = [left + right for left in syllables for right in syllables]
        pieces: list[str] = []
        length = 0
        while length < size:
            word = words[rng.randrange(len(words))]
            pieces.append(word)
            length += len(word) + 1
        return " ".join(pieces).encode("utf-8")

    def test_recommended_doc_weights_cover_every_corpus_group(self):
        # --doc-weights 要求每个语料群组恰好一个条目；此前只列 train
        # 群组并归一化总和为 1，含 val split 的任何语料都被
        # ByteDataset 拒绝（权重条目数与语料群组数不一致）。
        rng = random.Random(15)
        docs = [self._prose(rng, 700) for _ in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prose.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
            )
            corpus_groups = sum(dataset.groups_per_split.values())
            audit = experiment.build_data_processing_record(dataset)["data_quality"]
            weights = audit["recommended_doc_weights"]
            self.assertIsNotNone(weights)
            self.assertEqual(len(weights), corpus_groups)
            self.assertEqual(audit["summary"]["corpus_groups"], corpus_groups)
            train_groups = dataset.groups_per_split["train"]
            # train 群组：软权重原值；val/test 群组：占位 1.0。
            self.assertEqual(
                weights[:train_groups],
                [group["soft_weight"] for group in audit["groups"]],
            )
            self.assertEqual(weights[train_groups:], [1.0] * (corpus_groups - train_groups))
            self.assertTrue(all(value > 0.0 for value in weights[:train_groups]))
            self.assertEqual(
                audit["summary"]["recommended_doc_weights_total"],
                round(sum(weights[:train_groups]), 6),
            )
            # 同一清单直接交给 ByteDataset 与 --doc-weights 读取器。
            weighted = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
                doc_weights=weights,
            )
            self.assertEqual(weighted.doc_weighting["corpus_groups"], corpus_groups)
            manifest = Path(tmp) / "weights.jsonl"
            manifest.write_text(
                "".join(
                    json.dumps({"group_id": index, "weight": weight}) + "\n"
                    for index, weight in enumerate(weights)
                ),
                encoding="utf-8",
            )
            evidence = experiment.read_doc_weight_manifest(
                str(manifest), expected_groups=corpus_groups
            )
            self.assertTrue(evidence["ok"], evidence["violations"])
            self.assertEqual(evidence["weights"], weights)

    def test_self_overlap_flags_repetition_not_ordinary_text(self):
        # 此前「自我重复」= 前后两半字节直方图的 JS 距离 < 0.70：
        # 任何文本两半的字节分布都几乎相同，普通文本被成批标记
        # 「群组内自我重复较高」，去重复性得分趋近 0。
        rng = random.Random(16)
        ordinary = [self._prose(rng, 900) for _ in range(20)]
        docs = []
        labels = []
        for index in range(40):
            if index % 2 == 0:
                docs.append(ordinary[index // 2])
                labels.append("ordinary")
            else:
                docs.append(ordinary[index // 2] * 2)
                labels.append("doubled")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prose.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.1,
                test_fraction=0.0,
                group_separator=b"\n",
            )
            # 质量记录只覆盖 train 群组（语料前缀），按构造对应前缀。
            records = experiment.build_data_processing_record(dataset)["data_quality"]["groups"]
            self.assertEqual(len(records), dataset.groups_per_split["train"])
            self.assertEqual(len(records) % 2, 0)
            seen: dict[str, list[dict]] = {"ordinary": [], "doubled": []}
            for label, record in zip(labels[: len(records)], records, strict=True):
                seen[label].append(record)
            self.assertEqual(len(seen["ordinary"]), len(seen["doubled"]))
            self.assertGreaterEqual(len(seen["ordinary"]), 10)
            for record in seen["ordinary"]:
                self.assertFalse(any("自我重复" in text for text in record["warnings"]))
                self.assertLess(record["self_overlap_ratio"], 0.3)
                self.assertGreater(record["dimensions"]["duplication"]["score"], 0.7)
                # 旧度量的失效模式：两半分布几乎相同（JS 距离远低于
                # 旧下限 0.70），旧代码据此把每篇普通文本判为重复。
                self.assertLess(record["self_overlap_js"], 0.70)
            for record in seen["doubled"]:
                self.assertEqual(record["self_overlap_ratio"], 1.0)
                self.assertTrue(any("自我重复" in text for text in record["warnings"]))
                self.assertEqual(record["dimensions"]["duplication"]["score"], 0.0)

            def median_overall(rows: list[dict]) -> float:
                values = sorted(float(record["overall"]) for record in rows)
                return values[len(values) // 2]

            # 重复两遍的群组总分显著低于普通文本（duplication 维度
            # 权重 0.30）。
            self.assertGreater(
                median_overall(seen["ordinary"]) - median_overall(seen["doubled"]),
                0.2,
            )

    def test_self_overlap_ratio_units(self):
        rng = random.Random(17)
        head = bytes(rng.choice(b"abcdef ") for _ in range(400))
        tail = bytes(rng.choice(b"ghijkl ") for _ in range(400))  # 与 head 无公共字节
        raw = memoryview(b"".join([head, head, tail, b"\n"]))
        end = len(raw) - 1
        from exp.analysis.data_quality import _self_overlap_ratio

        # 整段 = head + head：后一半的片段全部出现在前一半。
        self.assertEqual(_self_overlap_ratio(raw, 0, 2 * len(head), 16), 1.0)
        # 两半字节不相交：没有任何共享片段。
        self.assertEqual(_self_overlap_ratio(raw, len(head), end, 16), 0.0)
        # 过短（不足两个窗口长度 2 × (seq_len + 1)）：维度无定义。
        self.assertIsNone(_self_overlap_ratio(raw, 0, 33, 16))
        self.assertEqual(_self_overlap_ratio(raw, 0, 34, 16), 0.0)

    # ---------------------------------------------------------------
    # 8. 清洗消融套件对读取范围别名的剥离
    # ---------------------------------------------------------------

    @staticmethod
    def _child_dataset(argv: list[str], corpus: str) -> object:
        """子进程入口对清洗参数的处理：argparse → 归一化别名 →
        build_byte_dataset（与 experiment.py 子进程同一条路径）。"""
        parser = argparse.ArgumentParser(add_help=False)
        parser.exit_on_error = False
        for flag in experiment._CLEANING_ABLATION_BOOL_FLAGS:
            parser.add_argument(flag, action="store_true")
        parser.add_argument("--near-duplicate-threshold", type=float, default=0.8)
        parser.add_argument("--near-duplicate-shingle-bytes", type=int, default=8)
        child, _unknown = parser.parse_known_args(argv)
        child.data = str(corpus)
        child.val_fraction = 0.2
        child.test_fraction = 0.1
        experiment._normalize_clean_against_test(child)
        return experiment.build_byte_dataset(child, 16, b"\n")

    def test_cleaning_ablation_strips_scope_alias_for_every_arm(self):
        # 别名 --allow-eval-content-for-cleaning 此前不在剥离表里：
        # 用别名声明的套件把它原样透传给每一个臂，noclean 与不读
        # val/test 的 *_only 臂上「读取 test 内容」为真却没有启用
        # 任何跨 split 清洗，ByteDataset 直接拒绝，整套消融跑不起来。
        rng = random.Random(18)
        duplicate = _iid_bytes(rng, 400)
        docs = []
        for index in range(60):
            doc = _iid_bytes(rng, 300)
            if index % 10 == 0:
                doc = b"\x00" + doc[1:]
            if index % 7 == 0:
                doc = duplicate
            docs.append(doc)
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "groups.bin"
            corpus.write_bytes(b"\n".join(docs) + b"\n")
            argv = [
                "--suite-cleaning-ablation",
                "--seeds",
                "1",
                "--data",
                str(corpus),
                "--group-separator",
                "\\n",
                "--deduplicate-train-groups",
                "--drop-train-corrupt-groups",
                "--allow-eval-content-for-cleaning",
                "--domain-justification",
                "x",
            ]
            base_argv = experiment.strip_sweep_args(
                argv,
                extra_bool_flags=experiment._CLEANING_ABLATION_BOOL_FLAGS,
                extra_single_value_flags=experiment._CLEANING_ABLATION_VALUE_FLAGS,
            )
            for spelling in ("--clean-train-against-test", "--allow-eval-content-for-cleaning"):
                self.assertNotIn(spelling, base_argv)
                self.assertIn(spelling, experiment._CLEANING_ABLATION_BOOL_FLAGS)
            self.assertIn("--data", base_argv)
            # 父进程入口把两种拼写归一化成同一个值。
            suite_args = argparse.Namespace(
                seeds=[1],
                mode="B",
                balance_coef=0.01,
                preregistration=None,
                cleaning_ablation_kinds=None,
                deduplicate_train_groups=True,
                drop_train_shared_chunks=False,
                drop_train_near_duplicate_groups=False,
                near_duplicate_threshold=0.8,
                near_duplicate_shingle_bytes=8,
                clean_train_against_test=True,
                allow_eval_content_for_cleaning=True,
                drop_train_corrupt_groups=True,
                drop_train_corrupt_bytes=False,
                drop_train_degenerate_groups=False,
                drop_train_degenerate_runs=False,
            )
            plan = experiment.build_cleaning_ablation_plan(suite_args)
            self.assertEqual(
                [item["cleaning_arm"] for item in plan],
                ["noclean", "full", "dedup_only", "corrupt_groups_only"],
            )
            for item in plan:
                with self.subTest(arm=item["cleaning_arm"]):
                    child_argv = (
                        base_argv
                        + ["--seed", "1", "--out", str(Path(tmp) / "run")]
                        + item["extra_cli"]
                    )
                    dataset = self._child_dataset(child_argv, str(corpus))
                    kinds = set(
                        dataset.train_cleaning["cleaning_kinds"] if dataset.train_cleaning else []
                    )
                    used_test = bool((dataset.train_cleaning or {}).get("test_used_for_cleaning"))
                    arm = item["cleaning_arm"]
                    if arm == "noclean":
                        self.assertEqual(kinds, set())
                        self.assertFalse(used_test)
                    elif arm in ("full", "dedup_only"):
                        # 引用 val/test 内容的臂保留声明的读取范围。
                        self.assertIn("duplicate", kinds)
                        self.assertTrue(used_test)
                    else:
                        # 不读 val/test 的单因子臂：范围修饰符保持关闭。
                        self.assertEqual(kinds, {"corrupt"})
                        self.assertFalse(used_test)

    # ---------------------------------------------------------------
    # 9. 死局部变量
    # ---------------------------------------------------------------

    def test_reviewed_functions_have_no_dead_locals(self):
        # exp/part_*.py 对静态检查整体豁免（名字跨 part 解析），
        # ruff F841 抓不到拆分文件里的死局部变量；这里按函数
        # 显式核对，防止同类残留再次出现。
        def dead_locals(path: Path, function_name: str) -> set[str]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            function = next(
                (
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == function_name
                ),
                None,
            )
            self.assertIsNotNone(function, f"{path.name} 中找不到函数 {function_name}")
            stored: set[str] = set()
            loaded: set[str] = set()
            for child in ast.walk(function):
                if isinstance(child, ast.Name):
                    if isinstance(child.ctx, ast.Store):
                        stored.add(child.id)
                    else:
                        loaded.add(child.id)
            return stored - loaded

        package = Path(experiment.__file__).resolve().parent / "exp"
        self.assertEqual(
            dead_locals(package / "part_006_dataset.py", "_plan_train_group_health_audit"),
            set(),
        )
        self.assertEqual(
            dead_locals(
                package / "part_007_data_pipeline.py", "quantify_cleaning_statistical_impact"
            ),
            set(),
        )

    # ---------------------------------------------------------------
    # 2. 数据处理位级复现性检查
    # ---------------------------------------------------------------

    def test_reproducibility_check_compares_real_fingerprints(self):
        # 此前比较协议记录顶层的两个键（指纹在 protocol 子记录里），
        # 两侧恒为 None 且由同一对象构建：任何数据集都恒「一致」。
        rng = random.Random(9)
        duplicate = _iid_bytes(rng, 400)
        docs = [duplicate if index % 7 == 0 else _iid_bytes(rng, 300) for index in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            for extra in ({}, {"group_separator": b"\n", "deduplicate_train_groups": True}):
                with self.subTest(extra=tuple(extra)):
                    dataset = experiment.ByteDataset(
                        str(path), seq_len=16, val_fraction=0.2, test_fraction=0.1, **extra
                    )
                    if extra:
                        self.assertTrue(dataset.train_excluded_spans)
                    report = experiment.verify_data_processing_reproducibility(dataset)
                    self.assertTrue(report["reproducible"])
                    self.assertEqual(report["mismatch_fields"], [])
                    record = experiment.build_data_processing_record(dataset)
                    for run in (report["run_1"], report["run_2"]):
                        self.assertEqual(
                            run["effective_train_sha256"], dataset.effective_train_sha256
                        )
                        self.assertEqual(run["split_sha256"], dataset.split_sha256)
                        self.assertEqual(run["protocol_sha256"], record["protocol_sha256"])
                        self.assertEqual(run["raw_train_bytes"], len(dataset.train))
                        self.assertEqual(
                            run["effective_train_bytes"], dataset.effective_train_bytes
                        )
                        for value in run.values():
                            self.assertIsNotNone(value)
                    self.assertEqual(report["missing_fields"], [])
                    audit = experiment.audit_data_splits(dataset)
                    self.assertTrue(audit["data_processing_reproducibility"]["reproducible"])

    def test_reproducibility_check_detects_tampered_dataset(self):
        rng = random.Random(10)
        duplicate = _iid_bytes(rng, 400)
        docs = [duplicate if index % 7 == 0 else _iid_bytes(rng, 300) for index in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            body = b"\n".join(docs) + b"\n"
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
                "deduplicate_train_groups": True,
            }

            def tampered(key, mutate):
                path.write_bytes(body)
                dataset = experiment.ByteDataset(str(path), **common)
                mutate(dataset)
                report = experiment.verify_data_processing_reproducibility(dataset)
                self.assertFalse(report["reproducible"])
                self.assertIn(key, report["mismatch_fields"])
                return report

            def drop_cached_effective_sha(dataset):
                dataset.effective_train_sha256 = "0" * 64

            def corrupt_cached_val_sha(dataset):
                dataset.split_sha256["val"] = "0" * 64

            def rewrite_raw_bytes(dataset):
                # 写穿原始缓冲区：tensor / memoryview 与缓存指纹脱节
                dataset._raw_buffer[len(dataset.train) // 2] ^= 0x5A

            def drop_an_excluded_span(dataset):
                dataset.train_excluded_spans = dataset.train_excluded_spans[1:]

            def erase_effective_sha(dataset):
                dataset.effective_train_sha256 = None

            report = tampered("effective_train_sha256", drop_cached_effective_sha)
            self.assertEqual(
                report["mismatch_fields"], ["effective_train_sha256", "protocol_sha256"]
            )
            report = tampered("split_sha256", corrupt_cached_val_sha)
            self.assertIn("protocol_sha256", report["mismatch_fields"])
            tampered("split_sha256", rewrite_raw_bytes)
            # 清洗区间被改：两侧字节计数同源于被改的区间表，缓存指纹
            # 却是按原区间算的——由指纹差异暴露。
            report = tampered("effective_train_sha256", drop_an_excluded_span)
            self.assertEqual(
                report["mismatch_fields"], ["effective_train_sha256", "protocol_sha256"]
            )
            # 缺失不能当作「相等」：按未通过处理并点名缺失字段。
            report = tampered("effective_train_sha256", erase_effective_sha)
            self.assertEqual(report["missing_fields"], ["effective_train_sha256"])
            self.assertTrue(any("字段缺失" in warning for warning in report["warnings"]))

    # ---------------------------------------------------------------
    # 3. 「先划分再处理」自检的放行开关
    # ---------------------------------------------------------------

    def test_split_first_then_process_uses_the_caller_allow_flag(self):
        # 放行值此前读自数据集自己的 train_cleaning.test_used_for_cleaning：
        # 记录与「开关」永远一致，「test 参与清洗却未显式放行」
        # 与「记录与开关不一致」两条违规不可能触发。
        rng = random.Random(11)
        duplicate = _iid_bytes(rng, 400)
        docs = [duplicate if index % 7 == 0 else _iid_bytes(rng, 300) for index in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
                "deduplicate_train_groups": True,
            }
            against_test = experiment.ByteDataset(
                str(path), clean_train_against_test=True, **common
            )
            self.assertTrue(against_test.train_cleaning["test_used_for_cleaning"])
            self.assertEqual(against_test.eval_content_access["splits"], ["val", "test"])

            strict = experiment.audit_data_splits(against_test)
            section = strict["split_first_then_process"]
            self.assertFalse(section["compliant"])
            self.assertTrue(section["violations"])
            self.assertIs(section["evidence"]["allow_eval_content_for_cleaning"], False)
            self.assertTrue(
                any("先划分再处理原则【未】通过" in warning for warning in strict["warnings"])
            )

            allowed = experiment.audit_data_splits(
                against_test, allow_eval_content_for_cleaning=True
            )
            section = allowed["split_first_then_process"]
            self.assertTrue(section["compliant"])
            self.assertEqual(section["violations"], [])
            self.assertTrue(
                any(
                    "--allow-eval-content-for-cleaning" in warning
                    for warning in allowed["warnings"]
                )
            )

            # 调用方声明放行、数据集却没有读 test：合规，但给出提示。
            val_only = experiment.ByteDataset(str(path), **common)
            self.assertEqual(val_only.eval_content_access["splits"], ["val"])
            report = experiment.audit_data_splits(val_only, allow_eval_content_for_cleaning=True)
            section = report["split_first_then_process"]
            self.assertTrue(section["compliant"])
            self.assertTrue(
                any("test_used_for_cleaning 为 False" in warning for warning in report["warnings"])
            )

    def test_statistical_baseline_test_audit_gets_cleaning_allow_flag(self):
        # main() 的审计经 data_methodology_audit_kwargs 拿到放行标志，
        # 统计基线的 test 审计（part_015）此前不传：数据集在
        # --clean-train-against-test 下合法的清洗会被记成
        # 「先划分再处理」违规。走真实 CLI，记录每次审计的入参。
        import contextlib
        import io
        import sys

        rng = random.Random(13)
        docs = [_iid_bytes(rng, 300) for _ in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(b"\n".join(docs) + b"\n")
            calls = []
            real_audit = experiment.audit_data_splits

            def recording_audit(dataset, *audit_args, **audit_kwargs):
                report = real_audit(dataset, *audit_args, **audit_kwargs)
                calls.append(
                    (
                        bool(audit_kwargs.get("include_test", False)),
                        bool(audit_kwargs.get("allow_eval_content_for_cleaning", False)),
                        report["split_first_then_process"]["compliant"],
                    )
                )
                return report

            def run(out_name: str, *extra: str) -> None:
                old_argv = sys.argv
                try:
                    sys.argv = [
                        "experiment.py",
                        "--data",
                        str(path),
                        "--out",
                        str(Path(tmp) / out_name),
                        "--statistical-baseline",
                        "--evaluate-test",
                        "--seq-len",
                        "16",
                        "--val-fraction",
                        "0.2",
                        "--test-fraction",
                        "0.1",
                        "--group-separator",
                        "\\n",
                        "--ngram-max-order",
                        "2",
                        "--ngram-alpha-grid",
                        "0.5",
                        "1",
                        *extra,
                    ]
                    with contextlib.redirect_stdout(io.StringIO()):
                        experiment.main()
                finally:
                    sys.argv = old_argv

            allowed = (
                "--clean-train-against-test",
                "--drop-train-near-duplicate-groups",
            )
            with unittest.mock.patch.object(experiment, "audit_data_splits", recording_audit):
                calls.clear()
                run("allowed", *allowed)
                test_audits = [entry for entry in calls if entry[0]]
            self.assertEqual(len(test_audits), 1, calls)
            # 数据集读 test 参与清洗，调用方显式放行：test 审计合规。
            self.assertEqual(test_audits[0], (True, True, True))

            with unittest.mock.patch.object(experiment, "audit_data_splits", recording_audit):
                calls.clear()
                run("not_allowed")
                test_audits = [entry for entry in calls if entry[0]]
            # 没放行时不得把标志置真。
            self.assertEqual(test_audits[0], (True, False, True))

    # ---------------------------------------------------------------
    # 5. recommend_cleaning 的评估参照区间
    # ---------------------------------------------------------------

    @staticmethod
    def _overlap_corpus(*, test_only_chunk: bool = False) -> bytes:
        """60 个群组：train 群组与 val 群组共享一段 900B 内容定义块、
        两个 train 群组完全相同。默认另有一个 train 群组是 val 群组
        的近重复（改 2 个字节）。``test_only_chunk`` 时共享块只出现在
        train 与 test 之间，且不含任何 train↔val 近重复，val 侧干净。"""
        rng = random.Random(12)
        chunk = _iid_bytes(rng, 900)
        docs = [_iid_bytes(rng, 300) for _ in range(60)]
        holders = (25, 57) if test_only_chunk else (3, 11, 19, 50)
        for index in holders:
            docs[index] = docs[index][:80] + chunk + docs[index][80:]
        docs[40] = docs[6]
        if not test_only_chunk:
            docs[30] = (
                docs[46][:150]
                + bytes([docs[46][150] ^ 0x5A])
                + docs[46][151:270]
                + bytes([docs[46][270] ^ 0x33])
                + docs[46][271:]
            )
        return b"\n".join(docs) + b"\n"

    def _issues(self, dataset) -> dict:
        report = experiment.recommend_cleaning(dataset)
        return {item["issue"]: item for item in report["recommendations"]}

    def test_recommend_cleaning_estimates_cross_split_cleaning(self):
        # 此前两个规划器都拿到空评估区间 {"val": (0, 0), ...}，对照侧
        # 没有任何群组：val/test 共享块与跨 split 近重复从不进入推荐。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(self._overlap_corpus())
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            dataset = experiment.ByteDataset(str(path), **common)
            issues = self._issues(dataset)
            self.assertIn("shared_chunks_train_val", issues)
            self.assertIn("near_duplicates", issues)
            real = experiment.ByteDataset(str(path), drop_train_shared_chunks=True, **common)
            self.assertEqual(
                issues["shared_chunks_train_val"]["groups_affected"],
                real.train_cleaning["shared_chunks"]["groups_dropped"],
            )
            self.assertGreater(issues["shared_chunks_train_val"]["groups_affected"], 0)
            real = experiment.ByteDataset(
                str(path), drop_train_near_duplicate_groups=True, **common
            )
            self.assertEqual(
                issues["near_duplicates"]["groups_affected"],
                real.train_cleaning["near_duplicates"]["groups_dropped"],
            )
            self.assertGreater(issues["near_duplicates"]["groups_affected"], 0)
            # 阈值文本取数据集自己的清洗参数，而不是写死的 0.8/8。
            tuned = experiment.ByteDataset(
                str(path), near_duplicate_threshold=0.95, near_duplicate_shingle_bytes=12, **common
            )
            issues = self._issues(tuned)
            self.assertEqual(
                issues["near_duplicates"]["recommended_flags"],
                ["drop_train_near_duplicate_groups (threshold=0.95, shingle_bytes=12)"],
            )

    def test_recommend_cleaning_reads_test_only_when_explicitly_allowed(self):
        # 与 ByteDataset.__init__ 的 cleaning_eval_ranges 同一规则：默认
        # 只对照 val；test 仅在数据集显式放行时纳入。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.bin"
            path.write_bytes(self._overlap_corpus(test_only_chunk=True))
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
                "deduplicate_train_groups": True,
            }
            val_only = experiment.ByteDataset(str(path), **common)
            self.assertNotIn("shared_chunks_train_val", self._issues(val_only))
            allowed = experiment.ByteDataset(str(path), clean_train_against_test=True, **common)
            issues = self._issues(allowed)
            self.assertIn("shared_chunks_train_val", issues)
            real = experiment.ByteDataset(
                str(path), drop_train_shared_chunks=True, clean_train_against_test=True, **common
            )
            self.assertEqual(
                issues["shared_chunks_train_val"]["groups_affected"],
                real.train_cleaning["shared_chunks"]["groups_dropped"],
            )
            self.assertCountEqual(real.train_cleaning["cleaning_eval_splits"], ["val", "test"])

    # ---------------------------------------------------------------
    # 第二轮复审（2026-12-24）：每个测试对应一个已确认并修复的缺陷。
    # ---------------------------------------------------------------

    def test_data_drift_reference_distribution_is_split_relative(self):
        # data_drift 用绝对偏移切 split 相对张量：val 的参考分布恒为空，
        # val 条目恒报 JS=sqrt(0.5) 的「最大漂移」、条件 JS 超过上界 1
        # （与 split_representativeness 修复的是同一处缺陷）。
        from exp.analysis import data_drift

        rng = random.Random(11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "drift.bin"
            path.write_bytes(_iid_bytes(rng, 60_000))
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.2, test_fraction=0.0
            )
            begin, end = dataset.split_bounds["val"]
            byte_counts, _bigram_counts = data_drift._split_full_distributions(dataset, "val", [])
            self.assertEqual(int(byte_counts.sum()), end - begin)
            record = data_drift.monitor_data_drift(
                dataset, torch.device("cpu"), checkpoint_step=1, batches=8, batch_size=4
            )
            entry = next(e for e in record["entries"] if e["split"] == "val")
            # 同分布采样对全量分布的 JS 远小于对零分布比较的 sqrt(0.5)；
            # JS 距离的取值上界是 1。
            self.assertLess(entry["byte_js"], 0.5)
            self.assertLessEqual(entry["conditional_js"], 1.0)
            train_entry = next(e for e in record["entries"] if e["split"] == "train")
            self.assertLessEqual(train_entry["conditional_js"], 1.0)

    def test_subpopulation_audit_handles_domain_absent_from_one_split(self):
        # 领域只出现在一侧（按时间切分的语料很常见）时直方图为 None，
        # 此前 _subpop_domain_js 对 None 调用 .sum() 使整个审计崩溃，
        # 文档承诺的「train 中完全缺席」告警永远走不到。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "domains.txt"
            docs = [
                f"news article {i} about sparse mixture of experts routing. " * 4 for i in range(30)
            ]
            docs += [
                f"forum thread {i} asking about evaluation protocol details. " * 4 for i in range(6)
            ]
            path.write_text("\n".join(docs) + "\n", encoding="utf-8")
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.2, test_fraction=0.0, group_separator=b"\n"
            )
            manifest = {
                "ok": True,
                "domains": ["news"] * 30 + ["forum"] * 6,
                "sha256": "x" * 64,
                "violations": [],
            }
            section = experiment.build_subpopulation_shift(dataset, manifest)
            self.assertTrue(section["available"])
            self.assertTrue(any("train 中完全缺席" in text for text in section["warnings"]))
            forum = section["domains"]["forum"]
            self.assertEqual(forum["train_groups"], 0)
            self.assertGreater(forum["val_groups"], 0)
            # 反过来：领域在 val 没有任何群组（within_domain_js 不可比）。
            narrow = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.02, test_fraction=0.0, group_separator=b"\n"
            )
            section = experiment.build_subpopulation_shift(narrow, manifest)
            self.assertTrue(section["available"])

    def test_subpopulation_train_shares_use_effective_train_bytes(self):
        # lengths 在「清洗剔除则 continue」之前追加：被剔除群组的字节
        # 仍计入占比分母，任何群组级清洗都会压低全部 train_share。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cleaned.txt"
            docs_a = [
                f"alpha document {i} unique {i} " + "lorem ipsum dolor " * 4 for i in range(20)
            ]
            docs_b = []
            for i in range(10):
                doc = f"beta document {i} shared content " + "quill feather ink " * 4
                docs_b += [doc, doc]  # train 内的完全重复：去重剔除每组第 2 份
            val_docs = [f"validation text {i} " + "the quick brown fox " * 4 for i in range(6)]
            path.write_text("\n".join(docs_a + docs_b + val_docs) + "\n", encoding="utf-8")
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.1,
                test_fraction=0.0,
                group_separator=b"\n",
                deduplicate_train_groups=True,
            )
            self.assertGreater(dataset.train_cleaning["groups_dropped"], 0)
            manifest = {
                "ok": True,
                "domains": ["A"] * 20 + ["B"] * 20 + ["V"] * 6,
                "sha256": "x" * 64,
                "violations": [],
            }
            section = experiment.build_subpopulation_shift(dataset, manifest)
            shares = [entry["train_share"] for entry in section["domains"].values()]
            # 各域占比各自舍入到 6 位小数，允许 1e-5 的舍入误差
            # （修复前这个和约为 0.77）。
            self.assertAlmostEqual(sum(shares), 1.0, places=5)
            self.assertEqual(section["domains"]["B"]["train_groups"], 10)

    def test_data_card_auto_hint_fires_for_subpopulation_warnings(self):
        # audit_data_splits 把子群段的 warnings 并入审计级列表后再存储，
        # 数据卡片却读取段内的 warnings：提示在真实审计里恒不出现。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dominant.txt"
            docs = [
                f"news article {i} about sparse mixture of experts routing. " * 4 for i in range(40)
            ]
            docs += ["forum thread zero asking about protocol details. " * 4]
            docs += [
                f"forum thread {i} asking about evaluation protocol details. " * 4
                for i in range(1, 5)
            ]
            docs += [f"news article final {i} about delayed expert merging. " * 4 for i in range(2)]
            path.write_text("\n".join(docs) + "\n", encoding="utf-8")
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.1, test_fraction=0.0, group_separator=b"\n"
            )
            manifest = {
                "ok": True,
                "domains": ["news"] * 40 + ["forum"] * 5 + ["news"] * 2,
                "sha256": "x" * 64,
                "violations": [],
            }
            report = experiment.audit_data_splits(dataset, domain_manifest=manifest)
            self.assertTrue(report["subpopulation_shift"]["warning_count"] > 0)
            hints = experiment._data_card_auto_hints(report)
            self.assertTrue(any("子群体" in hint for hint in hints), hints)

    def test_mixture_solver_counts_only_legal_window_starts(self):
        # 训练段末尾 seq_len 字节内放不下完整窗口；起点区间没有以
        # total_starts 封顶时，无清洗、无缩放下实际配比也偏离目标。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixture.txt"
            text = (
                ("A document zero " + "lorem ipsum dolor sit amet " * 40)[:400]
                + "\n"
                + ("B document one " + "lorem ipsum dolor sit amet " * 40)[:200]
                + "\nab\ncd\n"
                + ("V document one " + "lorem ipsum dolor sit amet " * 40)[:400]
                + "\n"
                + ("V document two " + "lorem ipsum dolor sit amet " * 40)[:400]
                + "\n"
            )
            path.write_text(text, encoding="utf-8")
            spec = {"target_proportions": {"A": 0.5, "B": 0.5}, "path": "x", "sha256": "y"}
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=64,
                val_fraction=0.57,
                test_fraction=0.0,
                group_separator=b"\n",
                mixture_spec=spec,
                mixture_domains=["A", "B", "B", "B", "V", "V"],
            )
            mixture = dataset.doc_weighting["mixture"]
            self.assertAlmostEqual(mixture["achieved_proportions"]["A"], 0.5, places=9)
            self.assertAlmostEqual(mixture["achieved_proportions"]["B"], 0.5, places=9)
            self.assertEqual(
                sum(mixture["window_starts_by_domain"].values()), len(dataset.train) - 64
            )

    def test_progressive_cleaning_snapshot_attributes_bytes_by_reason(self):
        # 渐进清洗快照的 reason_stats 写死为 {}：按原因归因恒为 0 字节，
        # 与同一开关在 ByteDataset 里的真实记录不一致。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.txt"
            docs = [
                f"document {i} " + "lorem ipsum dolor sit amet consectetur " * 6 for i in range(30)
            ]
            bad = b"broken doc with invalid utf8 " + b"text text text " * 6 + b"\xff\xfe\x80"
            path.write_bytes(
                ("\n".join(docs[:5]) + "\n").encode()
                + bad
                + ("\n" + "\n".join(docs[5:]) + "\n").encode()
            )
            common = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            reports = experiment.progressive_cleaning_workflow(
                experiment.ByteDataset(str(path), **common), steps=["drop_train_corrupt_groups"]
            )
            snapshot = reports[0]["protocol"]
            real = experiment.build_data_processing_record(
                experiment.ByteDataset(str(path), drop_train_corrupt_groups=True, **common)
            )
            self.assertGreater(reports[0]["dropped_bytes"], 0)
            self.assertEqual(snapshot["dropped_bytes_by_reason"], real["dropped_bytes_by_reason"])
            self.assertTrue(snapshot["reason_attribution_complete"])
            self.assertEqual(snapshot["reason_attributed_bytes"], real["reason_attributed_bytes"])

    def test_near_miss_warning_not_suppressed_by_float_rounding(self):
        # 翻转表的阈值舍入到 6 位小数，而 threshold - 0.05 没有：
        # threshold=0.4 时恰好低 0.05 的那一档被排除出「0.05 以内」。
        pair_scores = {
            "pairs": [
                {"jaccard": 0.36, "containment": 0.36, "eval_split": "val", "train_group": (0, 10)}
            ]
        }
        for threshold in (0.4, 0.41):
            section = experiment.build_near_duplicate_threshold_sensitivity(pair_scores, threshold)
            self.assertEqual(section["near_miss_band"]["pairs"], 1)
            self.assertTrue(section["warnings"], threshold)

    def test_train_text_integrity_does_not_flag_split_boundary_character(self):
        # 横跨 train→val 边界的合法多字节字符被按 final 解码判为损坏：
        # 推荐出一个实际什么都删不掉的清洗步骤。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boundary.txt"
            data = (("train part " * 40)[:399] + "é" + ("val part text " * 40)[:399]).encode(
                "utf-8"
            )
            path.write_bytes(data)
            dataset = experiment.ByteDataset(
                str(path), seq_len=16, val_fraction=0.25, test_fraction=0.25
            )
            record = experiment.build_data_processing_record(dataset)
            self.assertEqual(record["text_integrity"]["utf8_replacements"], 0)
            issues = [
                item
                for item in experiment.recommend_cleaning(dataset)["recommendations"]
                if item["issue"] == "text_integrity"
            ]
            self.assertEqual(issues, [])
            self.assertEqual(experiment._progressive_default_steps(dataset), [])

    def test_data_lineage_edges_reference_defined_nodes(self):
        # 每个清洗阶段的输出 train_stage_N 只连了边、没有定义节点。
        import argparse

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lineage.txt"
            docs = [
                f"document {i} " + "lorem ipsum dolor sit amet consectetur " * 6 for i in range(30)
            ]
            docs.insert(10, docs[3])
            path.write_text("\n".join(docs) + "\n", encoding="utf-8")
            args = argparse.Namespace(
                data=str(path), split_policy="contiguous", mode="smelt", seed=1
            )
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=16,
                val_fraction=0.2,
                test_fraction=0.1,
                group_separator=b"\n",
                deduplicate_train_groups=True,
            )
            lineage = experiment.build_data_lineage(dataset, args)
            node_ids = {node["id"] for node in lineage["nodes"]}
            endpoints = {edge["from"] for edge in lineage["edges"]} | {
                edge["to"] for edge in lineage["edges"]
            }
            self.assertTrue(endpoints <= node_ids, sorted(endpoints - node_ids))
            self.assertIn("train_stage_1", node_ids)
