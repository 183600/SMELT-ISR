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

import itertools
import random
import tempfile
import types
import unittest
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
            path.write_bytes(
                _iid_bytes(rng, 42_000) + b"d" * 12_000 + _iid_bytes(rng, 6_000)
            )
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
            dist, used = _split_byte_distribution(
                dataset, "train", dataset.train_excluded_spans
            )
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
                exact_pairs.extend(
                    left * 256 + right for left, right in itertools.pairwise(block)
                )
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
                results = report["protocol"]["split_representativeness"]["results"]
                self.assertIn("test", results)
                self.assertEqual(
                    report["protocol"]["data_provenance"]["split_fractions"],
                    dataset.split_fractions,
                )
            # 与「同开关真实构建」的记录一致：test 段确实被纳入代表性段。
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
                experiment.build_data_processing_record(real)[
                    "split_representativeness"
                ],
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
                    self.assertEqual(
                        report["protocol"]["protocol_sha256"], real["protocol_sha256"]
                    )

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
                        self.assertEqual(
                            report["retained_train_bytes"], real.effective_train_bytes
                        )
                        snapshot = report["protocol"]
                        self.assertEqual(snapshot["protocol_sha256"], real_record["protocol_sha256"])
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

            against_test = experiment.ByteDataset(str(path), clean_train_against_test=True, **common)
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
                entry
                for entry in scorecard["dimensions"]
                if entry["name"] == "cleaning_impact"
            )
            self.assertFalse(dimension["passed"])
            self.assertLess(dimension["score"], 100.0)
            self.assertTrue(any("MDE 膨胀" in reason for reason in dimension["reasons"]))
            self.assertTrue(
                any("清洗影响显著" in item for item in scorecard["recommendations"])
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
                        self.assertEqual(run["effective_train_sha256"], dataset.effective_train_sha256)
                        self.assertEqual(run["split_sha256"], dataset.split_sha256)
                        self.assertEqual(run["protocol_sha256"], record["protocol_sha256"])
                        self.assertEqual(run["raw_train_bytes"], len(dataset.train))
                        self.assertEqual(run["effective_train_bytes"], dataset.effective_train_bytes)
                        for value in run.values():
                            self.assertIsNotNone(value)
                    self.assertEqual(report["missing_fields"], [])
                    audit = experiment.audit_data_splits(dataset)
                    self.assertTrue(
                        audit["data_processing_reproducibility"]["reproducible"]
                    )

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
            against_test = experiment.ByteDataset(str(path), clean_train_against_test=True, **common)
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
                any("--allow-eval-content-for-cleaning" in warning for warning in allowed["warnings"])
            )

            # 调用方声明放行、数据集却没有读 test：合规，但给出提示。
            val_only = experiment.ByteDataset(str(path), **common)
            self.assertEqual(val_only.eval_content_access["splits"], ["val"])
            report = experiment.audit_data_splits(
                val_only, allow_eval_content_for_cleaning=True
            )
            section = report["split_first_then_process"]
            self.assertTrue(section["compliant"])
            self.assertTrue(
                any("test_used_for_cleaning 为 False" in warning for warning in report["warnings"])
            )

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
