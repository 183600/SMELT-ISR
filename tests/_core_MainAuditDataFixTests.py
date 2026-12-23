"""数据链路复审（2026-12-24，第二批）确认缺陷的回归测试。

每个测试类对应一个已独立复现并修复的缺陷，防止同类问题回归：

- 有效数据量的窗口来源误读审计记录：把「实际扫描的窗口数」
  ``sampled`` 当作布尔值，占比按全部窗口数做分母（抽样扫描时被
  高估），穷尽扫描也被判成「按 stride 抽样」；
- 渐进清洗工作流多步之后的协议快照只写当前一步的清洗种类，
  ``reason_attribution_complete`` / ``sample_selection_dependencies``
  与「同时启用这些开关」的 ``ByteDataset`` 记录相互矛盾；
- ``recommend_cleaning`` 推荐当前配置会被 ``ByteDataset`` 拒绝的
  开关（有分隔符时推荐字节级、无分隔符时推荐整组）；
- 领域清单接受负 ``group_id``，领域标签相对群组整体错位；
- 重切分审计为无分隔符语料的每个字节各分配一个 Python int。
"""

import bisect
import json
import random
import tempfile
import types
import tracemalloc
import unittest
from pathlib import Path

from _core_support import *

from exp.analysis.effective_data import derive_effective_train_data


def _iid_bytes(rng: random.Random, size: int, alphabet: bytes = b"abcd") -> bytes:
    """从固定字母表独立均匀抽样（低熵、易复现的同分布语料）。"""
    return bytes(alphabet[rng.randrange(len(alphabet))] for _ in range(size))


def _write_bytes(tmp: str, name: str, payload: bytes) -> Path:
    path = Path(tmp) / name
    path.write_bytes(payload)
    return path


class EffectiveDataWindowSourceTests(unittest.TestCase):
    """窗口来源按审计记录的真实形状解读：sampled 是扫描窗口数。"""

    @staticmethod
    def _audit(train: dict) -> dict:
        """按 audit_data_splits 产出的 duplicate_windows 形状构造输入。"""
        return {"duplicate_windows": {"train": train}}

    def test_exhaustive_stride1_scan_is_not_flagged_as_sampled(self):
        # 审计只要扫描过窗口 sampled 就非零；此前把它的真值当作
        # 「做了抽样」，stride == 1 的穷尽扫描也被判成抽样并附带
        # 「按 stride 抽样」的提示。
        report = derive_effective_train_data(
            self._audit({"sampled": 1000, "total": 1000, "stride": 1, "within_duplicates": 50})
        )
        windows = report["sources"]["windows"]
        self.assertTrue(windows["exhaustive"])
        self.assertEqual(windows["sampled"], 1000)
        self.assertEqual(windows["unique"], 950)
        self.assertAlmostEqual(report["effective_unique_fraction"], 0.95, places=10)
        self.assertFalse(any("stride 抽样" in note for note in report["notes"]))

    def test_real_audit_record_is_read_with_sampled_denominator(self):
        # 与真实审计联动：窗口总数超过 max_windows 时按 stride 等间距
        # 抽样，within_duplicates 只在抽到的窗口内计数。占比必须以
        # sampled 为分母；此前以 total 为分母，抽样扫描时占比被高估。
        rng = np.random.default_rng(0)
        lines = [bytes(97 + int(v) for v in rng.integers(0, 12, 24)) + b"\n" for _ in range(4000)]
        # 前 2000 行各出现两次：重复内容相距 100000 字节，stride 4
        # 能整除该距离，抽样窗口里仍然找得到重复。
        corpus = b"".join(lines + lines[:2000])
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_bytes(tmp, "windows.bin", corpus)
            dataset = experiment.ByteDataset(
                str(path), seq_len=31, val_fraction=0.2, test_fraction=0.1
            )
            exhaustive = experiment.audit_data_splits(dataset, max_windows=10**9)[
                "duplicate_windows"
            ]
            total = exhaustive["train"]["total"]
            # max_windows 恰好使 stride = ceil(total / max_windows) == 4。
            sampled = experiment.audit_data_splits(dataset, max_windows=total // 4 + 1)[
                "duplicate_windows"
            ]
            self.assertEqual(exhaustive["train"]["stride"], 1)
            self.assertEqual(sampled["train"]["stride"], 4)
            for records in (exhaustive, sampled):
                record = records["train"]
                report = derive_effective_train_data({"duplicate_windows": records})
                windows = report["sources"]["windows"]
                scanned = record["sampled"]
                within = record["within_duplicates"]
                self.assertEqual(report["primary_source"], "windows")
                self.assertGreater(within, 0)
                self.assertEqual(windows["sampled"], scanned)
                self.assertEqual(windows["unique"], scanned - within)
                self.assertAlmostEqual(
                    report["effective_unique_fraction"],
                    round((scanned - within) / scanned, 10),
                    places=12,
                )
                self.assertEqual(windows["exhaustive"], record["stride"] == 1)
                has_note = any("stride 抽样" in note for note in report["notes"])
                self.assertEqual(has_note, record["stride"] != 1)

    def test_missing_sampled_is_interpreted_from_stride(self):
        # 穷尽扫描（stride 缺省为 1）时 sampled 缺失或为 0 都按窗口
        # 总数解读；抽样扫描没有采样规模（缺失、0 或布尔值）则无法
        # 解读，该来源按不可用处理而不是给出可能失真的数字。
        base = {"total": 1000, "within_duplicates": 100}
        for extra in ({"stride": 1}, {}, {"sampled": 0}):
            with self.subTest(extra=extra):
                report = derive_effective_train_data(self._audit({**base, **extra}))
                windows = report["sources"]["windows"]
                self.assertTrue(windows["exhaustive"])
                self.assertEqual(windows["sampled"], 1000)
                self.assertAlmostEqual(report["effective_unique_fraction"], 0.9, places=10)
        unreadable = [{"stride": 2}, {"sampled": 0, "stride": 2}, {"sampled": True, "stride": 4}]
        for extra in unreadable:
            with self.subTest(extra=extra):
                report = derive_effective_train_data(self._audit({**base, **extra}))
                self.assertNotIn("windows", report["sources"])
                self.assertFalse(report["available"])


class ProgressiveCleaningKindsTests(unittest.TestCase):
    """多步渐进清洗的协议快照累计清洗种类。"""

    @staticmethod
    def _two_kind_corpus() -> bytes:
        """40 个群组：train 群组 3、11 与 val 群组 35 共享一段 900B
        内容块；群组 20 含 NUL 字节且不共享任何块（只触发整组
        的标签噪声清洗）。"""
        rng = random.Random(12)
        chunk = _iid_bytes(rng, 900)
        docs = [_iid_bytes(rng, 300) for _ in range(40)]
        for index in (3, 11, 35):
            docs[index] = docs[index][:80] + chunk + docs[index][80:]
        docs[20] = b"corrupt group with nul ->\x00<- " + _iid_bytes(rng, 250)
        return b"\n".join(docs) + b"\n"

    def _common(self) -> dict:
        return {"seq_len": 16, "val_fraction": 0.2, "test_fraction": 0.0, "group_separator": b"\n"}

    def test_later_step_snapshot_matches_dataset_with_both_flags(self):
        # 排除区间、dropped_bytes 与 reason_stats 都是累计口径，快照的
        # cleaning_kinds 却只写当前这一步：第 2 步起少报清洗种类，
        # reason_attribution_complete 恒为 False，val/test 依赖也丢失。
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_bytes(tmp, "groups.bin", self._two_kind_corpus())
            common = self._common()
            reports = experiment.progressive_cleaning_workflow(
                experiment.ByteDataset(str(path), **common),
                steps=["drop_train_shared_chunks", "drop_train_corrupt_groups"],
            )
            real = experiment.build_data_processing_record(
                experiment.ByteDataset(
                    str(path),
                    drop_train_shared_chunks=True,
                    drop_train_corrupt_groups=True,
                    **common,
                )
            )
            # 两个步骤各自确有删除，快照与真实记录比较的不是空集。
            self.assertGreater(reports[0]["dropped_bytes"], 0)
            self.assertGreater(reports[1]["dropped_bytes"], 0)
            snapshot = reports[-1]["protocol"]
            self.assertEqual(snapshot["cleaning_kinds"], ["shared_chunks", "corrupt"])
            self.assertEqual(snapshot["cleaning_kinds"], real["cleaning_kinds"])
            self.assertTrue(snapshot["reason_attribution_complete"])
            self.assertEqual(
                snapshot["reason_attribution_complete"], real["reason_attribution_complete"]
            )
            self.assertEqual(
                snapshot["protocol"]["sample_selection_dependencies"],
                ["train", "val"],
            )
            self.assertEqual(
                snapshot["protocol"]["sample_selection_dependencies"],
                real["protocol"]["sample_selection_dependencies"],
            )
            self.assertEqual(snapshot["dropped_bytes_by_reason"], real["dropped_bytes_by_reason"])
            # 截至第 1 步只有一种清洗；报告级字段仍是本步的种类。
            self.assertEqual(reports[0]["protocol"]["cleaning_kinds"], ["shared_chunks"])
            self.assertEqual(
                [report["cleaning_kinds"] for report in reports], [["shared_chunks"], ["corrupt"]]
            )

    def test_kinds_accumulate_once_in_dataset_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_bytes(tmp, "groups.bin", self._two_kind_corpus())
            reports = experiment.progressive_cleaning_workflow(
                experiment.ByteDataset(str(path), **self._common()),
                steps=[
                    "drop_train_corrupt_groups",
                    "drop_train_shared_chunks",
                    "drop_train_corrupt_groups",
                    "drop_train_degenerate_groups",
                ],
            )
            # 同一种类的步骤重复出现只记一次；累计种类按 ByteDataset 的
            # 固定顺序排列，而不是首次出现的顺序。
            self.assertEqual(
                reports[-1]["protocol"]["cleaning_kinds"],
                ["shared_chunks", "corrupt", "degenerate"],
            )
            self.assertEqual(
                [report["cleaning_kinds"] for report in reports],
                [["corrupt"], ["shared_chunks"], ["corrupt"], ["degenerate"]],
            )

    def test_snapshot_is_identical_to_dataset_record_in_either_step_order(self):
        # 步骤顺序只影响每一步新增的删除量；最终快照必须与同时启用
        # 这些开关的 ByteDataset 记录逐位一致（含 protocol_sha256），
        # 否则同一清洗配置会因执行顺序不同而得到不同的协议指纹。
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_bytes(tmp, "groups.bin", self._two_kind_corpus())
            common = self._common()
            real = experiment.build_data_processing_record(
                experiment.ByteDataset(
                    str(path),
                    drop_train_shared_chunks=True,
                    drop_train_corrupt_groups=True,
                    **common,
                )
            )
            for steps in (
                ["drop_train_shared_chunks", "drop_train_corrupt_groups"],
                ["drop_train_corrupt_groups", "drop_train_shared_chunks"],
            ):
                reports = experiment.progressive_cleaning_workflow(
                    experiment.ByteDataset(str(path), **common),
                    steps=steps,
                )
                snapshot = reports[-1]["protocol"]
                self.assertEqual(snapshot["cleaning_kinds"], real["cleaning_kinds"])
                self.assertEqual(
                    snapshot["dropped_bytes_by_reason"], real["dropped_bytes_by_reason"]
                )
                self.assertEqual(snapshot["protocol"], real["protocol"])
                self.assertEqual(snapshot.get("protocol_sha256"), real.get("protocol_sha256"))


class RecommendCleaningFlagTests(unittest.TestCase):
    """清洗推荐只推荐当前配置下 ByteDataset 接受的开关。"""

    @staticmethod
    def _write_corpus(tmp: str, separator: bytes) -> Path:
        """40 个普通群组，train 内的第 8 个群组同时含 NUL 与非法 UTF-8。
        ``separator`` 在无分隔符配置下只是普通的分隔文本。"""
        docs = [f"document {i} ".encode() + b"lorem ipsum dolor sit amet " * 8 for i in range(40)]
        docs.insert(7, b"has a nul byte here ->\x00<- " * 3 + b"bad utf8 ->\xff\xfe<- " * 3)
        return _write_bytes(tmp, "corpus.bin", separator.join(docs) + separator)

    def _integrity_flags(self, path: Path, **kwargs) -> list:
        dataset = experiment.ByteDataset(str(path), **kwargs)
        issues = [
            item
            for item in experiment.recommend_cleaning(dataset)["recommendations"]
            if item["issue"] == "text_integrity"
        ]
        self.assertEqual(len(issues), 1)
        self.assertGreater(issues[0]["utf8_replacements"], 0)
        self.assertGreater(issues[0]["nul_bytes"], 0)
        return issues[0]["recommended_flags"]

    def test_grouped_corpus_recommends_only_group_level_flag(self):
        # 有分隔符时 ByteDataset 拒绝字节级的 drop_train_corrupt_bytes；
        # 此前 NUL 字节触发的正是这条推荐。
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_corpus(tmp, b"\n")
            kwargs = {
                "seq_len": 16,
                "val_fraction": 0.2,
                "test_fraction": 0.1,
                "group_separator": b"\n",
            }
            flags = self._integrity_flags(path, **kwargs)
            self.assertEqual([flag.split()[0] for flag in flags], ["drop_train_corrupt_groups"])
            cleaned = experiment.ByteDataset(str(path), drop_train_corrupt_groups=True, **kwargs)
            self.assertGreater(cleaned.train_cleaning["dropped_bytes"], 0)
            with self.assertRaises(ValueError):
                experiment.ByteDataset(str(path), drop_train_corrupt_bytes=True, **kwargs)

    def test_ungrouped_corpus_recommends_only_byte_level_flag(self):
        # 没有分隔符时 ByteDataset 拒绝整组的 drop_train_corrupt_groups；
        # 此前非法 UTF-8 触发的正是这条推荐。
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_corpus(tmp, b" || ")
            kwargs = {"seq_len": 16, "val_fraction": 0.2, "test_fraction": 0.1}
            flags = self._integrity_flags(path, **kwargs)
            self.assertEqual([flag.split()[0] for flag in flags], ["drop_train_corrupt_bytes"])
            cleaned = experiment.ByteDataset(str(path), drop_train_corrupt_bytes=True, **kwargs)
            self.assertGreater(cleaned.train_cleaning["dropped_bytes"], 0)
            # 字节级清洗逐字节定位：估计的字节数就是实际删除的字节数。
            self.assertEqual(
                flags[0],
                f"drop_train_corrupt_bytes (estimated bytes: {cleaned.train_cleaning['dropped_bytes']})",
            )
            with self.assertRaises(ValueError):
                experiment.ByteDataset(str(path), drop_train_corrupt_groups=True, **kwargs)

    def test_auto_steps_only_select_flags_bytedataset_accepts(self):
        # _progressive_default_steps 按推荐自动选步骤：每一步都必须是
        # 当前配置能构建的开关。此前有分隔符的语料会自动选出字节级
        # 的损坏清洗步骤。
        for separator, expected, rejected in (
            (b"\n", "drop_train_corrupt_groups", "drop_train_corrupt_bytes"),
            (None, "drop_train_corrupt_bytes", "drop_train_corrupt_groups"),
        ):
            with self.subTest(separator=separator), tempfile.TemporaryDirectory() as tmp:
                path = self._write_corpus(tmp, separator or b" || ")
                kwargs = {"seq_len": 16, "val_fraction": 0.2, "test_fraction": 0.1}
                if separator is not None:
                    kwargs["group_separator"] = separator
                steps = experiment._progressive_default_steps(
                    experiment.ByteDataset(str(path), **kwargs)
                )
                self.assertIn(expected, steps)
                self.assertNotIn(rejected, steps)
                for step in steps:
                    experiment.ByteDataset(str(path), **kwargs, **{step: True})


class DomainManifestNegativeIdTests(unittest.TestCase):
    """领域清单的 group_id 必须是非负整数，domains 按群组序号对齐。"""

    @staticmethod
    def _write_manifest(tmp: str, rows: list) -> Path:
        path = Path(tmp) / "domains.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def _dataset(self, tmp: str):
        # 3 个群组：train 2 个、val 1 个（第 3 个群组）。
        _write_bytes(tmp, "groups.txt", b"alpha doc one\nbeta doc two\ngamma doc three\n")
        return experiment.ByteDataset(
            str(Path(tmp) / "groups.txt"),
            seq_len=4,
            val_fraction=0.34,
            test_fraction=0.0,
            group_separator=b"\n",
        )

    def test_negative_group_id_is_a_validation_violation(self):
        # 负 group_id 此前通过校验：groups 按 max + 1 计数，domains 却
        # 按全部键排序对齐，负键排在最前，每个真实群组的领域标签
        # 整体后移一位，分层审计把字节记到相邻的域上。
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self._write_manifest(
                tmp,
                [
                    {"group_id": -1, "domain": "STRAY"},
                    {"group_id": 0, "domain": "a"},
                    {"group_id": 1, "domain": "b"},
                ],
            )
            evidence = experiment.read_domain_manifest(str(manifest))
            self.assertFalse(evidence["ok"])
            self.assertTrue(
                any(
                    "非负整数" in violation and "-1" in violation
                    for violation in evidence["violations"]
                )
            )
            section = experiment.build_subpopulation_shift(
                self._dataset(tmp), evidence, include_test=False
            )
            self.assertFalse(section["available"])
            self.assertEqual(section["reason"], "领域清单格式无效")

    def test_domains_follow_group_index_regardless_of_line_order(self):
        # 标签按 group_id 的序号对齐，与清单行序无关；缺口按序号留空。
        with tempfile.TemporaryDirectory() as tmp:
            shuffled = experiment.read_domain_manifest(
                str(
                    self._write_manifest(
                        tmp, [{"group_id": 1, "domain": "b"}, {"group_id": 0, "domain": "a"}]
                    )
                )
            )
            self.assertEqual(shuffled["domains"], ["a", "b"])
            gapped = experiment.read_domain_manifest(
                str(
                    self._write_manifest(
                        tmp, [{"group_id": 0, "domain": "a"}, {"group_id": 2, "domain": "c"}]
                    )
                )
            )
            self.assertFalse(gapped["ok"])
            # 缺口（序号 1）按序号留空，其后的标签不前移。
            self.assertEqual(gapped["domains"], ["a", "", "c"])
            # 端到端：3 个群组的清单与语料对齐，val 群组（序号 2）
            # 的字节只记在它自己的域上。
            complete = experiment.read_domain_manifest(
                str(
                    self._write_manifest(
                        tmp,
                        [
                            {"group_id": 2, "domain": "c"},
                            {"group_id": 1, "domain": "b"},
                            {"group_id": 0, "domain": "a"},
                        ],
                    )
                )
            )
            self.assertEqual(complete["domains"], ["a", "b", "c"])
            section = experiment.build_subpopulation_shift(
                self._dataset(tmp), complete, include_test=False
            )
            self.assertTrue(section["available"])
            groups = {domain: entry["train_groups"] for domain, entry in section["domains"].items()}
            self.assertEqual(groups, {"a": 1, "b": 1, "c": 0})
            val_groups = {
                domain: entry["val_groups"] for domain, entry in section["domains"].items()
            }
            self.assertEqual(val_groups, {"a": 0, "b": 0, "c": 1})


def _reference_nearest(values: list, target: int) -> int:
    """修复前 ``_resplit_nearest_cut`` 的实现（直接在列表上二分）。"""
    index = bisect.bisect_left(values, target)
    if index <= 0:
        return values[0]
    if index >= len(values):
        return values[-1]
    before, after = values[index - 1], values[index]
    return after if (after - target) < (target - before) else before


def _reference_bounds(cuts, num_bytes: int, val_fraction: float, test_fraction: float):
    """修复前 ``_resplit_bounds_from_fractions`` 的实现：候选集物化成
    列表、每步重切分再切片出 later_cuts。作为逐位对照的参照。"""
    ordered = list(cuts)
    min_bytes = experiment._RESPLIT_MIN_SPLIT_BYTES
    val_target = max(min_bytes, round(num_bytes * val_fraction))
    test_target = max(min_bytes, round(num_bytes * test_fraction)) if test_fraction > 0.0 else 0
    train_end = _reference_nearest(ordered, num_bytes - val_target - test_target)
    if train_end < min_bytes:
        return None
    if test_fraction > 0.0:
        index = bisect.bisect_right(ordered, train_end + min_bytes)
        later_cuts = [cut for cut in ordered[index:] if cut <= num_bytes - min_bytes]
        if not later_cuts:
            return None
        val_end = _reference_nearest(later_cuts, num_bytes - test_target)
    else:
        val_end = num_bytes
    if not train_end < val_end <= num_bytes:
        return None
    if (val_end - train_end) < min_bytes or (
        test_fraction > 0.0 and (num_bytes - val_end) < min_bytes
    ):
        return None
    actual_val = (val_end - train_end) / num_bytes
    actual_test = (num_bytes - val_end) / num_bytes if test_fraction > 0.0 else 0.0
    return train_end, val_end, actual_val, actual_test


class ResplitCutCandidatesTests(unittest.TestCase):
    """重切分的候选切分点：无分隔符时不为每个字节分配 int，结果逐位不变。"""

    @staticmethod
    def _dataset(tmp: str, separator: bytes | None, *, size: int, test: float):
        if separator is None:
            body = random.Random(9).randbytes(size)
        else:
            rng = random.Random(9)
            docs = [_iid_bytes(rng, 240, bytes(range(97, 123))) for _ in range(size)]
            body = separator.join(docs) + separator
        path = _write_bytes(tmp, "resplit.bin", body)
        kwargs = {"group_separator": separator} if separator is not None else {}
        return experiment.ByteDataset(
            str(path), seq_len=16, val_fraction=0.2, test_fraction=test, **kwargs
        )

    def test_candidates_without_separator_are_a_range(self):
        # 无分隔符时每个字节位置都是候选；候选集只被 len / 下标 /
        # bisect 读取，range 与 list 逐位同义。有分隔符时仍是群组
        # 边界列表。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, None, size=5000, test=0.1)
            cuts = experiment._resplit_cut_candidates(dataset)
            self.assertIsInstance(cuts, range)
            self.assertEqual(len(cuts), int(dataset.num_bytes) - 1)
            self.assertEqual((cuts[0], cuts[-1]), (1, int(dataset.num_bytes) - 1))
            grouped = self._dataset(tmp, b"\n", size=40, test=0.1)
            group_cuts = experiment._resplit_cut_candidates(grouped)
            self.assertIsInstance(group_cuts, list)
            self.assertEqual(group_cuts, sorted(set(group_cuts)))
            self.assertTrue(all(0 < cut < grouped.num_bytes for cut in group_cuts))

    def test_too_short_corpus_has_no_candidates(self):
        # 候选集为空（没有内部切分点）时返回 None；range 的空集与
        # 空列表同样按假值处理。真实 ByteDataset 无法构建这么短的
        # 语料，用只带被读属性的替身对象覆盖这一分支。
        for separator in (None, b"\n"):
            with self.subTest(separator=separator):
                stub = types.SimpleNamespace(
                    num_bytes=1, group_separator=separator, _raw_buffer=bytearray(b"x")
                )
                self.assertIsNone(experiment._resplit_cut_candidates(stub))

    def test_candidates_without_separator_allocate_nothing_per_byte(self):
        # 修复前 list(range(1, num_bytes)) 为语料的每个字节各分配一个
        # int（1MB 语料约 36MB）；range 不持有任何元素对象。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, None, size=1_000_000, test=0.0)
            tracemalloc.start()
            try:
                cuts = experiment._resplit_cut_candidates(dataset)
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertIsInstance(cuts, range)
            self.assertLess(peak, 1 << 20)

    def test_nearest_cut_in_index_window_equals_sliced_list(self):
        # 下标窗口 [begin, end) 上的最近候选，与先切片再在列表上
        # 查找一致（穷举全部窗口与一组目标值）。
        grouped = [10, 25, 40, 41, 90, 150, 151, 152, 300, 301, 650]
        mismatches = []
        for cuts in (range(1, 320), grouped):
            for begin in range(0, len(cuts)):
                for end in range(begin + 1, len(cuts) + 1):
                    window = list(cuts)[begin:end]
                    for target in (0, 1, 41, 150, 299, 319, 10_000):
                        actual = experiment._resplit_nearest_cut(cuts, target, begin=begin, end=end)
                        if actual != _reference_nearest(window, target):
                            mismatches.append((type(cuts).__name__, begin, end, target, actual))
        self.assertEqual(mismatches, [])

    def test_bounds_match_sliced_reference_for_every_fraction(self):
        # 修复只改变候选集与窗口的表示，切分点必须逐位不变：含
        # later_cuts 为空（返回 None）与正常返回两种分支。
        with tempfile.TemporaryDirectory() as tmp:
            datasets = [
                self._dataset(tmp, None, size=6000, test=0.1),
                self._dataset(tmp, b"\n", size=30, test=0.1),
                self._dataset(tmp, None, size=1500, test=0.1),
            ]
            for dataset in datasets:
                cuts = experiment._resplit_cut_candidates(dataset)
                num_bytes = int(dataset.num_bytes)
                outcomes = set()
                for val_fraction in (0.0, 0.02, 0.1, 0.2, 0.5, 0.9, 0.99):
                    for test_fraction in (0.0, 0.05, 0.1, 0.3, 0.6):
                        actual = experiment._resplit_bounds_from_fractions(
                            cuts, num_bytes, val_fraction, test_fraction
                        )
                        expected = _reference_bounds(cuts, num_bytes, val_fraction, test_fraction)
                        outcomes.add(actual is None)
                        self.assertEqual(
                            actual,
                            expected,
                            f"num_bytes={num_bytes} val={val_fraction} test={test_fraction}",
                        )
                # 两种分支都被这组比例覆盖到，比较的不是单一情形。
                self.assertEqual(outcomes, {True, False})

    def test_resplit_section_on_ungrouped_corpus_with_test_split(self):
        # 含 test split 时才走「val_end 在 train_end 之后的候选窗口」
        # 这条分支；无分隔符语料上结果可用且确定。
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp, None, size=6000, test=0.1)
            first = experiment.build_resplit_sensitivity(dataset, count=4, seed=20261203)
            second = experiment.build_resplit_sensitivity(dataset, count=4, seed=20261203)
            self.assertTrue(first["available"])
            self.assertEqual(first, second)
            self.assertGreater(len(first["resplits"]), 0)
            min_bytes = experiment._RESPLIT_MIN_SPLIT_BYTES
            for record in first["resplits"]:
                self.assertGreaterEqual(record["train_end"], min_bytes)
                self.assertGreaterEqual(record["val_end"] - record["train_end"], min_bytes)
                self.assertGreaterEqual(int(dataset.num_bytes) - record["val_end"], min_bytes)


if __name__ == "__main__":
    unittest.main()
