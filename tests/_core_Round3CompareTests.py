"""Round-3 对比/元分析回归测试：家族重叠、Welch 种子数与重复对比去重。

覆盖 T4 审计 F1/F6、T6 审计发现 1 与 T4 低严重度 ``_family_id`` 碰撞：

- **T4-F1 家族重叠**：``factor_contrasts`` 的单因子对比与
  ``--compare-baseline`` / 预注册基线驱动的 ``compare_cells_to_baseline``
  直接对比可以包含同一个检验。修复前两个家族各自按更小的家族规模做
  Holm 校正：3 模式 smelt/A/B + 预注册基线 smelt 时，同一 ``smelt→A``
  在单因子家族 m=3 下 p_holm≈0.0624（不显著），在基线家族 m=2 下
  p_holm≈0.0416（显著）。现在检测重叠、以并集家族 m=3 统一重算、在
  报告落 ``family_overlap`` 并打印 ``[family-overlap]``；
- **T4-F6 Welch 等价性展示**：Welch 对比 ``n_pairs=0``，此前
  ``power_equivalence`` 投影缺 ``n_baseline``/``n_variant``，
  ``[inconclusive]`` 行漏报「当前 N 个种子」；现在投影携带每臂种子数；
- **T6-1 元分析/扩展重复**：``contrasts + reference_contrasts`` 直接拼接
  会把同一对比当两个独立研究（2 模式时未去重得 k=2、固定效应 SE 被压小
  1/√2；3 模式时多出重复研究）。现在按无序 ``(baseline, variant)`` +
  因子/指标去重，``meta_analysis`` 报告唯一研究数与跳过的重复数；
- **家族指纹碰撞**：``_family_id`` 此前忽略 name/correction/alpha，
  同一批成员声明为不同家族会在进程级登记表互相覆盖。

Run with: python -m pytest tests/_core_Round3CompareTests.py -q --no-cov
"""

from tests._core_support import *
from tests._core_support import _load_experiment

import contextlib
import importlib.util
import io
import json
import unittest
from pathlib import Path

experiment = _load_experiment()
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _comparison_row(mode, seed, val_loss, **extra):
    """构造最小对比行（protocol 记录齐全，避免受控变量误报）。"""
    row = {
        "run": f"{mode}_{seed}",
        "mode": mode,
        "seed": seed,
        "val_loss": val_loss,
        "protocol": {"comparison_family": "neural", "data_sha256": "sha-abc"},
        "protocol_recorded_keys": ["comparison_family", "data_sha256"],
    }
    row.update(extra)
    return row


def _family_overlap_rows(*, hypothesis_baseline=None):
    """3 模式 smelt/A/B，smelt→A 配对 t 原始 p≈0.0208（落在 [0.0167, 0.025)）。

    该区间是 F1 判定的关键：原始 p 在 0.05/3 与 0.05/2 之间，
    旧代码按 m=3 校正得到 ≈0.0624（不显著）、按 m=2 校正得到
    ≈0.0416（显著），同一报告里同一假设自相矛盾。
    """
    base = [3.00, 3.01, 2.98, 3.02, 2.99]
    delta_a = [-0.17, -0.04, -0.10, -0.04, -0.15]
    delta_b = [0.05, -0.08, 0.02, -0.06, 0.04]
    rows = []
    for mode, values in (
        ("smelt", base),
        ("A", [b + d for b, d in zip(base, delta_a, strict=True)]),
        ("B", [b + d for b, d in zip(base, delta_b, strict=True)]),
    ):
        for seed, value in zip((41, 42, 43, 44, 45), values, strict=True):
            extra = (
                {"hypothesis_baseline": hypothesis_baseline}
                if hypothesis_baseline is not None
                else {}
            )
            rows.append(_comparison_row(mode, seed, value, **extra))
    return rows


def _two_mode_rows():
    """2 模式 A/B（配对，差异可变，se>0）：同一对比出现在两家族。"""
    base = [3.00, 3.01, 2.98, 3.02, 2.99]
    delta = [-0.17, -0.04, -0.10, -0.04, -0.15]
    rows = []
    for mode, values in (
        ("A", base),
        ("B", [b + d for b, d in zip(base, delta, strict=True)]),
    ):
        for seed, value in zip((41, 42, 43, 44, 45), values, strict=True):
            rows.append(_comparison_row(mode, seed, value))
    return rows


def _welch_rows():
    """两臂种子集合不相交 → Welch t（n_pairs=0，每臂 3 个种子）。"""
    rows = []
    for mode, seeds, values in (
        ("smelt", (41, 42, 43), (3.00, 3.01, 2.99)),
        ("A", (44, 45, 46), (3.02, 3.03, 3.01)),
    ):
        for seed, value in zip(seeds, values, strict=True):
            rows.append(_comparison_row(mode, seed, value))
    return rows


def _analyse(rows, **kwargs):
    """运行 print_comparison_analysis，同时捕获 stdout 与结构化报告。"""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        report = experiment.print_comparison_analysis(
            rows, factors=["mode"], metric="val_loss", **kwargs
        )
    return report, output.getvalue()


def _find_contrast(entries, baseline, variant):
    for contrast in entries:
        if contrast.get("baseline") == baseline and contrast.get("variant") == variant:
            return contrast
    raise AssertionError(f"未找到对比 {baseline}→{variant}")


def _collect_meta_sensitivity_contrasts(report):
    """按 scripts/meta_sensitivity.py 的收集逻辑读取报告里的对比。

    只加载脚本模块调用 ``_collect_contrasts``，不重跑训练也不写文件。
    """
    path = _REPO_ROOT / "scripts" / "meta_sensitivity.py"
    spec = importlib.util.spec_from_file_location("_meta_sensitivity_round3", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module._collect_contrasts(report)


class FamilyOverlapRound3Tests(unittest.TestCase):
    """T4-F1：单因子与基线直接家族的重复检验必须共享同一 Holm 判定。"""

    @classmethod
    def setUpClass(cls):
        # smelt/A/B + 预注册基线 smelt（自动采用）的分析只跑一次，
        # 供两个断言拆分测试共用（报告只读，不在测试里修改）。
        cls._rows = _family_overlap_rows(hypothesis_baseline="smelt")
        cls._report, cls._text = _analyse(
            cls._rows,
            baseline_mode=None,
            equivalence_margin=0.01,
            meta_analysis=True,
        )

    def test_duplicate_baseline_contrast_reuses_single_factor_holm_decision(self):
        report = self._report
        text = self._text
        self.assertTrue(report["baseline_preregistration"]["auto_selected"])
        self.assertEqual(report["baseline_preregistration"]["baseline_mode"], "smelt")

        # 重叠诊断落盘：两个 cells 对同时出现在两个家族。
        overlap = report["family_overlap"]
        self.assertTrue(overlap["has_overlap"])
        self.assertTrue(overlap["overlap_detected_by_cells"])
        self.assertTrue(overlap["reconciled"])
        self.assertEqual(overlap["n_duplicate_contrasts_skipped"], 2)
        self.assertEqual(overlap["single_factor_family_size"], 3)
        self.assertEqual(overlap["baseline_family_size"], 2)
        self.assertEqual(overlap["union_family_size"], 3)
        self.assertEqual(overlap["union_eligible_family_size"], 3)
        self.assertEqual(len(overlap["overlaps"]), 2)
        self.assertEqual(len(overlap["duplicates_skipped"]), 2)
        for duplicate in overlap["duplicates_skipped"]:
            self.assertEqual(duplicate["family"], "baseline")
            self.assertEqual(duplicate["kept_family"], "single_factor")

        single = _find_contrast(report["contrasts"], "mode=smelt", "mode=A")
        reference = _find_contrast(report["reference_contrasts"], "mode=smelt", "mode=A")
        # 原始 p 落在 (0.05/3, 0.05/2)：旧代码 m=2 时显著、m=3 时不显著。
        raw_p = float(single["p_value"])
        self.assertGreaterEqual(raw_p, 0.0167)
        self.assertLess(raw_p, 0.025)
        self.assertAlmostEqual(float(reference["p_value"]), raw_p)
        # 两个家族里的同一检验必须得到同一 Holm 判定（不能再一个显著一个不显著）。
        self.assertAlmostEqual(float(reference["p_value_holm"]), float(single["p_value_holm"]))
        self.assertFalse(single["significant"])
        self.assertFalse(reference["significant"])
        self.assertGreater(float(single["p_value_holm"]), 0.05)
        self.assertAlmostEqual(float(single["p_value_holm"]), raw_p * 3.0)
        self.assertEqual(reference["significance_family_size"], 3)
        self.assertEqual(single["significance_family_size"], 3)
        self.assertEqual(reference["holm_alpha_threshold"], single["holm_alpha_threshold"])
        # TOST 等价性口径同样共享。
        self.assertAlmostEqual(
            float(reference["tost_p_value_holm"]),
            float(single["tost_p_value_holm"]),
        )
        self.assertEqual(bool(reference["equivalent"]), bool(single["equivalent"]))
        # 重复成员显式标记来源家族与并集家族规模。
        self.assertTrue(reference.get("family_overlap_shared"))
        self.assertEqual(reference.get("family_overlap_source_family"), "single_factor")
        self.assertEqual(reference.get("family_overlap_effective_family_size"), 3)

        # 终端诊断：[family-overlap] 警告 + 两条 smelt→A 行都是 Holm 0.0624。
        self.assertIn("[family-overlap]", text)
        self.assertIn("并集家族 m=3", text)
        self.assertIn("重复实验单元对", text)
        self.assertNotIn("Holm 0.0416", text)
        smelt_a_lines = [line for line in text.splitlines() if "mode: smelt→A" in line]
        self.assertEqual(len(smelt_a_lines), 2)
        for line in smelt_a_lines:
            self.assertIn("Holm 0.0624", line)

    def test_duplicate_members_are_not_counted_twice_in_extensions_or_meta(self):
        report = self._report
        text = self._text
        reference = _find_contrast(report["reference_contrasts"], "mode=smelt", "mode=A")
        # 扩展块按唯一对比计数（3 个），不把重复的基线对比再算一次。
        verdict_entries = report["result_extensions"]["result_verdicts"]["entries"]
        labels = [entry["label"] for entry in verdict_entries]
        self.assertEqual(len(labels), 3)
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(
            sum(report["result_extensions"]["result_verdicts"]["verdict_counts"].values()), 3
        )
        self.assertEqual(len(report["power_equivalence"]), 3)
        # 重复的基线对比仍保留完整派生字段（Markdown/结论卡片消费），
        # 且判定与单因子一致。
        self.assertIsInstance(reference.get("result_verdict"), dict)
        self.assertEqual(
            bool(reference["result_verdict"].get("significant")),
            bool(reference["significant"]),
        )

        # 元分析也只看到 3 个唯一对比（旧代码会得到 5 个"研究"）。
        meta = report["meta_analysis"]
        self.assertTrue(meta["available"], meta.get("reason"))
        self.assertEqual(meta["k"], 3)
        self.assertEqual(len(meta["effects"]), 3)
        self.assertEqual(meta["n_duplicate_contrasts_skipped"], 2)
        self.assertEqual(meta["n_unique_contrasts"], 3)
        self.assertEqual(len(meta["duplicates_skipped"]), 2)

        self.assertIn("[meta] 去重: 跳过 2 个", text)
        # 报告严格 JSON 安全（无 NaN/Inf）。
        json.dumps(report, ensure_ascii=False, allow_nan=False)

    def test_reversed_direction_duplicate_keeps_own_orientation(self):
        # 基线显式选 A：单因子家族是 smelt→A，基线直接对比是 A→smelt
        # （同一检验、方向相反）。家族判定共享，但方向敏感字段必须按各自
        # 方向保留，不能把单因子的符号/方向照搬到参考对比。
        rows = _family_overlap_rows()
        report, text = _analyse(rows, baseline_mode="A", equivalence_margin=0.01)
        single = _find_contrast(report["contrasts"], "mode=smelt", "mode=A")
        reference = _find_contrast(report["reference_contrasts"], "mode=A", "mode=smelt")
        self.assertAlmostEqual(float(reference["p_value_holm"]), float(single["p_value_holm"]))
        self.assertEqual(bool(reference["significant"]), bool(single["significant"]))
        self.assertEqual(reference["significance_family_size"], 3)
        self.assertTrue(reference.get("family_overlap_shared"))
        # 方向相反：单因子是改善（Δ<0），基线直接对比是变差（Δ>0）。
        self.assertLess(float(single["delta"]), 0.0)
        self.assertGreater(float(reference["delta"]), 0.0)
        self.assertEqual(single["verdict"], "improvement")
        self.assertEqual(reference["verdict"], "regression")
        single_fragility = single.get("fragility") or {}
        reference_fragility = reference.get("fragility") or {}
        if (
            single_fragility.get("n_positive") is not None
            and reference_fragility.get("n_positive") is not None
        ):
            # 配对差值取反：正/负计数互换，而不是照抄单因子方向。
            self.assertEqual(single_fragility["n_positive"], reference_fragility["n_negative"])
            self.assertEqual(single_fragility["n_negative"], reference_fragility["n_positive"])
        # 重复的参考对比不进入裁决条目列表，保留唯一单因子条目。
        labels = [
            entry["label"] for entry in report["result_extensions"]["result_verdicts"]["entries"]
        ]
        self.assertNotIn("mode=A→mode=smelt", labels)
        self.assertIn("mode=smelt→mode=A", labels)
        # 终端里参考行同样显示 Holm 0.0624（不再出现旧 m=2 的 0.0416）。
        reference_lines = [line for line in text.splitlines() if "mode: A→smelt" in line]
        self.assertEqual(len(reference_lines), 1)
        self.assertIn("Holm 0.0624", reference_lines[0])
        self.assertNotIn("Holm 0.0416", text)

    def test_three_contrast_meta_counts_unique_studies(self):
        # 3 模式（smelt/A/B）+ 基线 A：单因子 3 条，基线直接 2 条均为
        # 重复；去重后元分析 k=3（旧代码 k=5，并把重复研究计入差质性与 Egger）。
        rows = _family_overlap_rows()
        report, text = _analyse(
            rows, baseline_mode="A", equivalence_margin=0.01, meta_analysis=True
        )
        self.assertEqual(report["family_overlap"]["n_duplicate_contrasts_skipped"], 2)
        meta = report["meta_analysis"]
        self.assertTrue(meta["available"], meta.get("reason"))
        self.assertEqual(meta["k"], 3)
        self.assertEqual(meta["n_unique_contrasts"], 3)
        self.assertEqual(meta["n_duplicate_contrasts_skipped"], 2)
        self.assertEqual(len(meta["effects"]), 3)
        # 纳入效应正好是三个单因子对比的 delta（重复的参考对比未进入）。
        expected = [float(contrast["delta"]) for contrast in report["contrasts"]]
        self.assertEqual(len(expected), 3)
        for got, wanted in zip(meta["effects"], expected, strict=True):
            self.assertAlmostEqual(float(got), wanted)
        self.assertEqual(meta["egger"]["k"], 3)
        self.assertEqual(len(meta["duplicates_skipped"]), 2)
        self.assertIn("[meta] 去重: 跳过 2 个", text)


class WelchEquivalenceSeedCountRound3Tests(unittest.TestCase):
    """T4-F6：Welch 对比的 equivalence_entries 必须带每臂种子数。"""

    def test_welch_entry_carries_arm_seed_counts_and_prints_current_seeds(self):
        report, text = _analyse(_welch_rows(), baseline_mode=None, equivalence_margin=0.01)
        contrast = report["contrasts"][0]
        self.assertEqual(contrast["test"], "welch_t")
        self.assertEqual(contrast["n_pairs"], 0)
        self.assertEqual(contrast["n_baseline"], 3)
        self.assertEqual(contrast["n_variant"], 3)
        self.assertIsInstance(contrast["seeds_to_detect"], int)
        # 没有基线直接对比：不应误报重叠。
        self.assertFalse(report["family_overlap"]["has_overlap"])
        self.assertNotIn("[family-overlap]", text)

        entries = [
            entry
            for entry in report["power_equivalence"]
            if entry["baseline"] == "mode=smelt" and entry["variant"] == "mode=A"
        ]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        # 修复前投影只有 n_pairs，_current_seed_count 对 Welch 恒为 None。
        self.assertEqual(entry["n_baseline"], 3)
        self.assertEqual(entry["n_variant"], 3)
        self.assertEqual(entry["test"], "welch_t")
        self.assertEqual(entry["equivalence_blocker"], "insufficient_precision")
        self.assertEqual(experiment._current_seed_count(entry), 3.0)

        inconclusive_lines = [
            line
            for line in text.splitlines()
            if "[inconclusive]" in line and "mode=smelt→mode=A" in line
        ]
        self.assertEqual(len(inconclusive_lines), 1)
        line = inconclusive_lines[0]
        self.assertIn("当前 3 个", line)
        self.assertIn("检出该效应约需 6 个种子", line)
        json.dumps(report, ensure_ascii=False, allow_nan=False)


class MetaAnalysisDedupRound3Tests(unittest.TestCase):
    """T6-1：同一对比同时出现在 contrasts 与 reference_contrasts 时只计一次。"""

    def test_meta_analysis_is_unavailable_for_one_unique_contrast(self):
        # 2 模式 A/B + 基线 A：单因子与基线直接各 1 条，且是同一检验。
        # 修复前拿到 2 条重复研究：k=2、固定效应 SE 被压小 1/√2。
        report, text = _analyse(
            _two_mode_rows(),
            baseline_mode="A",
            equivalence_margin=0.01,
            meta_analysis=True,
        )
        overlap = report["family_overlap"]
        self.assertTrue(overlap["has_overlap"])
        self.assertTrue(overlap["reconciled"])
        self.assertEqual(overlap["n_duplicate_contrasts_skipped"], 1)
        reference = report["reference_contrasts"][0]
        self.assertTrue(reference.get("family_overlap_shared"))
        self.assertAlmostEqual(
            float(reference["p_value_holm"]),
            float(report["contrasts"][0]["p_value_holm"]),
        )

        meta = report["meta_analysis"]
        self.assertFalse(meta["available"])
        self.assertEqual(meta["k"], 1)
        self.assertEqual(meta["n_unique_contrasts"], 1)
        self.assertEqual(meta["n_duplicate_contrasts_skipped"], 1)
        self.assertIn("收到 1", str(meta.get("reason")))
        self.assertNotIn("egger", meta)
        self.assertFalse(meta.get("effects"))
        self.assertEqual(len(meta["duplicates_skipped"]), 1)
        self.assertEqual(meta["duplicates_skipped"][0]["kept_family"], "single_factor")
        self.assertIn("[meta] 去重: 跳过 1 个", text)
        self.assertIn("收到 1", text)

        # 扩展块只保留唯一对比。
        verdicts = report["result_extensions"]["result_verdicts"]
        self.assertEqual(len(verdicts["entries"]), 1)
        self.assertEqual(sum(verdicts["verdict_counts"].values()), 1)
        self.assertEqual(len(report["result_extensions"]["cost_efficiency"]), 1)
        self.assertEqual(len(report["power_equivalence"]), 1)

        # 与 scripts/meta_sensitivity.py 的收集口径一致：同一 (A→B) 只算 1 个。
        collected = _collect_meta_sensitivity_contrasts(report)
        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0]["baseline"], "mode=A")
        self.assertEqual(collected[0]["variant"], "mode=B")
        from exp.analysis.extensions import run_meta_analysis

        script_payload = run_meta_analysis(collected)
        self.assertFalse(script_payload["available"])
        self.assertIn("收到 1", str(script_payload.get("reason")))
        json.dumps(report, ensure_ascii=False, allow_nan=False)

    def test_meta_sensitivity_script_matches_meta_analysis_on_reversed_duplicates(self):
        # 3 模式（smelt/A/B）+ 基线 A：单因子 smelt→A 与基线直接 A→smelt
        # 方向相反地重复。脚本按无序臂对去重后收集 3 个唯一对比，效应与
        # 符号必须与 --meta-analysis 一致，不能把 A→smelt 和 smelt→A 当
        # 两个独立研究（此前 ordered key 会收集 4 条）。
        rows = _family_overlap_rows()
        report, _ = _analyse(rows, baseline_mode="A", equivalence_margin=0.01, meta_analysis=True)
        meta = report["meta_analysis"]
        self.assertTrue(meta["available"], meta.get("reason"))
        self.assertEqual(meta["k"], 3)
        collected = _collect_meta_sensitivity_contrasts(report)
        self.assertEqual(len(collected), 3)
        # 保留单因子方向（smelt→A 的 delta<0），而不是基线对比的反向记录。
        smelt_a = [
            contrast
            for contrast in collected
            if {contrast.get("baseline"), contrast.get("variant")} == {"mode=smelt", "mode=A"}
        ]
        self.assertEqual(len(smelt_a), 1)
        self.assertEqual(smelt_a[0]["baseline"], "mode=smelt")
        self.assertLess(float(smelt_a[0]["delta"]), 0.0)
        from exp.analysis.extensions import run_meta_analysis

        script_payload = run_meta_analysis(collected)
        self.assertTrue(script_payload["available"], script_payload.get("reason"))
        script_result = script_payload["result"]
        self.assertEqual(script_result["k"], meta["k"])
        for got, wanted in zip(script_result["effects"], meta["effects"], strict=True):
            self.assertAlmostEqual(float(got), float(wanted))
        self.assertAlmostEqual(
            float(script_result["fixed"]["estimate"]),
            float(meta["fixed"]["estimate"]),
        )
        self.assertAlmostEqual(
            float(script_result["random"]["estimate"]),
            float(meta["random"]["estimate"]),
        )


class FamilyFingerprintRound3Tests(unittest.TestCase):
    """T4 低严重度：_family_id 必须区分 name/correction/alpha。"""

    @staticmethod
    def _members():
        return [
            {
                "cells": ["mode=local_base", "mode=A"],
                "baseline": "mode=local_base",
                "variant": "mode=A",
                "factor": "mode",
                "metric": "val_loss",
                "p_value": 0.02,
                "significant": True,
            }
        ]

    def test_distinct_families_with_same_members_do_not_collide(self):
        members = self._members()
        experiment.reset_family_registry()
        try:
            holm = experiment.declare_comparison_family("holm-family", members)
            bh = experiment.declare_comparison_family(
                "bh-family", members, correction="bh", alpha=0.10
            )
            self.assertNotEqual(holm["family_id"], bh["family_id"])
            registry = experiment.get_family_registry()
            self.assertEqual(len(registry), 2)
            self.assertEqual(
                {entry["name"] for entry in registry.values()},
                {"holm-family", "bh-family"},
            )
            # 同 name/correction/alpha 的重复声明仍按同一指纹幂等覆盖。
            again = experiment.declare_comparison_family("holm-family", members)
            self.assertEqual(again["family_id"], holm["family_id"])
            self.assertEqual(len(experiment.get_family_registry()), 2)

            corrected_holm = experiment.apply_family_correction(holm)
            self.assertEqual(corrected_holm["status"], "corrected")
            # 校正一个家族不能覆盖另一个家族的登记项。
            family_entries = experiment.get_family_registry()
            self.assertEqual(family_entries[bh["family_id"]]["status"], "declared")
            self.assertEqual(family_entries[holm["family_id"]]["status"], "corrected")
            experiment.apply_family_correction(bh)
            summary = experiment.summarize_comparison_families([holm, bh])
            by_name = {entry["name"]: entry for entry in summary["families"]}
            self.assertEqual(set(by_name), {"holm-family", "bh-family"})
            self.assertEqual(by_name["holm-family"]["family_id"], holm["family_id"])
            self.assertEqual(by_name["bh-family"]["family_id"], bh["family_id"])
            self.assertEqual(by_name["holm-family"]["correction"], "holm")
            self.assertEqual(by_name["bh-family"]["correction"], "bh")
            self.assertAlmostEqual(by_name["bh-family"]["alpha"], 0.10)
            self.assertEqual(by_name["holm-family"]["n_corrected"], 1)
            self.assertEqual(by_name["bh-family"]["n_corrected"], 1)
        finally:
            experiment.reset_family_registry()

    def test_membership_key_is_unordered_and_dedupes_reversed_pair(self):
        single = {
            "baseline": "mode=A",
            "variant": "mode=B",
            "factor": "mode",
            "cells": ["mode=A", "mode=B"],
            "p_value": 0.02,
        }
        reference = {
            "baseline": "mode=B",
            "variant": "mode=A",
            "factor": "mode",
            "cells": ["mode=B", "mode=A"],
            "p_value": 0.02,
        }
        self.assertEqual(
            experiment.family_membership_key(single, "val_loss"),
            experiment.family_membership_key(reference, "val_loss"),
        )
        dedup = experiment.deduplicate_family_members([single], [reference], metric="val_loss")
        self.assertEqual(dedup["unique"], [single])
        self.assertEqual(dedup["n_duplicates_skipped"], 1)
        self.assertEqual(dedup["duplicates"][0]["family"], "baseline")
        self.assertEqual(dedup["duplicates"][0]["kept_family"], "single_factor")
        kept_family, kept, duplicate = dedup["duplicate_pairs"][0]
        self.assertEqual((kept_family, kept, duplicate), ("single_factor", single, reference))


if __name__ == "__main__":
    unittest.main()
