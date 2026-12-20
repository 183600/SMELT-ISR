"""种子抽样稳定性与重分充分性诊断的回归测试。

覆盖本轮接入 ``--compare`` 的结果分析新能力：

- **种子抽样稳定性**（``run_seed_stability_analysis``）：全部平衡
  对半切分（穷举、去重互补对）的方向/显著性一致性统计、下一个
  种子的 t 预测区间与方向翻转概率、确定性；
- **重分充分性**（``run_bootstrap_adequacy_analysis``）：bootstrap
  区间边界的蒙特卡洛误差、1/√B 标度的建议 B、重分次数不足被检出；
- **分析计划覆盖**：``seed_stability`` / ``resampling_adequacy``
  两个维度的 missing/applied/not_evaluable 三态（minor 级，不改变
  结论强度分级）；
- **报告集成**：Markdown 摘要的新小节与 CSV 的增量列（列名只增
  不改）；
- **CLI 接线**：新旗标必须配合 ``--compare``，``--help`` 暴露。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    analysis_plan_coverage,
    format_bootstrap_adequacy_summary,
    format_seed_stability_summary,
    run_bootstrap_adequacy_analysis,
    run_seed_stability_analysis,
    validate_bootstrap_adequacy_options,
    validate_seed_stability_options,
)

experiment = _load_experiment()


def _contrast(
    baseline: str = "mode=smelt",
    variant: str = "mode=A",
    *,
    deltas: tuple[float, ...] = (-0.30, -0.32, -0.28, -0.31, -0.29, -0.33),
    significant: bool = True,
    **extra,
) -> dict:
    """构造一个配对对比：deltas 是逐种子的 variant−baseline 差值。"""
    contrast = {
        "baseline": baseline,
        "variant": variant,
        "delta": sum(deltas) / len(deltas),
        "se": 0.01,
        "df": float(len(deltas) - 1),
        "p_value": 0.001 if significant else 0.4,
        "p_value_holm": 0.002 if significant else 0.5,
        "paired_differences": list(deltas),
        "paired_seeds": [41, 42, 43, 44, 45, 46][: len(deltas)],
        "significant": significant,
        "equivalent": False,
        "power_at_effect": 0.95,
        "confounded": False,
    }
    contrast.update(extra)
    return contrast


def _analysis(**extra) -> dict:
    analysis = {
        "metric": "val_loss",
        "n_runs": 6,
        "contrasts": [_contrast()],
        "reference_contrasts": [],
        "aggregates": [],
    }
    analysis.update(extra)
    return analysis


class SeedStabilityOptionTests(unittest.TestCase):
    def test_valid_options_pass(self):
        self.assertIsNone(validate_seed_stability_options(min_seeds=4, max_splits=1000))
        self.assertIsNone(validate_bootstrap_adequacy_options(n_bootstrap=2000, replications=4))
        self.assertIsNone(validate_bootstrap_adequacy_options(n_bootstrap=0, replications=2))

    def test_invalid_seed_options_rejected(self):
        self.assertIsNotNone(validate_seed_stability_options(min_seeds=3))
        self.assertIsNotNone(validate_seed_stability_options(max_splits=0))
        self.assertIsNotNone(validate_seed_stability_options(min_seeds=1000))

    def test_invalid_bootstrap_options_rejected(self):
        self.assertIsNotNone(validate_bootstrap_adequacy_options(n_bootstrap=-1))
        self.assertIsNotNone(validate_bootstrap_adequacy_options(n_bootstrap=50))
        self.assertIsNotNone(validate_bootstrap_adequacy_options(n_bootstrap=100, replications=1))
        self.assertIsNotNone(validate_bootstrap_adequacy_options(n_bootstrap=100, replications=100))


class SeedStabilitySplitHalfTests(unittest.TestCase):
    """平衡对半切分：穷举计数、方向/显著性判定。"""

    def test_exact_enumeration_counts(self):
        from exp.analysis.seed_stability import _balanced_partitions

        # n=6：C(6,3)/2 = 10 份无序切分；n=4：C(4,2)/2 = 3 份；
        # n=5：2+3 切分，C(5,2) = 10 份。
        for n, expected in ((4, 3), (5, 10), (6, 10)):
            method, iterator, count = _balanced_partitions(n, 100000)
            self.assertEqual(method, "exact", n)
            self.assertEqual(count, expected, n)
            seen = {tuple(sorted(subset)) for subset in iterator}
            self.assertEqual(len(seen), expected, n)

    def test_sampled_mode_for_large_max_splits_constraint(self):
        from exp.analysis.seed_stability import _balanced_partitions

        method, iterator, count = _balanced_partitions(6, 2)
        self.assertEqual(method, "sampled")
        self.assertEqual(count, 2)
        self.assertEqual(len(list(iterator)), 2)

    def test_stable_contrast_verdict(self):
        report = run_seed_stability_analysis([_contrast()])
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "stable")
        self.assertTrue(report["available"])
        self.assertEqual(entry["split_half"]["n_partitions"], 10)
        self.assertEqual(entry["split_half"]["method"], "exact")
        # 方向极其一致：所有半研究与全样本同号。
        self.assertEqual(entry["split_half"]["share_half_sign_disagrees_full"], 0.0)
        self.assertEqual(entry["split_half"]["share_splits_halves_opposite_sign"], 0.0)

    def test_direction_unstable_contrast_detected(self):
        # 三个种子大幅改善、三个大幅变差：对半切分一定会产生方向矛盾。
        report = run_seed_stability_analysis([_contrast(deltas=(1.0, 1.0, 1.0, -1.0, -1.0, -1.0))])
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "direction_unstable")
        self.assertGreater(
            entry["split_half"]["share_splits_halves_opposite_sign"],
            0.05,
        )
        self.assertEqual(report["n_direction_unstable"], 1)
        self.assertTrue(
            any(
                advisory.startswith("[seed-unstable-direction]")
                for advisory in report["advisories"]
            )
        )

    def test_significance_unstable_contrast_detected(self):
        # 五个种子强负效应 + 一个近零：含弱种子的半研究永远不显著，
        # 另一侧永远显著 → 全部切分「恰有一侧显著」。
        deltas = (-0.60, -0.62, -0.58, -0.61, -0.59, -0.02)
        report = run_seed_stability_analysis([_contrast(deltas=deltas)])
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "significance_unstable")
        self.assertEqual(
            entry["split_half"]["share_splits_exactly_one_half_significant"],
            1.0,
        )
        # 方向仍然一致（所有半研究都是负的）。
        self.assertEqual(entry["split_half"]["share_half_sign_disagrees_full"], 0.0)
        self.assertEqual(report["n_significance_unstable"], 1)
        self.assertTrue(
            any(
                advisory.startswith("[seed-unstable-significance]")
                for advisory in report["advisories"]
            )
        )

    def test_constant_deltas_not_evaluable(self):
        report = run_seed_stability_analysis(
            [_contrast(deltas=(-0.3, -0.3, -0.3, -0.3, -0.3, -0.3))]
        )
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "not_evaluable")
        self.assertIn("确定性", entry["split_half_reason"])

    def test_too_few_seeds_not_evaluable(self):
        report = run_seed_stability_analysis([_contrast(deltas=(-0.3, -0.3, -0.3))])
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "not_evaluable")
        self.assertIsNone(entry["split_half"])
        self.assertIn("少于 4 个", entry["split_half_reason"])

    def test_confounded_contrast_excluded(self):
        report = run_seed_stability_analysis([_contrast(confounded=True)])
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "confounded")
        self.assertEqual(report["verdict_counts"], {"confounded": 1})

    def test_deterministic_output(self):
        first = run_seed_stability_analysis([_contrast()])
        second = run_seed_stability_analysis([_contrast()])
        self.assertEqual(first, second)

    def test_empty_contrasts_reports_reason(self):
        report = run_seed_stability_analysis([])
        self.assertFalse(report["available"])
        self.assertIsNotNone(report["reason"])

    def test_invalid_options_reported(self):
        report = run_seed_stability_analysis([_contrast()], min_seeds=2)
        self.assertFalse(report["available"])
        self.assertIn("至少为 4", report["reason"])


class SeedStabilityPredictionTests(unittest.TestCase):
    """下一个种子的 t 预测区间与方向翻转概率。"""

    def test_prediction_interval_contains_mean_and_wider_than_ci(self):
        deltas = (-0.30, -0.32, -0.28, -0.31, -0.29, -0.33)
        report = run_seed_stability_analysis([_contrast(deltas=deltas)])
        prediction = report["entries"][0]["prediction"]
        mean = prediction["mean"]
        ci_low, ci_high = prediction["ci95_mean"]
        pi_low, pi_high = prediction["prediction_interval_95_next_seed"]
        self.assertTrue(ci_low <= mean <= ci_high)
        self.assertTrue(pi_low <= mean <= pi_high)
        # 预测区间应严格宽于均值置信区间（√(n+1) 倍标准误）。
        self.assertLess(ci_high - ci_low, pi_high - pi_low)
        n = len(deltas)
        self.assertAlmostEqual(
            (pi_high - pi_low) / (ci_high - ci_low),
            math.sqrt(n + 1),
            places=6,
        )

    def test_flip_probability_bounded_and_small_for_clean_signal(self):
        report = run_seed_stability_analysis([_contrast()])
        p_flip = report["entries"][0]["prediction"]["p_next_seed_opposite_sign"]
        self.assertIsNotNone(p_flip)
        self.assertGreaterEqual(p_flip, 0.0)
        self.assertLessEqual(p_flip, 0.5)
        # 信号远大于噪声：翻转概率应当极小。
        self.assertLess(p_flip, 0.001)

    def test_prediction_missing_for_constant_deltas(self):
        report = run_seed_stability_analysis(
            [_contrast(deltas=(-0.3, -0.3, -0.3, -0.3, -0.3, -0.3))]
        )
        entry = report["entries"][0]
        self.assertIsNone(entry["prediction"])
        self.assertIsNotNone(entry["prediction_reason"])

    def test_prediction_available_for_mixed_contrast(self):
        # 方差相对效应较大：预测仍可用，翻转概率落在 [0, 0.5]。
        deltas = (-0.30, -0.05, -0.35, -0.02, -0.28, -0.04)
        report = run_seed_stability_analysis([_contrast(deltas=deltas)])
        entry = report["entries"][0]
        p_flip = entry["prediction"]["p_next_seed_opposite_sign"]
        self.assertIsNotNone(p_flip)
        self.assertGreaterEqual(p_flip, 0.0)
        self.assertLessEqual(p_flip, 0.5)


class SeedStabilitySummaryTests(unittest.TestCase):
    def test_summary_lines_render(self):
        lines = format_seed_stability_summary(run_seed_stability_analysis([_contrast()]))
        text = "\n".join(lines)
        self.assertIn("[seed-stability]", text)
        self.assertIn("stable", text)
        self.assertIn("下一个种子预测区间", text)

    def test_summary_unavailable(self):
        lines = format_seed_stability_summary({"available": False, "reason": "没有可分析的对比"})
        self.assertIn("不可用", "\n".join(lines))


class BootstrapAdequacyTests(unittest.TestCase):
    """重分充分性：MC 误差量化、建议 B、确定性。"""

    def test_adequate_for_large_b_on_outlier_data(self):
        contrast = _contrast(deltas=(10.0, 10.0, 10.0, 0.0, 0.0, 0.0), significant=False)
        report = run_bootstrap_adequacy_analysis([contrast], n_bootstrap=20000, replications=4)
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "adequate")
        self.assertLessEqual(entry["rel_mc_se"], 0.05)
        self.assertTrue(report["available"])

    def test_small_b_flags_increase_b_with_recommendation(self):
        contrast = _contrast(deltas=(10.0, 10.0, 10.0, 0.0, 0.0, 0.0), significant=False)
        report = run_bootstrap_adequacy_analysis([contrast], n_bootstrap=100, replications=4)
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "increase_b")
        self.assertGreater(entry["rel_mc_se"], 0.05)
        self.assertIsNotNone(entry["recommended_b"])
        self.assertGreater(entry["recommended_b"], 100)
        self.assertTrue(
            any(advisory.startswith("[bootstrap-increase-b]") for advisory in report["advisories"])
        )

    def test_deterministic_output(self):
        contrast = [_contrast()]
        first = run_bootstrap_adequacy_analysis(contrast, n_bootstrap=500)
        second = run_bootstrap_adequacy_analysis(contrast, n_bootstrap=500)
        self.assertEqual(first, second)

    def test_confounded_excluded(self):
        report = run_bootstrap_adequacy_analysis([_contrast(confounded=True)], n_bootstrap=500)
        self.assertFalse(report["available"])
        self.assertEqual(len(report["excluded"]), 1)
        self.assertIn("混杂", report["excluded"][0]["reason"])

    def test_constant_deltas_adequate_by_construction(self):
        report = run_bootstrap_adequacy_analysis(
            [_contrast(deltas=(-0.3, -0.3, -0.3, -0.3, -0.3, -0.3))],
            n_bootstrap=500,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "adequate")
        self.assertIn("相同", entry["reason"])

    def test_disabled_via_zero_b(self):
        report = run_bootstrap_adequacy_analysis([_contrast()], n_bootstrap=0)
        self.assertFalse(report["available"])
        self.assertIn("关闭", report["reason"])

    def test_invalid_options_reported(self):
        report = run_bootstrap_adequacy_analysis([_contrast()], n_bootstrap=10, replications=4)
        self.assertFalse(report["available"])
        self.assertIn("至少为 100", report["reason"])

    def test_summary_lines_render(self):
        lines = format_bootstrap_adequacy_summary(
            run_bootstrap_adequacy_analysis([_contrast()], n_bootstrap=2000)
        )
        text = "\n".join(lines)
        self.assertIn("[bootstrap-diagnostics]", text)
        self.assertIn("adequate", text)

    def test_summary_unavailable(self):
        lines = format_bootstrap_adequacy_summary(
            {
                "available": False,
                "reason": "bootstrap 诊断已通过 --bootstrap-diagnostics-b 0 显式关闭",
            }
        )
        self.assertIn("不可用", "\n".join(lines))


class SeedStabilityCoverageDimensionTests(unittest.TestCase):
    """覆盖审计：seed_stability / resampling_adequacy 两个新维度。"""

    def test_dimensions_missing_without_extensions(self):
        coverage = analysis_plan_coverage(_analysis())
        keys = {d["key"] for d in coverage["dimensions"]}
        self.assertIn("seed_stability", keys)
        self.assertIn("resampling_adequacy", keys)
        by_key = {d["key"]: d for d in coverage["dimensions"]}
        self.assertEqual(by_key["seed_stability"]["status"], "missing")
        self.assertEqual(by_key["seed_stability"]["severity"], "minor")
        self.assertEqual(by_key["resampling_adequacy"]["status"], "missing")
        self.assertEqual(by_key["resampling_adequacy"]["severity"], "minor")
        self.assertIsNotNone(by_key["seed_stability"]["remedy"])

    def test_missing_dimensions_do_not_downgrade_conclusion(self):
        coverage = analysis_plan_coverage(_analysis())
        # 两个新维度都是 minor：缺它们不改变结论强度分级。
        blocking_or_major = [
            gap for gap in coverage["gaps"] if gap["severity"] in ("blocking", "major")
        ]
        has_only_minor_new = all(
            gap["key"] not in ("seed_stability", "resampling_adequacy")
            or gap["severity"] == "minor"
            for gap in coverage["gaps"]
        )
        self.assertTrue(has_only_minor_new)
        if not blocking_or_major:
            self.assertEqual(coverage["conclusion_strength"], "supportive")

    def test_applied_when_extension_enabled(self):
        analysis = _analysis(
            seed_stability=run_seed_stability_analysis([_contrast()]),
            bootstrap_diagnostics=run_bootstrap_adequacy_analysis([_contrast()], n_bootstrap=500),
        )
        coverage = analysis_plan_coverage(
            analysis,
            enabled_extensions={
                "seed_stability": True,
                "bootstrap_diagnostics": True,
            },
        )
        by_key = {d["key"]: d for d in coverage["dimensions"]}
        self.assertEqual(by_key["seed_stability"]["status"], "applied")
        self.assertEqual(by_key["resampling_adequacy"]["status"], "applied")

    def test_unavailable_reports_not_evaluable(self):
        analysis = _analysis(
            seed_stability={"available": False, "reason": "种子数不足"},
            bootstrap_diagnostics={"available": False, "reason": "显式关闭"},
        )
        coverage = analysis_plan_coverage(
            analysis,
            enabled_extensions={
                "seed_stability": True,
                "bootstrap_diagnostics": True,
            },
        )
        by_key = {d["key"]: d for d in coverage["dimensions"]}
        self.assertEqual(by_key["seed_stability"]["status"], "not_evaluable")
        self.assertEqual(by_key["resampling_adequacy"]["status"], "not_evaluable")


class SeedStabilityReportIntegrationTests(unittest.TestCase):
    def test_markdown_contains_new_sections(self):
        analysis = _analysis(
            seed_stability=run_seed_stability_analysis([_contrast()]),
            bootstrap_diagnostics=run_bootstrap_adequacy_analysis([_contrast()], n_bootstrap=500),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, analysis)
            text = path.read_text(encoding="utf-8")
        self.assertIn("## 种子抽样稳定性（平衡对半切分）", text)
        self.assertIn("## 重分充分性（bootstrap 蒙特卡洛误差）", text)
        self.assertIn("mode=smelt→mode=A", text)

    def test_markdown_omitted_when_not_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, _analysis())
            text = path.read_text(encoding="utf-8")
        self.assertNotIn("## 种子抽样稳定性", text)
        self.assertNotIn("## 重分充分性", text)

    def test_csv_columns_append_only(self):
        analysis = _analysis(
            seed_stability=run_seed_stability_analysis([_contrast()]),
            bootstrap_diagnostics=run_bootstrap_adequacy_analysis([_contrast()], n_bootstrap=500),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contrasts.csv"
            experiment.write_comparison_csv_files(path, analysis)
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                rows = list(reader)
        for column in (
            "seed_stability_verdict",
            "seed_stability_share_sign_disagree",
            "seed_stability_share_one_significant",
            "seed_stability_p_next_flip",
            "seed_stability_pi95_low",
            "seed_stability_pi95_high",
            "bootstrap_adequacy_verdict",
            "bootstrap_adequacy_rel_mc_se",
            "bootstrap_adequacy_recommended_b",
        ):
            self.assertIn(column, header)
        verdict_column = header.index("seed_stability_verdict")
        self.assertEqual(rows[0][verdict_column], "stable")


class SeedStabilityCliWiringTests(unittest.TestCase):
    def test_flags_require_compare(self):
        root = Path(__file__).resolve().parents[1]
        for flag in (
            "--seed-stability",
            "--bootstrap-diagnostics",
        ):
            result = subprocess.run(
                [sys.executable, "experiment.py", flag],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0, flag)
            self.assertIn("--compare", result.stderr)

    def test_options_require_parent_flag(self):
        root = Path(__file__).resolve().parents[1]
        for flag, value in (
            ("--seed-stability-min-seeds", "8"),
            ("--seed-stability-max-splits", "10"),
            ("--bootstrap-diagnostics-b", "500"),
            ("--bootstrap-diagnostics-replicates", "8"),
        ):
            result = subprocess.run(
                [sys.executable, "experiment.py", flag, value],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0, flag)
            self.assertIn("需要", result.stderr)

    def test_invalid_options_rejected_at_cli(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "experiment.py",
                "--seed-stability",
                "--seed-stability-min-seeds",
                "2",
                "--compare",
                str(root),
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("seed-stability-min-seeds", result.stderr)

    def test_help_exposes_flags(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "experiment.py", "--help"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        for flag in (
            "--seed-stability",
            "--seed-stability-min-seeds",
            "--seed-stability-max-splits",
            "--bootstrap-diagnostics",
            "--bootstrap-diagnostics-b",
            "--bootstrap-diagnostics-replicates",
        ):
            self.assertIn(flag, result.stdout, flag)


if __name__ == "__main__":
    unittest.main()
