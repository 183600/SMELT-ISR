"""多重宇宙分析（specification curve）的回归测试。

覆盖本轮接入 ``--compare`` 的结果分析新能力：

- **估计量轴**（``run_multiverse_analysis``）：均值 / 截尾均值 /
  中位数三个稳健位置估计量对逐种子配对差值的计算、方向折算、
  确定性 bootstrap 区间与截尾稳健性；
- **指标轴**：复用 ``cross_metric`` 逐指标条目的份额聚合，不重算
  主判定；
- **裁决**：``consistent`` / ``divergent`` / ``primary_outlier`` /
  ``confounded`` / ``not_evaluable`` 的判定树与离群围栏；
- **分析计划覆盖**：``multiverse`` 维度的 missing/applied/
  not_evaluable 三态（minor 级，不改变结论强度分级）；
- **报告集成**：Markdown 摘要的「多重宇宙分析」小节与 CSV 的
  增量列（列名只增不改）；
- **CLI 接线**：新旗标必须配合 ``--compare``，``--help`` 暴露。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    analysis_plan_coverage,
    format_multiverse_summary,
    run_multiverse_analysis,
    validate_multiverse_options,
)

experiment = _load_experiment()


def _cross_metric_entry(
    metric: str,
    improvement: float,
    *,
    p_value: float | None = 0.2,
    family: str = "loss",
    higher_is_better: bool = False,
    hedges_g: float | None = None,
    cliffs_delta: float | None = None,
    relative_delta: float | None = None,
) -> dict:
    entry = {
        "metric": metric,
        "family": family,
        "higher_is_better": bool(higher_is_better),
        "n_baseline": 6,
        "n_variant": 6,
        "delta": -improvement,
        "improvement": improvement,
        "improvement_direction": (
            "improves" if improvement > 0 else "degrades" if improvement < 0 else "tie"
        ),
        "p_value": p_value,
        "significant": bool(p_value is not None and p_value <= 0.05),
    }
    if hedges_g is not None:
        entry["improvement_hedges_g"] = hedges_g
    if cliffs_delta is not None:
        entry["improvement_cliffs_delta"] = cliffs_delta
    if relative_delta is not None:
        entry["relative_delta"] = relative_delta
    return entry


def _contrast(
    baseline: str = "mode=smelt",
    variant: str = "mode=A",
    *,
    deltas: tuple[float, ...] = (-0.30, -0.32, -0.28, -0.31, -0.29, -0.33),
    significant: bool = True,
    cross_metrics: tuple[dict, ...] | None = None,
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
        "cross_metric": {
            "schema": "smelt-isr/cross-metric-profile/v1",
            "available": True,
            "metrics": list(cross_metrics)
            if cross_metrics is not None
            else [
                _cross_metric_entry("val_loss", 0.30),
                _cross_metric_entry("val_ppl", 0.28),
            ],
        },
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


class MultiverseOptionTests(unittest.TestCase):
    def test_valid_options_pass(self):
        self.assertIsNone(validate_multiverse_options(trim=0.2, n_bootstrap=500))
        self.assertIsNone(validate_multiverse_options(trim=0.2, n_bootstrap=0))

    def test_invalid_trim_rejected(self):
        self.assertIsNotNone(validate_multiverse_options(trim=0.0, n_bootstrap=500))
        self.assertIsNotNone(validate_multiverse_options(trim=0.6, n_bootstrap=500))
        self.assertIsNotNone(validate_multiverse_options(trim=float("nan"), n_bootstrap=500))

    def test_invalid_bootstrap_rejected(self):
        self.assertIsNotNone(validate_multiverse_options(trim=0.2, n_bootstrap=-1))
        self.assertIsNotNone(validate_multiverse_options(trim=0.2, n_bootstrap=50))


class MultiverseEstimatorTests(unittest.TestCase):
    """估计量轴：截尾均值与中位数的手算核对。"""

    def test_trimmed_mean_matches_hand_computation(self):
        from exp.analysis.multiverse import _trimmed_mean

        values = [1.0, 2.0, 3.0, 4.0, 100.0]
        # trim=0.2, n=5 → 每侧截 1 个：[2, 3, 4] → 均值 3.0。
        self.assertAlmostEqual(_trimmed_mean(values, 0.2), 3.0)
        # trim=0 → 与均值一致。
        self.assertAlmostEqual(_trimmed_mean(values, 0.0), sum(values) / 5)
        # 极端 trim 掏空样本时退回中位数（至少保留中位观测）。
        self.assertAlmostEqual(_trimmed_mean(values, 0.99), 3.0)

    def test_trimmed_mean_robust_to_outlier(self):
        from exp.analysis.multiverse import _trimmed_mean

        clean = [0.28, 0.29, 0.30, 0.31, 0.32, 0.33]
        contaminated = [*clean, 50.0]
        # 一个极端种子对截尾估计的移动远小于对均值的移动。
        trimmed_shift = abs(_trimmed_mean(contaminated, 0.2) - _trimmed_mean(clean, 0.2))
        mean_shift = abs(sum(contaminated) / len(contaminated) - sum(clean) / len(clean))
        self.assertLess(trimmed_shift, 0.01)
        self.assertGreater(mean_shift, 5.0)
        self.assertLess(trimmed_shift, mean_shift / 100)

    def test_estimator_specs_use_paired_differences(self):
        deltas = (-0.30, -0.32, -0.28, -0.31, -0.29, -0.33)
        report = run_multiverse_analysis(
            [_contrast(deltas=deltas)],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        specs = {spec["spec"]: spec for spec in entry["estimator_specs"]}
        self.assertIn("paired_mean", specs)
        self.assertIn("paired_trimmed_0.20", specs)
        self.assertIn("paired_median", specs)
        # val_loss 越低越好：improvement = −(variant−baseline)。
        self.assertAlmostEqual(specs["paired_mean"]["improvement"], 0.305, places=10)
        # 偶数个配对差值的中位数 = 中间两值的平均。
        self.assertAlmostEqual(specs["paired_median"]["improvement"], 0.305, places=10)
        self.assertAlmostEqual(entry["primary_improvement"], 0.305, places=10)

    def test_direction_folding_for_higher_is_better(self):
        deltas = (0.10, 0.12, 0.11, 0.13, 0.09, 0.12)
        report = run_multiverse_analysis(
            [_contrast(deltas=deltas, significant=False)],
            metric="val_pr_auc_macro",
            higher_is_better=True,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        specs = {spec["spec"]: spec for spec in entry["estimator_specs"]}
        # 越高越好：improvement = +diff 均值。
        self.assertAlmostEqual(
            specs["paired_mean"]["improvement"],
            sum(deltas) / len(deltas),
            places=10,
        )

    def test_bootstrap_ci_deterministic_and_contains_estimate(self):
        contrast = _contrast()
        first = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=500,
        )
        second = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=500,
        )
        spec_first = first["entries"][0]["estimator_specs"][0]
        spec_second = second["entries"][0]["estimator_specs"][0]
        self.assertEqual(spec_first["ci95_low"], spec_second["ci95_low"])
        self.assertEqual(spec_first["ci95_high"], spec_second["ci95_high"])
        estimate = spec_first["improvement"]
        self.assertLessEqual(spec_first["ci95_low"], estimate)
        self.assertGreaterEqual(spec_first["ci95_high"], estimate)

    def test_bootstrap_disabled_reports_reason(self):
        report = run_multiverse_analysis(
            [_contrast()],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        spec = report["entries"][0]["estimator_specs"][0]
        self.assertIsNone(spec["ci95_low"])
        self.assertEqual(spec["ci_unavailable_reason"], "bootstrap_disabled")


class MultiverseVerdictTests(unittest.TestCase):
    def test_consistent_when_primary_matches_multiverse(self):
        report = run_multiverse_analysis(
            [_contrast()],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        self.assertEqual(report["entries"][0]["verdict"], "consistent")
        self.assertEqual(report["verdict_counts"].get("consistent"), 1)

    def test_divergent_when_primary_conflicts_with_spec_median(self):
        # 主口径显著改善，但所有其它指标都大幅退化 → 规范中位数为负。
        contrast = _contrast(
            cross_metrics=(
                _cross_metric_entry("val_token_accuracy", -0.5),
                _cross_metric_entry("val_macro_f1", -0.4),
                _cross_metric_entry("val_precision_macro", -0.6),
                _cross_metric_entry("val_recall_macro", -0.45),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "divergent")
        self.assertTrue(report["advisories"])

    def test_primary_outlier_flagged_when_far_from_fences(self):
        # 主口径显著改善（hedges_g=1.2），而其余规范的无量纲效应量
        # 都聚在 0.04~0.12 附近 → 围栏外。
        contrast = _contrast(
            cross_metrics=(
                _cross_metric_entry("val_loss", 0.30, p_value=0.001, hedges_g=1.2),
                _cross_metric_entry("val_ppl", 0.02, hedges_g=0.08),
                _cross_metric_entry("val_bits_per_byte", 0.03, hedges_g=0.12),
                _cross_metric_entry("val_macro_nll", 0.01, hedges_g=0.04),
                _cross_metric_entry("val_token_accuracy", 0.02, hedges_g=0.08),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertTrue(entry["primary_spec_outlier"])
        self.assertEqual(entry["verdict"], "primary_outlier")
        self.assertEqual(entry["fences"]["measure"], "improvement_hedges_g")
        self.assertAlmostEqual(entry["primary_comparable_improvement"], 1.2)

    def test_cliffs_delta_fallback_used_for_fence(self):
        """缺 improvement_hedges_g 时退回 improvement_cliffs_delta（仍为无量纲）。"""
        contrast = _contrast(
            cross_metrics=(
                _cross_metric_entry("val_loss", 0.30, p_value=0.001, cliffs_delta=0.90),
                _cross_metric_entry("val_ppl", 0.02, cliffs_delta=0.08),
                _cross_metric_entry("val_bits_per_byte", 0.03, cliffs_delta=0.12),
                _cross_metric_entry("val_macro_nll", 0.01, cliffs_delta=0.04),
                _cross_metric_entry("val_token_accuracy", 0.02, cliffs_delta=0.08),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["fences"]["measure"], "improvement_cliffs_delta")
        self.assertTrue(entry["primary_spec_outlier"])
        self.assertEqual(entry["verdict"], "primary_outlier")

    def test_relative_delta_fallback_orients_by_metric_direction(self):
        """仅 relative_delta 可用时按指标方向折算后比较，不再使用原始 Δ。"""
        contrast = _contrast(
            cross_metrics=(
                # val_loss 越低越好：raw Δ<0 是改善；relative_delta=-0.10 → 改善 0.10。
                _cross_metric_entry("val_loss", 0.30, p_value=0.001, relative_delta=-0.10),
                # 越高越好的指标：relative_delta 正号为改善。
                _cross_metric_entry(
                    "val_token_accuracy", 0.001, higher_is_better=True, relative_delta=0.01
                ),
                _cross_metric_entry(
                    "val_macro_f1", 0.002, higher_is_better=True, relative_delta=0.02
                ),
                _cross_metric_entry(
                    "val_precision_macro", 0.003, higher_is_better=True, relative_delta=0.015
                ),
                _cross_metric_entry(
                    "val_recall_macro", 0.004, higher_is_better=True, relative_delta=0.012
                ),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["fences"]["measure"], "relative_delta")
        self.assertTrue(entry["primary_spec_outlier"])

    def test_outlier_not_triggered_by_raw_metric_units_when_effects_comparable(self):
        """全指标同向改善、仅原始 Δ 量级不同：无量纲效应量相近时不得判离群。"""
        contrast = _contrast(
            cross_metrics=(
                _cross_metric_entry("val_loss", 0.010, p_value=0.001, hedges_g=0.80),
                _cross_metric_entry("val_token_accuracy", 0.001, hedges_g=0.75),
                _cross_metric_entry("val_macro_f1", 0.002, hedges_g=0.70),
                _cross_metric_entry("val_precision_macro", 0.003, hedges_g=0.78),
                _cross_metric_entry("val_recall_macro", 0.004, hedges_g=0.72),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertFalse(entry["primary_spec_outlier"])
        self.assertEqual(entry["verdict"], "consistent")
        self.assertEqual(entry["fences"]["measure"], "improvement_hedges_g")

    def test_outlier_not_triggered_without_comparable_effect_sizes(self):
        """缺少无量纲效应量时不得退回原始 Δ 跨量纲比较，应显式标记不可用。"""
        contrast = _contrast(
            cross_metrics=(
                _cross_metric_entry("val_token_accuracy", 0.001),
                _cross_metric_entry("val_macro_f1", 0.002),
                _cross_metric_entry("val_precision_macro", 0.003),
                _cross_metric_entry("val_recall_macro", 0.004),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertIsNone(entry["primary_spec_outlier"])
        self.assertEqual(
            entry["fence_unavailable_reason"],
            "primary_metric_effect_size_missing",
        )
        self.assertEqual(entry["verdict"], "consistent")

    def test_not_outlier_when_primary_unsignificant(self):
        # 不显著的主口径即使落在围栏外也不构成「有利离群」预警。
        contrast = _contrast(significant=False)
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        self.assertIsNone(report["entries"][0]["primary_spec_outlier"])

    def test_confounded_contrast_excluded(self):
        report = run_multiverse_analysis(
            [_contrast(confounded=True)],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "confounded")
        self.assertEqual(report["verdict_counts"].get("confounded"), 1)

    def test_missing_evidence_not_evaluable(self):
        contrast = _contrast(cross_metrics=(), paired_differences=None)
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["verdict"], "not_evaluable")
        self.assertFalse(report["available"])

    def test_short_paired_differences_skipped(self):
        contrast = _contrast(deltas=(-0.30, -0.32), cross_metrics=())
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        self.assertFalse(report["available"])

    def test_metric_axis_counts_reuse_cross_metric(self):
        contrast = _contrast(
            cross_metrics=(
                _cross_metric_entry("val_loss", 0.30, p_value=0.001),
                _cross_metric_entry("val_ppl", 0.28, p_value=0.6),
                _cross_metric_entry("val_token_accuracy", -0.10, p_value=0.5),
            ),
        )
        report = run_multiverse_analysis(
            [contrast],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        entry = report["entries"][0]
        self.assertEqual(entry["n_metric_specs"], 3)
        self.assertEqual(entry["n_estimator_specs"], 3)
        self.assertEqual(entry["n_specs"], 6)
        # 2/3 的指标规范 + 全部估计量规范指向改善 → 5/6。
        self.assertAlmostEqual(entry["share_improving"], 5 / 6, places=10)
        # 显著的指标规范只有 1/3（描述性，不做校正）。
        self.assertAlmostEqual(entry["share_significant_metric_specs"], 1 / 3, places=10)

    def test_spec_curve_sorted_by_improvement(self):
        report = run_multiverse_analysis(
            [_contrast()],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        curve = report["entries"][0]["spec_curve"]
        improvements = [spec["improvement"] for spec in curve]
        self.assertEqual(improvements, sorted(improvements, reverse=True))


class MultiverseCoverageDimensionTests(unittest.TestCase):
    def _dimension(self, coverage: dict, key: str) -> dict:
        for dimension in coverage["dimensions"]:
            if dimension["key"] == key:
                return dimension
        raise AssertionError(f"dimension {key} not found")

    def test_multiverse_missing_by_default_is_minor(self):
        coverage = analysis_plan_coverage(_analysis())
        dimension = self._dimension(coverage, "multiverse")
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "minor")
        self.assertIn("--multiverse-analysis", dimension["remedy"])
        # minor 缺口不改变结论强度分级。
        self.assertNotIn("multiverse", [item["key"] for item in coverage["action_items"]])

    def test_multiverse_applied_when_available(self):
        analysis = _analysis(
            multiverse_analysis=run_multiverse_analysis(
                [_contrast()],
                metric="val_loss",
                higher_is_better=False,
                n_bootstrap=0,
            )
        )
        coverage = analysis_plan_coverage(
            analysis, enabled_extensions={"multiverse_analysis": True}
        )
        dimension = self._dimension(coverage, "multiverse")
        self.assertEqual(dimension["status"], "applied")
        self.assertIn("consistent", str(dimension["message"]))

    def test_multiverse_not_evaluable_when_unavailable(self):
        analysis = _analysis(
            multiverse_analysis=run_multiverse_analysis(
                [_contrast(cross_metrics=(), paired_differences=None)],
                metric="val_loss",
                higher_is_better=False,
                n_bootstrap=0,
            )
        )
        coverage = analysis_plan_coverage(
            analysis, enabled_extensions={"multiverse_analysis": True}
        )
        dimension = self._dimension(coverage, "multiverse")
        self.assertEqual(dimension["status"], "not_evaluable")

    def test_multiverse_findings_surfaced_in_message(self):
        report = run_multiverse_analysis(
            [
                _contrast(
                    cross_metrics=(
                        _cross_metric_entry("val_token_accuracy", -0.5),
                        _cross_metric_entry("val_macro_f1", -0.4),
                        _cross_metric_entry("val_precision_macro", -0.6),
                        _cross_metric_entry("val_recall_macro", -0.45),
                    ),
                )
            ],
            metric="val_loss",
            higher_is_better=False,
            n_bootstrap=0,
        )
        analysis = _analysis(multiverse_analysis=report)
        coverage = analysis_plan_coverage(
            analysis, enabled_extensions={"multiverse_analysis": True}
        )
        dimension = self._dimension(coverage, "multiverse")
        self.assertIn("divergent", str(dimension["message"]))


class MultiverseReportIntegrationTests(unittest.TestCase):
    def _analysis(self) -> dict:
        analysis = _analysis(
            contrasts=[_contrast()],
            multiverse_analysis=run_multiverse_analysis(
                [_contrast()],
                metric="val_loss",
                higher_is_better=False,
                n_bootstrap=200,
            ),
        )
        return analysis

    def test_markdown_contains_multiverse_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, self._analysis())
            text = path.read_text(encoding="utf-8")
        self.assertIn("## 多重宇宙分析（specification curve）", text)
        self.assertIn("mode=smelt→mode=A", text)

    def test_markdown_omits_section_without_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, _analysis())
            text = path.read_text(encoding="utf-8")
        self.assertNotIn("多重宇宙分析", text)

    def test_csv_has_multiverse_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contrasts.csv"
            experiment.write_comparison_csv_files(path, self._analysis())
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        for column in (
            "multiverse_n_specs",
            "multiverse_share_improving",
            "multiverse_spec_median_improvement",
            "multiverse_primary_outlier",
            "multiverse_verdict",
        ):
            self.assertIn(column, rows[0])
        filled = [row for row in rows if row.get("multiverse_verdict")]
        self.assertTrue(filled)

    def test_summary_lines_contain_markers(self):
        lines = format_multiverse_summary(self._analysis()["multiverse_analysis"])
        text = "\n".join(lines)
        self.assertIn("[multiverse]", text)
        self.assertIn("裁决分布", text)
        self.assertIn("说明", text)

    def test_summary_lines_report_unavailable(self):
        report = run_multiverse_analysis([], metric="val_loss", higher_is_better=False)
        lines = format_multiverse_summary(report)
        self.assertIn("不可用", "\n".join(lines))


class MultiverseCliWiringTests(unittest.TestCase):
    def test_flags_require_compare(self):
        root = Path(__file__).resolve().parents[1]
        for flag in ("--multiverse-analysis", "--multiverse-trim", "--multiverse-bootstrap"):
            result = subprocess.run(
                [sys.executable, "experiment.py", flag],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0, flag)
            self.assertIn("--compare", result.stderr)

    def test_invalid_trim_rejected_at_cli(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "experiment.py",
                "--multiverse-analysis",
                "--multiverse-trim",
                "0.9",
                "--compare",
                str(root),
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("multiverse-trim", result.stderr)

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
            "--multiverse-analysis",
            "--multiverse-trim",
            "--multiverse-bootstrap",
        ):
            self.assertIn(flag, result.stdout)


if __name__ == "__main__":
    unittest.main()
