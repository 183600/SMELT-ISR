"""效应量领域校准与收敛表型聚类的回归测试。

覆盖本轮接入 ``--compare`` 的两项结果分析方法学扩展
（ANALYSIS_IMPROVEMENTS.md §1.3 与 §2.3）：

- **效应量领域校准**（``run_effect_size_calibration``）：Cohen 通用
  阈值在领域分布中的分位位置、逐对比的领域内分位数、历史报告
  基准与样本内回退的声明、损坏来源的显式记录；
- **收敛表型聚类**（``run_curve_phenotype_analysis``）：早降/晚降
  形状分组、确定性输出、常数/缺曲线运行的显式排除、逐臂构成
  散落提示、选项校验；
- **覆盖审计维度**：``effect_calibration`` 与 ``curve_phenotypes``
  的三态（missing/applied/not_evaluable），minor 级不改变结论强度；
- **CLI 接线**：新参数必须配合 ``--compare``、``--help`` 暴露、
  Markdown 摘要新增小节。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    CURVE_PHENOTYPE_SCHEMA,
    EFFECT_CALIBRATION_SCHEMA,
    analysis_plan_coverage,
    format_curve_phenotype_summary,
    format_effect_calibration_summary,
    run_curve_phenotype_analysis,
    run_effect_size_calibration,
    validate_curve_phenotype_options,
)

experiment = _load_experiment()


def _contrast(
    baseline: str = "mode=smelt",
    variant: str = "mode=A",
    hedges_g: float = -0.3,
    **extra,
) -> dict:
    contrast = {
        "baseline": baseline,
        "variant": variant,
        "delta": -0.02,
        "hedges_g": hedges_g,
        "p_value": 0.01,
        "significant": True,
        "confounded": False,
    }
    contrast.update(extra)
    return contrast


def _write_run(
    directory: Path,
    name: str,
    exponent: float,
    *,
    steps: int = 10,
    constant: bool = False,
    metric: str = "val_loss",
) -> Path:
    run_dir = directory / name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for step in range(1, steps + 1):
            progress = step / steps
            value = 1.0 if constant else 1.0 - 0.9 * (progress**exponent)
            handle.write(
                json.dumps(
                    {"step": step * 200, metric: value},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return run_dir


class EffectCalibrationTests(unittest.TestCase):
    def test_schema_and_in_sample_fallback(self):
        report = run_effect_size_calibration([_contrast(hedges_g=g) for g in (0.05, 0.2, 0.6)])
        self.assertEqual(report["schema"], EFFECT_CALIBRATION_SCHEMA)
        self.assertTrue(report["available"])
        self.assertEqual(report["domain"]["source"], "current_analysis")
        self.assertIn("样本内", report["domain"]["note"])

    def test_insufficient_effects_is_reported_not_raised(self):
        report = run_effect_size_calibration([_contrast(hedges_g=0.1)])
        self.assertFalse(report["available"])
        self.assertIn("不足", report["reason"])

    def test_confounded_contrasts_are_excluded(self):
        report = run_effect_size_calibration(
            [
                _contrast(hedges_g=0.1),
                _contrast(hedges_g=0.4),
                _contrast(hedges_g=0.7),
                _contrast(hedges_g=99.0, confounded=True),
            ]
        )
        self.assertTrue(report["available"])
        # 混杂对比不进领域分布：P90 远小于 99。
        self.assertLess(report["domain"]["abs_g_max"], 10.0)
        self.assertEqual(report["n_contrasts"], 3)

    def test_percentiles_and_verdicts(self):
        report = run_effect_size_calibration(
            [_contrast(hedges_g=g) for g in (0.05, 0.1, 0.15, 0.3)]
        )
        entries = {entry["label"]: entry for entry in report["contrasts"]}
        smallest = entries["mode=smelt→mode=A"]  # |g| = 0.3 → 最大
        self.assertEqual(smallest["domain_verdict"], "domain_large")
        self.assertGreater(smallest["percentile_in_domain"], 0.9)
        thresholds = {item["name"]: item for item in report["cohen_thresholds"]}
        # 领域 |g| 都小于 0.5：medium/large 阈值落在分布末端之外。
        self.assertEqual(thresholds["large"]["percentile_in_domain"], 1.0)

    def test_historical_reports_provide_domain_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            path.write_text(
                json.dumps(
                    {
                        "metric": "val_loss",
                        "contrasts": [_contrast(hedges_g=g) for g in (0.05, 0.08, 0.12, 0.2, 0.33)],
                    }
                ),
                encoding="utf-8",
            )
            report = run_effect_size_calibration(
                [_contrast(hedges_g=0.1)],
                historical_reports=[path],
                metric="val_loss",
            )
        self.assertEqual(report["domain"]["source"], "historical_reports")
        self.assertEqual(report["domain"]["n_effects"], 5)

    def test_metric_mismatch_falls_back_in_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            path.write_text(
                json.dumps(
                    {
                        "metric": "val_loss",
                        "contrasts": [_contrast(hedges_g=g) for g in (0.1, 0.2)],
                    }
                ),
                encoding="utf-8",
            )
            report = run_effect_size_calibration(
                [_contrast(hedges_g=g) for g in (0.05, 0.2, 0.6)],
                historical_reports=[path],
                metric="val_ppl",
            )
        # 历史条目指标不匹配时不混入：回退样本内并显式声明。
        self.assertEqual(report["domain"]["source"], "current_analysis")

    def test_unreadable_source_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(
                json.dumps(
                    {
                        "metric": "val_loss",
                        "contrasts": [_contrast(hedges_g=g) for g in (0.1, 0.2, 0.3)],
                    }
                ),
                encoding="utf-8",
            )
            bad = Path(tmp) / "bad.json"
            bad.write_text("not json", encoding="utf-8")
            report = run_effect_size_calibration(
                [_contrast(hedges_g=0.2)],
                historical_reports=[good, bad, Path(tmp) / "missing.json"],
                metric="val_loss",
            )
        self.assertTrue(report["available"])
        self.assertEqual(len(report["unreadable_sources"]), 2)

    def test_format_summary_contains_sections(self):
        report = run_effect_size_calibration([_contrast(hedges_g=g) for g in (0.05, 0.2, 0.6)])
        lines = format_effect_calibration_summary(report)
        text = "\n".join(lines)
        self.assertIn("[effect-calibration]", text)
        self.assertIn("领域分布", text)
        self.assertIn("Cohen 通用阈值", text)

    def test_format_unavailable_reports_reason(self):
        report = run_effect_size_calibration([_contrast(hedges_g=0.1)])
        text = "\n".join(format_effect_calibration_summary(report))
        self.assertIn("不可用", text)


class CurvePhenotypeTests(unittest.TestCase):
    def _rows(self, tmp: str) -> list[dict]:
        root = Path(tmp)
        early = _write_run(root, "early_a", 0.3)
        _write_run(root, "early_b", 0.25)
        late = _write_run(root, "late_a", 3.0)
        _write_run(root, "late_b", 3.5)
        return [
            {"run": "early_a", "path": str(early), "mode": "B", "seed": 41},
            {"run": "late_a", "path": str(late), "mode": "B", "seed": 42},
            {"run": "early_b", "path": str(root / "early_b"), "mode": "smelt", "seed": 43},
            {"run": "late_b", "path": str(root / "late_b"), "mode": "smelt", "seed": 44},
        ]

    def test_shapes_separate_into_clusters(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(tmp)
            report = run_curve_phenotype_analysis(rows, grid_points=32)
        self.assertEqual(report["schema"], CURVE_PHENOTYPE_SCHEMA)
        self.assertTrue(report["available"])
        self.assertEqual(report["n_clustered"], 4)
        self.assertGreaterEqual(len(report["clusters"]), 2)
        shapes = {cluster["shape"]["label"] for cluster in report["clusters"]}
        self.assertIn("early_drop", shapes)
        self.assertIn("late_drop", shapes)

    def test_threshold_is_fraction_of_max_merge_height_not_max_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(tmp)
            report = run_curve_phenotype_analysis(
                rows,
                grid_points=32,
                cut_fraction=0.95,
            )
        # 切割高度 = 0.95 × 最后一次合并高度 < 最后一次合并高度，
        # 因此早降/晚降仍应分开；若误用最大成对距离作分母，0.95 ×
        # 最大距离可能越过最后一次合并，把两组静默并成一簇。
        self.assertEqual(len(report["clusters"]), 2)
        self.assertLess(report["max_merge_height"], report["distance_max"])
        self.assertAlmostEqual(
            report["cut_height"],
            0.95 * report["max_merge_height"],
        )

    def test_deterministic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(tmp)
            first = run_curve_phenotype_analysis(rows, grid_points=32)
            second = run_curve_phenotype_analysis(rows, grid_points=32)
        self.assertEqual(first, second)

    def test_exclusions_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_run(root, "const_run", 1.0, constant=True)
            _write_run(root, "short_run", 0.3, steps=2)
            rows = [
                {
                    "run": "const_run",
                    "path": str(root / "const_run"),
                    "mode": "B",
                    "seed": 41,
                },
                {
                    "run": "short_run",
                    "path": str(root / "short_run"),
                    "mode": "B",
                    "seed": 42,
                },
            ]
            report = run_curve_phenotype_analysis(rows, grid_points=16)
        self.assertFalse(report["available"])
        reasons = {item["run"]: item["reason"] for item in report["excluded"]}
        self.assertIn("const_run", reasons)
        self.assertIn("short_run", reasons)

    def test_mode_scattered_across_clusters_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(tmp)
            # 同一模式 B 的两个种子分别放在早降/晚降形状里。
            rows[0]["mode"] = "B"
            rows[1]["mode"] = "B"
            report = run_curve_phenotype_analysis(rows, grid_points=32)
        self.assertTrue(report["available"])
        self.assertTrue(
            any("模式 B" in advisory for advisory in report["advisories"]),
            report["advisories"],
        )

    def test_missing_path_is_excluded_not_raised(self):
        report = run_curve_phenotype_analysis([{"run": "x", "path": None}])
        self.assertFalse(report["available"])

    def test_option_validation(self):
        with self.assertRaises(ValueError):
            validate_curve_phenotype_options(grid_points=4, cut_fraction=0.5, band_fraction=0.1)
        with self.assertRaises(ValueError):
            validate_curve_phenotype_options(grid_points=64, cut_fraction=0.0, band_fraction=0.1)
        with self.assertRaises(ValueError):
            validate_curve_phenotype_options(grid_points=64, cut_fraction=0.5, band_fraction=0.9)
        validate_curve_phenotype_options(grid_points=64, cut_fraction=0.5, band_fraction=0.1)

    def test_format_summary_contains_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(tmp)
            report = run_curve_phenotype_analysis(rows, grid_points=32)
        text = "\n".join(format_curve_phenotype_summary(report))
        self.assertIn("[curve-phenotype]", text)
        self.assertIn("phenotype_1", text)
        self.assertIn("说明", text)


def _coverage_analysis(**extra) -> dict:
    analysis = {
        "metric": "val_loss",
        "n_runs": 6,
        "contrasts": [
            {
                "baseline": "mode=smelt",
                "variant": "mode=A",
                "delta": -0.30,
                "p_value": 0.001,
                "significant": True,
                "equivalent": False,
                "power_at_effect": 0.95,
                "confounded": False,
            }
        ],
        "hypothesis_alignment": {"n_checks": 1, "checks": [], "status_counts": {}, "refuted": []},
        "baseline_preregistration": {"ok": True, "mismatch": False, "declared_modes": ["smelt"]},
        "equivalence_margin_preregistration": {
            "status": "consistent",
            "current_margin": 0.01,
            "declared_values": [0.01],
        },
        "equivalence_margin": 0.01,
        "power_equivalence": [{"tost_p_value": 0.2}],
        "failure_rates": {"n_failed": 0, "n_runs": 6},
        "numerical_failures": {"runs": []},
        "duplicate_seed_cells": [],
        "deterministic_conflict_cells": [],
    }
    analysis.update(extra)
    return analysis


def _coverage_dimension(coverage: dict, key: str) -> dict:
    for dimension in coverage["dimensions"]:
        if dimension["key"] == key:
            return dimension
    raise AssertionError(f"维度 {key} 不存在")


class CoverageDimensionTests(unittest.TestCase):
    def test_dimensions_default_to_minor_missing(self):
        coverage = analysis_plan_coverage(_coverage_analysis())
        for key in ("effect_calibration", "curve_phenotypes"):
            dimension = _coverage_dimension(coverage, key)
            self.assertEqual(dimension["status"], "missing")
            self.assertEqual(dimension["severity"], "minor")
            self.assertTrue(dimension["remedy"])

    def test_missing_minor_gaps_do_not_downgrade_conclusion(self):
        coverage = analysis_plan_coverage(_coverage_analysis())
        self.assertEqual(coverage["conclusion_strength"], "supportive")

    def test_enabled_and_available_is_applied(self):
        analysis = _coverage_analysis(
            effect_size_calibration={
                "available": True,
                "domain": {"source": "historical_reports", "n_effects": 5},
                "contrasts": [{"label": "a→b"}],
            },
            curve_phenotype={
                "available": True,
                "n_clustered": 4,
                "clusters": [
                    {"label": "phenotype_1", "n_runs": 2},
                    {"label": "phenotype_2", "n_runs": 2},
                ],
            },
        )
        coverage = analysis_plan_coverage(
            analysis,
            enabled_extensions={
                "effect_size_calibration": True,
                "curve_phenotypes": True,
            },
        )
        self.assertEqual(
            _coverage_dimension(coverage, "effect_calibration")["status"],
            "applied",
        )
        self.assertEqual(
            _coverage_dimension(coverage, "curve_phenotypes")["status"],
            "applied",
        )

    def test_enabled_but_unavailable_is_not_evaluable(self):
        analysis = _coverage_analysis(
            effect_size_calibration={"available": False, "reason": "条目不足"},
            curve_phenotype={"available": False, "reason": "曲线不足"},
        )
        coverage = analysis_plan_coverage(
            analysis,
            enabled_extensions={
                "effect_size_calibration": True,
                "curve_phenotypes": True,
            },
        )
        self.assertEqual(
            _coverage_dimension(coverage, "effect_calibration")["status"],
            "not_evaluable",
        )
        self.assertEqual(
            _coverage_dimension(coverage, "curve_phenotypes")["status"],
            "not_evaluable",
        )


class MethodologyCliWiringTests(unittest.TestCase):
    def test_new_flags_require_compare(self):
        root = Path(__file__).resolve().parents[1]
        for flag in (
            "--effect-size-calibration",
            "--curve-phenotype",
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

    def test_calibration_from_requires_calibration(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "experiment.py", "--effect-size-calibration-from", "x.json"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--effect-size-calibration", result.stderr)

    def test_help_exposes_new_flags(self):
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
            "--effect-size-calibration",
            "--effect-size-calibration-from",
            "--curve-phenotype",
            "--curve-phenotype-threshold",
            "--curve-phenotype-grid",
            "--curve-phenotype-band",
        ):
            self.assertIn(flag, result.stdout)


class MethodologyReportIntegrationTests(unittest.TestCase):
    def _full_analysis(self) -> dict:
        return {
            "metric": "val_loss",
            "contrasts": [_contrast(hedges_g=-0.3)],
            "effect_size_calibration": {
                "schema": EFFECT_CALIBRATION_SCHEMA,
                "available": True,
                "domain": {
                    "source": "historical_reports",
                    "n_effects": 5,
                    "abs_g_quantiles": {
                        "p25": 0.08,
                        "p50": 0.12,
                        "p75": 0.2,
                        "p90": 0.3,
                    },
                },
                "cohen_thresholds": [
                    {"name": "small", "g": 0.2, "percentile_in_domain": 0.75},
                    {"name": "medium", "g": 0.5, "percentile_in_domain": 1.0},
                    {"name": "large", "g": 0.8, "percentile_in_domain": 1.0},
                ],
                "contrasts": [
                    {
                        "label": "mode=smelt→mode=A",
                        "hedges_g": -0.3,
                        "percentile_in_domain": 0.9,
                        "domain_verdict": "domain_large",
                        "cohen_label": "small",
                    }
                ],
                "unreadable_sources": [],
                "note": "领域校准说明",
            },
            "curve_phenotype": {
                "schema": CURVE_PHENOTYPE_SCHEMA,
                "available": True,
                "metric": "val_loss",
                "grid_points": 64,
                "cut_fraction": 0.5,
                "dtw_band": 6,
                "n_clustered": 4,
                "clusters": [
                    {
                        "label": "phenotype_1",
                        "n_runs": 2,
                        "members": [
                            {"run": "early_a", "mode": "B", "seed": 41},
                            {"run": "early_b", "mode": "smelt", "seed": 43},
                        ],
                        "mode_counts": {"B": 1, "smelt": 1},
                        "shape": {"label": "early_drop", "early_drop_share": 0.7},
                    }
                ],
                "advisories": [],
                "excluded": [],
                "note": "表型聚类说明",
            },
        }

    def test_markdown_contains_new_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, self._full_analysis())
            text = path.read_text(encoding="utf-8")
        for heading in (
            "## 效应量领域校准",
            "## 收敛表型聚类（DTW）",
        ):
            self.assertIn(heading, text)
        self.assertIn("domain_large", text)
        self.assertIn("early_drop", text)

    def test_markdown_reports_unavailable(self):
        analysis = self._full_analysis()
        analysis["effect_size_calibration"] = {
            "available": False,
            "reason": "条目不足",
        }
        analysis["curve_phenotype"] = {
            "available": False,
            "reason": "曲线不足",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, analysis)
            text = path.read_text(encoding="utf-8")
        self.assertIn("条目不足", text)
        self.assertIn("曲线不足", text)

    def test_json_report_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison_analysis.json"
            experiment.write_comparison_report_file(path, self._full_analysis())
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("effect_size_calibration", payload)
        self.assertIn("curve_phenotype", payload)

    def test_csv_has_calibration_columns(self):
        import csv

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contrasts.csv"
            experiment.write_comparison_csv_files(path, self._full_analysis())
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        for column in (
            "effect_g_percentile_in_domain",
            "effect_domain_verdict",
            "effect_cohen_label",
        ):
            self.assertIn(column, rows[0])
        filled = [row for row in rows if row.get("effect_domain_verdict")]
        self.assertTrue(filled)


if __name__ == "__main__":
    unittest.main()
