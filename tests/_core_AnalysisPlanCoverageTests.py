"""分析计划覆盖审计与结果分析扩展的回归测试。

覆盖本轮接入 ``--compare`` 的结果分析方法学能力：

- **分析计划覆盖**（``analysis_plan_coverage``）：各方法学维度的
  状态/严重度分级、结论强度（confirmatory/supportive/exploratory）、
  补救动作清单；缺预注册、缺盲分析、方向与预注册相反等情形必须
  被显式标出，不能默认「方法学齐备」；
- **序贯检验**（``compute_sequential_boundaries`` /
  ``run_sequential_analysis``）：精确群体序贯标定（递归数值积分）
  保证 K 次查看下 FWER 恰好 = alpha（比 union bound 更紧）；
  「看到显著就停」必须被检出；
- **负对照**（``run_negative_controls``）：标签置换零分布 + 参数/
  置换检验逐对比一致性核对；
- **盲分析往返**（``apply_blind_analysis`` / ``unblind_and_record``）：
  匿名化后不留真实模式名，解盲后留下可审计的记录；
- **元分析 I² 口径**：I² 必须在 [0, 1] 且展示值不得 > 100%。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    ANALYSIS_COVERAGE_SCHEMA,
    analysis_plan_coverage,
    apply_blind_analysis,
    compute_sequential_boundaries,
    format_coverage_summary,
    run_meta_analysis,
    run_negative_controls,
    run_sequential_analysis,
    unblind_and_record,
)

experiment = _load_experiment()


def _contrast(
    baseline: str = "mode=smelt",
    variant: str = "mode=A",
    *,
    delta: float = -0.30,
    se: float = 0.1,
    p_value: float = 0.001,
    randomization_p_value: float = 0.002,
    **extra,
) -> dict:
    contrast = {
        "baseline": baseline,
        "variant": variant,
        "delta": delta,
        "se": se,
        "df": 5.0,
        "p_value": p_value,
        "p_value_holm": p_value,
        "randomization_p_value": randomization_p_value,
        "paired_seeds": [41, 42, 43, 44, 45, 46],
        "significant": p_value <= 0.05,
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
        "hypothesis_checks": [],
    }
    analysis.update(extra)
    return analysis


def _dimension(coverage: dict, key: str) -> dict:
    for dimension in coverage["dimensions"]:
        if dimension["key"] == key:
            return dimension
    raise AssertionError(f"dimension {key} not found")


class AnalysisPlanCoverageTests(unittest.TestCase):
    def test_public_star_import_exports_resolve(self):
        from exp import analysis

        namespace = {}
        exec("from exp.analysis import *", namespace)
        for name in analysis.__all__:
            self.assertIn(name, namespace)
            self.assertTrue(hasattr(analysis, name))

    def test_schema_and_dimension_inventory(self):
        coverage = analysis_plan_coverage(_analysis())
        self.assertEqual(coverage["schema"], ANALYSIS_COVERAGE_SCHEMA)
        keys = [dimension["key"] for dimension in coverage["dimensions"]]
        self.assertEqual(len(keys), len(set(keys)))
        for expected in (
            "preregistration",
            "hypothesis_alignment",
            "baseline_selection",
            "equivalence_margin",
            "controlled_variables",
            "provenance",
            "multiplicity",
            "equivalence_testing",
            "power",
            "blinding",
            "negative_controls",
            "sequential_correction",
            "meta_analysis",
            "null_results",
            "run_integrity",
        ):
            self.assertIn(expected, keys)

    def test_missing_preregistration_and_blinding_are_major_gaps(self):
        coverage = analysis_plan_coverage(_analysis())
        self.assertEqual(
            _dimension(coverage, "preregistration")["status"],
            "missing",
        )
        self.assertEqual(
            _dimension(coverage, "preregistration")["severity"],
            "major",
        )
        self.assertEqual(_dimension(coverage, "blinding")["status"], "missing")
        # 缺预注册 + 缺盲分析 → 结论不能算确证性。
        self.assertEqual(coverage["conclusion_strength"], "supportive")
        self.assertGreater(coverage["n_gaps"], 0)
        titles = {item["title"] for item in coverage["action_items"]}
        self.assertTrue(titles)

    def test_blocking_gap_downgrades_to_exploratory(self):
        analysis = _analysis()
        coverage = analysis_plan_coverage(
            analysis,
            preregistration_coverage={
                "ok": False,
                "errors": ["缺 mode=smelt 的种子 42"],
            },
        )
        self.assertEqual(
            _dimension(coverage, "preregistration")["severity"],
            "blocking",
        )
        self.assertEqual(coverage["conclusion_strength"], "exploratory")

    def test_preregistration_ok_is_applied(self):
        coverage = analysis_plan_coverage(
            _analysis(),
            preregistration_coverage={"ok": True, "errors": []},
        )
        dimension = _dimension(coverage, "preregistration")
        self.assertEqual(dimension["status"], "applied")
        self.assertEqual(dimension["severity"], "info")

    def test_hypothesis_direction_mismatch_is_reported(self):
        analysis = _analysis(
            hypothesis_alignment={
                "metric": "val_loss",
                "n_checks": 1,
                "checks": [
                    {
                        "baseline": "mode=smelt",
                        "variant": "mode=A",
                        "status": "refuted",
                    }
                ],
                "status_counts": {"refuted": 1},
                "refuted": ["mode=A→mode=B（Δ=+0.2000，预期 decrease）"],
            }
        )
        coverage = analysis_plan_coverage(analysis)
        dimension = _dimension(coverage, "hypothesis_alignment")
        self.assertEqual(dimension["status"], "partial")
        self.assertEqual(dimension["severity"], "major")

    def test_aligned_hypothesis_is_applied(self):
        analysis = _analysis(
            hypothesis_alignment={
                "metric": "val_loss",
                "n_checks": 1,
                "checks": [{"status": "supported"}],
                "status_counts": {"supported": 1},
                "refuted": [],
            }
        )
        coverage = analysis_plan_coverage(analysis)
        dimension = _dimension(coverage, "hypothesis_alignment")
        self.assertEqual(dimension["status"], "applied")

    def test_null_results_are_counted(self):
        analysis = _analysis(
            contrasts=[
                _contrast(
                    p_value=0.4,
                    randomization_p_value=0.4,
                    significant=False,
                    power_at_effect=0.3,
                )
            ]
        )
        coverage = analysis_plan_coverage(analysis)
        dimension = _dimension(coverage, "null_results")
        self.assertEqual(dimension["status"], "applied")
        self.assertEqual(dimension["evidence"]["n_null_results"], 1)

    def test_format_summary_mentions_conclusion_strength(self):
        coverage = analysis_plan_coverage(_analysis())
        text = "\n".join(format_coverage_summary(coverage))
        self.assertIn("结论强度=", text)
        self.assertIn("分析计划覆盖", text)


class SequentialAnalysisTests(unittest.TestCase):
    def test_exact_calibration_attains_target_family_wise_error(self):
        import math

        from exp.analysis import crossing_probability

        for looks in (2, 4, 6):
            boundaries = compute_sequential_boundaries(looks)
            self.assertEqual(len(boundaries), looks)
            fractions = [entry["information_fraction"] for entry in boundaries]
            critical_z = [entry["critical_z"] for entry in boundaries]
            # 精确标定：联合越界概率（递归积分）恰好 = alpha。
            self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)
            # Bonferroni 不等式：各次查看边际越界概率之和 ≥ 联合概率。
            marginal_sum = sum(
                math.erfc(entry["critical_z"] / math.sqrt(2.0)) for entry in boundaries
            )
            self.assertGreaterEqual(marginal_sum, 0.05 - 1e-12)

    def test_obrien_fleming_is_more_conservative_early(self):
        boundaries = compute_sequential_boundaries(6, shape="obrien_fleming")
        # 早期查看更保守：临界 z 更大、临界 p 更小。
        self.assertGreater(boundaries[0]["critical_z"], boundaries[-1]["critical_z"])
        self.assertLess(boundaries[0]["critical_p"], boundaries[-1]["critical_p"])

    def test_pocock_boundary_is_flat_before_calibration(self):
        boundaries = compute_sequential_boundaries(6, shape="pocock")
        critical = [entry["critical_z"] for entry in boundaries]
        # 标定前形状是常数（标定只做整体缩放）。
        self.assertAlmostEqual(critical[0], critical[-1], delta=1e-9)

    def test_repeated_looking_flips_significance(self):
        # p=0.045：未校正时显著、Bonferroni 与精确序贯边界下都不显著。
        # （精确标定的末期边界比 union bound 更紧；p=0.03 在 OBF K=5
        # 的精确边界下仍显著，因此用更贴近边界的 p 值检验翻转。）
        contrasts = [_contrast(p_value=0.045)]
        report = run_sequential_analysis(contrasts, n_looks=5)
        self.assertEqual(report["n_looks"], 5)
        entry = report["entries"][0]
        self.assertTrue(entry["significant_unchanged"])
        self.assertFalse(entry["significant_bonferroni"])
        self.assertFalse(entry["significant_boundary"])
        self.assertEqual(entry["verdict"], "significant_only_without_correction")
        self.assertEqual(report["n_significance_changed"], 1)

    def test_single_look_keeps_significance(self):
        contrasts = [_contrast(p_value=0.001)]
        report = run_sequential_analysis(contrasts, n_looks=2)
        entry = report["entries"][0]
        self.assertTrue(entry["significant_bonferroni"])
        self.assertEqual(entry["verdict"], "significant_under_all_corrections")
        self.assertEqual(report["n_significance_changed"], 0)

    def test_n_looks_defaults_to_seed_count(self):
        contrasts = [_contrast()]
        report = run_sequential_analysis(contrasts)
        self.assertEqual(report["n_looks"], 6)


class NegativeControlTests(unittest.TestCase):
    def _rows(self):
        rows = []
        for mode, offset in (("smelt", 0.0), ("A", -0.4)):
            for seed in (41, 42, 43, 44, 45, 46):
                rows.append(
                    {
                        "run": f"{mode}{seed}",
                        "mode": mode,
                        "seed": seed,
                        "val_loss": 3.0 + offset + (seed % 3) * 0.05,
                    }
                )
        return rows

    def test_permutation_null_and_parametric_agreement(self):
        report = run_negative_controls(
            self._rows(),
            [_contrast()],
            metric="val_loss",
            n_permutations=200,
        )
        self.assertTrue(report["available"])
        self.assertEqual(report["n_contrasts_checked"], 1)
        self.assertEqual(report["n_significance_disagreements"], 0)
        self.assertEqual(report["verdict"], "consistent")
        self.assertIsNotNone(report["global_p_value"])

    def test_disagreement_is_flagged(self):
        # 参数检验显著、置换检验不显著 → 显著性判定不一致。
        report = run_negative_controls(
            self._rows(),
            [_contrast(p_value=0.001, randomization_p_value=0.4)],
            metric="val_loss",
            n_permutations=100,
        )
        self.assertEqual(report["n_significance_disagreements"], 1)
        self.assertEqual(report["verdict"], "discrepant")
        self.assertTrue(report["advisories"])

    def test_missing_randomization_p_value_is_skipped(self):
        contrast = _contrast()
        contrast.pop("randomization_p_value")
        report = run_negative_controls(
            self._rows(), [contrast], metric="val_loss", n_permutations=50
        )
        self.assertEqual(report["n_contrasts_checked"], 0)


class MetaAnalysisExtensionTests(unittest.TestCase):
    def test_meta_analysis_reports_heterogeneity(self):
        contrasts = [
            _contrast(variant="mode=A", delta=-0.30, se=0.1),
            _contrast(variant="mode=B", delta=-0.20, se=0.12),
            _contrast(variant="mode=C", delta=-0.40, se=0.08),
        ]
        payload = run_meta_analysis(contrasts)
        self.assertTrue(payload["available"])
        result = payload["result"]
        self.assertEqual(result["k"], 3)
        heterogeneity = result["heterogeneity"]
        # I² 是比例：必须在 [0, 1]，展示值不得 > 100%。
        self.assertGreaterEqual(heterogeneity["i_squared"], 0.0)
        self.assertLessEqual(heterogeneity["i_squared"], 1.0)
        self.assertIn("I²=", payload["summary"])

    def test_insufficient_suites_is_reported_not_raised(self):
        payload = run_meta_analysis([_contrast()])
        self.assertFalse(payload["available"])
        self.assertTrue(payload["reason"])

    def test_zero_standard_error_contrast_is_excluded(self):
        contrasts = [
            _contrast(variant="mode=A", delta=-0.30, se=0.1),
            _contrast(variant="mode=B", delta=-0.20, se=0.0),
            _contrast(variant="mode=C", delta=-0.10, se=0.05),
        ]
        payload = run_meta_analysis(contrasts)
        self.assertTrue(payload["available"])
        self.assertEqual(payload["result"]["k"], 2)
        self.assertTrue(payload["excluded"])


class BlindingRoundTripTests(unittest.TestCase):
    def _run_dir(self, root: Path, name: str, mode: str) -> Path:
        run_dir = root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({"args": {"mode": mode}}), encoding="utf-8")
        return run_dir

    def test_blind_then_unblind_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._run_dir(root, "a", "A")
            mapping_path = root / "mapping.json"
            experiment.blind_analysis_plan([str(run_dir)], mapping_path)
            rows = [
                {
                    "run": str(run_dir),
                    "mode": "A",
                    "seed": 42,
                    "val_loss": 2.0,
                }
            ]
            blinded = apply_blind_analysis(rows, mapping_path)
            self.assertNotEqual(blinded[0]["mode"], "A")
            self.assertEqual(rows[0]["mode"], "A")

            with contextlib.redirect_stdout(io.StringIO()):
                record = unblind_and_record(
                    mapping_path,
                    analyst="alice",
                    conclusion="RQ1 定稿",
                )
            self.assertEqual(record["analyst"], "alice")
            self.assertTrue(record["conclusion"])
            reloaded = experiment.load_blind_mapping(mapping_path)
            self.assertEqual(len(reloaded["unblindings"]), 1)

    def test_basename_rows_are_matched_via_path(self):
        # compare_runs 写入的 run 只是目录名，映射记录的是完整路径：
        # 两种写法必须能对上，否则 --compare --blind-analysis 直接报
        # 「不在盲分析映射中」。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._run_dir(root, "a", "A")
            mapping_path = root / "mapping.json"
            experiment.blind_analysis_plan([str(run_dir)], mapping_path)
            rows = [
                {
                    "run": run_dir.name,
                    "path": str(run_dir),
                    "mode": "A",
                    "seed": 42,
                    "val_loss": 2.0,
                }
            ]
            blinded = apply_blind_analysis(rows, mapping_path)
            self.assertNotEqual(blinded[0]["mode"], "A")
            self.assertTrue(blinded[0]["blinding"]["enabled"])

    def test_relative_mapping_path_is_matched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._run_dir(root, "a", "A")
            mapping_path = root / "mapping.json"
            experiment.blind_analysis_plan([str(run_dir)], mapping_path)
            rows = [
                {
                    "run": "a",
                    "path": str(run_dir),
                    "mode": "A",
                    "seed": 42,
                    "val_loss": 2.0,
                }
            ]
            blinded = apply_blind_analysis(rows, mapping_path)
            self.assertTrue(blinded[0]["blinding"]["enabled"])

    def test_unmapped_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._run_dir(root, "a", "A")
            mapping_path = root / "mapping.json"
            experiment.blind_analysis_plan([str(run_dir)], mapping_path)
            with self.assertRaises(ValueError):
                apply_blind_analysis(
                    [{"run": "/unmapped/run", "mode": "B"}],
                    mapping_path,
                )


class ReportIntegrationTests(unittest.TestCase):
    def _full_analysis(self) -> dict:
        analysis = _analysis(
            contrasts=[
                _contrast(variant="mode=A"),
                _contrast(
                    variant="mode=B",
                    p_value=0.4,
                    randomization_p_value=0.45,
                    significant=False,
                    power_at_effect=0.3,
                ),
            ],
            sequential_analysis=run_sequential_analysis([_contrast(variant="mode=A")], n_looks=4),
            negative_controls=run_negative_controls(
                [
                    {
                        "run": "smelt41",
                        "mode": "smelt",
                        "seed": 41,
                        "val_loss": 3.0,
                    },
                    {
                        "run": "A41",
                        "mode": "A",
                        "seed": 41,
                        "val_loss": 2.5,
                    },
                ],
                [_contrast(variant="mode=A")],
                metric="val_loss",
                n_permutations=50,
            ),
        )
        analysis["analysis_plan_coverage"] = analysis_plan_coverage(analysis)
        return analysis

    def test_markdown_contains_new_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, self._full_analysis())
            text = path.read_text(encoding="utf-8")
        for heading in (
            "## 分析计划覆盖",
            "## 序贯检验（α 花费校正）",
            "## 负对照",
            "## 零结果显性登记",
        ):
            self.assertIn(heading, text)

    def test_markdown_lists_null_result_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            experiment.write_comparison_report_markdown(path, self._full_analysis())
            text = path.read_text(encoding="utf-8")
        self.assertIn("underpowered", text)

    def test_csv_has_sequential_columns(self):
        import csv

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contrasts.csv"
            experiment.write_comparison_csv_files(path, self._full_analysis())
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        for column in (
            "p_value_sequential",
            "p_value_sequential_bonferroni",
            "significant_sequential_boundary",
            "sequential_verdict",
        ):
            self.assertIn(column, rows[0])
        filled = [row for row in rows if row.get("sequential_verdict")]
        self.assertTrue(filled)


class CliWiringTests(unittest.TestCase):
    def test_new_flags_require_compare(self):
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        for flag in (
            "--meta-analysis",
            "--sequential-testing",
            "--negative-controls",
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

    def test_help_exposes_new_flags(self):
        import subprocess
        import sys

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
            "--meta-analysis",
            "--blind-analysis",
            "--unblind-with",
            "--sequential-testing",
            "--sequential-looks",
            "--sequential-boundary",
            "--negative-controls",
            "--negative-control-permutations",
        ):
            self.assertIn(flag, result.stdout)
