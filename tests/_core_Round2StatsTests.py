"""Round 2 统计/置换/BF10/裁决修复回归测试（2026-12-29）。

覆盖：
- ``_paired_sign_flip_test``：fsum + 2 的幂缩放 + ulp 紧容差；抵消残差
  不再被朴素求和吃掉，结果不依赖种子排列顺序；
- ``restricted_permutation``：精确/蒙特卡洛分支共用紧容差，
  ``[1,-1,1e-12,1e-12]`` 为 0.75 而非 1.0；
- BF10 两处路径（``run_bayesian_analysis.max_bf10`` 与
  ``_attach_bayesian_contrast_to_record``）有限饱和、严格 JSON 可序列化；
- ``_result_verdict`` / ``_card_verdict``：显著但依赖分布假设或脆弱性
  不可评估时不得判为稳健显著/supported；
- ``_hierarchical_fwer`` 探索层过滤 NaN/字符串/越界 p，严格 JSON 通过。
"""

from __future__ import annotations

import json
import math
import unittest

from tests._core_support import _load_experiment

experiment = _load_experiment()


class PairedSignFlipCancellationTests(unittest.TestCase):
    """``_paired_sign_flip_test``：抵消残差、顺序不变性与既有边界。"""

    def test_order_invariance_and_exact_p_for_cancelling_residuals(self):
        first = experiment._paired_sign_flip_test([1.0, 1e-16, 1e-16, -1.0])
        second = experiment._paired_sign_flip_test([1.0, -1.0, 1e-16, 1e-16])
        for result in (first, second):
            self.assertEqual(result["method"], "exact")
            self.assertEqual(result["p_value"], 0.75)
            # 精确残差 = 2×1e-16 / 4 = 5e-17；不能被朴素求和吃掉变成 0。
            self.assertAlmostEqual(result["effect"], 5e-17, delta=1e-25)
            json.dumps(result, allow_nan=False)

    def test_existing_sign_flip_p_values_stay_exact(self):
        cases = [
            ([1.0, 1e-16, -1.0], 1.0),
            ([1.0, -1.0, 1e-12, 1e-12], 0.75),
            ([1.0, -1.0, 1e-12, 3e-12], 0.75),
            ([1e-15, 1e-15, 1e-15, 1e-15], 0.125),
            ([1e-300, 2e-300, 3e-300], 0.25),
            ([1e308, 1e308, 1e308], 0.25),
            ([0.0, 0.0, 0.0], 1.0),
        ]
        for values, expected in cases:
            with self.subTest(values=values):
                result = experiment._paired_sign_flip_test(values)
                self.assertEqual(result["method"], "exact")
                self.assertEqual(result["p_value"], expected)
                self.assertTrue(math.isfinite(result["effect"]))
                json.dumps(result, allow_nan=False)

    def test_monte_carlo_branch_is_deterministic_and_order_independent_p(self):
        # 13 个差值触发 MC 分支；同一输入重复调用逐位一致，且有限。
        values = [1.0, 1e-16, 1e-16, -1.0, 0.5, -0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4, 0.5]
        first = experiment._paired_sign_flip_test(values)
        second = experiment._paired_sign_flip_test(values)
        self.assertEqual(first["method"], "monte_carlo")
        self.assertEqual(first["p_value"], second["p_value"])
        self.assertTrue(math.isfinite(first["effect"]))
        json.dumps(first, allow_nan=False)


class RestrictedPermutationTightToleranceTests(unittest.TestCase):
    """受限置换：抵消残差按精确枚举判读，不再按 Σ|delta| 放宽。"""

    def test_exact_branch_cancellation_and_scale_cases(self):
        from exp.analysis.restricted_permutation import _exact_sign_flip_p_value

        cases = [
            ([1.0, 1e-16, -1.0], 1.0),
            ([1.0, 1e-16, 1e-16, -1.0], 0.75),
            ([1.0, -1.0, 1e-12, 1e-12], 0.75),
            ([1.0, -1.0, 1e-12, 3e-12], 0.75),
            ([1e-15, 1e-15, 1e-15, 1e-15], 0.125),
            ([1e-300, 2e-300, 3e-300], 0.25),
            ([1e308, 1e308, 1e308], 0.25),
            ([0.0, 0.0, 0.0], 1.0),
        ]
        for values, expected in cases:
            with self.subTest(values=values):
                p_value, total = _exact_sign_flip_p_value(values)
                self.assertEqual(total, 1 << len(values))
                self.assertEqual(p_value, expected)

    def test_monte_carlo_branch_does_not_use_sum_abs_tolerance(self):
        from exp.analysis.restricted_permutation import (
            _exact_sign_flip_p_value,
            _monte_carlo_sign_flip_p_value,
        )

        values = [1.0, -1.0, 1e-12, 1e-12]
        exact_p, _total = _exact_sign_flip_p_value(values)
        self.assertEqual(exact_p, 0.75)
        mc_p, draws = _monte_carlo_sign_flip_p_value(values, n_permutations=2000, seed=7)
        self.assertEqual(draws, 2000)
        # 旧实现容差 2e-12 ≥ observed，MC 会把所有抽样计为达到观测值 → p=1.0。
        self.assertGreater(mc_p, 0.6)
        self.assertLess(mc_p, 0.9)

    def test_paired_null_reports_observed_mean_without_overflow(self):
        from exp.analysis.restricted_permutation import paired_sign_flip_null

        rows = [
            {"mode": "base", "seed": 1, "val_loss": 0.0},
            {"mode": "var", "seed": 1, "val_loss": 0.25},
            {"mode": "base", "seed": 2, "val_loss": 0.0},
            {"mode": "var", "seed": 2, "val_loss": 0.25},
        ]
        contrast = {"baseline": "mode=base", "variant": "mode=var", "p_value": 0.01}
        report = paired_sign_flip_null(rows, [contrast], metric="val_loss")
        self.assertTrue(report["available"])
        self.assertAlmostEqual(report["entries"][0]["observed_mean_delta"], 0.25)
        json.dumps(report, allow_nan=False)


class BayesianFiniteSaturationTests(unittest.TestCase):
    """BF10 线性尺度溢出必须有限饱和且严格 JSON 可序列化。"""

    @staticmethod
    def _saturating_contrast() -> dict[str, object]:
        return {
            "test": "paired_t",
            "t": 100.0,
            "df": 1000.0,
            "n_pairs": 6.0,
            "baseline": "base",
            "variant": "smelt",
            "delta": 1.0,
        }

    def test_run_bayesian_analysis_saturates_max_bf10(self):
        from exp.analysis.bayesian import format_bayesian_summary, run_bayesian_analysis

        report = run_bayesian_analysis([self._saturating_contrast()])
        self.assertTrue(report["available"])
        self.assertTrue(report["max_bf10_saturated"])
        self.assertTrue(math.isfinite(report["max_bf10"]))
        self.assertAlmostEqual(math.log(report["max_bf10"]), 709.0, places=9)
        self.assertTrue(math.isfinite(report["entries"][0]["bayes_factor_10"]))
        json.dumps(report, allow_nan=False)
        max_line = next(line for line in format_bayesian_summary(report) if "最大 BF10" in line)
        self.assertIn("已饱和", max_line)
        self.assertNotIn("inf", max_line)

    def test_run_bayesian_analysis_normal_case_unsaturated(self):
        from exp.analysis.bayesian import run_bayesian_analysis

        report = run_bayesian_analysis(
            [
                {
                    "test": "paired_t",
                    "t": 6.0,
                    "df": 9.0,
                    "n_pairs": 10.0,
                    "baseline": "base",
                    "variant": "smelt",
                    "delta": 0.1,
                }
            ]
        )
        self.assertTrue(report["available"])
        self.assertFalse(report["max_bf10_saturated"])
        self.assertTrue(math.isfinite(report["max_bf10"]))
        json.dumps(report, allow_nan=False)

    def test_legacy_bayes_factor_path_saturates_instead_of_inf(self):
        record: dict[str, object] = {}
        experiment._attach_bayesian_contrast_to_record(record, 1.0, 1e-12)
        self.assertTrue(math.isfinite(record["bayes_factor"]))
        self.assertTrue(record["bayes_factor_saturated"])
        self.assertAlmostEqual(math.log(record["bayes_factor"]), 709.0, places=9)
        json.dumps(record, allow_nan=False)

        # z=30（log BF=450）：旧阈值 z²<700 会写 inf，新口径应保留有限值。
        moderate: dict[str, object] = {}
        experiment._attach_bayesian_contrast_to_record(moderate, 3.0, 0.1)
        self.assertTrue(math.isfinite(moderate["bayes_factor"]))
        self.assertFalse(moderate["bayes_factor_saturated"])
        expected_log = 0.5 * (3.0 / 0.1) ** 2
        self.assertAlmostEqual(math.log(moderate["bayes_factor"]), expected_log, places=6)
        json.dumps(moderate, allow_nan=False)


class VerdictAlignmentTests(unittest.TestCase):
    """result 裁决与结论卡在 assumption-dependent / fragility not_evaluable 上同口径。"""

    @staticmethod
    def _contrast(**overrides: object) -> dict[str, object]:
        contrast: dict[str, object] = {
            "baseline": "base",
            "variant": "smelt",
            "verdict": "improvement",
            "significant": True,
            "equivalent": False,
            "delta": -0.5,
            "power_at_effect": 0.95,
            "fragility": {"verdict": "stable"},
            "attrition_bounds": {"verdict": "complete_cases", "sign_robust": True},
            "randomization_significant": True,
            "significant_robust_possible": True,
            "equivalence_blocker": None,
        }
        contrast.update(overrides)
        return contrast

    def test_assumption_dependent_matches_card(self):
        contrast = self._contrast(randomization_significant=False)
        result = experiment._result_verdict(contrast)
        code, _text, _caveats = experiment._card_verdict(contrast)
        self.assertEqual(result["verdict"], "significant_assumption_dependent")
        self.assertEqual(code, "significant_assumption_dependent")
        self.assertTrue(any("符号翻转" in reason for reason in result["reasons"]))

    def test_assumption_dependent_priority_matches_card(self):
        # 结论卡在 assumption-dependent 之后才检查 regression；
        # result_verdict 必须按同一优先级，否则同一对比得到相反裁决。
        contrast = self._contrast(
            verdict="regression",
            randomization_significant=False,
            significant_robust_possible=True,
        )
        result = experiment._result_verdict(contrast)
        code, _text, _caveats = experiment._card_verdict(contrast)
        self.assertEqual(result["verdict"], "significant_assumption_dependent")
        self.assertEqual(code, "significant_assumption_dependent")

    def test_fragility_not_evaluable_is_not_robust_significant_or_supported(self):
        contrast = self._contrast(fragility={"verdict": "not_evaluable"})
        result = experiment._result_verdict(contrast)
        code, _text, caveats = experiment._card_verdict(contrast)
        self.assertEqual(result["verdict"], "significant_fragility_not_evaluable")
        self.assertEqual(result["action"], "add_seeds")
        self.assertEqual(code, "significant_fragility_not_evaluable")
        self.assertNotEqual(result["verdict"], "significant")
        self.assertNotEqual(code, "supported")
        self.assertTrue(any("脆弱性不可评估" in reason for reason in result["reasons"]))
        self.assertTrue(any("脆弱性不可评估" in caveat for caveat in caveats))

    def test_stable_robust_improvement_remains_supported(self):
        contrast = self._contrast(randomization_significant=True)
        result = experiment._result_verdict(contrast)
        code, _text, _caveats = experiment._card_verdict(contrast)
        self.assertEqual(result["verdict"], "significant")
        self.assertEqual(code, "supported")


class HierarchicalFwerInvalidPValueTests(unittest.TestCase):
    """``_hierarchical_fwer`` 各层都必须过滤损坏 p，且严格 JSON 可序列化。"""

    def test_exploratory_layer_filters_nan_string_out_of_range(self):
        report = experiment._hierarchical_fwer(
            [
                {"metric": "val_loss", "p_value": 0.01},
                {"metric": "val_ppl", "p_value": float("nan")},
                {"metric": "val_macro_f1", "p_value": "bad"},
                {"metric": "val_recall_macro", "p_value": 1.5},
                {"metric": "val_precision_macro", "p_value": -0.1},
            ],
            {
                "exploratory": [
                    "val_loss",
                    "val_ppl",
                    "val_macro_f1",
                    "val_recall_macro",
                    "val_precision_macro",
                ]
            },
        )
        self.assertEqual(report["hierarchy_level"], ["exploratory"] * 5)
        self.assertEqual(report["hierarchy_alpha"], [0.1] * 5)
        self.assertEqual(report["adjusted_p_values"][0], 0.01)
        for index in (1, 2, 3, 4):
            self.assertIsNone(report["adjusted_p_values"][index])
            self.assertIsNone(report["fdr_adjusted"][index])
            self.assertFalse(report["significant"][index])
        self.assertTrue(all(type(flag) is bool for flag in report["significant"]))
        json.dumps(report, allow_nan=False)

    def test_invalid_p_in_main_layer_keeps_metadata_and_json_safe(self):
        report = experiment._hierarchical_fwer(
            [
                {"metric": "val_loss", "p_value": 0.01, "hierarchy_level": "main"},
                {"metric": "val_loss", "p_value": float("nan"), "hierarchy_level": "main"},
            ],
            {"main": ["val_loss"]},
        )
        self.assertEqual(report["holm_adjusted"], [0.01, None])
        self.assertEqual(report["significant"], [True, False])
        self.assertEqual(report["hierarchy_level"], ["main", "main"])
        self.assertEqual(report["hierarchy_alpha"], [0.05, 0.05])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
