"""A4 审计修复回归测试（2026-12-29）。

覆盖：
- A4-1 ``_result_verdict`` 显著分支：显著回归判 ``significant_opposite_direction``、
  显著但 TOST 等价判 ``significant_but_equivalent``，且优先级与
  ``_card_verdict`` 一致（fragile/attrition 仍优先）；
- A4-2 ``meta_analyze``/``egger_regression_test``：只对已纳入研究做 Egger，
  缺效应/None 方差/混杂 dict/缺键均不抛 TypeError/KeyError；
- A4-3 家族 Bonferroni 同时区间的 ``family_size`` 纳入 randomization
  回退成员，与 Holm 家族规模一致；
- A4-4 ``_hierarchical_fwer``：``hierarchy`` 声明对未显式声明层级的
  contrast 生效、显式层级优先，返回原生 bool 且可严格 JSON 序列化；
- A1-12 ``_bayesian_contrast``：极大 log BF10 时 BF10 有限饱和、
  P(H1|D)=1.0、结果可严格 JSON 序列化；
- A4-5 零方差配对差值走随机化回退时脆弱性判 ``not_evaluable``，
  不再出现 ``stable`` 与 ``significance_survives_leave_one_out=False``
  自相矛盾；
- A4-6 ``suite_factor_error``：suite 未启用时（默认 --compare-factors
  含 mode/balance_coef）必须返回 None，不再让训练入口误报错误；
- A4-7 ``_fragility_summary`` 的所需等价界按 fragility 的家族 alpha 计算；
- A4-8 ``design_plan_consistency_error`` 遇非对象 config.json 不崩溃。
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

experiment = _load_experiment()


class FixA4ResultVerdictTests(unittest.TestCase):
    """A4-1：_result_verdict 显著分支补齐方向与等价性判定。"""

    def _contrast(self, **overrides):
        contrast = {
            "baseline": "base",
            "variant": "variant",
            "significant": True,
            "equivalent": False,
            "delta": -0.5,
            "power_at_effect": 0.95,
            "fragility": {"verdict": "stable"},
            "attrition_bounds": {"verdict": "complete_cases", "sign_robust": True},
            "equivalence_blocker": None,
        }
        contrast.update(overrides)
        return contrast

    def test_significant_regression_is_opposite_direction_even_if_underpowered(self):
        verdict = experiment._result_verdict(
            self._contrast(verdict="regression", power_at_effect=0.4)
        )
        self.assertEqual(verdict["verdict"], "significant_opposite_direction")
        self.assertTrue(
            any("方向与假设相反" in reason and "regression" in reason for reason in verdict["reasons"])
        )

    def test_significant_equivalent_is_flagged_before_underpowered(self):
        verdict = experiment._result_verdict(
            self._contrast(equivalent=True, power_at_effect=0.4)
        )
        self.assertEqual(verdict["verdict"], "significant_but_equivalent")
        self.assertTrue(any("等价界" in reason for reason in verdict["reasons"]))

    def test_regression_takes_priority_over_equivalence(self):
        verdict = experiment._result_verdict(
            self._contrast(verdict="regression", equivalent=True)
        )
        self.assertEqual(verdict["verdict"], "significant_opposite_direction")

    def test_fragile_and_attrition_keep_priority(self):
        fragile = experiment._result_verdict(
            self._contrast(
                verdict="regression",
                fragility={"verdict": "fragile", "fragile_by_deletion": True},
            )
        )
        self.assertEqual(fragile["verdict"], "inconclusive_fragile")
        attrition = experiment._result_verdict(
            self._contrast(
                verdict="regression",
                attrition_bounds={"verdict": "crosses_zero", "sign_robust": False},
            )
        )
        self.assertEqual(attrition["verdict"], "inconclusive_attrition")

    def test_normal_significant_improvement_remains_significant(self):
        verdict = experiment._result_verdict(self._contrast(verdict="improvement"))
        self.assertEqual(verdict["verdict"], "significant")

    def test_pipeline_significant_regression_is_labeled_opposite_direction(self):
        base = [1.00, 1.01, 0.99, 1.00, 1.02, 0.98]
        variant = [1.50, 1.53, 1.47, 1.51, 1.54, 1.49]
        rows = []
        for index, (base_value, variant_value) in enumerate(zip(base, variant, strict=True)):
            for mode, value in (("base", base_value), ("smelt", variant_value)):
                rows.append(
                    {
                        "run": f"{mode}-{index}",
                        "mode": mode,
                        "seed": 100 + index,
                        "val_loss": value,
                        "protocol": {
                            "comparison_family": "neural",
                            "data_sha256": "sha-a4",
                        },
                        "protocol_recorded_keys": ["data_sha256"],
                    }
                )
        contrasts = experiment.factor_contrasts(
            experiment.aggregate_runs(rows, ["mode"]),
            ["mode"],
            "val_loss",
            equivalence_margin=0.01,
        )
        self.assertEqual(len(contrasts), 1)
        self.assertEqual(contrasts[0]["verdict"], "regression")
        self.assertTrue(contrasts[0]["significant"])
        result = experiment._result_verdict(contrasts[0])
        self.assertEqual(result["verdict"], "significant_opposite_direction")

    def test_pipeline_significant_but_equivalent_improvement(self):
        base = [1.00, 1.01, 0.99, 1.00, 1.02, 0.98]
        variant = [0.95, 0.96, 0.94, 0.95, 0.97, 0.93]
        rows = []
        for index, (base_value, variant_value) in enumerate(zip(base, variant, strict=True)):
            for mode, value in (("base", base_value), ("smelt", variant_value)):
                rows.append(
                    {
                        "run": f"{mode}-{index}",
                        "mode": mode,
                        "seed": 100 + index,
                        "val_loss": value,
                        "protocol": {
                            "comparison_family": "neural",
                            "data_sha256": "sha-a4",
                        },
                        "protocol_recorded_keys": ["data_sha256"],
                    }
                )
        contrasts = experiment.factor_contrasts(
            experiment.aggregate_runs(rows, ["mode"]),
            ["mode"],
            "val_loss",
            equivalence_margin=0.10,
        )
        contrast = contrasts[0]
        self.assertEqual(contrast["verdict"], "improvement")
        self.assertTrue(contrast["significant"])
        self.assertTrue(contrast["equivalent"])
        result = experiment._result_verdict(contrast)
        self.assertEqual(result["verdict"], "significant_but_equivalent")


class FixA4MetaAnalyzeTests(unittest.TestCase):
    """A4-2：meta_analyze/Egger 只用纳入研究且容忍缺失输入。"""

    def test_missing_effect_dict_is_excluded_without_type_error(self):
        result = experiment.meta_analyze([-0.3, -0.2, {}], [0.01, 0.04, 0.09])
        self.assertTrue(result["available"])
        self.assertEqual(result["k"], 2)
        self.assertEqual(result["excluded"], [{"index": 3, "reason": "missing_effect"}])

    def test_none_variance_is_excluded_without_type_error(self):
        result = experiment.meta_analyze([-0.3, -0.2, -0.1], [0.01, 0.04, None])
        self.assertTrue(result["available"])
        self.assertEqual(result["k"], 2)
        self.assertEqual(result["excluded"], [{"index": 3, "reason": "missing_effect"}])

    def test_egger_uses_only_included_studies(self):
        result = experiment.meta_analyze(
            [-0.3, -0.2, -0.05, {}],
            [0.01, 0.04, 0.09, 0.16],
        )
        self.assertEqual(result["k"], 3)
        egger = result["egger"]
        self.assertEqual(egger["k"], 3)
        self.assertEqual(len(egger["studies"]), 3)
        self.assertTrue(all(study["effect"] is not None for study in egger["studies"]))

    def test_confounded_dict_is_excluded_from_meta_and_egger(self):
        result = experiment.meta_analyze(
            [
                {"delta": -0.3, "confounded": True},
                {"delta": -0.2},
                {"delta": -0.1},
                {"delta": -0.4},
            ],
            [0.01, 0.04, 0.09, 0.16],
        )
        self.assertEqual(result["k"], 3)
        self.assertEqual(result["excluded"], [{"index": 1, "reason": "confounded_contrast"}])
        self.assertEqual(result["egger"]["k"], 3)

    def test_egger_directly_tolerates_none_entries(self):
        result = experiment.egger_regression_test(
            [-0.3, None, -0.2, -0.05],
            [0.01, 0.04, 0.04, 0.09],
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["k"], 3)
        insufficient = experiment.egger_regression_test(
            [-0.3, None, -0.1],
            [0.01, 0.04, 0.09],
        )
        self.assertFalse(insufficient["available"])


class FixA4FamilyAdjustedIntervalTests(unittest.TestCase):
    """A4-3：同时区间 family_size 纳入 randomization 回退成员。"""

    def test_fallback_p_member_counts_in_family_size(self):
        c1 = {
            "baseline": "a",
            "variant": "b",
            "factor": "mode",
            "delta": 1.0,
            "se": 0.1,
            "df": 2.0,
            "p_value": None,
            "randomization_p_value": 0.25,
            "significant": False,
            "effect": 1.0,
        }
        c2 = {
            "baseline": "a",
            "variant": "c",
            "factor": "mode",
            "delta": 0.5,
            "se": 0.05,
            "df": 2.0,
            "p_value": 0.01,
            "significant": False,
            "effect": 0.5,
        }
        experiment._apply_multiple_comparison_correction([c1, c2])
        for contrast in (c1, c2):
            self.assertEqual(contrast["significance_family_size"], 2)
            self.assertEqual(contrast["ci_family_adjusted_family_size"], 2)
            self.assertAlmostEqual(contrast["ci_family_adjusted_alpha"], 0.025)

    def test_direct_helper_counts_fallback_p(self):
        fallback = {
            "effect": 1.0,
            "se": 0.1,
            "df": 2.0,
            "p_value": None,
            "randomization_p_value": 0.03,
            "significant": False,
        }
        parametric = {
            "effect": 0.5,
            "se": 0.05,
            "df": 2.0,
            "p_value": 0.01,
            "significant": True,
        }
        experiment._attach_family_adjusted_intervals([fallback, parametric])
        self.assertEqual(fallback["ci_family_adjusted_family_size"], 2)
        self.assertEqual(parametric["ci_family_adjusted_family_size"], 2)
        self.assertAlmostEqual(parametric["ci_family_adjusted_alpha"], 0.025)


class FixA4HierarchicalFwerTests(unittest.TestCase):
    """A4-4：hierarchy 参数生效且 significant 为原生 bool。"""

    def test_hierarchy_declaration_classifies_contrasts(self):
        report = experiment._hierarchical_fwer(
            [
                {"metric": "val_loss", "p_value": 0.01},
                {"metric": "val_macro_f1", "p_value": 0.02},
                {"metric": "val_ppl", "p_value": 0.05},
            ],
            {
                "main": ["val_loss"],
                "secondary": ["val_macro_f1"],
                "exploratory": ["val_ppl"],
            },
        )
        self.assertEqual(report["hierarchy_level"], ["main", "secondary", "exploratory"])
        self.assertEqual(report["hierarchy_alpha"], [0.05, 0.025, 0.10])
        self.assertEqual(report["significant"], [True, True, True])
        self.assertTrue(all(type(flag) is bool for flag in report["significant"]))
        self.assertEqual(report["holm_adjusted"][:2], [0.01, 0.02])
        self.assertAlmostEqual(report["fdr_adjusted"][2], 0.05)
        json.dumps(report, allow_nan=False)

    def test_explicit_hierarchy_level_overrides_declaration(self):
        report = experiment._hierarchical_fwer(
            [{"metric": "val_loss", "p_value": 0.01, "hierarchy_level": "secondary"}],
            {"main": ["val_loss"]},
        )
        self.assertEqual(report["hierarchy_level"], ["secondary"])
        self.assertEqual(report["hierarchy_alpha"], [0.025])

    def test_hierarchy_matches_label_and_baseline_variant(self):
        report = experiment._hierarchical_fwer(
            [
                {"baseline": "A", "variant": "B", "p_value": 0.01},
                {"label": "RQ1_val_loss", "p_value": 0.02},
            ],
            {"main": ["A→B", "RQ1_val_loss"]},
        )
        self.assertEqual(report["hierarchy_level"], ["main", "main"])
        # p=[0.01, 0.02]，m=2：Holm 校正后 [0.02, 0.02]。
        self.assertEqual(report["holm_adjusted"], [0.02, 0.02])

    def test_unknown_explicit_level_falls_back_to_exploratory(self):
        report = experiment._hierarchical_fwer(
            [{"metric": "val_loss", "p_value": 0.01, "hierarchy_level": "other"}],
            {"main": ["val_loss"]},
        )
        self.assertEqual(report["hierarchy_level"], ["exploratory"])


class FixA4BayesianSaturationTests(unittest.TestCase):
    """A1-12：_bayesian_contrast 的 exp 溢出保护。"""

    def test_large_log_bf_is_saturated_and_json_safe(self):
        contrast = {
            "test": "paired_t",
            "t": 100.0,
            "df": 1000.0,
            "n_pairs": 6.0,
            "baseline": "base",
            "variant": "smelt",
            "delta": 1.0,
        }
        entry = experiment._bayesian_contrast(contrast)
        self.assertTrue(entry["available"])
        self.assertGreater(entry["log_bayes_factor_10"], 709.0)
        self.assertTrue(math.isfinite(entry["bayes_factor_10"]))
        self.assertAlmostEqual(entry["bayes_factor_10"], math.exp(709.0))
        self.assertEqual(entry["posterior_prob_alternative"], 1.0)
        json.dumps(entry, allow_nan=False)

    def test_normal_case_posterior_prob_stays_between_zero_and_one(self):
        entry = experiment._bayesian_contrast(
            {
                "test": "paired_t",
                "t": 10.0,
                "df": 5.0,
                "n_pairs": 6.0,
                "baseline": "base",
                "variant": "smelt",
                "delta": 1.0,
            }
        )
        self.assertTrue(entry["available"])
        bf10 = entry["bayes_factor_10"]
        prob = entry["posterior_prob_alternative"]
        self.assertTrue(0.0 < prob < 1.0)
        self.assertAlmostEqual(prob, bf10 / (1.0 + bf10))


class FixA4SuiteFactorErrorTests(unittest.TestCase):
    """A4-6：suite 未启用时不得返回错误/警告字符串（返回值会被当作硬错误）。"""

    def test_no_suite_flags_returns_none(self):
        self.assertIsNone(
            experiment.suite_factor_error(["mode", "balance_coef"], None, False)
        )
        self.assertIsNone(experiment.suite_factor_error(["mode"], None, False))
        self.assertIsNone(experiment.suite_factor_error(["seed"], None, False))

    def test_enabled_suite_still_reports_missing_axis(self):
        error = experiment.suite_factor_error(["mode", "seed"], None, True)
        self.assertIsNotNone(error)
        self.assertIn("balance_coef", error)
        modes_error = experiment.suite_factor_error(["seed"], ["A", "B"], False)
        self.assertIsNotNone(modes_error)
        self.assertIn("mode", modes_error)
        self.assertIsNone(
            experiment.suite_factor_error(["mode", "balance_coef", "seed"], None, True)
        )


class FixA4DesignPlanConsistencyTests(unittest.TestCase):
    """A4-8：非对象 config.json 不崩溃。"""

    def test_non_object_config_is_reported_not_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = root / "good"
            valid.mkdir()
            (valid / "config.json").write_text(
                json.dumps({"design_assignment": {"plan_id": "plan-1"}}),
                encoding="utf-8",
            )
            invalid = root / "invalid"
            invalid.mkdir()
            (invalid / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
            self.assertIsNone(
                experiment.design_plan_consistency_error([str(valid)], "plan-1")
            )
            error = experiment.design_plan_consistency_error(
                [str(valid), str(invalid)], "plan-1"
            )
            self.assertIsNotNone(error)
            self.assertIn("invalid", error)


class FixA4FragilityConsistencyTests(unittest.TestCase):
    """A4-5：零方差随机化回退的脆弱性判 not_evaluable，不再自相矛盾。"""

    def test_all_equal_differences_are_not_evaluable(self):
        report = experiment._paired_result_fragility([1.0] * 6, alpha=0.05)
        self.assertEqual(report["p_value_source"], "randomization_sign_flip")
        self.assertEqual(report["verdict"], "not_evaluable")
        self.assertIsNone(report["significance_survives_leave_one_out"])
        self.assertFalse(report["fragile_by_deletion"])

    def test_normal_stable_and_fragile_paths_unchanged(self):
        stable = experiment._paired_result_fragility(
            [1.0, 1.0, 1.0, 1.0, 1.2], alpha=0.05
        )
        self.assertEqual(stable["verdict"], "stable")
        self.assertTrue(stable["significance_survives_leave_one_out"])
        fragile = experiment._paired_result_fragility(
            [1.0, 1.0, 1.0, 1.0, 3.0], alpha=0.05
        )
        self.assertEqual(fragile["verdict"], "fragile")
        self.assertTrue(fragile["fragile_by_deletion"])


class FixA4FragilitySummaryAlphaTests(unittest.TestCase):
    """A4-7：_fragility_summary 所需等价界按 fragility 的家族 alpha 计算。"""

    def test_margin_needed_tracks_family_alpha(self):
        fragility = {
            "available": True,
            "verdict": "fragile",
            "alpha": 0.025,
            "n": 6,
            "n_positive": 6,
            "n_negative": 0,
            "fragile_by_deletion": True,
            "min_seed_deletions_to_lose_significance": 1,
            "min_seed_deletions_p_value": 0.04,
            "sign_test": {},
        }
        contrast = {
            "baseline": "A",
            "variant": "B",
            "delta": 1.0,
            "se": 0.1,
            "df": 5.0,
            "mean_baseline": 2.0,
            "n_pairs": 6,
            "fragility": fragility,
            "significant": True,
        }
        entry = experiment._fragility_summary([contrast])["entries"][0]
        expected = 1.0 + experiment._t_critical(5.0, 2.0 * 0.025) * 0.1
        global_alpha_value = 1.0 + experiment._t_critical(5.0, 2.0 * 0.05) * 0.1
        self.assertAlmostEqual(entry["equivalence_margin_needed"], expected)
        self.assertNotAlmostEqual(entry["equivalence_margin_needed"], global_alpha_value)

    def test_default_alpha_behavior_preserved(self):
        contrast = {
            "baseline": "A",
            "variant": "B",
            "delta": 0.2,
            "se": 0.05,
            "df": 8.0,
            "mean_baseline": 10.0,
            "n_pairs": 9,
            "significant": True,
            "fragility": {
                "available": True,
                "verdict": "stable",
                "n": 9,
                "n_positive": 9,
                "n_negative": 0,
                "alpha": 0.05,
                "sign_test": {},
            },
        }
        entry = experiment._fragility_summary([contrast])["entries"][0]
        self.assertAlmostEqual(
            entry["equivalence_margin_needed"],
            0.2 + experiment._t_critical(8.0, 0.10) * 0.05,
        )
