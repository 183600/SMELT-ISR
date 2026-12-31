"""Round-3 统计修复回归测试（T1-1…T1-5）。

覆盖：

- T1-1 Egger：SND–精度精确共线（残差方差≈0，含浮点舍入量级）时返回
  ``available=False`` / ``reason="zero_residual_variance"``，不再把
  ``t=0``、``p=1``、``significant=False`` 当作「无不对称证据」；全部精度
  相同仍保持旧约定；非共线数据可正常检验；元分析入口不输出退化的
  ``p=1`` Egger；
- T1-5 ``meta_eligibility_report``：非 dict 的 ``preregistration_record`` /
  ``meta_analysis`` 记录进入 ``undeclared_runs``，不再抛 ``AttributeError``；
- T1-4 ``bca_bootstrap_interval``：自定义统计量在全样本或重抽阶段抛异常、
  返回 None 或非有限值时降级为 ``available=False``，不让异常逃逸；
- T1-2 Sobol ``S2`` 语义：``S2`` 是闭合二阶指数（含三阶及以上交互），
  诊断与文本摘要显式披露；``f=xyz`` 上接近解析闭合值且 ΣS1+ΣS2>1，
  二参数模型 ΣS1+ΣS2≈1；
- T1-3 Sobol 尺度不变性：输出按 max|f| 归一化后再做方差分解，
  ``f -> k·f``（k=1e-6 / 1e6）下 S1/ST/S2 与退化判定不变，而
  ``diagnostics.output_variance`` 仍以原始单位报告；全零输出仍判退化。

Run with: python -m pytest tests/_core_Round3StatsTests.py -q --no-cov
"""

from __future__ import annotations

import json
import math
import unittest

from tests._core_support import experiment

from exp.analysis.bca_bootstrap import BCA_BOOTSTRAP_SCHEMA, bca_bootstrap_interval
from exp.analysis.sobol_sensitivity import (
    SOBOL_SCHEMA,
    format_sobol_sensitivity_summary,
    sobol_indices,
)

# f(x, y, z) = x*y*z on [0,1]^3：V = 37/1728，V_i = 9/1728，
# V_ij = 3/1728，V_ijk = 1/1728；故 S1_i = 9/37，纯二阶 = 3/37，
# 闭合二阶（含三阶项）= (3+1)/37 = 4/37，闭合分解合计 = 39/37 > 1。
_XYZ_BOUNDS = {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)}
_XYZ_S1 = 9.0 / 37.0
_XYZ_S2_PURE = 3.0 / 37.0
_XYZ_S2_CLOSED = 4.0 / 37.0
_XYZ_SUM_S1 = 27.0 / 37.0
_XYZ_SUM_S2_CLOSED = 12.0 / 37.0
_XYZ_CLOSED_TOTAL = 39.0 / 37.0


def _exact_linear_egger_points(k):
    """构造 k 个精确落在 ``SND = precision + 1`` 上的 Egger 输入。

    精度 p=1..k，se=1/p，snd=p+1；返回 (effects, variances)，使
    ``delta/se = p+1``（截距 1、斜率 1、残差方差 0 或浮点量级）。
    """
    precisions = [float(index) for index in range(1, k + 1)]
    snds = [precision + 1.0 for precision in precisions]
    ses = [1.0 / precision for precision in precisions]
    effects = [snd * se for snd, se in zip(snds, ses, strict=True)]
    variances = [se * se for se in ses]
    return effects, variances


def _eligible_meta_row(
    run: str,
    *,
    effect_size: str = "hedges_g",
    model: str = "der_simonian_laird",
) -> dict:
    """构造一条合法声明了 meta_analysis 的合资格运行记录。"""
    return {
        "run": run,
        "preregistration_record": {
            "meta_analysis": {
                "effect_size": effect_size,
                "random_effects_model": model,
            },
            "meta_analyze_eligible": True,
        },
    }


class Round3StatsEggerTests(unittest.TestCase):
    """T1-1：Egger 零残差方差不再被当成「检验完成且 p=1」。"""

    def test_exact_linear_k3_and_k4_are_unavailable(self):
        for k in (3, 4):
            with self.subTest(k=k):
                effects, variances = _exact_linear_egger_points(k)
                result = experiment.egger_regression_test(effects, variances)
                self.assertFalse(result["available"])
                self.assertEqual(result["reason"], "zero_residual_variance")
                self.assertEqual(result["k"], k)
                self.assertEqual(len(result["studies"]), k)
                self.assertAlmostEqual(result["intercept"], 1.0, places=9)
                self.assertAlmostEqual(result["slope"], 1.0, places=9)
                # 退化报告不能携带 t=0 / p=1 / significant=False 这类会被
                # 调用方误读为「检验完成且无证据」的取值；字段保留但置空。
                self.assertIsNone(result["t"])
                self.assertIsNone(result["p_value"])
                self.assertIsNone(result["significant"])
                json.dumps(result, allow_nan=False)

    def test_exact_linear_k5_floating_residual_is_still_unavailable(self):
        # k=5 时同一构造的残差方差是 ~4e-31（浮点舍入，而非精确 0）；
        # 相对阈值仍须识别为精确共线，否则会翻转为 t≈1e15、p≈0。
        effects, variances = _exact_linear_egger_points(5)
        result = experiment.egger_regression_test(effects, variances)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "zero_residual_variance")
        self.assertAlmostEqual(result["intercept"], 1.0, places=9)
        self.assertAlmostEqual(result["slope"], 1.0, places=9)
        json.dumps(result, allow_nan=False)

    def test_non_collinear_data_remains_testable(self):
        effects = (-0.31, -0.22, -0.30, -0.55, -0.62, -0.78, -0.95, -1.10)
        variances = (0.01, 0.02, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49)
        result = experiment.egger_regression_test(list(effects), list(variances))
        self.assertTrue(result["available"])
        self.assertEqual(result["df"], 6)
        self.assertTrue(math.isfinite(result["t"]))
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)
        self.assertIsInstance(result["significant"], bool)
        json.dumps(result, allow_nan=False)

    def test_all_precisions_equal_keeps_legacy_degenerate_contract(self):
        # 既有约定：全部精度相同（斜率不可识别）仍返回 available=True、
        # t=0、p=1，不因 T1-1 修复而改变。
        result = experiment.egger_regression_test(
            [-0.2, -0.3, -0.1, 0.05],
            [0.04, 0.04, 0.04, 0.04],
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["t"], 0.0)
        self.assertEqual(result["p_value"], 1.0)
        self.assertFalse(result["significant"])

    def test_meta_analyze_does_not_report_p1_egger_for_exact_linear_data(self):
        effects, variances = _exact_linear_egger_points(3)
        result = experiment.meta_analyze(effects, variances)
        self.assertTrue(result["available"])
        self.assertIsNone(result.get("egger"))
        rendered = experiment.format_meta_summary(result)
        self.assertNotIn("Egger 漏斗图不对称检验", rendered)
        self.assertNotIn("p=1", rendered)
        json.dumps(result, allow_nan=False)

    def test_meta_analyze_contrasts_omits_degenerate_egger(self):
        effects, variances = _exact_linear_egger_points(3)
        contrasts = [
            {
                "baseline": "base",
                "variant": f"variant_{index}",
                "delta": effect,
                "variance": variance,
            }
            for index, (effect, variance) in enumerate(
                zip(effects, variances, strict=True), start=1
            )
        ]
        result = experiment.meta_analyze_contrasts(contrasts)
        self.assertTrue(result["available"])
        self.assertEqual(result["k"], 3)
        self.assertIsNone(result.get("egger"))
        self.assertNotIn("Egger 漏斗图不对称检验", experiment.format_meta_summary(result))
        json.dumps(result, allow_nan=False)


class Round3StatsMetaEligibilityTests(unittest.TestCase):
    """T1-5：非 dict 预注册/元分析块按未声明记录，不崩溃。"""

    def test_non_dict_preregistration_record_is_recorded_not_crashed(self):
        for bad in ("bad", ["bad"], 7):
            with self.subTest(record=bad):
                report = experiment.meta_eligibility_report(
                    [
                        _eligible_meta_row("run_ok"),
                        {"run": "run_bad", "preregistration_record": bad},
                    ]
                )
                self.assertEqual(report["eligible_runs"], ["run_ok"])
                self.assertEqual(report["undeclared_runs"], ["run_bad"])
                self.assertEqual(report["n_eligible"], 1)
                self.assertFalse(report["consistent"])
                json.dumps(report, allow_nan=False)

    def test_non_dict_meta_analysis_block_is_recorded_not_crashed(self):
        for bad in ("bad", ["bad"], []):
            with self.subTest(block=bad):
                row = {
                    "run": "run_bad",
                    "preregistration_record": {
                        "meta_analysis": bad,
                        "meta_analyze_eligible": True,
                    },
                }
                report = experiment.meta_eligibility_report([row])
                self.assertEqual(report["undeclared_runs"], ["run_bad"])
                self.assertEqual(report["n_eligible"], 0)
                self.assertEqual(report["declared_effect_sizes"], [])
                self.assertEqual(report["declared_models"], [])
                self.assertFalse(report["consistent"])
                json.dumps(report, allow_nan=False)

    def test_missing_and_not_eligible_records_still_route_to_undeclared(self):
        rows = [
            {"run": "missing", "preregistration_record": None},
            {"run": "undeclared", "preregistration_record": {"meta_analyze_eligible": True}},
            {
                "run": "not_eligible",
                "preregistration_record": {
                    "meta_analysis": {
                        "effect_size": "hedges_g",
                        "random_effects_model": "der_simonian_laird",
                    },
                    "meta_analyze_eligible": False,
                },
            },
        ]
        report = experiment.meta_eligibility_report(rows)
        self.assertEqual(report["undeclared_runs"], ["missing", "undeclared", "not_eligible"])
        self.assertEqual(report["n_eligible"], 0)
        self.assertFalse(report["consistent"])

    def test_format_summary_renders_invalid_record_report(self):
        report = experiment.meta_eligibility_report(
            [{"run": "bad_run", "preregistration_record": "bad"}]
        )
        text = experiment.format_meta_eligibility_summary(report)
        self.assertIn("[meta-eligibility]", text)
        self.assertIn("[meta-undeclared]", text)
        self.assertIn("bad_run", text)


class Round3StatsBcaStatisticTests(unittest.TestCase):
    """T1-4：自定义统计量失败按契约降级，不让异常逃出 BCa。"""

    def test_raising_statistic_degrades_to_unavailable(self):
        def bad_statistic(values):
            raise ValueError("statistic exploded")

        report = bca_bootstrap_interval([1.0, 2.0, 3.0], statistic=bad_statistic, n_resamples=100)
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "estimate_statistic_failed")
        self.assertEqual(report["schema"], BCA_BOOTSTRAP_SCHEMA)
        self.assertEqual(report["n"], 3)
        json.dumps(report, allow_nan=False)

    def test_none_and_nonfinite_statistic_degrades_to_unavailable(self):
        cases = (
            (lambda values: None, "estimate_statistic_failed"),
            (lambda values: float("nan"), "estimate_nonfinite"),
            (lambda values: float("inf"), "estimate_nonfinite"),
        )
        for statistic, reason in cases:
            with self.subTest(reason=reason):
                report = bca_bootstrap_interval(
                    [1.0, 2.0, 3.0], statistic=statistic, n_resamples=100
                )
                self.assertFalse(report["available"])
                self.assertEqual(report["reason"], reason)
                json.dumps(report, allow_nan=False)

    def test_resample_statistic_failure_degrades_to_unavailable(self):
        # n=2 时重抽极易抽到全同值：统计量在全样本可用、在退化重抽上抛异常，
        # 整份报告应降级而不是让异常逃逸。
        def fragile(values):
            if len(set(values)) == 1:
                raise RuntimeError("degenerate resample")
            return sum(values) / float(len(values))

        report = bca_bootstrap_interval([1.0, 2.0], statistic=fragile, n_resamples=100, seed=0)
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "resample_statistic_failed")
        self.assertEqual(report["n"], 2)

    def test_nonfinite_resample_statistic_degrades_to_unavailable(self):
        def fragile(values):
            if len(set(values)) == 1:
                return float("nan")
            return sum(values) / float(len(values))

        report = bca_bootstrap_interval([1.0, 2.0], statistic=fragile, n_resamples=100, seed=0)
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "resample_statistic_nonfinite")

    def test_working_custom_statistic_still_available(self):
        report = bca_bootstrap_interval(
            [1.0, 2.0, 3.0, 4.0, 100.0],
            statistic=lambda values: sorted(values)[len(values) // 2],
            n_resamples=1000,
            seed=11,
        )
        self.assertTrue(report["available"])
        self.assertEqual(report["estimate"], 3.0)


class Round3StatsSobolTests(unittest.TestCase):
    """T1-2/T1-3：Sobol S2 闭合二阶语义与尺度不变性。"""

    @classmethod
    def setUpClass(cls):
        cls.three_way = sobol_indices(
            lambda params: params["x"] * params["y"] * params["z"],
            dict(_XYZ_BOUNDS),
            n_base_samples=16384,
            seed=7,
            calc_second_order=True,
        )

    def test_three_way_s2_tracks_closed_not_pure_second_order(self):
        report = self.three_way
        self.assertEqual(report["schema"], SOBOL_SCHEMA)
        # 基础 (k+2)N + 二阶 C(k,2)N = 8N。
        self.assertEqual(report["n_model_evals"], 16384 * 8)
        self.assertFalse(report["diagnostics"]["degenerate"])

        s1 = report["S1"]
        st = report["ST"]
        s2 = report["S2"]
        self.assertEqual(set(s2), {"x × y", "x × z", "y × z"})
        for name in ("x", "y", "z"):
            self.assertAlmostEqual(s1[name], _XYZ_S1, delta=0.05)
            self.assertGreater(st[name], s1[name])
        for pair, value in s2.items():
            self.assertAlmostEqual(value, _XYZ_S2_CLOSED, delta=0.05, msg=pair)

        # 闭合二阶指数含三阶交互：报告值应更接近 closed=4/37 而非 pure=3/37。
        mean_s2 = sum(s2.values()) / len(s2)
        self.assertLess(
            abs(mean_s2 - _XYZ_S2_CLOSED),
            abs(mean_s2 - _XYZ_S2_PURE),
        )

        diagnostics = report["diagnostics"]
        self.assertEqual(diagnostics["s2_definition"], "closed_second_order")
        self.assertAlmostEqual(diagnostics["sum_s1"], _XYZ_SUM_S1, delta=0.05)
        self.assertAlmostEqual(diagnostics["sum_s2"], _XYZ_SUM_S2_CLOSED, delta=0.07)
        self.assertAlmostEqual(diagnostics["sum_s1_s2"], _XYZ_CLOSED_TOTAL, delta=0.06)
        self.assertAlmostEqual(
            diagnostics["sum_s1_s2"],
            diagnostics["sum_s1"] + diagnostics["sum_s2"],
            places=12,
        )
        self.assertGreater(diagnostics["sum_s1_s2"], 1.0)
        self.assertTrue(diagnostics["closed_s2_total_exceeds_one"])
        json.dumps(report, allow_nan=False)

    def test_three_way_summary_discloses_closed_semantics(self):
        joined = "\n".join(format_sobol_sensitivity_summary(self.three_way))
        self.assertIn("二阶闭合指数", joined)
        self.assertIn("closed second-order", joined)
        self.assertIn("不能当作纯成对贡献", joined)
        self.assertIn("ΣS1+ΣS2", joined)
        self.assertNotIn("二阶交互指数", joined)

    def test_two_way_model_closed_decomposition_sums_to_one(self):
        report = sobol_indices(
            lambda params: params["x"] * params["y"],
            {"x": (0.0, 1.0), "y": (0.0, 1.0)},
            n_base_samples=8192,
            seed=7,
            calc_second_order=True,
        )
        self.assertEqual(report["diagnostics"]["s2_definition"], "closed_second_order")
        self.assertEqual(set(report["S2"]), {"x × y"})
        # 只有二参数时没有三阶及以上交互：闭合=纯二阶=1/7，ΣS1+ΣS2≈1。
        self.assertAlmostEqual(report["S2"]["x × y"], 1.0 / 7.0, delta=0.06)
        self.assertAlmostEqual(report["diagnostics"]["sum_s1"], 6.0 / 7.0, delta=0.06)
        self.assertAlmostEqual(report["diagnostics"]["sum_s1_s2"], 1.0, delta=0.06)
        self.assertFalse(report["diagnostics"]["closed_s2_total_exceeds_one"])
        json.dumps(report, allow_nan=False)

    def test_second_order_off_reports_none_diagnostics(self):
        report = sobol_indices(
            lambda params: params["x"] + params["y"],
            {"x": (0.0, 1.0), "y": (0.0, 1.0)},
            n_base_samples=2048,
            seed=7,
        )
        self.assertIsNone(report["S2"])
        diagnostics = report["diagnostics"]
        self.assertIsNone(diagnostics["s2_definition"])
        self.assertIsNone(diagnostics["sum_s2"])
        self.assertIsNone(diagnostics["sum_s1_s2"])
        self.assertIsNone(diagnostics["closed_s2_total_exceeds_one"])
        self.assertAlmostEqual(diagnostics["sum_s1"], 1.0, delta=0.08)
        json.dumps(report, allow_nan=False)

    def test_small_and_large_output_scaling_is_invariant(self):
        # F3 复现：旧实现按绝对方差 1e-12 判退化，scale=1e-6 时 S1/ST 归零。
        reports = {}
        for scale in (1.0, 1e-6, 1e6):
            reports[scale] = sobol_indices(
                lambda params, scale=scale: scale * (params["x"] + params["y"]),
                {"x": (0.0, 1.0), "y": (0.0, 1.0)},
                n_base_samples=1024,
                seed=1,
            )
        base = reports[1.0]
        self.assertFalse(base["diagnostics"]["degenerate"])
        self.assertAlmostEqual(base["S1"]["x"], 0.5, delta=0.05)
        self.assertAlmostEqual(base["S1"]["y"], 0.5, delta=0.05)
        for scale in (1e-6, 1e6):
            report = reports[scale]
            self.assertFalse(report["diagnostics"]["degenerate"])
            for key in ("S1", "ST"):
                self.assertEqual(set(report[key]), set(base[key]))
                for name in base[key]:
                    self.assertAlmostEqual(report[key][name], base[key][name], places=12)
            expected_variance = base["diagnostics"]["output_variance"] * scale * scale
            self.assertAlmostEqual(
                report["diagnostics"]["output_variance"],
                expected_variance,
                delta=expected_variance * 1e-9,
            )
            self.assertGreater(report["diagnostics"]["output_variance"], 0.0)
            self.assertGreater(report["diagnostics"]["output_scale"], 0.0)
            json.dumps(report, allow_nan=False)

    def test_second_order_indices_invariant_under_output_scaling(self):
        def scaled_model(scale):
            def model(params):
                return scale * (
                    params["x"]
                    + 2.0 * params["y"]
                    + 0.5 * params["x"] * params["y"]
                    + params["z"]
                    + 0.3 * params["x"] * params["z"]
                )

            return model

        reports = {}
        for scale in (1.0, 1e-6, 1e6):
            reports[scale] = sobol_indices(
                scaled_model(scale),
                _XYZ_BOUNDS,
                n_base_samples=2048,
                seed=7,
                calc_second_order=True,
            )
        base = reports[1.0]
        for scale in (1e-6, 1e6):
            report = reports[scale]
            self.assertFalse(report["diagnostics"]["degenerate"])
            for key in ("S1", "ST", "S2"):
                self.assertEqual(set(report[key]), set(base[key]))
                for name in base[key]:
                    self.assertAlmostEqual(report[key][name], base[key][name], places=12)
            self.assertAlmostEqual(
                report["diagnostics"]["sum_s1_s2"],
                base["diagnostics"]["sum_s1_s2"],
                places=12,
            )
            json.dumps(report, allow_nan=False)

    def test_all_zero_output_is_degenerate_without_nan(self):
        report = sobol_indices(
            lambda params: 0.0,
            {"x": (0.0, 1.0), "y": (0.0, 1.0)},
            n_base_samples=512,
            seed=1,
            calc_second_order=True,
        )
        diagnostics = report["diagnostics"]
        self.assertTrue(diagnostics["degenerate"])
        self.assertEqual(diagnostics["output_variance"], 0.0)
        self.assertEqual(diagnostics["output_mean"], 0.0)
        self.assertEqual(diagnostics["output_scale"], 1.0)
        self.assertEqual(report["S1"], {"x": 0.0, "y": 0.0})
        self.assertEqual(report["ST"], {"x": 0.0, "y": 0.0})
        self.assertIsNone(report["S2"])
        self.assertEqual(diagnostics["sum_s1"], 0.0)
        self.assertIsNone(diagnostics["sum_s1_s2"])
        joined = "\n".join(format_sobol_sensitivity_summary(report))
        self.assertIn("[degenerate]", joined)
        json.dumps(report, allow_nan=False)

    def test_constant_output_keeps_original_units(self):
        report = sobol_indices(
            lambda params: 3.14,
            {"x": (0.0, 1.0)},
            n_base_samples=512,
            seed=1,
        )
        diagnostics = report["diagnostics"]
        self.assertTrue(diagnostics["degenerate"])
        self.assertEqual(diagnostics["output_variance"], 0.0)
        self.assertAlmostEqual(diagnostics["output_mean"], 3.14, places=12)
        self.assertEqual(report["S1"], {"x": 0.0})
        self.assertEqual(report["ST"], {"x": 0.0})


if __name__ == "__main__":
    unittest.main()
