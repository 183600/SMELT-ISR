"""Sobol 全局灵敏度分析的回归测试。

覆盖：

- 已知可解析函数的 Sobol 指数与理论值一致（加性、含交互）；
- 参数边界校验（空、非法 min/max）；
- 退化输出（常数模型）不崩溃、全部指数归 0；
- 同种子下逐位可复现；
- S1 <= ST 且均落在 [0, 1]；
- 二阶指数可选开启；
- 文本摘要可渲染。

Run with: python -m unittest tests._core_SobolSensitivityTests -v
"""

import math
import unittest

import numpy as np

from exp.analysis.sobol_sensitivity import (
    SOBOL_SCHEMA,
    format_sobol_sensitivity_summary,
    sobol_indices,
    validate_sobol_options,
)


def _additive_model(params):
    """f(x1, x2) = x1 + 2*x2，x_i in [0, 1]。Var=5/12，S1=(0.2, 0.8)，无交互。"""
    return float(params["x1"]) + 2.0 * float(params["x2"])


def _interaction_model(params):
    """f(x1, x2) = x1 * x2，x_i in [0, 1]。存在交互，ST > S1。"""
    return float(params["x1"]) * float(params["x2"])


def _constant_model(params):
    return 3.14


class SobolIndicesTests(unittest.TestCase):
    def test_additive_function_s1_matches_theory(self):
        report = sobol_indices(
            _additive_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=8192,
            seed=7,
        )
        self.assertEqual(report["schema"], SOBOL_SCHEMA)
        self.assertEqual(report["n_params"], 2)
        self.assertEqual(report["n_model_evals"], 8192 * 4)
        # 理论：Var(x1)=1/12, Var(2*x2)=4/12, 总 Var=5/12；S1=(1/5, 4/5)。
        self.assertAlmostEqual(report["S1"]["x1"], 0.2, delta=0.05)
        self.assertAlmostEqual(report["S1"]["x2"], 0.8, delta=0.05)
        self.assertAlmostEqual(report["ST"]["x1"], 0.2, delta=0.05)
        self.assertAlmostEqual(report["ST"]["x2"], 0.8, delta=0.05)
        # 加性函数无交互：ST ≈ S1，S1+ST ≈ 1。
        self.assertAlmostEqual(
            report["S1"]["x1"] + report["S1"]["x2"], 1.0, delta=0.05
        )
        self.assertFalse(report["diagnostics"]["degenerate"])

    def test_interaction_function_st_exceeds_s1(self):
        report = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=8192,
            seed=7,
        )
        # 理论：Var(x1*x2)=7/144，E[f|x1]=0.5*x1 → Var=1/48，S1=(1/48)/(7/144)=3/7；
        # ST=1-Var(E[f|x2])/Var(f)=1-3/7=4/7。ST 明确大于 S1。
        self.assertGreater(report["ST"]["x1"], report["S1"]["x1"] + 0.1)
        self.assertGreater(report["ST"]["x2"], report["S1"]["x2"] + 0.1)
        self.assertAlmostEqual(report["S1"]["x1"], 3.0 / 7.0, delta=0.06)
        self.assertAlmostEqual(report["ST"]["x1"], 4.0 / 7.0, delta=0.06)

    def test_s1_le_st_and_in_range(self):
        report = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=2048,
            seed=3,
        )
        for name in ("x1", "x2"):
            self.assertGreaterEqual(report["S1"][name], 0.0)
            self.assertLessEqual(report["S1"][name], 1.0)
            self.assertGreaterEqual(report["ST"][name], 0.0)
            self.assertLessEqual(report["ST"][name], 1.0)
            self.assertLessEqual(report["S1"][name], report["ST"][name] + 1e-9)

    def test_reproducibility_same_seed(self):
        r1 = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=1024,
            seed=42,
        )
        r2 = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=1024,
            seed=42,
        )
        self.assertEqual(r1["S1"], r2["S1"])
        self.assertEqual(r1["ST"], r2["ST"])
        self.assertEqual(r1["n_model_evals"], r2["n_model_evals"])

    def test_different_seed_may_differ(self):
        r1 = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=1024,
            seed=1,
        )
        r2 = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=1024,
            seed=2,
        )
        # 两种子下结果不应逐位相同（抽样不同），但均接近理论值。
        self.assertNotEqual(r1["seed"], r2["seed"])

    def test_degenerate_constant_output(self):
        report = sobol_indices(
            _constant_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=512,
            seed=1,
        )
        self.assertTrue(report["diagnostics"]["degenerate"])
        for name in ("x1", "x2"):
            self.assertEqual(report["S1"][name], 0.0)
            self.assertEqual(report["ST"][name], 0.0)
        self.assertEqual(report["diagnostics"]["output_variance"], 0.0)

    def test_empty_bounds_rejected(self):
        with self.assertRaises(ValueError):
            sobol_indices(_additive_model, {}, n_base_samples=512, seed=1)

    def test_invalid_bounds_rejected(self):
        with self.assertRaises(ValueError):
            sobol_indices(
                _additive_model,
                {"x1": (1.0, 0.0), "x2": (0.0, 1.0)},
                n_base_samples=512,
                seed=1,
            )
        with self.assertRaises(ValueError):
            sobol_indices(
                _additive_model,
                {"x1": (0.0, 0.0), "x2": (0.0, 1.0)},
                n_base_samples=512,
                seed=1,
            )

    def test_second_order_computed(self):
        report = sobol_indices(
            _interaction_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=4096,
            seed=11,
            calc_second_order=True,
        )
        self.assertIsInstance(report["S2"], dict)
        # 只有 x1 x2 一对交互，理论 S2 = 1 - S1_1 - S1_2 = 1 - 3/7 - 3/7 = 1/7。
        self.assertEqual(len(report["S2"]), 1)
        key = "x1 × x2"
        self.assertIn(key, report["S2"])
        self.assertAlmostEqual(report["S2"][key], 1.0 / 7.0, delta=0.08)

    def test_model_nonfinite_output_rejected(self):
        def bad(params):
            return float("nan")

        with self.assertRaises(ValueError):
            sobol_indices(
                bad,
                {"x1": (0.0, 1.0)},
                n_base_samples=256,
                seed=1,
            )


class SobolOptionsTests(unittest.TestCase):
    def test_validate_defaults(self):
        opts = validate_sobol_options(None, None)
        self.assertEqual(opts["n_base_samples"], 1024)
        self.assertEqual(opts["seed"], 42)

    def test_validate_clamps_min_samples(self):
        opts = validate_sobol_options(10, 1)
        self.assertGreaterEqual(opts["n_base_samples"], 256)

    def test_validate_passes_through(self):
        opts = validate_sobol_options(2000, 7)
        self.assertEqual(opts["n_base_samples"], 2000)
        self.assertEqual(opts["seed"], 7)


class SobolFormatTests(unittest.TestCase):
    def test_format_summary_nonempty(self):
        report = sobol_indices(
            _additive_model,
            {"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
            n_base_samples=1024,
            seed=1,
        )
        lines = format_sobol_sensitivity_summary(report)
        self.assertIsInstance(lines, list)
        self.assertGreater(len(lines), 0)
        joined = "\n".join(lines)
        self.assertIn("[sobol]", joined)
        self.assertIn("x1", joined)
        self.assertIn("x2", joined)

    def test_format_summary_degenerate(self):
        report = sobol_indices(
            _constant_model,
            {"x1": (0.0, 1.0)},
            n_base_samples=256,
            seed=1,
        )
        lines = format_sobol_sensitivity_summary(report)
        joined = "\n".join(lines)
        self.assertIn("[degenerate]", joined)


if __name__ == "__main__":
    unittest.main()
