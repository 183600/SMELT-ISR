"""A1 审计批次（统计/方法学模块）修复的回归测试。

覆盖：
- A1-2 ``selection_inflation`` 相对并列容差：极小量级（1e-13）与正常
  量级（1e-9/1e-6）下 ``p_select`` / 赢家稳定性 / 膨胀因子 / 裁决一致；
- A1-4 ``pcurve`` 接受 ``p=0.0``、跳过非法 p（<0 或 >1）且内外部
  ``n_significant`` / ``available`` 一致；
- A1-6 ``power_planning``：Welch 用臂内合并 SD、paired 用配对差值 SD，
  效应增大时所需种子数单调不增；无法对齐时安全降级并给原因；
- A1-7 ``extensions.run_sequential_analysis`` 容忍不可哈希
  ``paired_seeds``；
- A1-10 ``hierarchical_meta`` 自适应窗口接受率分母改为窗口长度；
- A1-5 ``time_to_quality`` 目标不可比时 cells 按目标拆分、pairs 只在
  同目标单元之间生成。

Run with: python -m pytest tests/_core_FixA1Tests.py -q
"""

from __future__ import annotations

import math
import statistics
import unittest

import numpy as np

from exp.analysis import hierarchical_meta as hierarchical_meta_module
from exp.analysis.extensions import run_sequential_analysis
from exp.analysis.hierarchical_meta import _run_chain, _window_acceptance_rate
from exp.analysis.pcurve import run_pcurve_analysis
from exp.analysis.power_planning import power_plan_for_contrast
from exp.analysis.selection_inflation import run_selection_inflation_analysis
from exp.analysis.time_to_quality import run_time_to_quality_analysis


class SelectionInflationScaleInvarianceTests(unittest.TestCase):
    """A1-2：选择膨胀审计的并列判定容差必须随效应尺度缩放。"""

    def _run(self, scale: float, *, n_seeds: int = 8, **kwargs) -> dict:
        seeds = list(range(1, n_seeds + 1))
        contrasts = [
            {
                "baseline": "base",
                "variant": "A",
                "paired_differences": [-scale] * n_seeds,
                "paired_seeds": seeds,
            },
            {
                "baseline": "base",
                "variant": "B",
                "paired_differences": [0.0] * n_seeds,
                "paired_seeds": seeds,
            },
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss", **kwargs)
        return report["groups"][0]

    def test_exact_path_p_select_is_scale_invariant(self):
        tiny = self._run(1e-13, n_permutations=200, n_bootstrap=200, seed=1)
        normal = self._run(1e-9, n_permutations=200, n_bootstrap=200, seed=1)
        # 8 个同号种子：精确零分布中只有恒等翻转达到观测值 → 1/256。
        self.assertAlmostEqual(tiny["p_select"], 1 / 256, places=12)
        self.assertEqual(tiny["p_select"], normal["p_select"])
        self.assertEqual(tiny["winner_stability"]["stability"], 1.0)
        self.assertEqual(
            tiny["winner_stability"]["stability"], normal["winner_stability"]["stability"]
        )
        self.assertEqual(tiny["winner_stability"]["n_ties"], 0)
        self.assertEqual(tiny["verdict"], "selection_robust")
        self.assertEqual(tiny["verdict"], normal["verdict"])
        self.assertAlmostEqual(
            tiny["selection_inflation_factor"], normal["selection_inflation_factor"]
        )
        self.assertGreater(tiny["selection_inflation_factor"], 1.0)

    def test_monte_carlo_path_p_select_is_scale_invariant(self):
        tiny = self._run(1e-13, n_seeds=20, n_permutations=200, n_bootstrap=100, seed=3)
        normal = self._run(1e-6, n_seeds=20, n_permutations=200, n_bootstrap=100, seed=3)
        self.assertEqual(tiny["flip_mode"], "monte_carlo")
        self.assertEqual(tiny["p_select"], normal["p_select"])
        self.assertEqual(
            tiny["winner_stability"]["stability"],
            normal["winner_stability"]["stability"],
        )
        self.assertAlmostEqual(
            tiny["selection_inflation_factor"], normal["selection_inflation_factor"]
        )
        self.assertEqual(tiny["verdict"], "selection_robust")

    def test_zero_effect_data_remains_finite(self):
        seeds = [1, 2, 3, 4]
        contrasts = [
            {
                "baseline": "base",
                "variant": name,
                "paired_differences": [0.0] * 4,
                "paired_seeds": seeds,
            }
            for name in ("A", "B")
        ]
        group = run_selection_inflation_analysis(
            contrasts, metric="val_loss", n_permutations=50, n_bootstrap=50, seed=1
        )["groups"][0]
        self.assertTrue(math.isfinite(group["p_select"]))
        self.assertEqual(group["p_select"], 1.0)
        self.assertIsNone(group["selection_inflation_factor"])


class PcurveZeroAndInvalidPTests(unittest.TestCase):
    """A1-4：p=0.0 参与 p-curve，非法 p 跳过并记录原因。"""

    def test_zero_p_values_are_counted_consistently(self):
        contrasts = [
            {"baseline": "b", "variant": f"v{index}", "p_value": 0.0} for index in range(5)
        ]
        report = run_pcurve_analysis(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertEqual(report["n_significant"], 5)
        self.assertEqual(report["pcurve_tests"]["n_significant"], 5)
        self.assertIsNone(report["reason"])
        self.assertEqual(report["pcurve_tests"]["right_skew_test"]["n_below_0.025"], 5)
        self.assertEqual(report["pcurve_tests"]["verdict"], "strong_evidential_value")

    def test_mixed_zero_and_small_p_values_are_all_included(self):
        contrasts = [
            {"baseline": "b", "variant": "z1", "p_value": 0.0},
            {"baseline": "b", "variant": "z2", "p_value": 0.0},
            {"baseline": "b", "variant": "s1", "p_value": 0.01},
            {"baseline": "b", "variant": "s2", "p_value": 0.02},
            {"baseline": "b", "variant": "s3", "p_value": 0.024},
        ]
        report = run_pcurve_analysis(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertEqual(report["n_significant"], 5)
        self.assertEqual(report["pcurve_tests"]["n_significant"], 5)

    def test_invalid_p_values_are_skipped_with_reason(self):
        contrasts = [
            {"baseline": "b", "variant": "neg", "p_value": -0.1},
            {"baseline": "b", "variant": "large", "p_value": 1.5},
            *({"baseline": "b", "variant": f"ok{index}", "p_value": 0.01} for index in range(4)),
        ]
        report = run_pcurve_analysis(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertEqual(report["n_significant"], 4)
        self.assertEqual(report["pcurve_tests"]["n_significant"], 4)
        self.assertEqual(report["n_skipped"], 2)
        reasons = "；".join(str(item.get("reason")) for item in report["skipped"])
        self.assertIn("非法", reasons)
        self.assertIn("不在 [0, 1]", reasons)
        labels = {entry["label"] for entry in report["entries"]}
        self.assertNotIn("b→neg", labels)
        self.assertNotIn("b→large", labels)


class PowerPlanningSeedSdTests(unittest.TestCase):
    """A1-6：Welch 用臂内合并 SD；paired 用配对差值 SD。"""

    def test_welch_uses_pooled_within_arm_sd(self):
        baseline = [0.0, 0.1, -0.1]
        variant = [0.5, 0.6, 0.4]
        plan = power_plan_for_contrast(baseline, variant, observed_effect=0.5, design="welch")
        self.assertEqual(plan["seed_sd_reason"], "pooled_within_arm_sd")
        self.assertAlmostEqual(plan["seed_sd"], 0.1, places=12)
        self.assertAlmostEqual(plan["mde_at_current_seeds"], 0.3070892272402021, places=10)
        self.assertEqual(plan["seeds_required"], 3)
        self.assertFalse(any("小于当前种子数下的 MDE" in item for item in plan["advisories"]))

    def test_welch_required_seeds_nonincreasing_with_effect(self):
        baseline = [0.0, 0.1, -0.1]
        required: list[int] = []
        for delta in (0.2, 0.5, 1.0, 5.0, 100.0):
            variant = [delta + value for value in baseline]
            plan = power_plan_for_contrast(baseline, variant, observed_effect=delta, design="welch")
            self.assertAlmostEqual(plan["seed_sd"], 0.1, places=10)
            self.assertIsNotNone(plan["seeds_required"])
            required.append(int(plan["seeds_required"]))
        self.assertEqual(required, sorted(required, reverse=True))
        self.assertLessEqual(required[-1], required[0])
        # 效应 100 时不应反而需要更多种子或得到大于效应的 MDE。
        self.assertLess(plan["mde_at_current_seeds"], 100.0)

    def test_paired_uses_difference_sd_not_baseline_sd(self):
        baseline = [0.0, 1.0, 2.0]
        variant = [0.1, 1.5, 2.2]
        differences = [0.1, 0.5, 0.2]
        expected_sd = statistics.stdev(differences)
        plan = power_plan_for_contrast(baseline, variant, observed_effect=0.3, design="paired")
        self.assertEqual(plan["seed_sd_reason"], "paired_difference_sd")
        self.assertAlmostEqual(plan["seed_sd"], expected_sd, places=12)
        self.assertNotAlmostEqual(plan["seed_sd"], statistics.stdev(baseline), places=2)

    def test_paired_unaligned_arms_are_reported_not_guessed(self):
        baseline = [0.0, 1.0, 2.0]
        variant = [0.1, 1.5]
        plan = power_plan_for_contrast(baseline, variant, observed_effect=0.3, design="paired")
        self.assertEqual(plan["seed_sd_reason"], "paired_arms_not_aligned")
        self.assertIsNone(plan["seed_sd"])
        self.assertIsNone(plan["seeds_required"])
        self.assertTrue(any("无法确定逐对差值" in item for item in plan["advisories"]))

    def test_paired_zero_diff_variance_fallback_is_explicit(self):
        baseline = [3.0, 3.1]
        variant = [2.7, 2.8]
        plan = power_plan_for_contrast(baseline, variant, observed_effect=0.3, design="paired")
        self.assertEqual(plan["seed_sd_reason"], "paired_diff_sd_zero_fallback_baseline_sd")
        self.assertAlmostEqual(plan["seed_sd"], statistics.stdev(baseline), places=12)
        self.assertGreater(plan["seeds_gap"], 0)
        self.assertFalse(plan["meets_power_target"])
        self.assertTrue(any("无离散度" in item for item in plan["advisories"]))


class SequentialUnhashableSeedTests(unittest.TestCase):
    """A1-7：paired_seeds 含 list/dict 等不可哈希记录时不崩溃。"""

    def test_unhashable_seed_records_do_not_crash(self):
        contrasts = [
            {
                "baseline": "mode=A",
                "variant": "mode=B",
                "p_value": 0.01,
                "paired_seeds": [[1], [2], [3]],
            }
        ]
        report = run_sequential_analysis(contrasts)
        self.assertTrue(report["available"])
        self.assertEqual(report["n_looks"], 3)
        self.assertEqual(len(report["boundaries"]), 3)
        self.assertEqual(report["entries"][0]["p_value"], 0.01)

    def test_mixed_hashable_and_unhashable_seed_records_are_deduplicated(self):
        contrasts = [
            {
                "baseline": "mode=A",
                "variant": "mode=B",
                "p_value": 0.02,
                "paired_seeds": [1, [2], [2], {"seed": 3}],
            }
        ]
        report = run_sequential_analysis(contrasts)
        self.assertEqual(report["n_looks"], 3)


class HierarchicalMetaWindowAcceptanceTests(unittest.TestCase):
    """A1-10：自适应窗口接受率的分母应为窗口长度。"""

    def test_window_acceptance_rate_uses_window_length(self):
        self.assertAlmostEqual(_window_acceptance_rate(37, 50), 0.74)
        self.assertAlmostEqual(_window_acceptance_rate(37, 100), 0.37)
        self.assertEqual(_window_acceptance_rate(0, 0), 0.0)

    def test_chain_uses_window_rate_not_cumulative_iteration_count(self):
        seen: list[tuple[int, float]] = []
        original = hierarchical_meta_module._adapt_proposal_sd

        def spy(
            proposal_sd: np.ndarray,
            acceptance_rate: float,
            iteration: int,
            adapt_steps: int,
        ) -> np.ndarray:
            seen.append((iteration, acceptance_rate))
            return original(proposal_sd, acceptance_rate, iteration, adapt_steps)

        try:
            hierarchical_meta_module._adapt_proposal_sd = spy
            _run_chain(
                np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
                np.full(6, 0.1),
                10.0,
                1.0,
                50,
                100,
                500,
                1,
                0.2,
                0.0,
            )
        finally:
            hierarchical_meta_module._adapt_proposal_sd = original
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0], 50)
        self.assertEqual(seen[1][0], 100)
        # 两个窗口长度相近（51 vs 50），接受率不应因分母换成累计 t
        # 而被系统性折半（旧实现第二个窗口会从 ~0.74 掉到 ~0.39）。
        self.assertGreater(seen[1][1], 0.6)
        self.assertLess(abs(seen[1][1] - seen[0][1]), 0.25)


class TimeToQualityIncomparableTargetTests(unittest.TestCase):
    """A1-5：目标不一致时 cells 按目标拆分，pairs 不跨目标比较。"""

    def _run(self) -> dict:
        rows = [
            {
                "run": "A1",
                "mode": "A",
                "seed": 1,
                "reference_baselines": {"unigram_loss": 2.0},
                "numerical_status": "ok",
            },
            {
                "run": "B1",
                "mode": "B",
                "seed": 1,
                "reference_baselines": {"unigram_loss": 4.0},
                "numerical_status": "ok",
            },
            {
                "run": "C1",
                "mode": "C",
                "seed": 1,
                "reference_baselines": {"unigram_loss": 4.0},
                "numerical_status": "ok",
            },
        ]
        curves = {
            "A1": [(100, 1.7), (200, 1.5)],  # target=1.6, reaches at ~150
            "B1": [(100, 3.3), (200, 3.0)],  # target=3.2, reaches at ~133
            "C1": [(100, 3.4), (200, 2.9)],  # target=3.2, reaches at ~163
        }
        return run_time_to_quality_analysis(
            rows,
            metric="val_loss",
            rel_unigram=0.2,
            group_keys=["mode"],
            curve_reader=lambda row, metric: curves[row["run"]],
        )

    def test_cells_split_by_target_and_pairs_require_same_target(self):
        report = self._run()
        self.assertFalse(report["comparable"])
        cells = report["cells"]
        self.assertEqual(len(cells), 3)
        self.assertEqual(
            {(cell["label"], round(float(cell["target"]), 6)) for cell in cells},
            {
                ("mode=A（target=1.6）", 1.6),
                ("mode=B（target=3.2）", 3.2),
                ("mode=C（target=3.2）", 3.2),
            },
        )
        # A 的目标 1.6 与 B/C 的 3.2 不同，不得生成跨目标配对；
        # B/C 共享目标 3.2，应保留它们的配对。
        self.assertEqual(len(report["pairs"]), 1)
        pair = report["pairs"][0]
        self.assertEqual(set(pair["cells"]), {"mode=B（target=3.2）", "mode=C（target=3.2）"})
        self.assertIsNotNone(pair["mean_delta_steps"])
        self.assertTrue(any("按目标值分组" in item for item in report["advisories"]))
