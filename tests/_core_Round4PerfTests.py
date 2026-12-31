"""Round-4 T6 性能修复回归测试：TOST 零效应功效快路径与 margin 缓存。

覆盖 T6 发现 1（``--plan-design`` 病理慢路径）：

1. ``_tost_power(effect=0, ...)`` 直接复用中心 t 双侧尾概率，不再走
   ``_tost_power_normal_mix`` 的 2400 段 Simpson × 每节点不完全 Gamma；
   结果与 SciPy / 解析参考在 1e-9 内一致，非零效应路径保持原实现。
2. ``_tost_margin_for_power`` 的 ``margin/se`` 比值只依赖
   ``(df, target_power, alpha)``，结果按 ``se`` 缩放并做 LRU 缓存；
   缓存后不再重复 200 次二分求根。
3. 3 种子 + 预注册 ``equivalence_margin`` 的
   ``preregistration_power_plan`` 从约 49–71s 降到秒级；``power_sensitivity``
   的 ``sd_multiplier=1.0`` 复用 base 条目，数值与旧实现一致。

Run with: python -m pytest tests/_core_Round4PerfTests.py -q -p no:cacheprovider
"""

from __future__ import annotations

import math
import time
import unittest
from unittest import mock

from tests._core_support import _load_experiment

experiment = _load_experiment()


# 3 种子 + 预注册 equivalence_margin 的合法 power 块（与 T6 复现探针同参）。
_PROBE_POWER = {
    "expected_seed_sd_relative": 0.05,
    "target_power": 0.8,
    "alpha": 0.05,
    "planned_comparisons": 2,
    "planned_contrasts": ["pairwise"],
    "expected_attrition_rate": 0.0,
    "pilot_calibration": "point",
    "plan_equivalence": False,
    "underpowered_acknowledged": True,
    "justification": "probe",
}


class Round4TostPowerFastPathTests(unittest.TestCase):
    """T6 发现 1：零效应 TOST 功效快路径与数值一致性。"""

    @staticmethod
    def _clear_margin_cache() -> None:
        cache = getattr(experiment, "_tost_margin_ratio_for_power", None)
        if cache is not None and hasattr(cache, "cache_clear"):
            cache.cache_clear()

    def test_zero_effect_power_matches_scipy_reference(self):
        # 参考值由 scipy.stats.t（df=inf 用 norm）独立计算：
        # P(|T_df| <= margin - t_{1-alpha,df})，margin/se=1。
        references = (
            (1.0, 10.0, 0.05, 0.831357454530661),
            (1.0, 20.0, 0.05, 0.9535672253656701),
            (2.0, 2.5, 0.05, 0.0),
            (2.0, 4.0, 0.05, 0.6069382799058942),
            (2.0, 6.19, 0.05, 0.9178413622717677),
            (2.0, 6.19, 0.025, 0.8002638751486273),
            (3.0, 2.5, 0.05, 0.10728153359871861),
            (3.0, 4.0, 0.05, 0.8018127724326709),
            (5.0, 4.0, 0.016666666666666666, 0.6738796420624285),
            (10.0, 4.0, 0.05, 0.9464415836008607),
            (100.0, 4.0, 0.05, 0.9787166753647892),
            (1.0e6, 4.0, 0.05, 0.981484321249922),
            (float("inf"), 4.0, 0.05, 0.9814845892530092),
            (float("inf"), 6.19, 0.025, 0.9999766346099344),
        )
        for df, margin, alpha, expected in references:
            power = experiment._tost_power(0.0, 1.0, df, margin, alpha)
            self.assertIsNotNone(power)
            self.assertAlmostEqual(
                float(power),
                expected,
                delta=1.0e-9,
                msg=f"df={df} margin={margin} alpha={alpha}",
            )

    def test_zero_effect_power_does_not_call_chi_mix_or_noncentral_cdf(self):
        # 旧路径在 df=2、upper≈1.89 时进入 2400 段 Simpson（单次 50–80ms）；
        # 快路径必须完全不触发这两条慢路径。
        def _forbidden(*_args, **_kwargs):
            raise AssertionError("零效应 TOST 功效不应进入 chi 混合/非中心 t CDF 慢路径")

        with (
            mock.patch.object(experiment, "_tost_power_normal_mix", side_effect=_forbidden),
            mock.patch.object(experiment, "_noncentral_t_cdf", side_effect=_forbidden),
        ):
            power = experiment._tost_power(0.0, 1.0, 2.0, 6.19, 0.05)
        self.assertIsNotNone(power)
        self.assertAlmostEqual(float(power), 0.9178413622717677, delta=1.0e-9)

    def test_nonzero_effect_power_keeps_original_path_and_values(self):
        # 非零效应（非中心 t）不受快路径影响，沿用既有回归参考值。
        for df, expected in (
            (2.0, 0.3678579568413044),
            (0.5, 0.25619706631310957),
        ):
            power = experiment._tost_power(1.0, 1.0e-5, df, 1.0, 0.05)
            self.assertIsNotNone(power)
            self.assertAlmostEqual(
                float(power),
                expected,
                delta=expected * 1.0e-9,
            )
        tiny = experiment._tost_power(-1.0e-3, 1.0e-4, 10.0, 1.0e-3, 1.0e-6)
        self.assertIsNotNone(tiny)
        self.assertAlmostEqual(
            float(tiny),
            9.814390514141384e-23,
            delta=9.814390514141384e-23 * 1.0e-9,
        )

    def test_margin_for_power_caches_ratio_and_scales_with_se(self):
        self._clear_margin_cache()
        ratio = experiment._tost_margin_for_power(1.0, 2.0, 0.8, 0.05)
        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(float(ratio), 4.80560366351779, delta=1.0e-9)
        info_after_first = experiment._tost_margin_ratio_for_power.cache_info()
        self.assertEqual(info_after_first.misses, 1)
        self.assertEqual(info_after_first.hits, 0)

        scaled = experiment._tost_margin_for_power(1.0e-200, 2.0, 0.8, 0.05)
        self.assertIsNotNone(scaled)
        self.assertAlmostEqual(float(scaled) / 1.0e-200, float(ratio), places=12)
        info_after_scaled = experiment._tost_margin_ratio_for_power.cache_info()
        self.assertEqual(info_after_scaled.misses, 1)
        self.assertGreaterEqual(info_after_scaled.hits, 1)

        # 不同 (df, target, alpha) 必须各自缓存，不能串用比值。
        other = experiment._tost_margin_for_power(1.0, 5.0, 0.8, 0.05)
        self.assertIsNotNone(other)
        self.assertAlmostEqual(float(other), 3.4909324221568827, delta=1.0e-9)
        self.assertEqual(experiment._tost_margin_ratio_for_power.cache_info().misses, 2)

    def test_margin_for_power_preserves_extreme_and_invalid_inputs(self):
        self._clear_margin_cache()
        self.assertIsNone(experiment._tost_margin_for_power(1.0e308, 2.0))
        self.assertIsNone(experiment._tost_margin_for_power(-1.0, 10.0))
        self.assertIsNone(experiment._tost_margin_for_power(1.0, float("nan")))
        self.assertEqual(
            experiment._tost_margin_for_power(0.0, 10.0),
            0.0,
        )
        inf_margin = experiment._tost_margin_for_power(1.0, float("inf"), 0.8, 0.05)
        self.assertIsNotNone(inf_margin)
        self.assertAlmostEqual(float(inf_margin), 2.9264051924960726, delta=1.0e-12)

    def test_extreme_alpha_margin_still_reaches_target_power(self):
        self._clear_margin_cache()
        for alpha in (1.0e-30, 1.0e-100, 1.0e-300):
            margin = experiment._tost_margin_for_power(1.0, 5.0, 0.8, alpha)
            self.assertIsNotNone(margin)
            power = experiment._tost_power(0.0, 1.0, 5.0, margin, alpha)
            self.assertIsNotNone(power)
            self.assertGreaterEqual(float(power), 0.8)


class Round4PowerPlanPerformanceTests(unittest.TestCase):
    """T6 发现 1：3 种子 + equivalence_margin 功效计划的端到端性能与数值。"""

    @staticmethod
    def _plan():
        return experiment.preregistration_power_plan(
            dict(_PROBE_POWER),
            0.01,
            3,
            3,
            contrast_types=["pairwise"],
            equivalence_margin=0.01,
        )

    def test_three_seed_equivalence_power_plan_is_seconds_not_minutes(self):
        cache = getattr(experiment, "_tost_margin_ratio_for_power", None)
        if cache is not None and hasattr(cache, "cache_clear"):
            cache.cache_clear()
        normal_mix_calls = 0
        original_normal_mix = experiment._tost_power_normal_mix

        def _counting_normal_mix(*args, **kwargs):
            nonlocal normal_mix_calls
            normal_mix_calls += 1
            return original_normal_mix(*args, **kwargs)

        with mock.patch.object(
            experiment, "_tost_power_normal_mix", side_effect=_counting_normal_mix
        ):
            started = time.perf_counter()
            plan = self._plan()
            elapsed = time.perf_counter() - started

        # 旧实现约 49–71s；修复后约 1.5–2s。阈值放宽以吸收 CI 负载，
        # 同时仍能抓住病理慢路径回归；真正的慢路径回归还会被上面的
        # normal_mix_calls == 0 / 缓存命中结构断言直接捕获。
        self.assertLess(
            elapsed,
            20.0,
            f"3 种子 + equivalence_margin 的功效计划耗时 {elapsed:.2f}s（旧实现约 49–71s）",
        )
        # 功效计划里的 TOST 调用全部是 effect=0；不应再有 chi 混合积分。
        self.assertEqual(normal_mix_calls, 0)

        # 数值 / 字段快照（与修复前旧实现逐字段对比，仅 margin 目标值因
        # 中心 t 精确化产生 ~1e-14 相对差）。
        self.assertFalse(plan["adequate"])
        self.assertFalse(plan["superiority_adequate"])
        self.assertFalse(plan["equivalence_adequate"])
        self.assertEqual(plan["binding_contrast"], "pairwise")
        self.assertIsNone(plan["required_seeds_for_t"])
        self.assertIsNone(plan["required_seeds_with_attrition"])
        self.assertEqual(plan["required_seeds"], 7)
        self.assertEqual(plan["planned_seeds"], 3)
        self.assertEqual(plan["planned_usable_seeds"], 3)
        self.assertAlmostEqual(plan["alpha_bonferroni"], 0.025, places=15)
        self.assertAlmostEqual(
            plan["minimum_detectable_effect_relative"],
            0.23124101839644076,
            delta=1.0e-9,
        )
        self.assertAlmostEqual(
            plan["achieved_power_at_min_effect"],
            0.027884163223842656,
            delta=1.0e-9,
        )
        self.assertAlmostEqual(
            plan["contrast_power"]["pairwise"]["equivalence_margin_for_target_power"],
            0.17863999098269648,
            delta=1.0e-11,
        )
        self.assertEqual(
            [entry["sd_multiplier"] for entry in plan["power_sensitivity"]],
            [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        )
        # margin/se 比值对 (df=2, alpha=0.0167, target=0.8) 只需一次求根，
        # 其余 5 个敏感性条目命中缓存。
        cache_info = cache.cache_info()
        self.assertEqual(cache_info.misses, 1)
        self.assertGreaterEqual(cache_info.hits, 5)

    def test_sensitivity_multiplier_one_reuses_base_contrast_entry(self):
        calls: list[tuple[object, ...]] = []
        original_entry = experiment._contrast_power_entry

        def _counting_entry(*args, **kwargs):
            calls.append(args[:3])
            return original_entry(*args, **kwargs)

        with mock.patch.object(experiment, "_contrast_power_entry", side_effect=_counting_entry):
            plan = self._plan()
        # 1 个 base + 5 个非 1.0 倍数 = 6 次；旧实现是 1 + 6 = 7 次。
        self.assertEqual(len(calls), 6)
        base_entry = plan["contrast_power"]["pairwise"]
        one_entry = plan["power_sensitivity"][2]
        self.assertEqual(one_entry["sd_multiplier"], 1.0)
        for key in (
            "binding_contrast",
            "required_seeds_for_t",
            "required_seeds_with_attrition",
            "achieved_power_at_min_effect",
            "equivalence_adequate_at_planned_seeds",
            "adequate_at_planned_seeds",
        ):
            self.assertIn(key, one_entry)
        self.assertEqual(
            one_entry["required_seeds_for_t"],
            base_entry["required_seeds_for_t"],
        )
        self.assertEqual(
            one_entry["required_seeds_with_attrition"],
            base_entry["required_seeds_with_attrition"],
        )
        self.assertEqual(
            one_entry["achieved_power_at_min_effect"],
            base_entry["achieved_power_at_min_effect"],
        )
        self.assertEqual(one_entry["binding_contrast"], plan["binding_contrast"])


class Round4PilotSizeRequiredSeedsTests(unittest.TestCase):
    """``plan_pilot_size`` 的轻量必需种子路径必须与完整功效计划同口径。"""

    def test_required_seeds_helper_matches_full_power_plan(self):
        for sd, contrasts in (
            # 0.025（baseline 的 0.5× 敏感性档）给出非空 required_seeds
            # （62），覆盖 required_t 可达与不可达两种分支；多对比类型
            # 则核对 binding 选择一致。
            (0.025, ["pairwise"]),
            (0.05, ["pairwise", "interaction"]),
        ):
            power = dict(_PROBE_POWER)
            power["expected_seed_sd_relative"] = sd
            full = experiment.preregistration_power_plan(
                power,
                0.01,
                3,
                3,
                contrast_types=contrasts,
                equivalence_margin=0.01,
            )
            light = experiment._power_plan_required_seeds(
                power,
                0.01,
                3,
                3,
                contrast_types=contrasts,
            )
            self.assertEqual(
                light["binding_contrast"],
                full["binding_contrast"],
                msg=f"sd={sd} contrasts={contrasts}",
            )
            self.assertEqual(
                light["required_seeds_with_attrition"],
                full["required_seeds_with_attrition"],
                msg=f"sd={sd} contrasts={contrasts}",
            )
            self.assertEqual(
                light["planned_comparisons"],
                full["planned_comparisons"],
            )

    def test_required_seeds_helper_preserves_invalid_power_fallbacks(self):
        # 与 preregistration_power_plan 相同的防御性回退：坏 sd/alpha/
        # planned_comparisons 不应抛异常，且 binding/required 与完整计划一致。
        power = {
            "expected_seed_sd_relative": "not-a-number",
            "target_power": 3.0,
            "alpha": -1.0,
            "planned_comparisons": "bad",
            "planned_contrasts": ["main"],
        }
        full = experiment.preregistration_power_plan(power, 0.01, 2, 2)
        light = experiment._power_plan_required_seeds(power, 0.01, 2, 2)
        self.assertEqual(
            light["binding_contrast"],
            full["binding_contrast"],
        )
        self.assertEqual(
            light["required_seeds_with_attrition"],
            full["required_seeds_with_attrition"],
        )
        self.assertEqual(
            light["planned_comparisons"],
            full["planned_comparisons"],
        )


if __name__ == "__main__":
    unittest.main()
