"""2026-12 统计/元分析审计回归测试（AuditStatsTests）。

覆盖本轮定位的两类统计正确性缺陷：

- 序贯边界数值积分在较大边界下欠分辨：固定 128 点 Gauss–Legendre
  铺在 [-b, b] 上，b=60 时会把标准正态尾积分算成 ~2e-4 的假越界，
  导致 α 花费边界把高界 60 当成根（K=10 O'Brien–Fleming 第二次查看
  z=60、累计 α 2.1e-4 而非 1.17e-5；K=50 Pocock 最终 FWER=0.69）。
  修复后每次查看的累计花费严格等于 α(t_k)，联合 FWER 回到 alpha，
  极早信息分数（花费函数下溢为 0）也不再抛 ValueError；
- ``meta_analyze`` 对 ``effects``/``variances`` 长度不一致时静默
  ``zip`` 截断套件，与 docstring 声明的长度必须一致不符；现显式
  抛 ValueError。

Run with: python -m unittest tests._core_AuditStatsTests -v
"""

from __future__ import annotations

import math
import unittest

from exp.analysis.sequential import (
    alpha_spending_boundaries,
    crossing_probability,
    exact_shape_boundaries,
    obrien_fleming_spending,
    pocock_spending,
)
from exp.part_050_meta import meta_analyze


def _equal_fractions(looks: int) -> list[float]:
    return [index / looks for index in range(1, looks + 1)]


class AuditStatsSequentialBoundaryTests(unittest.TestCase):
    """序贯边界标定：α 花费曲线与联合 FWER 必须在较大 K 下仍成立。"""

    def test_obrien_fleming_k10_spending_profile_matches_targets(self):
        fractions = _equal_fractions(10)
        boundaries = alpha_spending_boundaries(fractions, 0.05, "obrien_fleming")
        # 第 2 次查看（t=0.2）的累计花费目标 α(0.2)=1.17e-5：
        # 旧实现因高界 60 的积分误差返回 z=60、累计 2.10e-4。
        self.assertLess(boundaries[1]["critical_z"], 10.0)
        self.assertAlmostEqual(boundaries[1]["critical_z"], 4.3826, delta=0.01)
        for boundary, fraction in zip(boundaries, fractions, strict=True):
            self.assertAlmostEqual(
                boundary["cumulative_alpha"],
                obrien_fleming_spending(fraction, 0.05),
                delta=1e-8,
            )
        critical_z = [boundary["critical_z"] for boundary in boundaries]
        self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)

    def test_unequal_fractions_obrien_fleming_spending_targets(self):
        fractions = [0.01, 0.1, 1.0]
        boundaries = alpha_spending_boundaries(fractions, 0.05, "obrien_fleming")
        # 旧实现第 2 次查看 z=60.0（应为 ~6.2），最终 FWER=0.05021。
        self.assertAlmostEqual(boundaries[0]["critical_z"], 19.5996, delta=0.01)
        self.assertAlmostEqual(boundaries[1]["critical_z"], 6.1980, delta=0.01)
        for boundary, fraction in zip(boundaries, fractions, strict=True):
            self.assertAlmostEqual(
                boundary["cumulative_alpha"],
                obrien_fleming_spending(fraction, 0.05),
                delta=1e-8,
            )
        critical_z = [boundary["critical_z"] for boundary in boundaries]
        self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)

    def test_pocock_k50_fwer_matches_alpha(self):
        fractions = _equal_fractions(50)
        boundaries = alpha_spending_boundaries(fractions, 0.05, "pocock")
        # 旧实现在 K=50 时累计 α 漂移到 0.69：末次边界塌到 1.276。
        for boundary, fraction in zip(boundaries, fractions, strict=True):
            self.assertGreater(boundary["critical_z"], 1.5)
            self.assertAlmostEqual(
                boundary["cumulative_alpha"],
                pocock_spending(fraction, 0.05),
                delta=1e-8,
            )
        critical_z = [boundary["critical_z"] for boundary in boundaries]
        self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)

    def test_exact_shape_boundaries_large_looks_attain_fwer(self):
        for looks, shape in ((20, "obrien_fleming"), (20, "pocock"), (50, "pocock")):
            fractions = _equal_fractions(looks)
            boundaries = exact_shape_boundaries(looks, 0.05, shape)
            critical_z = [boundary["critical_z"] for boundary in boundaries]
            self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)
            self.assertAlmostEqual(boundaries[-1]["cumulative_alpha"], 0.05, delta=1e-8)
            if shape == "pocock":
                self.assertLess(
                    max(critical_z) - min(critical_z),
                    1e-8,
                )

    def test_very_early_fractions_with_underflowed_spending_do_not_crash(self):
        # t=0.001 时 O'Brien–Fleming 花费下溢为 0；旧实现把 0 传给
        # 分位数函数直接抛 ValueError。
        fractions = [0.001, 0.01, 0.1, 1.0]
        boundaries = alpha_spending_boundaries(fractions, 0.05, "obrien_fleming")
        self.assertEqual(len(boundaries), len(fractions))
        critical_z = [boundary["critical_z"] for boundary in boundaries]
        self.assertTrue(all(math.isfinite(value) and value > 0.0 for value in critical_z))
        self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)
        # 第 2 次查看（t=0.01）恢复为 19.6 附近的合理边界。
        self.assertAlmostEqual(critical_z[1], 19.5981, delta=0.01)
        self.assertAlmostEqual(critical_z[-1], 1.9600, delta=0.01)


class AuditStatsMetaAnalyzeInputTests(unittest.TestCase):
    """meta_analyze 输入长度必须一致，不能静默截断套件。"""

    def test_meta_analyze_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            meta_analyze([-0.30, -0.20, -0.10], [0.01, 0.04])
        with self.assertRaises(ValueError):
            meta_analyze([-0.30, -0.20], [0.01, 0.04, 0.09])

    def test_meta_analyze_equal_lengths_still_available(self):
        result = meta_analyze([-0.30, -0.20, -0.10], [0.01, 0.04, 0.09])
        self.assertTrue(result.get("available"))
        self.assertEqual(result.get("k"), 3)
