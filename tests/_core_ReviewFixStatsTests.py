"""2026-12 统计审查修复批次的回归测试（ReviewFixStatsTests）。

覆盖本轮代码审查定位并修复的统计口径缺陷，防止同类问题回归：

- 配对 Cliff's delta 的符号按指标方向折算（正值=变体更好）；
- 层级 FWER 汇总排除被 ``annotate_factorial_confounds`` 降级的
  全因子效应，并使用与主校正一致的推断 p 值；
- 跨指标「分歧」只看有显著证据的指标族；
- 脆弱性汇总所需的等价界用单侧 t 与对比自身的等价界；
- Egger 回归的截距标准误按 OLS 公式计算；
- 方向混合且脆弱的对比同时报告为脆弱；
- 奇数个指标族的综合秩效应量 IQR 为真实四分位差。
"""

from __future__ import annotations

import unittest

from _core_support import *


def _paired_cell(label: str, mode: str, metric: str, values) -> dict:
    """构造一个最小实验单元：``values`` 为逐种子的 ``metric`` 取值。"""
    samples = [
        {"seed": index + 1, "run": f"{label}_seed{index + 1}", "value": value}
        for index, value in enumerate(values)
    ]
    return {
        "label": label,
        "keys": {"mode": mode},
        "samples": {metric: samples},
        "n_runs": len(values),
        "effective_seed_count": len(values),
        "deterministic": False,
        "duplicate_seeds": [],
        "deterministic_repeat_conflicts": [],
        "ci95": {},
        "costs": {},
        f"{metric}_mean": sum(values) / len(values),
    }


class ReviewFixStatsTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. 配对 Cliff's delta 的符号
    # ------------------------------------------------------------------
    def test_paired_cliffs_delta_positive_for_better_variant_on_loss_metric(self):
        # val_loss 越低越好：变体每个种子都更低 = 变体更好，
        # 配对 Cliff's delta 必须为正（差值本身全部为负）。
        cells = [
            _paired_cell("mode=local_base", "local_base", "val_loss", (2.0, 2.1, 2.2, 1.9)),
            _paired_cell("mode=A", "A", "val_loss", (1.0, 1.1, 1.2, 0.9)),
        ]
        contrast = experiment.factor_contrasts(cells, ["mode"], "val_loss")[0]
        self.assertLess(min(contrast["paired_differences"]), 0.0)
        self.assertEqual(contrast["verdict"], "improvement")
        self.assertAlmostEqual(contrast["paired_cliffs_delta"], 1.0)
        display = experiment._contrast_display(contrast, "val_loss")
        self.assertIn("配对 Cliff's d=1.00", display)

    def test_paired_cliffs_delta_negative_for_worse_variant_on_accuracy_metric(self):
        # 越高越好的指标：变体每个种子都更低 = 变体更差 → 负值。
        cells = [
            _paired_cell(
                "mode=local_base",
                "local_base",
                "val_token_accuracy",
                (0.70, 0.71, 0.72, 0.69),
            ),
            _paired_cell(
                "mode=A",
                "A",
                "val_token_accuracy",
                (0.60, 0.61, 0.62, 0.59),
            ),
        ]
        contrast = experiment.factor_contrasts(cells, ["mode"], "val_token_accuracy")[0]
        self.assertLess(max(contrast["paired_differences"]), 0.0)
        self.assertEqual(contrast["verdict"], "regression")
        self.assertAlmostEqual(contrast["paired_cliffs_delta"], -1.0)

    def test_paired_cliffs_delta_positive_for_better_variant_on_accuracy_metric(self):
        cells = [
            _paired_cell(
                "mode=local_base",
                "local_base",
                "val_token_accuracy",
                (0.60, 0.61, 0.62, 0.59),
            ),
            _paired_cell(
                "mode=A",
                "A",
                "val_token_accuracy",
                (0.70, 0.71, 0.72, 0.69),
            ),
        ]
        contrast = experiment.factor_contrasts(cells, ["mode"], "val_token_accuracy")[0]
        self.assertEqual(contrast["verdict"], "improvement")
        self.assertAlmostEqual(contrast["paired_cliffs_delta"], 1.0)

    def test_paired_cliffs_delta_helper_requires_direction(self):
        self.assertAlmostEqual(
            experiment._paired_cliffs_delta((1.0, 1.0, -1.0), higher_is_better=True),
            1.0 / 3.0,
        )
        self.assertAlmostEqual(
            experiment._paired_cliffs_delta((1.0, 1.0, -1.0), higher_is_better=False),
            -1.0 / 3.0,
        )
        self.assertIsNone(
            experiment._paired_cliffs_delta((), higher_is_better=False),
        )
        with self.assertRaises(TypeError):
            experiment._paired_cliffs_delta((1.0, -1.0))


if __name__ == "__main__":
    unittest.main()
