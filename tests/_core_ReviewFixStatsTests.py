"""2026-12 统计审查修复批次的回归测试（ReviewFixStatsTests）。

覆盖本轮代码审查定位并修复的统计口径缺陷，防止同类问题回归：

- 配对 Cliff's delta 的符号按指标方向折算（正值=变体更好）；
- 层级 FWER 汇总排除被 ``annotate_factorial_confounds`` 降级的
  全因子效应，并使用与主校正一致的推断 p 值；
- 跨指标「分歧」只看有显著证据的指标族；
- 脆弱性汇总所需的等价界用单侧 t 与对比自身的等价界；
- Egger 回归的截距标准误按 OLS 公式计算；
- 方向混合且脆弱的对比同时报告为脆弱，advisory 给出真实的
  正/负种子数；
- 奇数个指标族的综合秩效应量 IQR 为真实四分位差；
- Holm 助手只保留 part_026 的权威定义；
- 死局部变量：声明模型一致性与序贯查看的消融覆盖门；
- p-curve 不再把同一个二项检验当成「z-curve」独立佐证；
- 显式对比家族的显著性按声明的校正方式与 alpha 判定；
- 序贯查看把相对等价界换算成绝对界；
- 贝叶斯方向概率 P(δ>0|D) 用以 0.5 为无信息点的分带标签；
- ``--compare-baseline`` 家族的未校正判定与缺失字段与
  ``factor_contrasts`` 同口径。
"""

from __future__ import annotations

import unittest
from typing import ClassVar

from _core_support import *


def _paired_cell(label: str, mode: str, metric: str, values) -> dict:
    """构造一个最小实验单元：``values`` 为逐种子的 ``metric`` 取值。"""
    return _multi_metric_cell(label, mode, {metric: values})


def _multi_metric_cell(label: str, mode: str, samples: dict) -> dict:
    """构造一个最小实验单元：``samples`` 为 {指标: 逐种子取值}。"""
    cell = {
        "label": label,
        "keys": {"mode": mode},
        "samples": {
            metric: [
                {"seed": index + 1, "run": f"{label}_seed{index + 1}", "value": value}
                for index, value in enumerate(values)
            ]
            for metric, values in samples.items()
        },
        "n_runs": max(len(values) for values in samples.values()),
        "effective_seed_count": max(len(values) for values in samples.values()),
        "deterministic": False,
        "duplicate_seeds": [],
        "deterministic_repeat_conflicts": [],
        "ci95": {},
        "costs": {},
    }
    for metric, values in samples.items():
        cell[f"{metric}_mean"] = sum(values) / len(values)
    return cell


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

    # ------------------------------------------------------------------
    # 2. 层级 FWER 汇总对混杂全因子效应的处理
    # ------------------------------------------------------------------
    @staticmethod
    def _hierarchy(factorial):
        return experiment._hierarchical_multiplicity_report(
            [],
            [],
            alignment=None,
            registry=None,
            factorial=factorial,
            aggregates=[],
            metric="val_loss",
        )

    def test_hierarchical_report_excludes_confounded_factorial_effects(self):
        # annotate_factorial_confounds 降级后的真实形态：没有 confounded
        # 键，只有 claim="confounded" 与 structural_confounded。
        factorial = {
            "effects": [
                {
                    "design": "A vs local_base",
                    "effect_name": "merge_main",
                    "p_value": 0.001,
                    "claim": "confounded",
                    "structural_confounded": True,
                    "controlled_variables_ok": False,
                },
                {
                    "design": "A vs local_base",
                    "effect_name": "balance_main",
                    "p_value": 0.04,
                    "claim": "supports_component",
                },
                {
                    "design": "A vs local_base",
                    "effect_name": "legacy_flag",
                    "p_value": 0.001,
                    "confounded": True,
                },
                # 其余阻塞类 claim（与组件裁决的 _COMPONENT_BLOCKING_CLAIMS
                # 同一口径）同样不可归因，不能留在次要层。
                {
                    "design": "A vs local_base",
                    "effect_name": "width_main",
                    "p_value": 0.001,
                    "claim": "balance_confounded",
                },
                {
                    "design": "A vs local_base",
                    "effect_name": "cost_main",
                    "p_value": 0.001,
                    "claim": "unverified_controls",
                },
            ]
        }
        report = self._hierarchy(factorial)
        self.assertEqual(
            [entry["label"] for entry in report["excluded"]],
            [
                "A vs local_base/merge_main",
                "A vs local_base/legacy_flag",
                "A vs local_base/width_main",
                "A vs local_base/cost_main",
            ],
        )
        self.assertEqual(
            [entry.get("claim") for entry in report["excluded"]],
            ["confounded", None, "balance_confounded", "unverified_controls"],
        )
        for entry in report["excluded"]:
            self.assertEqual(entry["family"], "factorial")
            self.assertEqual(entry["reason"], "confounded_unattributable")
        secondary = report["layers"]["secondary"]
        self.assertEqual(secondary["family_size"], 1)
        self.assertEqual(
            [entry["label"] for entry in secondary["entries"]],
            ["A vs local_base/balance_main"],
        )

    def test_hierarchical_report_sees_annotate_factorial_confounds_output(self):
        # 走真实的 annotate_factorial_confounds：受控变量违规与结构
        # 混杂都会把效应降级为 confounded，层级汇总必须把它们排除。
        factorial = {
            "effects": [
                {
                    "design": "A vs local_base",
                    "effect_name": "merge_main",
                    "delayed_mode": "A",
                    "p_value": 0.001,
                    "significant": True,
                    "claim": "supports_component",
                },
                {
                    "design": "B vs local_base",
                    "effect_name": "merge_main",
                    "delayed_mode": "B",
                    "p_value": 0.20,
                    "significant": False,
                    "claim": "not_significant",
                },
            ]
        }
        experiment.annotate_factorial_confounds(factorial, {"ok": False}, {})
        self.assertNotIn("confounded", factorial["effects"][0])
        self.assertEqual(factorial["effects"][0]["claim"], "confounded")
        factorial["effects"][1]["claim"] = "supports_component"
        experiment.annotate_factorial_confounds(
            factorial,
            {"ok": True},
            {"structural_confounds": [{"type": "k1_mismatch"}]},
        )
        self.assertTrue(factorial["effects"][1]["structural_confounded"])
        report = self._hierarchy(factorial)
        self.assertEqual(len(report["excluded"]), 2)
        self.assertEqual(report["layers"]["secondary"]["family_size"], 0)

    def test_hierarchical_report_uses_sign_flip_fallback_p_value(self):
        # 退化样本：参数 p 为空，主校正（part_028）按符号翻转 p 判定；
        # 层级汇总若只读 p_value 会把检验悄悄移出家族。
        factorial = {
            "effects": [
                {
                    "design": "A vs local_base",
                    "effect_name": "merge_main",
                    "p_value": None,
                    # 7 个种子精确符号翻转的最小可达双侧 p = 2/2^7。
                    "randomization_p_value": 0.015625,
                }
            ]
        }
        report = self._hierarchy(factorial)
        secondary = report["layers"]["secondary"]
        self.assertEqual(secondary["family_size"], 1)
        self.assertAlmostEqual(secondary["entries"][0]["p_value"], 0.015625)
        # 次要层 Holm α=0.025：符号翻转 p 在该口径下显著。
        self.assertTrue(secondary["entries"][0]["significant"])

    def test_hierarchical_report_contrast_uses_sign_flip_fallback_p_value(self):
        # 零方差配对差：参数 t 无定义（p_value=None），factor_contrasts
        # 的主校正按精确符号翻转 p=2/2^6=0.03125 判定显著；层级
        # 汇总必须用同一 p 值，否则该对比会从家族里消失。
        cells = [
            _paired_cell("mode=local_base", "local_base", "val_loss", (2.0,) * 6),
            _paired_cell("mode=A", "A", "val_loss", (1.5,) * 6),
        ]
        contrast = experiment.factor_contrasts(cells, ["mode"], "val_loss")[0]
        self.assertIsNone(contrast["p_value"])
        self.assertTrue(contrast["significant"])
        self.assertEqual(contrast["p_value_source"], "randomization_sign_flip")
        report = experiment._hierarchical_multiplicity_report(
            [contrast],
            [],
            alignment=None,
            registry=None,
            factorial=None,
            aggregates=cells,
            metric="val_loss",
        )
        exploratory = report["layers"]["exploratory"]
        self.assertEqual(exploratory["family_size"], 1)
        self.assertAlmostEqual(exploratory["entries"][0]["p_value"], 0.03125)

    # ------------------------------------------------------------------
    # 3. 跨指标分歧只看有显著证据的指标族
    # ------------------------------------------------------------------
    # 两个族的检验都不显著（p≈0.61），但族内 Cliff's δ 中位数符号
    # 相反：loss 族 +0.125（变体更低）、accuracy 族 −0.125（变体更
    # 低 = 更差）。
    _NOISY_BASELINE: ClassVar[dict] = {
        "val_loss": (2.0, 3.0, 4.0, 5.0),
        "val_token_accuracy": (0.60, 0.50, 0.70, 0.40),
    }
    _NOISY_VARIANT: ClassVar[dict] = {
        "val_loss": (1.9, 3.3, 3.7, 4.8),
        "val_token_accuracy": (0.59, 0.53, 0.67, 0.38),
    }

    def _cross_metric_contrast(self, variant_samples):
        cells = [
            _multi_metric_cell("mode=local_base", "local_base", self._NOISY_BASELINE),
            _multi_metric_cell("mode=A", "A", variant_samples),
        ]
        return experiment.factor_contrasts(cells, ["mode"], "val_loss")[0]

    def test_cross_metric_divergence_ignores_non_significant_families(self):
        contrast = self._cross_metric_contrast(self._NOISY_VARIANT)
        families = {entry["family"]: entry for entry in contrast["cross_metric"]["families"]}
        self.assertEqual(families["loss"]["n_significant"], 0)
        self.assertEqual(families["accuracy"]["n_significant"], 0)
        self.assertEqual(families["loss"]["improvement_direction"], "improves")
        self.assertEqual(families["accuracy"]["improvement_direction"], "degrades")
        self.assertFalse(contrast["cross_metric_divergent"])
        self.assertIsNone(contrast["cross_metric_summary"]["marker"])
        self.assertEqual(contrast["cross_metric_summary"]["divergent_families"], [])

    def test_cross_metric_divergence_ignores_non_significant_minority(self):
        # loss 族显著改善、accuracy 族不显著但点估计变差：只有有显著
        # 证据的族参与分歧判定，不能把噪声点估计读成结论冲突。
        variant = dict(self._NOISY_VARIANT)
        variant["val_loss"] = (1.0, 2.05, 3.0, 4.1)
        contrast = self._cross_metric_contrast(variant)
        families = {entry["family"]: entry for entry in contrast["cross_metric"]["families"]}
        self.assertEqual(families["loss"]["n_significant"], 1)
        self.assertEqual(families["loss"]["improvement_direction"], "improves")
        self.assertEqual(families["accuracy"]["improvement_direction"], "degrades")
        self.assertFalse(contrast["cross_metric_divergent"])

    def test_cross_metric_divergence_still_sees_significant_opposition(self):
        # 对照：两个族都显著且方向相反时仍必须判分歧。
        variant = dict(self._NOISY_VARIANT)
        variant["val_loss"] = (1.0, 2.05, 3.0, 4.1)
        variant["val_token_accuracy"] = (0.50, 0.45, 0.60, 0.30)
        contrast = self._cross_metric_contrast(variant)
        families = {entry["family"]: entry for entry in contrast["cross_metric"]["families"]}
        self.assertEqual(families["loss"]["n_significant"], 1)
        self.assertEqual(families["accuracy"]["n_significant"], 1)
        self.assertTrue(contrast["cross_metric_divergent"])
        self.assertEqual(
            contrast["cross_metric_summary"]["marker"],
            "[metric-divergence]",
        )

    def test_cross_metric_report_counts_evidence_from_metric_entries(self):
        # 旧/手工剖面缺 n_significant 字段时，按指标条目自身的显著性
        # 判断是否有显著证据。
        profile = {
            "metrics": [
                {
                    "metric": "val_loss",
                    "family": "loss",
                    "improvement_direction": "improves",
                    "significant": True,
                },
                {
                    "metric": "val_token_accuracy",
                    "family": "accuracy",
                    "improvement_direction": "degrades",
                    "significant": False,
                },
            ],
            "families": [
                {"family": "loss", "improvement_direction": "improves"},
                {"family": "accuracy", "improvement_direction": "degrades"},
            ],
        }
        report = experiment._cross_metric_consistency_report(profile)
        self.assertFalse(report["cross_metric_divergent"])
        profile["metrics"][1]["significant"] = True
        report = experiment._cross_metric_consistency_report(profile)
        self.assertTrue(report["cross_metric_divergent"])

    # ------------------------------------------------------------------
    # 4. 脆弱性汇总的所需等价界：单侧 t + 对比自身的等价界
    # ------------------------------------------------------------------
    @staticmethod
    def _fragile_contrast(equivalence_margin=None):
        rows = []
        for index, difference in enumerate((1.0, 1.0, 1.0, 1.0, 3.0)):
            seed = index + 1
            rows.append(
                {"run": f"base{seed}", "mode": "local_base", "seed": seed, "val_loss": 10.0}
            )
            rows.append(
                {
                    "run": f"A{seed}",
                    "mode": "A",
                    "seed": seed,
                    "val_loss": 10.0 + difference,
                }
            )
        aggregates = experiment.aggregate_runs(rows, ["mode"])
        contrasts = experiment.factor_contrasts(
            aggregates,
            ["mode"],
            "val_loss",
            equivalence_margin=equivalence_margin,
        )
        return contrasts[0]

    def test_fragility_summary_margin_needed_matches_equivalence_calculation(self):
        contrast = self._fragile_contrast(equivalence_margin=0.05)
        summary = experiment._fragility_summary([contrast])
        entry = summary["entries"][0]
        self.assertEqual(entry["verdict"], "fragile")
        # 与 part_026 _attach_power_equivalence 对同一对比算出的
        # 「主张等价所需的最小对称界」一致。
        self.assertAlmostEqual(
            entry["equivalence_margin_needed"],
            contrast["equivalence_margin_needed"],
        )
        # 单侧 t_{1-α}(df)·se（这里 df=4，t=2.1318），不是双侧
        # t_{1-α/2}=2.776：汇总值必须小于 |Δ| + 双侧半宽。
        se = contrast["se"]
        df = contrast["df"]
        delta_abs = abs(contrast["delta"])
        self.assertAlmostEqual(
            entry["equivalence_margin_needed"],
            delta_abs + experiment._t_critical(df, 0.10) * se,
        )
        self.assertLess(
            entry["equivalence_margin_needed"],
            delta_abs + experiment._t_critical(df, 0.05) * se - 1e-6,
        )
        # 效应 1.4 远超 5% 界（0.5）：阻塞原因是效应超界。
        self.assertEqual(entry["equivalence_blocker"], "effect_exceeds_margin")

    @staticmethod
    def _hand_built_contrast(extra):
        record = {
            "baseline": "b",
            "variant": "A",
            "factor": "mode",
            "significant": True,
            "test": "paired_t",
            "mean_baseline": 10.0,
            "delta": 0.2,
            "se": 0.05,
            "df": 8.0,
            "n_pairs": 9,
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
        record.update(extra)
        return record

    def test_fragility_summary_uses_contrast_own_margin(self):
        # |Δ|=0.2、基线均值 10：1% 界 = 0.1（效应超界），5% 界 = 0.5
        # （界内）。阻塞原因必须按对比自身声明的等价界判定。
        wide = experiment._fragility_summary(
            [self._hand_built_contrast({"equivalence_margin": 0.05})]
        )["entries"][0]
        narrow = experiment._fragility_summary(
            [self._hand_built_contrast({"equivalence_margin": 0.01})]
        )["entries"][0]
        # 未声明等价界的旧/手工记录：退回默认 1% 界。
        default_record = self._hand_built_contrast({})
        self.assertNotIn("equivalence_margin", default_record)
        default = experiment._fragility_summary([default_record])["entries"][0]
        self.assertEqual(narrow["equivalence_blocker"], "effect_exceeds_margin")
        self.assertEqual(default["equivalence_blocker"], "effect_exceeds_margin")
        self.assertNotEqual(wide["equivalence_blocker"], "effect_exceeds_margin")
        # 所需等价界不随声明界变化（只取决于 |Δ|、se、df）。
        self.assertEqual(
            wide["equivalence_margin_needed"],
            narrow["equivalence_margin_needed"],
        )

    def test_fragility_summary_does_not_print_margin_needed_as_mde(self):
        summary = experiment._fragility_summary([self._fragile_contrast()])
        self.assertTrue(summary["advisories"])
        for message in summary["advisories"]:
            self.assertNotIn("MDE", message)
        self.assertIn("主张等价所需等价界", summary["advisories"][0])

    # ------------------------------------------------------------------
    # 5. Egger 回归：截距标准误必须是 OLS 截距的标准误
    # ------------------------------------------------------------------
    def test_egger_t_matches_ols_intercept(self):
        import scipy.stats

        variances = (0.01, 0.02, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49)
        effects = (-0.31, -0.22, -0.30, -0.55, -0.62, -0.78, -0.95, -1.10)
        result = experiment.egger_regression_test(list(effects), list(variances))
        self.assertTrue(result["available"])
        ses = np.sqrt(np.asarray(variances, dtype=float))
        precisions = 1.0 / ses
        snd = np.asarray(effects, dtype=float) / ses
        design = np.column_stack([np.ones(len(effects)), precisions])
        beta, *_ = np.linalg.lstsq(design, snd, rcond=None)
        residuals = snd - design @ beta
        sigma_squared = float(residuals @ residuals) / (len(effects) - 2)
        cov_beta = sigma_squared * np.linalg.inv(design.T @ design)
        t_ols = float(beta[0]) / math.sqrt(cov_beta[0, 0])
        p_ols = 2.0 * scipy.stats.t.sf(abs(t_ols), len(effects) - 2)
        self.assertAlmostEqual(result["intercept"], float(beta[0]), places=12)
        self.assertAlmostEqual(result["slope"], float(beta[1]), places=12)
        self.assertAlmostEqual(result["t"], t_ols, places=10)
        self.assertAlmostEqual(result["p_value"], p_ols, places=10)
        # 旧实现把残差标准差当成截距标准误，t 与 OLS 明显不同。
        naive_t = float(beta[0]) / math.sqrt(sigma_squared)
        self.assertGreater(abs(result["t"] - naive_t), 0.5)

    def test_egger_degenerate_precision_is_not_tested(self):
        # 全部精度相同：设计矩阵两列共线，检验不可用而不是抛异常
        # 或伪造显著性。
        result = experiment.egger_regression_test(
            [-0.2, -0.3, -0.1, 0.05],
            [0.04, 0.04, 0.04, 0.04],
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["t"], 0.0)
        self.assertEqual(result["p_value"], 1.0)
        self.assertFalse(result["significant"])

    # ------------------------------------------------------------------
    # 6. 方向混合：文案给出真实计数；与脆弱并存时同时按脆弱报告
    # ------------------------------------------------------------------
    @staticmethod
    def _paired_loss_contrast(differences):
        """基线每个种子 val_loss=10.0，变体 = 10.0 + 逐种子差值。"""
        cells = [
            _paired_cell("mode=local_base", "local_base", "val_loss", (10.0,) * len(differences)),
            _paired_cell(
                "mode=A",
                "A",
                "val_loss",
                tuple(10.0 + difference for difference in differences),
            ),
        ]
        return experiment.factor_contrasts(cells, ["mode"], "val_loss")[0]

    @staticmethod
    def _advisory(summary, needle):
        return next(message for message in summary["advisories"] if needle in message)

    def test_direction_mixed_seven_to_one_keeps_verdict_and_reports_counts(self):
        # 固定口径：7 个 +5、1 个 −1 仍是 direction_mixed——删 3 个
        # 种子后仍显著，不脆弱。但文案不能说「并非多数种子同向」：
        # 8 个种子里 7 个同向。
        report = experiment._paired_result_fragility([5.0] * 7 + [-1.0], alpha=0.05)
        self.assertEqual(report["verdict"], "direction_mixed")
        self.assertFalse(report["fragile_by_deletion"])
        self.assertEqual(
            experiment._direction_mix_text(report),
            "7 个种子同向，但 1 个方向相反（正/负=7/1）",
        )
        contrast = self._paired_loss_contrast([5.0] * 7 + [-1.0])
        self.assertEqual(contrast["fragility"]["verdict"], "direction_mixed")
        summary = experiment._fragility_summary([contrast])
        advisory = self._advisory(summary, "配对差值方向不一致")
        self.assertIn("7 个种子同向，但 1 个方向相反（正/负=7/1）", advisory)
        self.assertNotIn("并非多数种子同向", advisory)
        self.assertNotIn("同时脆弱", advisory)
        self.assertEqual(summary["direction_mixed_fragile"], [])
        self.assertFalse(
            any(
                message.startswith("以下显著对比在删除少量种子后")
                for message in summary["advisories"]
            )
        )
        # 7 个 +5、1 个 -1 在 loss 上意味着变体显著更差（regression）：
        # 与 conclusion card 同一口径，裁决必须是 significant_opposite_direction，
        # 不能仅因「只混合不脆弱」写成 significant（支持方向）；理由里
        # 仍须带上方向混合的事实。
        verdict = experiment._result_verdict(contrast)
        self.assertEqual(verdict["verdict"], "significant_opposite_direction")
        self.assertTrue(
            any(
                "方向不一致（7 个种子同向，但 1 个方向相反（正/负=7/1））" in reason
                for reason in verdict["reasons"]
            )
        )
        display = experiment._contrast_display(contrast, "val_loss")
        self.assertIn("方向混合：7 个种子同向，但 1 个方向相反（正/负=7/1）", display)
        self.assertNotIn("并非多数同向", display)

    def test_direction_mixed_and_fragile_is_reported_as_fragile(self):
        # 5 个 +1、1 个 −0.6：均值显著（p≈0.040），删掉 1 个 +1
        # 种子后 p≈0.10。verdict 仍是 direction_mixed（既有口径），
        # 但它同时是脆弱的：汇总 advisory 与裁决都必须按脆弱报告。
        differences = [1.0] * 5 + [-0.6]
        report = experiment._paired_result_fragility(differences, alpha=0.05)
        self.assertEqual(report["verdict"], "direction_mixed")
        self.assertTrue(report["fragile_by_deletion"])
        self.assertEqual(report["min_seed_deletions_to_lose_significance"], 1)

        contrast = self._paired_loss_contrast(differences)
        self.assertEqual(contrast["fragility"]["verdict"], "direction_mixed")
        summary = experiment._fragility_summary([contrast])
        self.assertEqual(summary["verdict_counts"], {"direction_mixed": 1})
        self.assertEqual(
            [entry["verdict"] for entry in summary["direction_mixed_fragile"]],
            ["direction_mixed"],
        )
        fragile_advisory = self._advisory(summary, "以下显著对比在删除少量种子后不再显著")
        self.assertIn("删 1 个种子后", fragile_advisory)
        self.assertIn("同时差值方向混合", fragile_advisory)
        mixed_advisory = self._advisory(summary, "配对差值方向不一致")
        self.assertIn("5 个种子同向，但 1 个方向相反（正/负=5/1）", mixed_advisory)
        self.assertIn("同时脆弱", mixed_advisory)

        verdict = experiment._result_verdict(contrast)
        self.assertEqual(verdict["verdict"], "inconclusive_fragile")
        self.assertEqual(verdict["action"], "add_seeds")
        self.assertTrue(
            any("删除少量随机种子后显著性即消失" in reason for reason in verdict["reasons"])
        )
        self.assertTrue(any("方向不一致" in reason for reason in verdict["reasons"]))

        display = experiment._contrast_display(contrast, "val_loss")
        self.assertIn("5 个种子同向，但 1 个方向相反（正/负=5/1）", display)
        self.assertIn("同时脆弱：删除 1 个种子后", display)

    def test_fragile_by_deletion_flag_tracks_deletion_sensitivity(self):
        # 同向且脆弱 → True；不显著 / n=3 不可判定 → False。
        fragile = experiment._paired_result_fragility([1.0, 1.0, 1.0, 1.0, 3.0], alpha=0.05)
        self.assertEqual(fragile["verdict"], "fragile")
        self.assertTrue(fragile["fragile_by_deletion"])
        stable = experiment._paired_result_fragility([1.0, 1.0, 1.0, 1.0, 1.2], alpha=0.05)
        self.assertFalse(stable["fragile_by_deletion"])
        not_significant = experiment._paired_result_fragility(
            [1.0, 1.0, 1.0, 1.0, -0.5], alpha=0.001
        )
        self.assertEqual(not_significant["verdict"], "not_significant")
        self.assertFalse(not_significant["fragile_by_deletion"])
        not_evaluable = experiment._paired_result_fragility([1.0, 1.1, 0.9], alpha=0.05)
        self.assertEqual(not_evaluable["verdict"], "not_evaluable")
        self.assertFalse(not_evaluable["fragile_by_deletion"])

    def test_conclusion_card_treats_mixed_and_fragile_as_fragile(self):
        # verdict=direction_mixed 且 fragile_by_deletion=True：显著性
        # 同样依赖个别种子，结论卡片不能给 supported。
        def card(verdict: str, deletion_fragile: bool) -> Tuple[str, str, List[str]]:
            contrast = {
                "baseline": "base",
                "variant": "smelt",
                "significant": True,
                "equivalent": False,
                "fragility": {
                    "verdict": verdict,
                    "fragile_by_deletion": deletion_fragile,
                },
            }
            return experiment._card_verdict(contrast)

        code, _text, caveats = card("direction_mixed", True)
        self.assertEqual(code, "significant_but_fragile")
        self.assertTrue(any("fragile_by_deletion" in caveat for caveat in caveats))

        code, _text, caveats = card("fragile", True)
        self.assertEqual(code, "significant_but_fragile")
        self.assertTrue(any("fragility=fragile" in caveat for caveat in caveats))

        # 只方向混合、删除种子不改变显著性：仍按原判定。
        self.assertEqual(card("direction_mixed", False)[0], "supported")
        self.assertEqual(card("stable", False)[0], "supported")

    # ------------------------------------------------------------------
    # 7. 综合秩效应量的 IQR 必须是真实四分位差
    # ------------------------------------------------------------------
    @staticmethod
    def _profile_with_family_medians(medians):
        """每个指标族一个指标，族级 Cliff's δ 中位数取给定值。"""
        metrics = []
        families = []
        for index, (family, median) in enumerate(
            zip(("f1", "f2", "f3", "f4", "f5"), medians, strict=False)
        ):
            metrics.append(
                {
                    "metric": f"m{index}",
                    "family": family,
                    "improvement_direction": "improves",
                    "significant": False,
                }
            )
            families.append(
                {
                    "family": family,
                    "improvement_direction": "improves",
                    "median_improvement_cliffs_delta": median,
                    "n_significant": 0,
                }
            )
        return {"metrics": metrics, "families": families}

    def test_composite_cliffs_iqr_is_nonzero_for_odd_family_count(self):
        medians = [-0.5, 0.0, 1.0]
        report = experiment._cross_metric_consistency_report(
            self._profile_with_family_medians(medians)
        )
        self.assertEqual(report["composite_n_families"], 3)
        self.assertAlmostEqual(report["composite_cliffs_delta"], 0.0)
        expected = np.percentile(medians, 75) - np.percentile(medians, 25)
        self.assertAlmostEqual(expected, 0.75)
        self.assertAlmostEqual(report["composite_cliffs_delta_iqr"], expected)

    def test_composite_cliffs_iqr_matches_numpy_for_even_family_count(self):
        medians = [0.1, 0.2, 0.3, 0.4]
        report = experiment._cross_metric_consistency_report(
            self._profile_with_family_medians(medians)
        )
        expected = np.percentile(medians, 75) - np.percentile(medians, 25)
        self.assertAlmostEqual(expected, 0.15)
        # 旧实现取中间两个序统计量的间隙（0.1），不是 IQR。
        self.assertAlmostEqual(report["composite_cliffs_delta_iqr"], expected)

    def test_composite_cliffs_iqr_end_to_end_two_families(self):
        cells = [
            _multi_metric_cell("mode=local_base", "local_base", self._NOISY_BASELINE),
            _multi_metric_cell("mode=A", "A", self._NOISY_VARIANT),
        ]
        contrast = experiment.factor_contrasts(cells, ["mode"], "val_loss")[0]
        medians = [
            family["median_improvement_cliffs_delta"]
            for family in contrast["cross_metric"]["families"]
        ]
        self.assertEqual(len(medians), 2)
        self.assertAlmostEqual(
            contrast["cross_metric_summary"]["composite_cliffs_delta_iqr"],
            np.percentile(medians, 75) - np.percentile(medians, 25),
        )

    def test_composite_cliffs_iqr_undefined_for_single_family(self):
        report = experiment._cross_metric_consistency_report(
            self._profile_with_family_medians([0.3])
        )
        self.assertIsNone(report["composite_cliffs_delta_iqr"])

    # ------------------------------------------------------------------
    # 8. Holm 助手只保留 part_026 的权威定义
    # ------------------------------------------------------------------
    def test_holm_helpers_are_defined_once_in_the_composed_namespace(self):
        import ast
        import exp
        import exp._manifest

        # exp.__file__ 被组合入口改指向 experiment.py（仓库根）。
        parts_dir = Path(exp.__file__).resolve().parent / "exp"
        definitions = {}
        for part_name in exp._manifest.CORE_PARTS:
            tree = ast.parse((parts_dir / part_name).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in {
                    "_holm_bonferroni",
                    "_holm_rank_thresholds",
                    "_benjamini_hochberg",
                }:
                    definitions.setdefault(node.name, []).append(part_name)
        self.assertEqual(
            definitions,
            {
                "_holm_bonferroni": ["part_026_equivalence.py"],
                "_holm_rank_thresholds": ["part_026_equivalence.py"],
                "_benjamini_hochberg": ["part_026_equivalence.py"],
            },
        )
        # 名字仍在命名空间里：无效 p 原样保留，阈值按原始位置回填。
        self.assertEqual(experiment._holm_bonferroni([None, 0.01]), [None, 0.01])
        # p=0.01（下标 1）排第一：α/2=0.025；p=0.04（下标 0）：α/1。
        self.assertEqual(
            experiment._holm_rank_thresholds([0.04, 0.01]),
            [0.05, 0.025],
        )

    def test_hierarchical_fwer_tolerates_invalid_p_values(self):
        contrasts = [
            {"metric": "val_loss", "p_value": 0.01, "hierarchy_level": "main"},
            {"metric": "val_loss", "p_value": float("nan"), "hierarchy_level": "main"},
        ]
        report = experiment._hierarchical_fwer(contrasts, {"main": ["val_loss"]})
        self.assertEqual(report["holm_adjusted"], [0.01, None])
        self.assertEqual(report["significant"], [True, False])

    # ------------------------------------------------------------------
    # 9. 死局部变量：意图明确的接线，其余删除
    # ------------------------------------------------------------------
    def test_meta_eligibility_reports_declared_models(self):
        def row(run, model):
            return {
                "run": run,
                "preregistration_record": {
                    "meta_analysis": {
                        "effect_size": "hedges_g",
                        "random_effects_model": model,
                    },
                    "meta_analyze_eligible": True,
                },
            }

        consistent = experiment.meta_eligibility_report(
            [row("a", "der_simonian_laird"), row("b", "der_simonian_laird")]
        )
        self.assertTrue(consistent["consistent"])
        self.assertEqual(consistent["declared_models"], ["der_simonian_laird"])
        self.assertEqual(consistent["model_mismatches"], [])
        # 与首个声明不同的模型（即使日后进入白名单）也算不一致。
        mixed = experiment.meta_eligibility_report(
            [row("a", "der_simonian_laird"), row("b", "reml")]
        )
        self.assertFalse(mixed["consistent"])
        self.assertEqual(mixed["declared_models"], ["der_simonian_laird", "reml"])
        self.assertEqual(
            mixed["model_mismatches"],
            [{"run": "b", "declared": "reml"}],
        )

    @staticmethod
    def _sequential_rows(
        structural_mismatch=False,
        metric="val_loss",
        baseline=3.0,
        shift=-0.4,
        noise=0.004,
    ):
        """local_base × A × balance × 6 种子的 2×2 全因子行。

        A 的每个单元格 = local_base + ``shift``；``noise`` 给出单元格
        之间不同的种子噪声模式。"""
        rows = []
        cell_index = 0
        for mode, base in (("local_base", baseline), ("A", baseline + shift)):
            for balance in (0.0, 0.01):
                cell_index += 1
                for seed in range(1, 7):
                    rows.append(
                        {
                            "run": f"{mode}_{balance}_{seed}",
                            "mode": mode,
                            "balance_coef": balance,
                            "seed": seed,
                            # 每个单元格噪声模式不同：主效应的线性组合
                            # 才有非零方差（配对 t 才有定义）。
                            metric: base + noise * ((seed % 3) - 1) * (1.0 + 0.37 * cell_index),
                            "k1": 4 if (structural_mismatch and mode == "A") else 2,
                            "k2": 2,
                            "top_k": 2,
                            "residual_scale": 1.0,
                        }
                    )
        return rows

    def _sequential_look(self, rows, metric="val_loss", equivalence_margin=0.01):
        boundary = experiment.compute_sequential_boundaries(1, alpha=0.05, shape="obrien_fleming")[
            0
        ]
        return experiment.analyze_sequential_look(
            rows=rows,
            look_number=1,
            total_looks=1,
            alpha=0.05,
            beta=0.2,
            equivalence_margin=equivalence_margin,
            boundary=boundary,
            boundary_type="obrien_fleming",
            metric=metric,
            ablation_modes=["A"],
            controlled_variables={"ok": True, "violations": []},
        )

    def test_sequential_look_coverage_confounds_suppress_efficacy_stop(self):
        clean = self._sequential_look(self._sequential_rows())
        self.assertEqual(clean["coverage_confounds"], {})
        self.assertTrue(clean["stop_for_efficacy"])
        self.assertNotIn("advisories", clean)

        # 消融单元之间 k1 不同：主效应与分支几何混杂，同样显著的
        # 效应不能触发功效停机。
        confounded = self._sequential_look(self._sequential_rows(structural_mismatch=True))
        self.assertFalse(confounded["stop_for_efficacy"])
        self.assertFalse(confounded["stop_for_equivalence"])
        delayed = confounded["coverage_confounds"]["delayed_merge_main"]
        self.assertEqual(delayed, ["structural_confounds"])
        self.assertTrue(
            any("消融覆盖检查报告混杂" in message for message in confounded["advisories"])
        )

    def test_effect_coverage_confounds_follow_annotate_semantics(self):
        coverage = {
            "width_confounds": [{"delayed_mode": "A"}],
            "compute_parity": [
                {"delayed_mode": "A", "matched": True},
                {"delayed_mode": "B", "matched": False},
            ],
            "capacity_parity": [{"delayed_mode": "A", "matched": False}],
            "attrition_confounds": [{"affected_modes": ["A"]}],
        }
        self.assertEqual(
            experiment._effect_coverage_confounds(coverage, "A"),
            ["width_confounds", "capacity_parity", "attrition_confounds"],
        )
        self.assertEqual(
            experiment._effect_coverage_confounds(coverage, "B"),
            ["compute_parity"],
        )
        self.assertEqual(
            experiment._effect_coverage_confounds({"structural_confounds": ["k1"]}, "B"),
            ["structural_confounds"],
        )
        self.assertEqual(experiment._effect_coverage_confounds(None, "A"), [])

    # ------------------------------------------------------------------
    # 10. p-curve：换 z 后的同一个二项检验不是独立佐证
    # ------------------------------------------------------------------
    @staticmethod
    def _pcurve_contrasts(p_values):
        return [
            {"baseline": "local_base", "variant": f"mode=A{index}", "p_value": p}
            for index, p in enumerate(p_values)
        ]

    def test_pcurve_does_not_report_a_z_curve_corroboration(self):
        from exp.analysis.pcurve import format_pcurve_summary
        from exp.analysis.pcurve import run_pcurve_analysis

        report = run_pcurve_analysis(
            self._pcurve_contrasts([0.001, 0.002, 0.003, 0.01, 0.03, 0.041]),
            metric="val_loss",
        )
        self.assertTrue(report["available"])
        # 输出键保留，但不再有「z-curve 右偏检验」这条与 p-curve
        # 右偏检验逐位相同的重复结论。
        self.assertIn("z_curve_tests", report)
        self.assertIsNone(report["z_curve_tests"])
        self.assertEqual(report["verdict"], report["pcurve_tests"]["verdict"])
        self.assertNotIn("z-curve", " ".join(report["reasons"]))
        rendered = "\n".join(format_pcurve_summary(report))
        self.assertNotIn("z-curve", rendered)
        self.assertIn("裁决：", rendered)

    def test_pcurve_verdicts_follow_right_skew_and_flatness(self):
        from exp.analysis.pcurve import run_pcurve_analysis

        # 6 个全部 < 0.025：二项检验 p = 0.5^6 = 0.016 ≤ 0.05。
        strong = run_pcurve_analysis(
            self._pcurve_contrasts([0.001, 0.002, 0.003, 0.005, 0.0012, 0.0033])
        )["pcurve_tests"]
        self.assertEqual(strong["verdict"], "strong_evidential_value")
        self.assertTrue(strong["right_skew_test"]["significant"])

        flat = run_pcurve_analysis(
            self._pcurve_contrasts([0.026, 0.03, 0.04, 0.049, 0.035, 0.045, 0.049, 0.033])
        )["pcurve_tests"]
        self.assertEqual(flat["right_skew_test"]["n_below_0.025"], 0)
        self.assertTrue(flat["flatness_test"]["significant"])
        self.assertEqual(flat["verdict"], "flat_or_p_hacked")

        # 3/8 落在 [0, 0.025)：右偏与平坦检验都不显著 → 无证据价值。
        none = run_pcurve_analysis(
            self._pcurve_contrasts([0.01, 0.01, 0.03, 0.04, 0.045, 0.02, 0.035, 0.04])
        )["pcurve_tests"]
        self.assertEqual(none["right_skew_test"]["n_below_0.025"], 3)
        self.assertFalse(none["right_skew_test"]["significant"])
        self.assertFalse(none["flatness_test"]["significant"])
        self.assertEqual(none["verdict"], "no_evidential_value")

    def test_pcurve_is_not_evaluable_below_four_significant_results(self):
        from exp.analysis.pcurve import format_pcurve_summary
        from exp.analysis.pcurve import run_pcurve_analysis

        report = run_pcurve_analysis(self._pcurve_contrasts([0.01, 0.02, 0.03, 0.2]))
        self.assertFalse(report["available"])
        self.assertEqual(report["verdict"], "not_evaluable")
        self.assertIn("不足", report["reason"])
        self.assertTrue(any("不可用" in line for line in format_pcurve_summary(report)))

    # ------------------------------------------------------------------
    # 12. 序贯查看：相对等价界必须换算成绝对界
    # ------------------------------------------------------------------
    def test_sequential_look_tost_uses_absolute_margin_on_loss_scale(self):
        # val_loss 基线≈3：1% 相对界 = 0.03。主效应 0.02 落在界内
        # 且精度足够 → TOST 通过。把相对界 0.01 当绝对界时会被判
        # 「不等价」（界被收紧 3 倍）。
        rows = self._sequential_rows(shift=0.02, noise=0.0003)
        aggregates = experiment.aggregate_runs(rows, ["mode", "balance_coef"])
        effect = experiment.factorial_effects(
            aggregates, ["mode", "balance_coef"], "val_loss", 0.01
        )["effects"][0]
        self.assertAlmostEqual(effect["mean_baseline"], 3.0)
        self.assertAlmostEqual(effect["equivalence_margin_abs"], 0.03)
        look = self._sequential_look(rows)
        component = look["components"]["delayed_merge_main"]
        self.assertAlmostEqual(component["equivalence_margin_abs"], 0.03)
        self.assertTrue(component["equivalence_check"])
        # TOST p 与 part_026 对同一效应、同一绝对界算出的一致。
        self.assertAlmostEqual(component["tost_p_value"], float(effect["tost_p_value"]))
        self.assertTrue(look["stop_for_equivalence"])

    def test_sequential_look_tost_uses_absolute_margin_on_unit_scale(self):
        # accuracy 基线≈0.5：1% 相对界 = 0.005。主效应 0.008 已超出
        # 界 → 不等价。把相对界 0.01 当绝对界会误判为等价（界被放宽
        # 2 倍）。
        rows = self._sequential_rows(
            metric="val_token_accuracy",
            baseline=0.5,
            shift=0.008,
            noise=0.0003,
        )
        look = self._sequential_look(rows, metric="val_token_accuracy")
        component = look["components"]["delayed_merge_main"]
        self.assertAlmostEqual(component["equivalence_margin_abs"], 0.005)
        self.assertFalse(component["equivalence_check"])

    def test_sequential_look_skips_tost_without_absolute_margin(self):
        # 未声明等价界（或基线均值为 0 使相对界无定义）时效应上没有
        # equivalence_margin_abs：不做 TOST，不触发等价停机。
        rows = self._sequential_rows(shift=0.02, noise=0.0003)
        look = self._sequential_look(rows, equivalence_margin=None)
        for component in look["components"].values():
            self.assertNotIn("equivalence_check", component)
        self.assertFalse(look["stop_for_equivalence"])

        zero_baseline = self._sequential_rows(baseline=0.0, shift=0.02, noise=0.0)
        aggregates = experiment.aggregate_runs(zero_baseline, ["mode", "balance_coef"])
        main_effect = experiment.factorial_effects(
            aggregates, ["mode", "balance_coef"], "val_loss", 0.01
        )["effects"][0]
        self.assertIsNone(main_effect.get("equivalence_margin_abs"))

    # ------------------------------------------------------------------
    # 13. 贝叶斯方向概率的分带标签
    # ------------------------------------------------------------------
    def test_direction_prob_label_is_symmetric_about_one_half(self):
        from exp.analysis.bayesian import _direction_prob_label

        cases = {
            0.99: "decisive_positive",
            0.01: "decisive_negative",
            0.97: "very_strong_positive",
            0.03: "very_strong_negative",
            0.93: "strong_positive",
            0.07: "strong_negative",
            0.8: "moderate_positive",
            0.2: "moderate_negative",
            0.6: "weak_positive",
            0.4: "weak_negative",
            0.5: "undetermined",
        }
        for prob, label in cases.items():
            with self.subTest(prob=prob):
                self.assertEqual(_direction_prob_label(prob), label)
        self.assertEqual(_direction_prob_label(None), "unavailable")

    def test_bayesian_direction_distribution_separates_signs(self):
        from exp.analysis.bayesian import run_bayesian_analysis

        def contrast(name, t):
            return {
                "baseline": "local_base",
                "variant": name,
                "factor": "mode",
                "test": "paired_t",
                "t": t,
                "df": 9.0,
                "n_pairs": 10,
                "delta": 0.1 if t > 0 else -0.1,
            }

        report = run_bayesian_analysis([contrast("neg", -6.0), contrast("pos", 6.0)])
        self.assertTrue(report["available"])
        by_variant = {entry["variant"]: entry for entry in report["entries"]}
        self.assertLess(by_variant["neg"]["posterior_prob_superior"], 0.01)
        self.assertGreater(by_variant["pos"]["posterior_prob_superior"], 0.99)
        # 旧实现把两者都计入 P(H1|D) 的「weak」带。
        self.assertEqual(
            report["posterior_direction_distribution"],
            {"decisive_negative": 1, "decisive_positive": 1},
        )
        # 模型层面 P(H1|D) 的标签带保持不变：两个对比都是决定性证据。
        for entry in report["entries"]:
            self.assertEqual(entry["posterior_prob_alternative_label"], "decisive")

    # ------------------------------------------------------------------
    # 14. --compare-baseline 家族与 factor_contrasts 同口径
    # ------------------------------------------------------------------
    def test_baseline_family_raw_significance_uses_sign_flip_fallback(self):
        # 零方差配对差：参数 t 无定义（p_value=None），推断 p 退回
        # 精确符号翻转 p=2/2^6=0.03125。factor_contrasts 的未校正
        # 判定据此为真；--compare-baseline 家族不能只读参数 p 而把
        # 同一对单元的 significant_raw 记成 False（校正后为真，会被
        # 读成「校正后才显著」的反向翻转）。
        cells = [
            _paired_cell("mode=local_base", "local_base", "val_loss", (2.0,) * 6),
            _paired_cell("mode=A", "A", "val_loss", (1.5,) * 6),
        ]
        single = experiment.factor_contrasts(cells, ["mode"], "val_loss")[0]
        reference = experiment.compare_cells_to_baseline(cells, "local_base", "val_loss")[0]
        self.assertIsNone(reference["p_value"])
        self.assertTrue(single["significant_raw"])
        self.assertTrue(reference["significant_raw"])
        self.assertTrue(reference["significant"])
        self.assertTrue(reference["significant_robust"])

    def test_baseline_family_reports_missing_runs(self):
        # 基线 6 个运行都有指标；变体第 7 个运行缺该指标（未数值
        # 失败）：完整案例只覆盖 6 个，缺失必须显式暴露。
        rows = []
        for seed in range(1, 7):
            rows.append(
                {"run": f"base{seed}", "mode": "local_base", "seed": seed, "val_loss": 10.0}
            )
            rows.append({"run": f"A{seed}", "mode": "A", "seed": seed, "val_loss": 9.0})
        rows.append({"run": "A7", "mode": "A", "seed": 7, "val_loss": None})
        aggregates = experiment.aggregate_runs(rows, ["mode"])
        reference = experiment.compare_cells_to_baseline(aggregates, "local_base", "val_loss")[0]
        self.assertEqual(reference["n_expected_baseline"], 6)
        self.assertEqual(reference["n_expected_variant"], 7)
        self.assertEqual(reference["n_missing_baseline"], 0)
        self.assertEqual(reference["n_missing_variant"], 1)
        self.assertTrue(reference["differential_missingness"])
        # 同一批单元经 factor_contrasts 得到相同的缺失计数。
        single = experiment.factor_contrasts(aggregates, ["mode"], "val_loss")[0]
        for key in (
            "n_expected_baseline",
            "n_expected_variant",
            "n_missing_baseline",
            "n_missing_variant",
            "differential_missingness",
        ):
            self.assertEqual(reference[key], single[key], key)

    def test_baseline_family_missingness_clear_without_missing_runs(self):
        cells = [
            _paired_cell("mode=local_base", "local_base", "val_loss", (2.0,) * 6),
            _paired_cell("mode=A", "A", "val_loss", (1.9, 2.1, 1.8, 2.2, 1.7, 2.3)),
        ]
        reference = experiment.compare_cells_to_baseline(cells, "local_base", "val_loss")[0]
        self.assertEqual(reference["n_missing_baseline"], 0)
        self.assertEqual(reference["n_missing_variant"], 0)
        self.assertFalse(reference["differential_missingness"])
        # 任一单元为确定性复制时缺失计数置零（factor_contrasts 的
        # 既有规则）：两个家族对同一批单元必须给出同一结果。
        replicated = [
            dict(cells[0], n_runs=9),
            dict(cells[1], n_runs=9, deterministic=True),
        ]
        reference = experiment.compare_cells_to_baseline(replicated, "local_base", "val_loss")[0]
        single = experiment.factor_contrasts(replicated, ["mode"], "val_loss")[0]
        self.assertEqual(reference["n_missing_baseline"], 0)
        self.assertEqual(reference["n_missing_variant"], 0)
        self.assertFalse(reference["differential_missingness"])
        for key in ("n_missing_baseline", "n_missing_variant", "differential_missingness"):
            self.assertEqual(reference[key], single[key], key)

    # ------------------------------------------------------------------
    # 11. 显式对比家族：显著性按声明的校正方式判定
    # ------------------------------------------------------------------
    def setUp(self):
        experiment.reset_family_registry()

    def tearDown(self):
        experiment.reset_family_registry()

    @staticmethod
    def _family_members(p_values, **extra):
        return [
            {
                "baseline": "local_base",
                "variant": f"mode=A{index}",
                "cells": ["mode=local_base", f"mode=A{index}"],
                "factor": "mode",
                "p_value": p,
                "significant": p <= 0.05,
                **extra,
            }
            for index, p in enumerate(p_values)
        ]

    def test_family_correction_bh_decides_by_bh_adjusted_p(self):
        # p = [0.02, 0.024, 0.03, 0.5]：Holm 校正 [0.08, 0.08, 0.08, 0.5]
        # 全部不显著；BH 校正 [0.04, 0.04, 0.04, 0.5] 前三个显著。
        members = self._family_members([0.02, 0.024, 0.03, 0.5])
        bh_family = experiment.declare_comparison_family("bh", members, correction="bh")
        corrected = experiment.apply_family_correction(bh_family)["corrected"]
        self.assertEqual(
            [bool(member["significant"]) for member in corrected],
            [True, True, True, False],
        )
        self.assertTrue(all(member["family_correction"] == "bh" for member in corrected))
        # Holm 校正值仍然随成员落盘，两种口径都可追溯。
        self.assertAlmostEqual(corrected[0]["p_value_holm"], 0.08)
        self.assertAlmostEqual(corrected[1]["p_value_holm"], 0.08)
        self.assertAlmostEqual(corrected[1]["p_value_bh"], 0.04)

        holm_family = experiment.declare_comparison_family("holm", members)
        holm_corrected = experiment.apply_family_correction(holm_family)["corrected"]
        self.assertEqual(
            [bool(member["significant"]) for member in holm_corrected],
            [False, False, False, False],
        )

    def test_family_correction_uses_declared_alpha(self):
        members = self._family_members([0.01, 0.03, 0.04, 0.5])
        strict = experiment.declare_comparison_family("strict", members, alpha=0.01)
        corrected = experiment.apply_family_correction(strict)["corrected"]
        # Holm 校正后的最小 p 是 0.04 > 0.01（默认 0.05 下第 1 个显著）。
        self.assertFalse(any(member["significant"] for member in corrected))

    def test_family_power_follows_declared_alpha(self):
        members = self._family_members(
            [0.01, 0.03, 0.04, 0.5],
            delta=-0.2,
            se=0.05,
            df=7.0,
            n_pairs=8,
            test="paired_t",
            mean_baseline=2.0,
            equivalence_margin_abs=0.02,
        )
        family = experiment.declare_comparison_family("a01", members, alpha=0.01)
        corrected = experiment.apply_family_correction(family)["corrected"][0]
        self.assertAlmostEqual(corrected["alpha_bonferroni"], 0.01 / 4)
        self.assertAlmostEqual(
            corrected["mde_80_bonferroni"],
            experiment._minimum_detectable_effect(0.05, 7.0, alpha=0.01 / 4),
        )
        self.assertAlmostEqual(
            corrected["equivalence_margin_needed_bonferroni"],
            0.2 + experiment._t_critical(7.0, 2.0 * 0.01 / 4) * 0.05,
        )
        # 默认 alpha 的家族仍走 part_026 的 _attach_family_power。
        default = experiment.declare_comparison_family("a05", members)
        default_corrected = experiment.apply_family_correction(default)["corrected"][0]
        self.assertAlmostEqual(
            default_corrected["mde_80_bonferroni"],
            experiment._minimum_detectable_effect(0.05, 7.0, alpha=0.05 / 4),
        )
        self.assertGreater(corrected["mde_80_bonferroni"], default_corrected["mde_80_bonferroni"])

    def test_family_correction_skips_invalid_p_values(self):
        members = self._family_members([0.01, float("nan"), 1.5, 0.5])
        family = experiment.declare_comparison_family("mixed", members)
        self.assertEqual(family["n_eligible"], 2)
        corrected = experiment.apply_family_correction(family)["corrected"]
        self.assertEqual([member["variant"] for member in corrected], ["mode=A0", "mode=A3"])
        self.assertTrue(all(member["family_size"] == 2 for member in corrected))

    def test_report_comparison_family_bounds_round_trip(self):
        self.addCleanup(experiment.reset_family_registry)
        report = experiment.report_comparison_family_bounds(
            self._family_members([0.01, 0.03, 0.04, 0.5]),
            "bounds",
        )
        self.assertEqual(report["family"]["correction"], "holm")
        self.assertEqual(report["family"]["n_eligible"], 4)
        self.assertEqual(len(report["contrasts"]), 4)

    # ------------------------------------------------------------------
    # 第二轮复审（2026-12-24）：每个测试对应一个已确认并修复的缺陷。
    # ------------------------------------------------------------------

    def test_card_verdict_does_not_support_a_significant_regression(self):
        # 结论卡片在「显著」分支里只看脆弱性与假设冲突，不看效应方向
        # 与等价性：显著变差的变体、落在等价界内的显著效应都被写成
        # supported（「可作为支持证据」）。
        base = {
            "baseline": "A",
            "variant": "B",
            "significant": True,
            "equivalent": False,
            "fragility": {"verdict": "stable"},
            "cost_verdict": "neutral",
        }
        worse = experiment._card_verdict(dict(base, delta=0.25, verdict="regression"))
        self.assertEqual(worse[0], "significant_opposite_direction")
        self.assertTrue(any("verdict=regression" in caveat for caveat in worse[2]))
        dominated = experiment._card_verdict(
            dict(base, delta=0.25, verdict="regression", cost_verdict="dominated_regression")
        )
        self.assertEqual(dominated[0], "dominated")
        equivalent = experiment._card_verdict(
            dict(base, delta=-0.0005, verdict="improvement", equivalent=True)
        )
        self.assertEqual(equivalent[0], "significant_but_equivalent")
        supported = experiment._card_verdict(dict(base, delta=-0.25, verdict="improvement"))
        self.assertEqual(supported[0], "supported")

    def test_joint_metric_decision_vetoes_only_within_the_metric_family(self):
        # 注释与文档都写明「跨族指标只作 advisory」，代码却无条件追加
        # 否决理由；require_primary_significant=False 时文档约定仍做
        # 方向检查，代码却把方向检查包在开关里。
        primary = {"metric": "val_loss", "delta": -0.10, "significant": True, "equivalent": False}
        cross_family = {"metric": "routing_r2_dead_experts", "delta": 3.0, "significant": True}
        report = experiment.joint_metric_decision(primary, [cross_family])
        self.assertEqual(report["verdict"], "supported")
        self.assertEqual(report["rejected_reasons"], [])
        self.assertEqual(report["secondary_regressions"][0]["same_family"], False)
        self.assertTrue(any(text.startswith("[跨族]") for text in report["advisories"]))

        same_family = {"metric": "val_loss_at_common_step", "delta": 0.2, "significant": True}
        report = experiment.joint_metric_decision(primary, [same_family])
        self.assertEqual(report["verdict"], "rejected_secondary_regression")

        worse = {"metric": "val_loss", "delta": 0.30, "significant": True, "equivalent": False}
        report = experiment.joint_metric_decision(worse, [], require_primary_significant=False)
        self.assertEqual(report["verdict"], "rejected_primary_wrong_direction")

    def test_family_correction_syncs_dependent_verdicts(self):
        # 家族 alpha 把显著性翻转为 False 后，成员仍带着先前隐式校正
        # 留下的 fragility=stable（隐式校正会降级为 not_significant）。
        self.addCleanup(experiment.reset_family_registry)
        rows = []
        for mode, offset in (("A", 0.0), ("B", 1.0)):
            for seed in (41, 42, 43, 44):
                rows.append(
                    {
                        "run": f"{mode}{seed}",
                        "mode": mode,
                        "seed": seed,
                        "val_loss": 3.0
                        - offset
                        + (seed % 3) * 0.02 * (1.0 + 3.0 * offset)
                        + seed * 0.001 * (1.0 + 2.0 * offset),
                        "protocol": {"comparison_family": "neural", "data_sha256": "sha-abc"},
                        "protocol_recorded_keys": [],
                    }
                )
        contrasts = experiment.factor_contrasts(
            experiment.aggregate_runs(rows, ["mode"]), ["mode"], "val_loss"
        )
        contrast = contrasts[0]
        self.assertTrue(contrast["significant"])
        self.assertEqual(contrast["fragility"]["verdict"], "stable")
        family = experiment.declare_comparison_family("strict-sync", contrasts, alpha=0.00005)
        corrected = experiment.apply_family_correction(family)["corrected"][0]
        self.assertFalse(corrected["significant"])
        self.assertEqual(corrected["fragility"]["verdict"], "not_significant")
        self.assertFalse(corrected["significant_robust"])

    def test_placebo_test_report_statistics_share_one_sign(self):
        # welch_t_test(a, b) 的统计量对应 mean(b) - mean(a)：实参写成
        # (exp, null) 时 t 与 difference / cohens_d 符号相反。
        experimental = [2.0, 2.1, 1.9, 2.05, 1.95]
        null = [3.0, 3.1, 2.9, 3.05, 2.95]
        report = experiment.placebo_test_report(
            [{"val_loss": value} for value in experimental],
            [{"val_loss": value} for value in null],
            "val_loss",
        )
        self.assertLess(report["difference"], 0.0)
        self.assertLess(report["welch_t"], 0.0)
        self.assertLess(report["cohens_d"], 0.0)

    def test_leave_one_out_majority_is_deterministic_on_ties(self):
        # 平局时 max(set(...)) 取集合迭代顺序的第一个：字符串的集合
        # 顺序随 PYTHONHASHSEED 变化，同一输入得到不同的一致率。
        statuses = {"d1": "supported", "d2": "inconclusive", "d3": "inconclusive"}
        per_dataset = {
            name: {"verdicts": {"components": [{"component": "delayed_merge_A", "status": status}]}}
            for name, status in statuses.items()
        }
        component = experiment.analyze_generalization(per_dataset, "val_loss")["components"][
            "delayed_merge_A"
        ]
        for result in component["leave_one_out"].values():
            self.assertEqual(result["train_majority"], "inconclusive")
        self.assertAlmostEqual(component["consistency_rate"], 2.0 / 3.0)

    def test_extended_ablation_overall_can_be_unstable(self):
        # overall 只有 stable / conditionally_stable 两种取值：全部组件
        # unstable 时仍是 conditionally_stable，没有组件时是 stable。
        def main_ablation(status):
            return {
                "x": {
                    "verdicts": {
                        "components": [
                            {"component": "delayed_merge_A", "status": status},
                            {"component": "delayed_merge_B", "status": status},
                        ]
                    }
                }
            }

        self.assertEqual(
            experiment.analyze_cross_extended_verdicts(main_ablation("supported"), ["f"])[
                "overall"
            ],
            "stable",
        )
        self.assertEqual(
            experiment.analyze_cross_extended_verdicts(main_ablation("not_supported"), ["f"])[
                "overall"
            ],
            "unstable",
        )
        self.assertEqual(experiment.analyze_cross_extended_verdicts({}, [])["overall"], "unknown")

    def test_restricted_permutation_resolves_multi_factor_labels(self):
        # 单元标签是全部变化因子的 name=value 对；只取第一个 "=" 右侧
        # 时多因子设计下的全部对比都「无法映射」，且同一 mode 下不同
        # balance 水平的运行被混在一起取均值。
        from exp.analysis import restricted_permutation

        rows = []
        for mode, offset in (("A", 0.0), ("B", -0.25)):
            for balance_coef, penalty in ((0.0, 0.0), (0.01, 0.5)):
                for seed in (1, 2, 3, 4):
                    rows.append(
                        {
                            "run": f"{mode}-{balance_coef}-{seed}",
                            "mode": mode,
                            "balance_coef": balance_coef,
                            "seed": seed,
                            "val_loss": 3.0
                            + offset
                            + penalty
                            + (0.5 if mode == "B" and balance_coef else 0.0),
                        }
                    )
        contrast = {
            "baseline": "mode=A, balance_coef=0.01",
            "variant": "mode=B, balance_coef=0.01",
            "p_value": 0.01,
        }
        report = restricted_permutation.paired_sign_flip_null(rows, [contrast], metric="val_loss")
        self.assertTrue(report["available"], report["reason"])
        self.assertEqual(report["unresolved"], [])
        entry = report["entries"][0]
        self.assertEqual(entry["n_pairs"], 4)
        # B 的 balance=0.01 单元比 A 的同一单元差 0.25；若把 balance
        # 两个水平混在一起，差值会被摊成别的数。
        self.assertAlmostEqual(entry["observed_mean_delta"], 0.25)

    def test_run_influence_summary_prints_the_real_share(self):
        # 占比先乘 100 再用 "%" 格式（又乘 100）：打印值是真实值的 100 倍。
        from exp.analysis import run_influence

        report = run_influence.run_run_influence_analysis(
            [
                {
                    "baseline": "A",
                    "variant": "B",
                    "paired_differences": [0.05, 0.08, 0.12, 0.15],
                }
            ]
        )
        share = report["entries"][0]["profile"]["max_influence_share"]
        self.assertGreater(share, 0.1)
        self.assertLess(share, 0.2)
        line = next(
            text
            for text in run_influence.format_run_influence_summary(report)
            if "max|DFBETA|/|Δ|=" in text
        )
        self.assertIn("=17%", line)

    def test_sequential_summary_counts_by_the_sequential_boundary(self):
        # 裁决按精确标定的序贯边界，「校正后不再显著」的计数与标记却按
        # Bonferroni：通过边界的对比被同时报告为显著与不再显著。
        from exp.analysis import format_sequential_summary, run_sequential_analysis

        report = run_sequential_analysis(
            [{"baseline": "base", "variant": "v", "p_value": 0.0257}],
            n_looks=5,
            shape="obrien_fleming",
        )
        entry = report["entries"][0]
        self.assertFalse(entry["significant_bonferroni"])
        self.assertTrue(entry["significant_boundary"])
        self.assertEqual(report["n_significance_changed"], 0)
        line = next(text for text in format_sequential_summary(report) if "base→v" in text)
        self.assertTrue(line.startswith("  [significant]"), line)

    def test_negative_controls_do_not_leak_real_paths_when_blinded(self):
        # 盲分析下行的 run 是盲标签、path 仍是真实目录：零权重负对照的
        # 消息写的是真实路径，并进入 advisory 与 comparison_analysis.json。
        from exp.analysis import run_negative_controls

        with tempfile.TemporaryDirectory() as real_root:
            rows = []
            names = ("proposed_delayed_merge", "zzz_trivial_baseline")
            for index, name in enumerate(names, start=1):
                rows.append(
                    {
                        "run": f"run_{index:03d}",
                        "path": os.path.join(real_root, name, "s1"),
                        "mode": "smelt",
                        "balance_coef": 0.01 * (index - 1),
                        "val_loss": 2.5 - 0.2 * (index - 1),
                        "blinding": {"blind_run_id": f"run_{index:03d}"},
                    }
                )
            contrasts = [
                {
                    "baseline": "run_001",
                    "variant": "run_002",
                    "p_value": 0.01,
                    "randomization_p_value": 0.02,
                }
            ]
            report = run_negative_controls(rows, contrasts, metric="val_loss", n_permutations=50)
            self.assertTrue(report["available"])
            for advisory in report["advisories"]:
                self.assertNotIn(real_root, str(advisory))
            self.assertNotIn(real_root, json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
