"""2026-12 bug 修复批次的回归测试。

覆盖本轮代码审查定位并修复的缺陷，防止同类问题回归：

- 统计口径：BCa 加速因子符号（Efron 1987）、bootstrap 端点插值、
  Cliff's delta 的 bool 过滤、Clopper-Pearson 回退的单侧分位数、
  等价界扫描对负标准误的拒绝、TOST margin_needed 的单侧 t；
- 分析链路：种子稳定性 min_seeds 生效、曲线表型二级标签方向、
  轨迹分析的有限值过滤与标准化效应、清洗统计影响不被自我
  抵消、帕累托参考点方向与缺失值跳过、路由干预极值的 NaN
  防御、集合指示位的逐 slot 哨兵口径；
- 数据与设计：子群体审计的全语料群组序号对齐、实体审计的
  未覆盖区间显式上报、多尺度行回填与跨尺度方向未知语义、
  跨数据集元分析的证据取值、多指标联合判定的派生指标方向、
  评估窗口自相关阈值、功效建议回填、损坏输入的宽松折叠。
"""

from __future__ import annotations


import json
import math
from typing import ClassVar
import tempfile
import unittest
from pathlib import Path

import torch

from exp import Config
from exp._helpers import (
    _binom_upper_bound,
    _bootstrap_ci,
    _cliffs_delta,
)
from exp.analysis.bca_bootstrap import _acceleration
from exp.analysis.curve_phenotype import _shape_descriptor
from exp.analysis.margin_sensitivity import run_margin_sensitivity_analysis
from exp.analysis.seed_stability import run_seed_stability_analysis
from exp.analysis.trajectory_analysis import (
    _paired_standardized_effect,
    _trajectory_advisories,
)
from exp.part_002_layers import _SwiGLUDown
from exp.part_017_bad_cases import _routing_set_bool
from exp.part_043_order_sweep import recommend_run_order
from exp.part_051_repro_package import export_reproducibility_package
from exp.part_053_multi_scale_ablation import (
    analyze_multi_scale_ablation,
    analyze_scaling_laws,
    compute_component_stability,
)
from exp.part_053_pareto import pareto_frontier_analysis
from exp.part_055_sensitivity_analysis import run_robustness_check
from exp.part_058_cross_dataset import (
    analyze_heterogeneity,
    run_meta_analysis,
)
from exp.part_064_subpopulation_shift import _subpop_split_domain_bytes
from exp.part_074_evaluation_design import _solve_required_windows
from exp.part_077_multi_metric_decision import _improvement_sign


class BcaAccelerationSignTests(unittest.TestCase):
    """Efron (1987) 约定：分子为 Σ(θ̄ − θ̂₍ᵢ₎)³。"""

    def test_sign_matches_docstring_formula(self):
        values = [0.2, 0.5, 1.1, 0.4, 0.9, 0.3]
        jackknife = []
        for index in range(len(values)):
            left_out = values[:index] + values[index + 1 :]
            jackknife.append(sum(left_out) / len(left_out))
        acceleration, notes = _acceleration(jackknife)
        mean = sum(jackknife) / len(jackknife)
        numerator = sum((mean - value) ** 3 for value in jackknife)
        denominator = 6.0 * sum(
            (mean - value) ** 2 for value in jackknife
        ) ** 1.5
        expected = numerator / denominator
        self.assertEqual(notes, [])
        self.assertAlmostEqual(acceleration, expected, places=12)

    def test_right_skewed_data_has_positive_acceleration(self):
        # 右偏（指数）样本的均值统计量：偏度为正 → a > 0。
        import random

        rng = random.Random(11)
        values = [rng.expovariate(1.0) for _ in range(16)]
        jackknife = []
        for index in range(len(values)):
            left_out = values[:index] + values[index + 1 :]
            jackknife.append(sum(left_out) / len(left_out))
        acceleration, _ = _acceleration(jackknife)
        self.assertGreater(acceleration, 0.0)


class BootstrapEndpointTests(unittest.TestCase):
    def test_zero_alpha_reaches_maximum_statistic(self):
        values = [2.0, 4.0, 6.0, 9.0]
        low, high = _bootstrap_ci(values, 50, 0.0, max)
        self.assertEqual(high, 9.0)
        self.assertTrue(low <= high)

    def test_normal_alpha_is_ordered(self):
        values = [2.0, 4.0, 6.0, 9.0]
        low, high = _bootstrap_ci(values, 200, 0.05, lambda s: sum(s) / len(s))
        self.assertTrue(low <= high)


class CliffsDeltaBoolTests(unittest.TestCase):
    def test_bool_values_are_excluded(self):
        # bool 会被 isinstance(int) 放行：必须显式排除，否则
        # 外部 JSON 里的布尔字段被当成 1.0/0.0 混入序比较。
        self.assertIsNone(_cliffs_delta([True, False], [1.0, 2.0]))

    def test_numeric_comparison_unchanged(self):
        self.assertAlmostEqual(
            _cliffs_delta([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]),
            5.0 / 9.0,
        )


class BinomUpperBoundTests(unittest.TestCase):
    def test_fallback_uses_one_sided_quantiles(self):
        # k=0, n=100, alpha=0.05：精确 CP 上界 0.0295，单侧
        # Wilson 近似 ~0.0263；双侧 z 会给出 ~0.0370（偏宽）。
        upper = _binom_upper_bound(0, 100, 0.05)
        self.assertIsNotNone(upper)
        self.assertLess(upper, 0.032)
        self.assertGreater(upper, 0.02)

    def test_unknown_alpha_returns_none(self):
        self.assertIsNone(_binom_upper_bound(0, 100, 0.5))

    def test_degenerate_inputs(self):
        self.assertIsNone(_binom_upper_bound(-1, 10, 0.05))
        self.assertEqual(_binom_upper_bound(10, 10, 0.05), 1.0)


class ConfigOverflowTests(unittest.TestCase):
    def test_huge_integer_raises_value_error(self):
        # math.isfinite(10**400) 抛 OverflowError：必须折叠成
        # validate() 的 ValueError 契约。
        with self.assertRaises(ValueError):
            Config(balance_coef=10**400).validate()


class SwiGLUMixedFreezeTests(unittest.TestCase):
    def test_backward_works_with_frozen_input(self):
        # 冻结 gate_up 输入、只训 down 投影（部分微调）：
        # 保存条件必须覆盖任一输入需要梯度。
        down_weight = torch.nn.Parameter(torch.randn(2, 4, 5))
        gate_up_in = torch.randn(2, 3, 8)
        out = _SwiGLUDown.apply(gate_up_in, down_weight)
        out.sum().backward()
        self.assertIsNotNone(down_weight.grad)
        self.assertTrue(torch.isfinite(down_weight.grad).all())

    def test_forward_matches_reference(self):
        gate_up = torch.nn.Parameter(torch.randn(2, 3, 8))
        weight = torch.nn.Parameter(torch.randn(2, 4, 5))
        out = _SwiGLUDown.apply(gate_up, weight)
        gate, up = gate_up.chunk(2, dim=-1)
        reference = torch.bmm(
            torch.nn.functional.silu(gate) * up, weight
        )
        self.assertTrue(torch.allclose(out, reference, atol=1e-6))


class SeedStabilityMinSeedsTests(unittest.TestCase):
    def test_min_seeds_option_takes_effect(self):
        values = (0.5, -0.2, 0.3, 0.1, -0.4)
        contrast = {
            "baseline": "mode=smelt",
            "variant": "B",
            "delta": sum(values) / len(values),
            "paired_differences": list(values),
        }
        allowed = run_seed_stability_analysis([contrast], min_seeds=4)
        blocked = run_seed_stability_analysis([contrast], min_seeds=6)
        self.assertIsNotNone(allowed["entries"][0]["split_half"])
        self.assertIsNone(blocked["entries"][0]["split_half"])
        self.assertIn(
            "--seed-stability-min-seeds",
            blocked["entries"][0]["split_half_reason"],
        )


class CurvePhenotypeCategoryTests(unittest.TestCase):
    def test_category_matches_label_direction(self):
        early = [1.0, 0.9, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0]
        late = [1.0, 1.0, 1.0, 1.0, 0.95, 0.9, 0.1, 0.0]
        early_shape = _shape_descriptor(early)
        late_shape = _shape_descriptor(late)
        self.assertTrue(early_shape["label"].startswith("early_drop"))
        self.assertIn(
            early_shape["early_category"], ("very_early", "early")
        )
        self.assertTrue(late_shape["label"].startswith("late_drop"))
        self.assertIn(
            late_shape["early_category"], ("very_late", "late")
        )


class MarginSensitivityNegativeSeTests(unittest.TestCase):
    def test_negative_se_is_rejected(self):
        contrast = {
            "label": "x",
            "baseline": "A",
            "variant": "B",
            "delta": 0.1,
            "se": -0.5,
            "df": 8.0,
            "tost_margin": 0.3,
        }
        report = run_margin_sensitivity_analysis([contrast])
        entry = report["entries"][0]
        self.assertEqual(
            entry["reason"], "missing_or_invalid_effect_se_df"
        )
        self.assertEqual(entry["verdict"], "not_evaluable")

    def test_zero_se_still_evaluable(self):
        contrast = {
            "label": "x",
            "baseline": "A",
            "variant": "B",
            "delta": 0.1,
            "se": 0.0,
            "df": 8.0,
            "tost_margin": 0.3,
        }
        report = run_margin_sensitivity_analysis([contrast])
        self.assertNotEqual(
            report["entries"][0]["verdict"], "not_evaluable"
        )


class TrajectoryEffectTests(unittest.TestCase):
    def test_nonfinite_only_filter_keeps_negative_metrics(self):
        from exp.analysis.trajectory_analysis import _curve_values_by_seed

        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.jsonl"
            # val_pr_auc_macro_lift 可为负：>0 过滤会把合法观测
            # 整步丢掉。
            lines = [
                json.dumps(
                    {"event": "val_step", "step": s, "val_pr_auc_macro_lift": -0.1 - s * 0.01}
                )
                for s in (1, 2, 3)
            ]
            metrics.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows = [{"seed": 1, "path": str(tmp)}]
            values = _curve_values_by_seed(rows, "val_pr_auc_macro_lift")
        self.assertEqual(len(values[1]), 3)

    def test_paired_standardized_effect(self):
        self.assertAlmostEqual(
            _paired_standardized_effect([1.0, 1.2, 0.8, 1.1]),
            (sum([1.0, 1.2, 0.8, 1.1]) / 4)
            / (
                sum(
                    (v - 1.025) ** 2 for v in [1.0, 1.2, 0.8, 1.1]
                )
                / 3
            )
            ** 0.5,
            places=6,
        )
        self.assertIsNone(_paired_standardized_effect([0.3]))

    def test_advisory_grades_by_standardized_effect(self):
        # 原始 Δ 极小但跨种子完全一致：d_z 极大 → 「较大」；
        # 原始 Δ 大但噪声大：d_z 小 → 「较小」。Cohen 阈值必须
        # 作用在标准化量上。
        tiny = _trajectory_advisories(
            [0.002], None, [10], final_step_effects=[0.002] * 5
        )
        self.assertTrue(any("较大" in line for line in tiny))
        noisy = _trajectory_advisories(
            [0.6], None, [10], final_step_effects=[2.0, -1.0, 1.5, -1.4]
        )
        self.assertTrue(any("较小" in line for line in noisy))


class CleaningImpactTests(unittest.TestCase):
    class _FakeDataset:
        train = bytes(1000)

        def __init__(self, effective):
            self.effective_train_bytes = effective
            self.train_cleaning: dict = {}

    def _impact(self, effective):
        from exp.part_007_data_pipeline import (
            quantify_cleaning_statistical_impact,
        )

        return quantify_cleaning_statistical_impact(
            self._FakeDataset(effective)
        )

    def test_extra_seeds_scale_with_inflation(self):
        report = self._impact(500)
        self.assertEqual(report["seeds_needed_uncleaned"], 1)
        self.assertEqual(report["seeds_needed_cleaned"], 2)
        self.assertEqual(report["extra_seeds_due_to_cleaning"], 1)

    def test_exact_ratio_no_ceil_drift(self):
        # 90% 清洗 → 1/0.1 = 10 个种子；1 - 0.9 的浮点舍入不得
        # 带出 ceil 偏差（11）。
        report = self._impact(100)
        self.assertEqual(report["seeds_needed_cleaned"], 10)

    def test_no_cleaning_no_extra_seeds(self):
        report = self._impact(1000)
        self.assertEqual(report["extra_seeds_due_to_cleaning"], 0)


class SubpopulationIndexTests(unittest.TestCase):
    def test_val_groups_use_corpus_global_indices(self):
        raw = bytearray(b"aa\nbb\ncc\ndd\nee\n")
        separator = b"\n"
        domains = ["d0", "d1", "d2", "d3", "d4"]
        train_spans, _, _ = _subpop_split_domain_bytes(
            raw, separator, 0, 9, domains
        )
        val_spans, _, _ = _subpop_split_domain_bytes(
            raw, separator, 9, len(raw), domains
        )
        self.assertEqual(
            train_spans,
            {"d0": [0, 2], "d1": [3, 5], "d2": [6, 8]},
        )
        # val 的群组必须对齐清单的全语料 group_id（d3/d4），
        # 而不是 split 内序号（旧实现的 d0/d1）。
        self.assertEqual(val_spans, {"d3": [9, 11], "d4": [12, 14]})


class EntityManifestCoverageTests(unittest.TestCase):
    def test_uncovered_groups_are_reported(self):
        from exp.part_004_model_data import audit_entity_manifest

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "entities.json"
            manifest.write_text(
                json.dumps(["doc0", "doc0", "doc1"]),
                encoding="utf-8",
            )
            report = audit_entity_manifest(
                b"a\nb\nc\n",
                b"\n",
                {"train": (0, 2), "val": (2, 4)},
                str(manifest),
            )
        self.assertFalse(report["coverage_complete"])
        self.assertEqual(report["uncovered_groups"], 1)
        self.assertEqual(report["uncovered_group_indices"], [2])
        self.assertEqual(
            report["entities_with_uncovered_groups"], 1
        )

    def test_full_coverage_passes(self):
        from exp.part_004_model_data import audit_entity_manifest

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "entities.json"
            manifest.write_text(
                json.dumps(["doc0", "doc0", "doc1"]),
                encoding="utf-8",
            )
            report = audit_entity_manifest(
                b"a\nb\nc\n",
                b"\n",
                {"train": (0, 2), "val": (2, 6)},
                str(manifest),
            )
        self.assertTrue(report["coverage_complete"])
        self.assertEqual(report["cross_split_entities"], 1)


def _verdict_component(component, status, mean_effect, se=0.02):
    entry = {
        "effect_name": "delayed_merge_main",
        "mean_effect": mean_effect,
        "se": se,
        "significant": True,
        "p_value_holm": 0.01,
        "n_pairs": 3,
    }
    return {
        "component": component,
        "status": status,
        "primary": {"status": status, "reason": "x", "evidence": [entry]},
    }


class MultiScaleAblationTests(unittest.TestCase):
    _SCALES: ClassVar[list[dict[str, object]]] = [
        {"name": "S1", "d_model": 100, "n_layers": 4, "n_experts": 8, "top_k": 2},
        {"name": "S2", "d_model": 200, "n_layers": 8, "n_experts": 8, "top_k": 2},
        {"name": "S3", "d_model": 400, "n_layers": 16, "n_experts": 8, "top_k": 2},
    ]

    def test_rows_without_scale_key_backfilled_by_signature(self):
        rows = []
        for scale in self._SCALES:
            for mode in ("local_base", "A"):
                for seed in range(2):
                    rows.append(
                        {
                            "run": f"scale_{scale['name']}_mode_{mode}_seed{seed}",
                            "mode": mode,
                            "balance_coef": 0.0,
                            "seed": seed,
                            "d_model": scale["d_model"],
                            "n_layers": scale["n_layers"],
                            "n_experts": scale["n_experts"],
                            "top_k": scale["top_k"],
                            "val_loss": 5.0,
                        }
                    )
        report = analyze_multi_scale_ablation(
            rows, scales=self._SCALES, ablation_modes=["A"], metric="val_loss"
        )
        # 旧实现：行没有 scale 键 → 每个 scale 都报 No runs found。
        scale_advisories = [
            advisory
            for advisory in report["advisories"]
            if "No runs found" in advisory
        ]
        self.assertEqual(scale_advisories, [])
        self.assertEqual(set(report["per_scale"]), {"S1", "S2", "S3"})

    def test_scaling_laws_are_fitted(self):
        per_scale = {}
        for scale, loss in zip(self._SCALES, (5.0, 4.0, 3.0), strict=True):
            per_scale[scale["name"]] = {
                "coverage": {"expected_delayed_modes": ["A"]},
                "verdicts": {"applicable": True, "components": []},
                "mode_metric_means": {"local_base": loss, "A": loss - 0.1},
            }
        laws = analyze_scaling_laws(per_scale, self._SCALES, metric="val_loss")
        self.assertIn("local_base", laws)
        self.assertEqual(laws["local_base"]["n_scales"], 3)

    def test_missing_direction_data_is_not_direction_inconsistent(self):
        per_scale = {
            scale["name"]: {
                "verdicts": {
                    "applicable": True,
                    "components": [
                        _verdict_component("delayed_merge_A", "supported", None)
                    ],
                }
            }
            for scale in self._SCALES
        }
        stability = compute_component_stability(
            per_scale, self._SCALES, ["A"], metric="val_loss"
        )
        component = stability["components"]["delayed_merge_A"]
        self.assertEqual(component["status"], "stable")
        self.assertIsNone(component["direction_consistent"])
        self.assertNotIn(
            "delayed_merge_A: direction flips across scales",
            stability["blockers"],
        )

    def test_direction_flip_is_detected(self):
        effects = {"S1": -0.1, "S2": -0.2, "S3": 0.3}
        per_scale = {
            name: {
                "verdicts": {
                    "applicable": True,
                    "components": [
                        _verdict_component(
                            "delayed_merge_A", "supported", effect
                        )
                    ],
                }
            }
            for name, effect in effects.items()
        }
        stability = compute_component_stability(
            per_scale, self._SCALES, ["A"], metric="val_loss"
        )
        self.assertEqual(
            stability["components"]["delayed_merge_A"]["status"],
            "direction_inconsistent",
        )
        self.assertEqual(set(stability["components"]["delayed_merge_A"]["scale_statuses"]), {"S1", "S2", "S3"})


class CrossDatasetEvidenceTests(unittest.TestCase):
    def test_meta_analysis_reads_evidence_entries(self):
        per_dataset = {
            name: {
                "verdicts": {
                    "applicable": True,
                    "components": [
                        _verdict_component(
                            "delayed_merge_A", "supported", effect, se
                        )
                    ],
                }
            }
            for name, effect, se in (
                ("ds1", -0.10, 0.03),
                ("ds2", -0.12, 0.04),
                ("ds3", -0.11, 0.05),
            )
        }
        meta = run_meta_analysis(per_dataset, "val_loss")
        component = meta["components"]["delayed_merge_A"]
        self.assertEqual(component["n_datasets"], 3)
        self.assertEqual(
            component["verdict"], "significant_fixed"
        )

    def test_heterogeneity_reads_evidence_entries(self):
        per_dataset = {
            name: {
                "verdicts": {
                    "applicable": True,
                    "components": [
                        _verdict_component(
                            "balance_loss", "supported", effect
                        )
                    ],
                }
            }
            for name, effect in (
                ("ds1", 0.05),
                ("ds2", 0.06),
            )
        }
        heterogeneity = analyze_heterogeneity(per_dataset, "val_loss")
        component = heterogeneity["components"]["balance_loss"]
        self.assertAlmostEqual(component["mean_effect"], 0.055)
        self.assertFalse(component["heterogeneous"])


class ParetoAnalysisTests(unittest.TestCase):
    def test_missing_metric_does_not_crash(self):
        contrasts = [
            {"factor": "A", "val_loss_at_common_step": 2.0, "flops_per_forward": 100.0},
            {"factor": "B", "flops_per_forward": 80.0},
            {"factor": "C", "val_loss_at_common_step": 1.5, "flops_per_forward": 120.0},
        ]
        report = pareto_frontier_analysis(contrasts)
        self.assertEqual(report["pareto_indices"], [0, 2])
        self.assertEqual(
            report["pareto_frontier"][0]["contrast_label"], "A"
        )

    def test_reference_point_dominates_all_points(self):
        # min ≤ 0 时旧参考点（min×1.5）不劣于任何点 → HV 恒 0。
        contrasts = [
            {"val_loss_at_common_step": -1.0, "flops_per_forward": 10.0},
        ]
        report = pareto_frontier_analysis(contrasts)
        self.assertGreater(report["hypervolume"], 0.0)

    def test_single_point_convention_preserved(self):
        contrasts = [
            {"val_loss_at_common_step": 2.5, "flops_per_forward": 100.0},
        ]
        report = pareto_frontier_analysis(contrasts)
        self.assertEqual(report["hypervolume"], 62.5)


class MultiMetricDirectionTests(unittest.TestCase):
    def test_derived_lower_is_better_metrics(self):
        # 派生指标不在本地表里：下降必须是改善（+1）而不是回退。
        self.assertEqual(
            _improvement_sign(-0.1, "val_macro_nll_at_common_step"), 1
        )
        self.assertEqual(
            _improvement_sign(0.1, "val_macro_nll_at_common_step"), -1
        )
        self.assertEqual(_improvement_sign(-0.1, "val_loss"), 1)
        self.assertEqual(_improvement_sign(0.1, "val_macro_f1"), 1)


class RunOrderCorruptSeedTests(unittest.TestCase):
    def test_corrupt_seeds_do_not_crash(self):
        report = recommend_run_order(
            [
                {"mode": "A", "seed": {"bad": 1}},
                {"mode": "B", "seed": "7.5"},
                {"mode": "A", "seed": 42},
                {"mode": "B", "seed": 42},
            ]
        )
        self.assertIn(report["scheme"], ("randomized", "counterbalanced", "williams"))

    def test_two_treatments_two_seeds_counterbalanced(self):
        report = recommend_run_order(
            [{"mode": "A", "seed": 1}, {"mode": "B", "seed": 1}]
        )
        self.assertEqual(report["scheme"], "counterbalanced")


class ReproPackageDuplicateNameTests(unittest.TestCase):
    def test_duplicate_run_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a" / "baseline"
            second = Path(tmp) / "b" / "baseline"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            (first / "metrics.jsonl").write_text("step:1\n", encoding="utf-8")
            (second / "metrics.jsonl").write_text("step:2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_reproducibility_package(
                    [str(first), str(second)],
                    str(Path(tmp) / "out.zip"),
                    format="zip",
                )


class RoutingSetBoolTests(unittest.TestCase):
    def test_negative_slot_ignored_per_slot(self):
        # [5, -1]：专家 5 必须计入集合（与 usage/slot_reuse 同
        # 口径），而不是整行清零。
        flags = _routing_set_bool(torch.tensor([[5, -1]]), 6)
        self.assertEqual(
            flags.tolist(), [[False] * 5 + [True]]
        )

    def test_all_negative_is_empty_set(self):
        flags = _routing_set_bool(torch.tensor([[-1, -1]]), 4)
        self.assertFalse(flags.any())

    def test_views_are_not_mutated(self):
        base = torch.tensor([[0, 1]], dtype=torch.int64)
        expanded = base.expand(2, 2)
        flags = _routing_set_bool(expanded, 4)
        self.assertEqual(flags.shape, (2, 4))
        self.assertEqual(base.tolist(), [[0, 1]])


class SensitivityRobustnessTests(unittest.TestCase):
    def test_direction_flip_is_reported(self):
        report = {
            "hyperparameters": {
                "lr": {
                    "sensitivity_class": "high",
                    "relative_range": 0.6,
                    "results": [
                        {"factor": 0.5, "mean": 4.5},
                        {"factor": 1.0, "mean": 4.0},
                        {"factor": 2.0, "mean": 3.5},
                    ],
                },
                "wd": {
                    "sensitivity_class": "low",
                    "relative_range": 0.01,
                    "results": [
                        {"factor": 0.5, "mean": 4.01},
                        {"factor": 1.0, "mean": 4.0},
                        {"factor": 2.0, "mean": 4.02},
                    ],
                },
            }
        }
        robustness = run_robustness_check([{"delta": -0.1}], report)
        self.assertFalse(robustness["overall_robust"])
        self.assertIsFalse = None
        self.assertIs(
            robustness["hyperparameters"]["lr"]["direction_consistent"],
            False,
        )
        self.assertIs(
            robustness["hyperparameters"]["wd"]["direction_consistent"],
            True,
        )
        self.assertTrue(robustness["not_evaluated"])


class EvaluationWindowThresholdTests(unittest.TestCase):
    def test_ar1_inverse_mapping_stays_achievable(self):
        # 规划比 (1+ρ)/(1-ρ) 是 AR(1) 有效窗口映射的精确逆：
        # 任何 ρ>0 都必须做该映射，否则达标校验（用同一公式折算
        # 有效窗口）会误报 integer_rounding_unresolved。
        zero = _solve_required_windows(
            available_starts=200,
            target_ci_width=0.06,
            sd_relative=0.2,
            rho1=0.0,
            confidence=0.95,
            min_effective_windows=2.0,
        )
        small = _solve_required_windows(
            available_starts=200,
            target_ci_width=0.06,
            sd_relative=0.2,
            rho1=0.1,
            confidence=0.95,
            min_effective_windows=2.0,
        )
        large = _solve_required_windows(
            available_starts=200,
            target_ci_width=0.06,
            sd_relative=0.2,
            rho1=0.35,
            confidence=0.95,
            min_effective_windows=2.0,
        )
        self.assertTrue(zero["achievable"])
        self.assertTrue(small["achievable"])
        self.assertTrue(large["achievable"])
        self.assertEqual(zero["required_windows"], 46)
        self.assertEqual(small["required_windows"], 56)
        self.assertEqual(large["required_windows"], 94)
        # 披露口径的膨胀因子才受 0.3 阈值门控。
        self.assertEqual(small["ci_inflation_at_required"], 1.0)
        self.assertGreater(large["ci_inflation_at_required"], 1.0)


class DesignReadinessPowerAdviceTests(unittest.TestCase):
    def test_none_context_values_do_not_crash(self):
        from exp.part_062_design_readiness import (
            _format_power_recommendations,
        )

        report = {
            "context": {
                "power_status": None,
                "n_seeds": None,
                "planned_comparisons": None,
                "binding_contrast": None,
                "power_adequate": None,
            }
        }
        recommendations = _format_power_recommendations(report)
        self.assertEqual(len(recommendations), 1)
        self.assertIn("未声明先验功效", recommendations[0])

    def test_inadequate_power_recommendation(self):
        from exp.part_062_design_readiness import (
            _format_power_recommendations,
        )

        report = {
            "context": {
                "power_status": "declared",
                "n_seeds": 5,
                "planned_comparisons": 12,
                "binding_contrast": "interaction",
                "power_adequate": False,
            }
        }
        recommendations = _format_power_recommendations(report)
        self.assertTrue(
            any("先验功效不足" in line for line in recommendations)
        )


class PreregistrationCorruptProtocolTests(unittest.TestCase):
    def test_corrupt_shift_null_value_is_tolerated(self):
        from exp.part_035_preregistration_record import (
            preregistration_analysis_coverage,
        )

        rows = [
            {
                "label": "run1",
                "mode": "A",
                "seed": 1,
                "protocol": {
                    "data_sha256": "x",
                    "shift_null_permutations": {"bad": 1},
                    "shift_null_seed": 7,
                },
                "preregistration_file_sha256": "y",
                "study_id": "s",
            }
        ]
        payload = {
            "study_id": "s",
            "file_sha256": "y",
            "modes": ["A"],
            "seeds": [1],
            "metric": "val_loss",
            "data": {
                "methodology_extensions": {
                    "shift_null_seed": 7,
                    "shift_null_permutations": 0,
                }
            },
        }
        coverage = preregistration_analysis_coverage(rows, payload)
        self.assertIn("data_mismatches", coverage)


if __name__ == "__main__":
    unittest.main()
