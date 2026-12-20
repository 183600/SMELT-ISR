"""时间-质量（收敛里程碑 / 首达步）分析的回归测试。

覆盖本轮新增的结果分析方法学能力：

- 首达步定位：验证点之间的线性插值、首个验证点即达标的上界
  性质、预算内未达标的删失、非有限观测的剔除；
- ``run_time_to_quality_analysis``：行级派生指标
  ``steps_to_quality_target`` 只在可比较目标下写入；删失运行
  显式给出视界而不是冒充「步数=最后一步」；实验单元聚合把
  达标比例（无删失偏差的第一读数）与达标运行的条件步数
  （次级读数）分开；
- 差分删失、训练预算悬殊、验证密度不一致的显式警告；
- unigram 相对目标：逐运行折算、参考缺失排除、参考不一致时
  拒绝跨运行比较（不写行级指标）；
- 预注册核对：``time_to_quality`` 声明一致 / 不一致 / 未声明
  三态，事后改目标被点名；
- CLI 接线：新参数必须配合 ``--compare``、``--help`` 暴露、
  判定指标已是派生指标时要求显式底层指标、``--compare-report``
  携带 ``time_to_quality`` 块；
- 覆盖审计维度：``time_to_quality`` 的四态
  （missing/applied/partial/mismatch）与结论强度联动。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._core_support import _load_experiment

from exp.analysis import (
    analysis_plan_coverage,
    format_time_to_quality_summary,
    run_time_to_quality_analysis,
    validate_time_to_quality_options,
)
from exp.analysis.time_to_quality import (
    DERIVED_METRIC,
    _sign_test_two_sided,
    first_passage_step,
)

experiment = _load_experiment()

# Reproducibility: Set random seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass


def _write_run(
    root: Path,
    name: str,
    mode: str,
    seed: int,
    curve: list[tuple[int, float]],
    *,
    unigram_loss: float | None = 2.0,
    time_to_quality: dict | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    records = [{"step": float(step), "val_loss": float(value)} for step, value in curve]
    records.append({"step": "final", "val_loss": float(curve[-1][1])})
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )
    config: dict = {
        "config": {"mode": mode},
        "args": {"seed": seed},
        "deterministic": False,
    }
    if unigram_loss is not None:
        config["reference_baselines"] = {"unigram_loss": unigram_loss}
    if time_to_quality is not None:
        config["preregistration"] = {"time_to_quality": time_to_quality}
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False),
        encoding="utf-8",
    )
    return run_dir


class TimeToQualityFirstPassageTests(unittest.TestCase):
    def test_crossing_is_interpolated_between_eval_points(self):
        points = [(10.0, 2.5), (20.0, 2.0), (30.0, 1.4), (40.0, 1.2)]
        passage = first_passage_step(points, 1.5, lower_better=True)
        self.assertTrue(passage["reached"])
        self.assertAlmostEqual(passage["step"], 20.0 + 10.0 * (0.5 / 0.6))
        self.assertEqual(passage["method"], "linear_crossing")
        self.assertEqual(passage["bracket"], [20.0, 30.0])
        self.assertIsNone(passage["censored_at"])

    def test_exact_eval_point_hit_reports_observed_step(self):
        passage = first_passage_step(
            [(10.0, 2.0), (20.0, 1.5), (30.0, 1.2)], 1.5, lower_better=True
        )
        self.assertTrue(passage["reached"])
        self.assertEqual(passage["step"], 20.0)
        self.assertEqual(passage["method"], "linear_crossing")

    def test_first_point_reached_is_an_upper_bound(self):
        passage = first_passage_step([(10.0, 1.0), (20.0, 0.9)], 1.5, True)
        self.assertTrue(passage["reached"])
        self.assertEqual(passage["step"], 10.0)
        self.assertEqual(passage["method"], "first_eval_point")

    def test_never_reached_is_censored_at_last_step(self):
        passage = first_passage_step([(10.0, 2.0), (20.0, 1.9)], 1.5, True)
        self.assertFalse(passage["reached"])
        self.assertIsNone(passage["step"])
        self.assertEqual(passage["censored_at"], 20.0)
        self.assertEqual(passage["reason"], "target_not_reached_within_curve")

    def test_higher_is_better_metrics_cross_upward(self):
        passage = first_passage_step(
            [(10.0, 0.40), (20.0, 0.60), (30.0, 0.70)], 0.65, lower_better=False
        )
        self.assertTrue(passage["reached"])
        self.assertAlmostEqual(passage["step"], 25.0)

    def test_nonfinite_observations_are_dropped(self):
        passage = first_passage_step(
            [(10.0, float("nan")), (20.0, 1.5), (30.0, 1.1)],
            1.5,
            True,
        )
        self.assertTrue(passage["reached"])
        self.assertEqual(passage["n_points"], 2)

    def test_empty_curve_is_not_a_censoring_result(self):
        passage = first_passage_step([], 1.5, True)
        self.assertFalse(passage["reached"])
        self.assertIsNone(passage["censored_at"])
        self.assertEqual(passage["reason"], "no_periodic_validation_curve")

    def test_eval_interval_resolution_is_reported(self):
        passage = first_passage_step([(100.0, 2.0), (250.0, 1.8), (400.0, 1.2)], 1.5, True)
        # 两个验证间隔均为 150 步，中位数即分辨率。
        self.assertEqual(passage["eval_interval_median"], 150.0)
        self.assertEqual(passage["curve_last_step"], 400.0)


class TimeToQualityOptionTests(unittest.TestCase):
    def test_target_and_rel_are_mutually_exclusive(self):
        self.assertIsNotNone(validate_time_to_quality_options("val_loss", 1.5, 0.2))

    def test_one_of_target_or_rel_is_required(self):
        self.assertIsNotNone(validate_time_to_quality_options("val_loss", None, None))

    def test_absolute_target_must_be_positive(self):
        self.assertIsNotNone(validate_time_to_quality_options("val_loss", 0.0, None))
        self.assertIsNone(validate_time_to_quality_options("val_loss", 1.5, None))

    def test_relative_target_must_be_a_fraction(self):
        self.assertIsNotNone(validate_time_to_quality_options("val_loss", None, 1.0))
        self.assertIsNone(validate_time_to_quality_options("val_loss", None, 0.2))

    def test_relative_target_needs_a_unigram_reference(self):
        # PR-AUC 没有 unigram 参考口径（随机水平是 prevalence，
        # 不是固定参考值）：相对目标无法折算，必须拒绝。
        self.assertIsNotNone(validate_time_to_quality_options("val_pr_auc_macro", None, 0.2))


class TimeToQualityRunAnalysisTests(unittest.TestCase):
    def _rows(self, root: Path):
        paths = [
            _write_run(
                root,
                f"base{seed}",
                "base",
                seed,
                [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
            )
            for seed in (41, 42, 43)
        ] + [
            _write_run(
                root,
                f"A{seed}",
                "A",
                seed,
                [(100, 2.3), (200, 1.8), (300, 1.4), (400, 1.2), (500, 1.1)],
            )
            for seed in (41, 42, 43)
        ]
        return experiment.compare_runs([str(path) for path in paths])

    def test_derived_metric_written_for_reached_runs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(Path(tmp))
            run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            by_run = {row["run"]: row for row in rows}
            self.assertAlmostEqual(by_run["base41"][DERIVED_METRIC], 400.0)
            self.assertAlmostEqual(by_run["A41"][DERIVED_METRIC], 275.0)
            self.assertTrue(by_run["A41"][f"{DERIVED_METRIC}_reached"])
            self.assertFalse(by_run["base41"][f"{DERIVED_METRIC}_reached"])
            # 本 fixture 中 base41 在 400 处精确达标，censored_at 为空。
            self.assertIsNone(by_run["base41"][f"{DERIVED_METRIC}_censored_at"])

    def test_censored_runs_keep_missing_step_and_report_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(
                    root,
                    f"C{seed}",
                    "C",
                    seed,
                    [(100, 2.8), (200, 2.4), (300, 2.1), (400, 1.9), (500, 1.7)],
                )
                for seed in (41, 42, 43)
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            cell = report["cells"][0]
            self.assertEqual(cell["n_runs"], 3)
            self.assertEqual(cell["n_reached"], 0)
            self.assertEqual(cell["n_censored"], 3)
            self.assertIsNone(cell["steps_mean"])
            self.assertEqual(cell["censored_runs"], ["C41", "C42", "C43"])
            for row in rows:
                self.assertIsNone(row.get(DERIVED_METRIC))
                self.assertFalse(row[f"{DERIVED_METRIC}_reached"])
                self.assertEqual(row[f"{DERIVED_METRIC}_censored_at"], 500.0)

    def test_cells_separate_reach_rate_from_conditional_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = (
                [
                    _write_run(
                        root,
                        f"base{seed}",
                        "base",
                        seed,
                        [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                    )
                    for seed in (41, 42, 43)
                ]
                + [
                    _write_run(
                        root,
                        f"A{seed}",
                        "A",
                        seed,
                        [(100, 2.3), (200, 1.8), (300, 1.4), (400, 1.2), (500, 1.1)],
                    )
                    for seed in (41, 42, 43)
                ]
                + [
                    _write_run(
                        root, "D41", "D", 41, [(100, 2.9), (200, 2.7), (300, 2.6), (400, 2.5)]
                    )
                ]
            )
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            cells = {cell["label"]: cell for cell in report["cells"]}
            self.assertEqual(cells["mode=base"]["reach_rate"], 1.0)
            self.assertAlmostEqual(cells["mode=base"]["steps_mean"], 400.0)
            self.assertEqual(cells["mode=D"]["n_reached"], 0)
            self.assertEqual(cells["mode=D"]["reach_rate"], 0.0)
            # 达标 0/3 的单元没有条件步数：不能编造。
            self.assertIsNone(cells["mode=D"]["steps_mean"])

    def test_differential_censoring_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(
                    root,
                    f"base{seed}",
                    "base",
                    seed,
                    [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                )
                for seed in (41, 42, 43)
            ] + [
                _write_run(
                    root,
                    f"C{seed}",
                    "C",
                    seed,
                    [(100, 2.8), (200, 2.4), (300, 2.1), (400, 1.9), (500, 1.7)],
                )
                for seed in (41, 42, 43)
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            pair = report["pairs"][0]
            self.assertFalse(pair["available"])
            self.assertEqual(pair["n_censored_baseline"], 0)
            self.assertEqual(pair["n_censored_variant"], 3)
            self.assertTrue(
                any("删失" in caveat for caveat in report["caveats"]),
                report["caveats"],
            )

    def test_mixed_reach_pair_is_marked_differential(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(
                    root,
                    f"base{seed}",
                    "base",
                    seed,
                    [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                )
                for seed in (41, 42, 43)
            ] + [
                # A 臂只有部分种子达标：条件步数对比基于双侧都
                # 达标的种子，差分删失必须显式标记。
                _write_run(
                    root,
                    "A41",
                    "A",
                    41,
                    [(100, 2.3), (200, 1.8), (300, 1.4), (400, 1.2), (500, 1.1)],
                ),
                _write_run(
                    root,
                    "A42",
                    "A",
                    42,
                    [(100, 2.9), (200, 2.7), (300, 2.6), (400, 2.5), (500, 2.4)],
                ),
                _write_run(
                    root,
                    "A43",
                    "A",
                    43,
                    [(100, 2.3), (200, 1.9), (300, 1.7), (400, 1.3), (500, 1.2)],
                ),
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            pair = report["pairs"][0]
            self.assertTrue(pair["available"])
            self.assertEqual(pair["n_pairs_both_reached"], 2)
            self.assertTrue(pair["differential_censoring"])
            self.assertAlmostEqual(
                pair["mean_delta_steps"],
                (275.0 - 400.0 + 350.0 - 400.0) / 2,
            )

    def test_budget_spread_within_cell_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(root, "E41", "E", 41, [(100, 2.0), (200, 1.4), (300, 1.1)]),
                _write_run(root, "E42", "E", 42, [(100, 2.0), (200, 1.4), (900, 1.1)]),
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            cell = report["cells"][0]
            self.assertGreater(cell["budget_spread_fraction"], 0.5)
            self.assertTrue(
                any("训练预算" in caveat for caveat in report["caveats"]),
                report["caveats"],
            )

    def test_eval_interval_spread_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(root, "F41", "F", 41, [(100, 2.0), (200, 1.4), (300, 1.1)]),
                _write_run(root, "F42", "F", 42, [(100, 2.0), (500, 1.4), (900, 1.1)]),
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            self.assertTrue(
                any("验证密度" in caveat for caveat in report["caveats"]),
                report["caveats"],
            )


class TimeToQualityPairStatisticsTests(unittest.TestCase):
    """配对速度对比的统计口径回归。

    - 符号检验必须是双侧：p = min(1, 2·P(X ≤ min(pos, neg)))，
      与 ``_exact_sign_test``（exp/_helpers.py、
      part_024_window_comparison.py）同口径；漏掉因子 2 会把
      p 值减半、系统性夸大显著性。
    - 只有 1 个「双侧都达标」的种子对时不能除零崩溃：std/df/t
      检验置缺失，均值/中位数/符号检验仍然可用。
    """

    def test_sign_test_two_sided_matches_canonical_implementation(self):
        from exp._helpers import _exact_sign_test

        deltas = [3.0, -1.0, 2.0, -4.0, 1.0, -2.0]
        p_value = _sign_test_two_sided(deltas)
        canonical, _ = _exact_sign_test(positive=3, negative=3)
        self.assertIsNotNone(p_value)
        self.assertAlmostEqual(p_value, canonical)
        # 对称方向（3 正 3 负）的双侧 p 值应为 1.0，而不是单侧的
        # 0.65625。
        self.assertEqual(_sign_test_two_sided([1.0, 1.0, 1.0, -1.0, -1.0, -1.0]), 1.0)
        # 全部同向：双侧最小可达 p = 2/2^n。
        self.assertAlmostEqual(_sign_test_two_sided([1.0] * 5 + [-1.0]), 2.0 * 7 / 64)
        self.assertIsNone(_sign_test_two_sided([0.0, 0.0]))

    def test_single_common_seed_pair_does_not_crash(self):
        report = run_time_to_quality_analysis(
            [
                {
                    "run": "a1",
                    "mode": "A",
                    "seed": 1,
                    "numerical_status": "ok",
                    "path": "",
                },
                {
                    "run": "b1",
                    "mode": "B",
                    "seed": 1,
                    "numerical_status": "ok",
                    "path": "",
                },
            ],
            "val_loss",
            target=1.5,
            group_keys=["mode"],
            curve_reader=lambda row, metric: (
                [(100.0, 1.2), (200.0, 1.1)] if row["run"] == "a1" else [(150.0, 1.2), (200.0, 1.1)]
            ),
        )
        cells = {cell["label"]: cell for cell in report["cells"]}
        self.assertEqual(cells["mode=A"]["n_reached"], 1)
        pair = report["pairs"][0]
        self.assertTrue(pair["available"])
        self.assertEqual(pair["n_pairs_both_reached"], 1)
        # 单对样本方差不可得：std/df/t 检验置缺失，不崩溃。
        self.assertIsNone(pair["std_delta_steps"])
        self.assertIsNone(pair["p_value"])
        self.assertEqual(pair["sign_test_p_value"], 1.0)
        self.assertAlmostEqual(pair["mean_delta_steps"], 50.0)


class TimeToQualityUnigramRelativeTests(unittest.TestCase):
    def _rows(self, root: Path, unigram_loss: float):
        paths = [
            _write_run(
                root,
                f"base{seed}",
                "base",
                seed,
                [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                unigram_loss=unigram_loss,
            )
            for seed in (41, 42, 43)
        ]
        return experiment.compare_runs([str(path) for path in paths])

    def test_relative_target_is_resolved_from_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(Path(tmp), 2.0)
            report = run_time_to_quality_analysis(
                rows, "val_loss", rel_unigram=0.30, group_keys=["mode"]
            )
            self.assertEqual(report["basis"], "unigram_relative")
            self.assertAlmostEqual(report["target"], 2.0 * (1.0 - 0.30))
            self.assertTrue(report["comparable"])
            self.assertAlmostEqual(rows[0][DERIVED_METRIC], 450.0)

    def test_missing_reference_runs_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(Path(tmp), 2.0)
            rows[0]["reference_baselines"] = None
            report = run_time_to_quality_analysis(
                rows, "val_loss", rel_unigram=0.30, group_keys=["mode"]
            )
            excluded = {entry["run"] for entry in report["excluded_runs"]}
            self.assertIn("base41", excluded)
            self.assertTrue(any("unigram 参考" in advisory for advisory in report["advisories"]))

    def test_inconsistent_references_disable_cross_run_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(
                    root,
                    "base41",
                    "base",
                    41,
                    [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                    unigram_loss=2.0,
                ),
                _write_run(
                    root,
                    "base42",
                    "base",
                    42,
                    [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                    unigram_loss=2.4,
                ),
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            report = run_time_to_quality_analysis(
                rows, "val_loss", rel_unigram=0.30, group_keys=["mode"]
            )
            self.assertFalse(report["comparable"])
            self.assertIsNone(report["target"])
            for row in rows:
                self.assertIsNone(row.get(DERIVED_METRIC))
            self.assertTrue(any("不一致" in advisory for advisory in report["advisories"]))


class TimeToQualityPreregistrationTests(unittest.TestCase):
    def _rows(self, root: Path, **t2q_kwargs):
        paths = [
            _write_run(
                root,
                f"base{seed}",
                "base",
                seed,
                [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                **t2q_kwargs,
            )
            for seed in (41, 42, 43)
        ]
        return experiment.compare_runs([str(path) for path in paths])

    def test_consistent_declaration_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(
                Path(tmp),
                time_to_quality={"basis": "absolute", "value": 1.5},
            )
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            prereg = report["preregistration"]
            self.assertEqual(prereg["status"], "consistent")
            self.assertEqual(prereg["n_consistent"], 3)

    def test_unigram_relative_declaration_is_resolved_per_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(
                Path(tmp),
                time_to_quality={"basis": "unigram_relative", "value": 0.25},
            )
            report = run_time_to_quality_analysis(
                rows, "val_loss", rel_unigram=0.25, group_keys=["mode"]
            )
            self.assertEqual(report["preregistration"]["status"], "consistent")

    def test_changed_target_is_flagged_as_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(
                Path(tmp),
                time_to_quality={"basis": "absolute", "value": 1.2},
            )
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            self.assertEqual(report["preregistration"]["status"], "mismatch")
            self.assertTrue(
                any(
                    "target shopping" in advisory
                    for advisory in report["preregistration"]["advisories"]
                )
            )

    def test_undeclared_target_downgrades_to_exploratory(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(Path(tmp))
            report = run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            self.assertEqual(report["preregistration"]["status"], "not_preregistered")
            rendered = "\n".join(format_time_to_quality_summary(report))
            self.assertIn("[time-to-quality-prereg] [warn]", rendered)


class TimeToQualityAggregateIntegrationTests(unittest.TestCase):
    def test_derived_metric_flows_into_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(
                    root,
                    f"base{seed}",
                    "base",
                    seed,
                    [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                )
                for seed in (41, 42, 43)
            ] + [
                _write_run(
                    root,
                    f"A{seed}",
                    "A",
                    seed,
                    [(100, 2.3), (200, 1.8), (300, 1.4), (400, 1.2), (500, 1.1)],
                )
                for seed in (41, 42, 43)
            ]
            rows = experiment.compare_runs([str(path) for path in paths])
            run_time_to_quality_analysis(rows, "val_loss", target=1.5, group_keys=["mode"])
            aggregates = experiment.aggregate_runs(rows, ["mode"])
            by_label = {aggregate["label"]: aggregate for aggregate in aggregates}
            self.assertAlmostEqual(by_label["mode=base"][f"{DERIVED_METRIC}_mean"], 400.0)
            self.assertAlmostEqual(by_label["mode=A"][f"{DERIVED_METRIC}_mean"], 275.0)

    def test_report_json_export_carries_time_to_quality_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                _write_run(
                    root,
                    f"base{seed}",
                    "base",
                    seed,
                    [(100, 2.6), (200, 2.2), (300, 1.8), (400, 1.5), (500, 1.3)],
                )
                for seed in (41, 42, 43)
            ] + [
                _write_run(
                    root,
                    f"A{seed}",
                    "A",
                    seed,
                    [(100, 2.3), (200, 1.8), (300, 1.4), (400, 1.2), (500, 1.1)],
                )
                for seed in (41, 42, 43)
            ]
            run_args = [str(path) for path in paths]
            result = subprocess.run(
                [
                    sys.executable,
                    "experiment.py",
                    "--compare",
                    *run_args,
                    "--compare-factors",
                    "mode",
                    "--time-to-quality",
                    "1.5",
                    "--compare-report",
                    str(root / "report.json"),
                ],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads((root / "report.json").read_text(encoding="utf-8"))
            block = payload.get("time_to_quality")
            self.assertIsInstance(block, dict)
            self.assertEqual(block["schema"], "smelt-isr/time-to-quality/v1")
            self.assertAlmostEqual(block["target"], 1.5)
            self.assertIn("[time-to-quality]", result.stdout)


class TimeToQualityCliWiringTests(unittest.TestCase):
    _ROOT = Path(__file__).resolve().parents[1]

    def test_flags_require_compare(self):
        for flag in ("--time-to-quality", "--time-to-quality-rel-unigram"):
            result = subprocess.run(
                [sys.executable, "experiment.py", flag, "0.5"],
                cwd=str(self._ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0, flag)
            self.assertIn("--compare", result.stderr)

    def test_help_exposes_flags(self):
        result = subprocess.run(
            [sys.executable, "experiment.py", "--help"],
            cwd=str(self._ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        for flag in (
            "--time-to-quality",
            "--time-to-quality-rel-unigram",
            "--time-to-quality-metric",
        ):
            self.assertIn(flag, result.stdout)

    def test_derived_metric_requires_explicit_base_metric(self):
        result = subprocess.run(
            [
                sys.executable,
                "experiment.py",
                "--compare",
                "runs/x",
                "--time-to-quality",
                "1.5",
                "--compare-metric",
                "steps_to_quality_target",
            ],
            cwd=str(self._ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--time-to-quality-metric", result.stderr)


class TimeToQualityCoverageDimensionTests(unittest.TestCase):
    def _report(self, prereg_status: str) -> dict:
        return {
            "schema": "smelt-isr/time-to-quality/v1",
            "metric": "val_loss",
            "target": 1.5,
            "comparable": True,
            "cells": [
                {"label": "mode=base", "n_reached": 3, "n_runs": 3},
            ],
            "preregistration": {"status": prereg_status},
        }

    def test_consistent_target_is_applied(self):
        coverage = analysis_plan_coverage(
            {"time_to_quality": self._report("consistent")},
            enabled_extensions={"time_to_quality": True},
        )
        dimension = {item["key"]: item for item in coverage["dimensions"]}["time_to_quality"]
        self.assertEqual(dimension["status"], "applied")
        self.assertEqual(dimension["severity"], "info")

    def test_undeclared_target_is_a_major_gap(self):
        coverage = analysis_plan_coverage(
            {"time_to_quality": self._report("not_preregistered")},
            enabled_extensions={"time_to_quality": True},
        )
        dimension = {item["key"]: item for item in coverage["dimensions"]}["time_to_quality"]
        self.assertEqual(dimension["status"], "partial")
        self.assertEqual(dimension["severity"], "major")

    def test_changed_target_is_a_major_gap(self):
        coverage = analysis_plan_coverage(
            {"time_to_quality": self._report("mismatch")},
            enabled_extensions={"time_to_quality": True},
        )
        dimension = {item["key"]: item for item in coverage["dimensions"]}["time_to_quality"]
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "major")

    def test_absent_analysis_is_minor_gap(self):
        coverage = analysis_plan_coverage(
            {},
            enabled_extensions={"time_to_quality": False},
        )
        dimension = {item["key"]: item for item in coverage["dimensions"]}["time_to_quality"]
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "minor")
        self.assertIn("--time-to-quality", dimension["remedy"])

    def test_summary_lines_render_cells(self):
        report = self._report("consistent")
        lines = format_time_to_quality_summary(report)
        self.assertTrue(any("mode=base" in line for line in lines))
        self.assertTrue(any("预注册核对: OK" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
