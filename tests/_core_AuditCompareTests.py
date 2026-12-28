"""2026-12 审计回归测试：时间-质量派生指标的选型/假设/CLI 边界。

覆盖本轮审计确认并修复的缺陷：

- ``steps_to_quality_target`` 是分析期从验证曲线派生的指标，不能进入
  checkpoint 选型、基线/ngram 调参候选，也不应被
  ``selection_bias_report`` 当作选型后的 final 指标；
- 以 ``steps_to_quality_target`` 为主指标预注册时，假设文本里的
  「收敛更快 / 首达步数 / steps_to_quality_target」必须能与之对齐；
- ``--time-to-quality`` 的目标指标只能声明在周期验证实际写出的指标
  上；判定指标本身是分析期派生指标时必须显式给
  ``--time-to-quality-metric``，不能静默排除全部运行。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests._core_support import *
from tests._core_support import _load_experiment

experiment = _load_experiment()

_STEPS_METRIC = "steps_to_quality_target"


class AuditCompareTimeToQualityGuardrailTests(unittest.TestCase):
    """steps_to_quality_target 不进入选型/调参候选与选型偏差判定。"""

    def test_steps_metric_is_not_selection_or_tuning_target(self):
        self.assertIn(_STEPS_METRIC, experiment.COMPARISON_METRIC_KEYS)
        self.assertIn(_STEPS_METRIC, experiment._CURVE_DERIVED_METRICS)
        self.assertNotIn(_STEPS_METRIC, experiment._SELECTION_METRIC_KEYS)
        self.assertNotIn(_STEPS_METRIC, experiment._BASELINE_TUNING_METRIC_KEYS)
        self.assertNotIn(_STEPS_METRIC, experiment._NGRAM_TUNING_METRIC_KEYS)
        self.assertNotIn(_STEPS_METRIC, experiment._SELECTION_BIASED_METRICS)

    def test_selection_bias_report_and_common_step_sensitivity_agree(self):
        rows = [
            {
                "run": "a",
                "mode": "A",
                "seed": 1,
                "selected_model": "best_val",
                "selected_step": 100,
                "trained_steps": 100,
                "curve_n_eval_points": 5,
                "numerical_status": "ok",
            }
        ]
        report = experiment.selection_bias_report(rows, _STEPS_METRIC)
        self.assertFalse(report["applicable"])
        self.assertEqual(report["biased_runs"], [])
        sensitivity = experiment.factorial_common_step_sensitivity(
            [],
            [],
            _STEPS_METRIC,
            {},
            {},
        )
        self.assertFalse(sensitivity["applicable"])
        self.assertIn("无需做共同步数敏感性复核", str(sensitivity["reason"]))


class AuditCompareTimeToQualityHypothesisTests(unittest.TestCase):
    """steps_to_quality_target 主指标能与收敛假设对齐。"""

    def _args(self, hypothesis: str) -> SimpleNamespace:
        return SimpleNamespace(
            compare=None,
            final_test_comparison=None,
            sanity_only=False,
            statistical_baseline=False,
            hypothesis_direction="decrease",
            hypothesis_min_effect=0.02,
            primary_metric=_STEPS_METRIC,
            hypothesis_baseline=None,
            hypothesis=hypothesis,
            preregistration=None,
        )

    def test_convergence_and_explicit_metric_mentions_align(self):
        self.assertIn(
            _STEPS_METRIC,
            experiment._hypothesis_supported_metrics("convergence"),
        )
        self.assertIn(
            _STEPS_METRIC,
            experiment._hypothesis_supported_metrics("time_to_quality"),
        )
        for hypothesis in (
            "SMELT 相对基线收敛更快：首达步数更低",
            "按 steps_to_quality_target 判定，数值越低越好",
        ):
            with self.subTest(hypothesis=hypothesis):
                mentions = experiment.hypothesis_metric_mentions(hypothesis)
                self.assertTrue(mentions)
                self.assertIsNone(
                    experiment.hypothesis_preregistration_error(self._args(hypothesis))
                )

    def test_unrelated_hypothesis_is_still_rejected(self):
        error = experiment.hypothesis_preregistration_error(self._args("SMELT 的准确率提升 2%"))
        self.assertIsNotNone(error)
        self.assertIn("--primary-metric", str(error))


class AuditCompareTimeToQualityValidationTests(unittest.TestCase):
    """--time-to-quality 目标指标必须是周期验证指标。"""

    def test_resolve_periodic_metric_only(self):
        for metric in (
            "val_loss",
            "val_ppl",
            "val_bits_per_byte",
            "val_macro_nll",
            "val_token_accuracy",
            "val_macro_f1",
            "val_pr_auc_macro",
        ):
            with self.subTest(metric=metric):
                resolved, error = experiment.resolve_time_to_quality_metric(metric, None)
                self.assertEqual(resolved, metric)
                self.assertIsNone(error)

        resolved, error = experiment.resolve_time_to_quality_metric(
            "val_loss_at_common_step",
            "val_loss",
        )
        self.assertEqual(resolved, "val_loss")
        self.assertIsNone(error)

        resolved, error = experiment.resolve_time_to_quality_metric(
            "val_loss_at_common_step",
            None,
        )
        self.assertIsNone(resolved)
        self.assertIsNotNone(error)
        self.assertIn("--time-to-quality-metric", str(error))

        resolved, error = experiment.resolve_time_to_quality_metric(
            _STEPS_METRIC,
            None,
        )
        self.assertIsNone(resolved)
        self.assertIsNotNone(error)
        self.assertIn("--time-to-quality-metric", str(error))

        resolved, error = experiment.resolve_time_to_quality_metric(
            _STEPS_METRIC,
            "val_loss",
        )
        self.assertEqual(resolved, "val_loss")
        self.assertIsNone(error)

        resolved, error = experiment.resolve_time_to_quality_metric(
            _STEPS_METRIC,
            _STEPS_METRIC,
        )
        self.assertIsNone(resolved)
        self.assertIsNotNone(error)

        resolved, error = experiment.resolve_time_to_quality_metric(
            "routing_jaccard_branch",
            None,
        )
        self.assertIsNone(resolved)
        self.assertIsNotNone(error)

    def _write_run(self, root: Path, mode: str, offset: float) -> Path:
        run_dir = root / mode
        run_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "config": {"mode": mode, "seq_len": 16},
            "args": {"mode": mode, "seed": 1, "lr": 1e-3, "steps": 100},
            "comparison_protocol": {"comparison_family": "neural", "mode": mode},
            "n_params": 1000,
        }
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        records: list[dict[str, object]] = [
            {
                "step": float(step),
                "val_loss": 3.0 + offset - 0.01 * step / 10.0,
                "optimizer_steps": step,
            }
            for step in (10, 20, 30, 40, 50)
        ]
        records.append(
            {
                "step": "final",
                "val_loss": 2.5 + offset,
                "seed": 1,
                "selected_model": "best_val",
                "numerical_integrity_ok": True,
            }
        )
        (run_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )
        return run_dir

    def test_cli_rejects_derived_compare_metric_without_explicit_target_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = [self._write_run(root, "A", 0.0), self._write_run(root, "B", -0.2)]
            old_argv = sys.argv
            stderr = io.StringIO()
            try:
                sys.argv = [
                    "experiment.py",
                    "--compare",
                    *(str(run_dir) for run_dir in dirs),
                    "--time-to-quality",
                    "1.5",
                    "--compare-metric",
                    "val_loss_at_common_step",
                ]
                with (
                    self.assertRaises(SystemExit) as raised,
                    contextlib.redirect_stderr(stderr),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    experiment.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--time-to-quality-metric", stderr.getvalue())
            self.assertIn("val_loss_at_common_step", stderr.getvalue())

    def test_cli_accepts_explicit_periodic_target_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = [self._write_run(root, "A", 0.0), self._write_run(root, "B", -0.2)]
            report_path = root / "report.json"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "experiment.py",
                    "--compare",
                    *(str(run_dir) for run_dir in dirs),
                    "--time-to-quality",
                    "1.5",
                    "--compare-metric",
                    "val_loss_at_common_step",
                    "--time-to-quality-metric",
                    "val_loss",
                    "--compare-report",
                    str(report_path),
                ]
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    experiment.main()
            finally:
                sys.argv = old_argv
            self.assertTrue(report_path.exists())
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["time_to_quality"]["metric"], "val_loss")
            self.assertTrue(payload["time_to_quality"]["comparable"])


if __name__ == "__main__":
    unittest.main()
