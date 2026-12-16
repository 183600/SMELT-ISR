"""评估窗口功效规划（--plan-evaluation-windows / data.evaluation_design，
2026-12-11 批次 v6）的回归测试。

覆盖：
- 规划核心（plan_evaluation_windows）：AR(1) 有效样本量反解、
  --eval-batches 换算、单调性、不可达与退化输入；
- 预注册 schema（evaluation_design_schema_error）：结构、取值域、
  未知键、必填键；
- 训练入口核对（preregistration_evaluation_design_error）：
  窗口数不足 / planned_eval_batches 不一致 / 切分不可达 / 未声明直通；
- 实测审计（audit_evaluation_design_realized）：一致、阈值下的
  信息性差异、跨阈值的违规、窗口数低于设计、宽度超目标、样本不足；
- CLI 接线：--help 暴露新旗标、互斥与必填、端到端规划输出。
"""

from _core_support import *
from _core_support import _load_experiment

import argparse
import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


def _planner_args(**overrides):
    values = {
        "data": "corpus.txt",
        "plan_evaluation_windows": True,
        "eval_design_target_ci_width": 0.01,
        "eval_design_pilot_sd_relative": 0.05,
        "eval_design_pilot_lag1": 0.4,
        "eval_design_confidence": 0.95,
        "eval_design_min_effective_windows": 3.0,
        "eval_design_pilot_source": None,
        "batch_size": 32,
        "compare": None,
        "final_test_comparison": None,
        "evaluate_test": False,
        "resume": None,
        "sanity_only": False,
        "statistical_baseline": False,
        "suite_modes": None,
        "suite_ablation": False,
        "suite_baseline_tuning": False,
        "suite_cleaning_ablation": False,
        "plan_design": False,
        "design_readiness": False,
        "write_data_plan": None,
        "check_data_plan": None,
        "write_data_manifest": None,
        "data_manifest": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _valid_block(**overrides):
    block = {
        "target_ci_width": 0.01,
        "pilot_window_sd_relative": 0.05,
        "pilot_lag1_autocorrelation": 0.4,
        "confidence": 0.95,
        "min_effective_windows": 3.0,
    }
    block.update(overrides)
    return block


class _FakeDataset:
    """只暴露 len(val) / seq_len 的最小数据集替身。"""

    def __init__(self, val_bytes: int, seq_len: int = 128):
        self.seq_len = seq_len
        self.val = torch.zeros(max(0, val_bytes), dtype=torch.uint8)


class EvaluationDesignPlannerTests(unittest.TestCase):
    """规划核心：AR(1) 反解、换算与不可达披露。"""

    def test_rho_zero_matches_normal_approximation(self):
        plan = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.0
        )
        self.assertTrue(plan["achievable"])
        # z_{0.975}·0.05/sqrt(n) ≈ 0.01 → n ≈ 97；t 临界值略宽 → 99。
        self.assertEqual(plan["required_windows"], 99)
        self.assertEqual(plan["required_eval_batches"], 4)
        self.assertLessEqual(
            plan["expected_ci_half_width_at_required"], 0.01
        )
        # 忽略自相关的乐观口径必须比 AR(1) 调整口径更窄或相等。
        self.assertLessEqual(
            plan["expected_ci_half_width_no_adjustment"],
            plan["expected_ci_half_width_at_required"] + 1e-12,
        )

    def test_positive_rho_inflates_required_windows(self):
        plan = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.4
        )
        self.assertTrue(plan["achievable"])
        self.assertEqual(plan["required_windows"], 230)
        self.assertAlmostEqual(
            plan["effective_windows_at_required"],
            230.0 * 0.6 / 1.4,
            places=6,
        )
        self.assertAlmostEqual(
            plan["ci_inflation_at_required"],
            math.sqrt(230.0 / (230.0 * 0.6 / 1.4)),
            places=6,
        )
        self.assertEqual(plan["required_eval_batches"], 8)
        baseline = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.0
        )
        self.assertGreater(
            plan["required_windows"], baseline["required_windows"]
        )

    def test_available_starts_follow_dataset_convention(self):
        # num_starts = bytes - seq_len，与 fixed_eval_batch 一致。
        plan = experiment.plan_evaluation_windows(
            128 + 7, 128, 32, 0.01, 0.05, 0.0
        )
        self.assertEqual(plan["available_starts"], 7)

    def test_target_and_sd_monotonicity(self):
        wide = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.02, 0.05, 0.0
        )
        narrow = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.0
        )
        self.assertLess(
            wide["required_windows"], narrow["required_windows"]
        )
        noisy = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.10, 0.0
        )
        self.assertGreater(
            noisy["required_windows"], narrow["required_windows"]
        )
        correlated = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.8
        )
        self.assertGreater(
            correlated["required_windows"],
            experiment.plan_evaluation_windows(
                1_000_000, 128, 32, 0.01, 0.05, 0.4
            )["required_windows"],
        )

    def test_unreachable_target_is_disclosed(self):
        plan = experiment.plan_evaluation_windows(
            2000, 128, 32, 0.000001, 0.5, 0.0
        )
        self.assertFalse(plan["achievable"])
        self.assertEqual(
            plan["unachievable_reason"],
            "target_unreachable_within_available_starts",
        )
        self.assertIsNone(plan.get("required_windows"))

    def test_degenerate_autocorrelation_is_disclosed(self):
        plan = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.9995
        )
        self.assertFalse(plan["achievable"])
        self.assertEqual(
            plan["unachievable_reason"],
            "pilot_autocorrelation_degenerate",
        )

    def test_small_eval_split_is_disclosed(self):
        plan = experiment.plan_evaluation_windows(
            64, 128, 32, 0.01, 0.05, 0.0
        )
        self.assertFalse(plan["achievable"])
        self.assertEqual(plan["unachievable_reason"], "eval_split_too_small")

    def test_invalid_inputs_do_not_raise(self):
        base = {
            "eval_split_bytes": 1_000_000,
            "seq_len": 128,
            "batch_size": 32,
            "target_ci_width": 0.01,
            "pilot_window_sd_relative": 0.05,
            "pilot_lag1_autocorrelation": 0.0,
        }
        for override in (
            {"pilot_window_sd_relative": 0.0},
            {"pilot_lag1_autocorrelation": 1.5},
            {"confidence": 0.3},
            {"min_effective_windows": 1.0},
            {"batch_size": 0},
            {"seq_len": 0},
            {"target_ci_width": 0.0},
        ):
            plan = experiment.plan_evaluation_windows(
                **{**base, **override}
            )
            self.assertFalse(plan["achievable"])
            self.assertEqual(
                plan["unachievable_reason"], "invalid_inputs"
            )

    def test_nominal_windows_exceeding_starts_warns(self):
        # 起点数 100、每批 32：所需 99 窗 → 4 批 = 128 名义窗口，
        # 超过合法起点，应显式披露 fixed_eval_batch 的去重行为。
        plan = experiment.plan_evaluation_windows(
            128 + 100, 128, 32, 0.01, 0.05, 0.0
        )
        self.assertTrue(plan["achievable"])
        self.assertTrue(plan["warnings"])

    def test_summary_lines_cover_key_fields(self):
        plan = experiment.plan_evaluation_windows(
            1_000_000, 128, 32, 0.01, 0.05, 0.4
        )
        lines = experiment.format_evaluation_design_summary(plan)
        self.assertTrue(any("230" in line for line in lines))
        self.assertTrue(
            any("膨胀因子" in line for line in lines)
        )
        bad = experiment.plan_evaluation_windows(
            64, 128, 32, 0.01, 0.05, 0.0
        )
        bad_lines = experiment.format_evaluation_design_summary(bad)
        self.assertTrue(
            any("不可达" in line for line in bad_lines)
        )


class EvaluationDesignSchemaTests(unittest.TestCase):
    """预注册块的结构与取值域校验。"""

    def test_valid_block_passes(self):
        self.assertIsNone(
            experiment.evaluation_design_schema_error(_valid_block())
        )

    def test_non_dict_rejected(self):
        self.assertIn(
            "必须是对象",
            experiment.evaluation_design_schema_error([1, 2]),
        )

    def test_unknown_key_rejected(self):
        error = experiment.evaluation_design_schema_error(
            _valid_block(target_width=0.01)
        )
        self.assertIn("未知键", error)
        self.assertIn("target_width", error)

    def test_required_keys_enforced(self):
        for key in (
            "target_ci_width",
            "pilot_window_sd_relative",
            "pilot_lag1_autocorrelation",
        ):
            block = _valid_block()
            del block[key]
            error = experiment.evaluation_design_schema_error(block)
            self.assertIn("缺少必需字段", error)
            self.assertIn(key, error)

    def test_value_ranges_enforced(self):
        cases = [
            {"target_ci_width": 0.0},
            {"target_ci_width": -0.1},
            {"pilot_window_sd_relative": 0.0},
            {"pilot_lag1_autocorrelation": 1.5},
            {"pilot_lag1_autocorrelation": -1.5},
            {"confidence": 0.4},
            {"confidence": 1.0},
            {"min_effective_windows": 1.5},
        ]
        for override in cases:
            self.assertIsNotNone(
                experiment.evaluation_design_schema_error(
                    _valid_block(**override)
                ),
                msg=f"应拒绝 {override}",
            )

    def test_planned_eval_batches_type_enforced(self):
        for value in (True, 0, -1, 2.5):
            self.assertIsNotNone(
                experiment.evaluation_design_schema_error(
                    _valid_block(planned_eval_batches=value)
                ),
                msg=f"应拒绝 planned_eval_batches={value!r}",
            )
        self.assertIsNone(
            experiment.evaluation_design_schema_error(
                _valid_block(planned_eval_batches=8)
            )
        )

    def test_text_fields_must_be_non_empty(self):
        for key in ("pilot_source", "note"):
            self.assertIsNotNone(
                experiment.evaluation_design_schema_error(
                    _valid_block(**{key: "  "})
                )
            )
        self.assertIsNone(
            experiment.evaluation_design_schema_error(
                _valid_block(pilot_source="runs/pilot/eval_windows.json")
            )
        )

    def test_preregistration_schema_accepts_block(self):
        payload = {
            "study_id": "eval-design-smoke",
            "frozen_commit": "a" * 40,
            "primary_metric": "val_loss",
            "common_step": 10,
            "min_effect": 0.01,
            "direction": "decrease",
            "baseline_mode": "smelt",
            "comparisons": [["smelt", "B"]],
            "seeds": [1, 2, 3, 4, 5, 6, 7, 8],
            "budget_match": "smelt",
            "data": {
                "sha256": "b" * 64,
                "split_policy": "contiguous",
                "val_fraction": 0.05,
                "test_fraction": 0.05,
                "evaluation_design": _valid_block(
                    planned_eval_batches=20
                ),
            },
        }
        self.assertIsNone(
            experiment.preregistration_schema_error(payload)
        )
        payload["data"]["evaluation_design"]["unknown"] = 1
        self.assertIsNotNone(
            experiment.preregistration_schema_error(payload)
        )


class EvaluationDesignPreregistrationCheckTests(unittest.TestCase):
    """训练入口核对：窗口数、声明一致性与切分可达性。"""

    def _check(self, block, *, val_bytes=1_000_000, seq_len=128,
               batch_size=32, eval_batches=20):
        args = argparse.Namespace(
            batch_size=batch_size, eval_batches=eval_batches
        )
        return experiment.preregistration_evaluation_design_error(
            block, args, _FakeDataset(val_bytes, seq_len)
        )

    def test_undeclared_block_passes(self):
        self.assertIsNone(self._check(None))
        self.assertIsNone(
            experiment.preregistration_evaluation_design_error(
                None,
                argparse.Namespace(batch_size=32, eval_batches=20),
                _FakeDataset(1000),
            )
        )

    def test_schema_error_propagates(self):
        error = self._check(_valid_block(unknown_key=1))
        self.assertIn("未知键", error)

    def test_sufficient_windows_pass(self):
        # rho=0.4、目标 0.01 → 需要 230 窗；640 名义窗口充足。
        self.assertIsNone(self._check(_valid_block()))

    def test_insufficient_windows_rejected(self):
        error = self._check(_valid_block(), eval_batches=5)
        self.assertIn("230 个评估窗口", error)
        self.assertIn("--eval-batches>=8", error)
        self.assertIn("重新预注册", error)

    def test_planned_eval_batches_mismatch_rejected(self):
        error = self._check(_valid_block(planned_eval_batches=20),
                            eval_batches=12)
        self.assertIn("planned_eval_batches=20", error)
        self.assertIn("--eval-batches=12", error)
        # 声明与实际一致时通过（20 × 32 = 640 名义窗口 ≥ 所需 230）。
        self.assertIsNone(
            self._check(
                _valid_block(planned_eval_batches=20), eval_batches=20
            )
        )

    def test_unreachable_split_rejected(self):
        error = self._check(_valid_block(), val_bytes=300)
        self.assertIn("不可达", error)
        self.assertIn("重新预注册", error)

    def test_non_positive_batch_size_rejected(self):
        error = self._check(_valid_block(), batch_size=0)
        self.assertIn("--batch-size", error)


class EvaluationDesignRealizedAuditTests(unittest.TestCase):
    """实测审计：设计假设与最终评估窗口序列的对照。"""

    @staticmethod
    def _ar1_losses(n=400, phi=0.5, seed=7, mean=2.0):
        """平稳 AR(1) 窗口损失：均值 mean、单位新息、理论 ρ=phi。"""
        generator = torch.Generator().manual_seed(seed)
        sigma = 1.0
        stationary_sd = sigma / math.sqrt(1.0 - phi * phi)
        values = torch.empty(n).normal_(
            mean, stationary_sd, generator=generator
        )
        noise = torch.empty(n).normal_(0.0, sigma, generator=generator)
        for index in range(1, n):
            values[index] = (
                mean
                + phi * (values[index - 1] - mean)
                + math.sqrt(1.0 - phi * phi) * noise[index]
            )
        return values.tolist()

    def test_consistent_design_passes(self):
        losses = self._ar1_losses(phi=0.5)
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                pilot_lag1_autocorrelation=0.5,
                target_ci_width=1.0,
                pilot_window_sd_relative=0.5,
            ),
            losses,
            available_starts=100_000,
        )
        self.assertEqual(audit["status"], "consistent")
        self.assertTrue(audit["ok"])
        realized = audit["realized"]
        self.assertTrue(0.3 <= realized["lag1_autocorrelation"] <= 0.7)
        self.assertGreater(realized["effective_windows"], 1.0)
        self.assertGreater(realized["expected_ci_half_width_ar1"], 0.0)
        self.assertGreaterEqual(audit["required_windows"], 1)

    def test_below_threshold_drift_is_informational(self):
        losses = self._ar1_losses(phi=0.1)
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                pilot_lag1_autocorrelation=0.0,
                target_ci_width=10.0,
                pilot_window_sd_relative=0.5,
            ),
            losses,
            available_starts=100_000,
        )
        self.assertEqual(audit["status"], "consistent")
        self.assertTrue(audit["ok"])
        self.assertTrue(audit["warnings"])
        self.assertIn("记录备查", audit["warnings"][0])

    def test_cross_threshold_autocorrelation_flagged(self):
        losses = self._ar1_losses(phi=0.5)
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                pilot_lag1_autocorrelation=0.0,
                target_ci_width=10.0,
                pilot_window_sd_relative=0.5,
            ),
            losses,
            available_starts=100_000,
        )
        self.assertEqual(audit["status"], "autocorrelation_exceeds_design")
        self.assertFalse(audit["ok"])
        self.assertGreater(
            audit["realized"]["ci_inflation"], 1.0
        )

    def test_windows_below_design_flagged(self):
        # 目标 0.01 + sd 0.5 + ρ=0：所需窗口数 ~9800，远超提供的 40 条。
        losses = self._ar1_losses(n=40, phi=0.1)
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                pilot_lag1_autocorrelation=0.0,
                target_ci_width=0.01,
                pilot_window_sd_relative=0.5,
            ),
            losses,
            available_starts=1_000_000,
        )
        self.assertEqual(audit["status"], "windows_below_design")
        self.assertFalse(audit["ok"])
        self.assertGreater(
            audit["required_windows"], 40
        )

    def test_width_exceeds_design_flagged(self):
        # 声明的试点 sd 极小 → 所需窗口数只有个位数，但实测序列
        # 的真实波动（sd_rel ≈ 0.5）使实际 CI 半宽远超目标。
        losses = self._ar1_losses(n=200, phi=0.1)
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                pilot_lag1_autocorrelation=0.0,
                target_ci_width=0.000001,
                pilot_window_sd_relative=0.0000001,
            ),
            losses,
            available_starts=1_000_000,
        )
        self.assertEqual(audit["status"], "width_exceeds_design")
        self.assertFalse(audit["ok"])

    def test_insufficient_windows_reported(self):
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(), [1.0, 2.0, 3.0], available_starts=100
        )
        self.assertEqual(audit["status"], "insufficient_windows")
        self.assertFalse(audit["ok"])

    def test_invalid_block_reported(self):
        audit = experiment.audit_evaluation_design_realized(
            "not-a-dict", [1.0, 2.0, 3.0, 4.0], available_starts=100
        )
        self.assertEqual(audit["status"], "invalid_block")
        self.assertFalse(audit["ok"])

    def test_nonfinite_losses_dropped(self):
        losses = [1.0, float("nan"), 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                target_ci_width=10.0,
                pilot_window_sd_relative=0.5,
            ),
            losses,
            available_starts=100,
        )
        self.assertEqual(audit["n_windows_realized"], 7)

    def test_audit_summary_lines(self):
        audit = experiment.audit_evaluation_design_realized(
            _valid_block(
                pilot_lag1_autocorrelation=0.5,
                target_ci_width=10.0,
                pilot_window_sd_relative=0.5,
            ),
            self._ar1_losses(),
            available_starts=100_000,
        )
        lines = experiment.format_evaluation_design_audit_summary(audit)
        self.assertTrue(
            any("实测核对一致" in line for line in lines)
        )
        broken = experiment.audit_evaluation_design_realized(
            _valid_block(), [1.0], available_starts=10
        )
        broken_lines = experiment.format_evaluation_design_audit_summary(
            broken
        )
        self.assertTrue(
            any("insufficient_windows" in line for line in broken_lines)
        )


class EvaluationDesignCliWiringTests(unittest.TestCase):
    """CLI 接线：旗标暴露、互斥、必填与端到端规划输出。"""

    maxDiff = None

    @classmethod
    def _run_cli(cls, *tokens):
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(
            [sys.executable, "experiment.py", *tokens],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )

    @staticmethod
    def _write_corpus(directory: Path, target_bytes: int = 60_000):
        base = "评估窗口设计语料，用于规划模式的端到端冒烟。".encode()
        blob = base * 20
        payload = b""
        while len(payload) < target_bytes:
            payload += blob
        (directory / "corpus.txt").write_bytes(payload[:target_bytes])
        return directory / "corpus.txt"

    def test_mode_error_requires_inputs(self):
        self.assertIn(
            "--eval-design-target-ci-width",
            experiment.evaluation_design_mode_error(
                _planner_args(eval_design_target_ci_width=None)
            ),
        )
        self.assertIn(
            "只能配合 --plan-evaluation-windows",
            experiment.evaluation_design_mode_error(
                _planner_args(plan_evaluation_windows=False)
            ),
        )

    def test_mode_error_conflicts(self):
        error = experiment.evaluation_design_mode_error(
            _planner_args(compare=["runs/a"])
        )
        self.assertIn("--compare", error)
        error = experiment.evaluation_design_mode_error(
            _planner_args(plan_design=True)
        )
        self.assertIn("--plan-design", error)
        error = experiment.evaluation_design_mode_error(
            _planner_args(data=None)
        )
        self.assertIn("--data", error)

    def test_mode_error_value_ranges(self):
        self.assertIn(
            "必须落在",
            experiment.evaluation_design_mode_error(
                _planner_args(eval_design_pilot_lag1=2.0)
            ),
        )
        self.assertIn(
            "(0.5, 1)",
            experiment.evaluation_design_mode_error(
                _planner_args(eval_design_confidence=0.3)
            ),
        )

    def test_mode_error_accepts_valid_input(self):
        self.assertIsNone(
            experiment.evaluation_design_mode_error(_planner_args())
        )

    def test_help_exposes_flags(self):
        result = self._run_cli("--help")
        self.assertEqual(result.returncode, 0)
        for flag in (
            "--plan-evaluation-windows",
            "--eval-design-target-ci-width",
            "--eval-design-pilot-sd-relative",
            "--eval-design-pilot-lag1",
        ):
            self.assertIn(flag, result.stdout)

    def test_cli_planner_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write_corpus(Path(tmp))
            result = self._run_cli(
                "--data", str(corpus),
                "--plan-evaluation-windows",
                "--eval-design-target-ci-width", "0.01",
                "--eval-design-pilot-sd-relative", "0.05",
                "--eval-design-pilot-lag1", "0.4",
                "--eval-design-pilot-source", "unit-smoke",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("[eval-design] 可达", result.stdout)
            self.assertIn('"planned_eval_batches"', result.stdout)
            self.assertIn("--eval-batches >=", result.stdout)
            self.assertIn("data.evaluation_design", result.stdout)

    def test_cli_missing_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write_corpus(Path(tmp))
            result = self._run_cli(
                "--data", str(corpus),
                "--plan-evaluation-windows",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("显式给出", result.stderr)

    def test_cli_conflict_with_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._write_corpus(Path(tmp), 2000)
            result = self._run_cli(
                "--data", str(corpus),
                "--plan-evaluation-windows",
                "--eval-design-target-ci-width", "0.01",
                "--eval-design-pilot-sd-relative", "0.05",
                "--eval-design-pilot-lag1", "0.4",
                "--compare", str(tmp),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--compare", result.stderr)

    def test_cli_stray_flag_rejected(self):
        result = self._run_cli("--eval-design-target-ci-width", "0.01")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("只能配合 --plan-evaluation-windows", result.stderr)
