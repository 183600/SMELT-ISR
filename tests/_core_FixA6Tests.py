"""A6 审计修复回归测试（_argv_has_flag 缩写、受限置换容差、就绪度超预算、消融缺口）。

覆盖修复清单：

1. ``preregistration_apply(..., parser=parser)`` 能把 argparse 无歧义缩写
   （``--sequential-bound`` / ``--equivalence-marg`` / ``--step``）识别为
   显式命令行参数并拒绝与预注册冲突；``parser=None`` 时仍以单参数调用
   ``_argv_has_flag``，兼容旧测试 mock。
2. ``build_design_readiness_report`` / ``_readiness_preregistration_gate``
   把可选 ``parser`` 向下传给 ``preregistration_apply``。
3. ``_exact_sign_flip_p_value``：正负大幅抵消导致观测和极小（1e-16）时
   仍计入恒等翻转与全反号模式（p=1.0），同时保持同号极小效应可检出。
4. ``_readiness_budget_gate``：超预算已显式豁免时返回 WARN 而非 PASS。
5. 消融覆盖在无存活消融模式时仍将全部失败的 B 单元格标为 failed。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from tests._core_support import experiment

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE_PATH = _REPO_ROOT / "preregistration.example.json"


def _example_payload() -> dict:
    return json.loads(_EXAMPLE_PATH.read_text(encoding="utf-8"))


def _apply_args(**overrides):
    values = {
        "primary_metric": None,
        "hypothesis_direction": None,
        "hypothesis_min_effect": None,
        "hypothesis_baseline": None,
        "common_step": None,
        "budget_match": None,
        "equivalence_margin": 0.01,
        "steps": 2000,
        "seeds": None,
        "seed": 42,
        "sequential_boundary": None,
        "mode": "B",
        "statistical_baseline": False,
        "run_order": None,
        "run_order_seed": None,
        "resume": None,
        "evaluate_test": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _fake_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    for option in (
        "--sequential-boundary",
        "--steps",
        "--equivalence-margin",
        "--seed",
        "--seeds",
        "--run-order",
        "--run-order-seed",
    ):
        parser.add_argument(option)
    return parser


def _apply(payload, args, argv, parser=None):
    previous = sys.argv
    sys.argv = argv
    try:
        return experiment.preregistration_apply(
            args,
            copy.deepcopy(payload),
            current_commit=payload["frozen_commit"],
            working_tree_dirty=False,
            parser=parser,
        )
    finally:
        sys.argv = previous


class FixA6PreregistrationAbbrevTests(unittest.TestCase):
    """A6-1：预注册冲突检查必须识别 argparse 无歧义缩写参数。"""

    @staticmethod
    def _payload() -> dict:
        payload = _example_payload()
        payload["stopping_rules"] = {"boundary_shape": "obrien_fleming"}
        return payload

    def test_abbreviated_conflicting_flags_are_rejected_with_parser(self):
        payload = self._payload()
        parser = _fake_parser()
        cases = (
            ("--sequential-boundary", "pocock", {"sequential_boundary": "pocock"}),
            ("--sequential-bound", "pocock", {"sequential_boundary": "pocock"}),
            ("--equivalence-margin", "0.02", {"equivalence_margin": 0.02}),
            ("--equivalence-marg", "0.02", {"equivalence_margin": 0.02}),
            ("--steps", "2300", {"steps": 2300}),
            ("--step", "2300", {"steps": 2300}),
        )
        for flag, value, overrides in cases:
            with self.subTest(flag=flag):
                args = _apply_args(**overrides)
                _applied, error = _apply(
                    payload,
                    args,
                    ["experiment.py", flag, value],
                    parser=parser,
                )
                self.assertIsNotNone(error)
                self.assertIn("不一致", error)
                # 显式冲突值不得被预注册静默覆盖。
                for key, expected in overrides.items():
                    self.assertEqual(getattr(args, key), expected)

    def test_parser_none_keeps_single_arg_argv_flag_call_for_legacy_mocks(self):
        payload = self._payload()
        args = _apply_args(sequential_boundary="pocock")
        calls: list[str] = []

        def legacy_flag(flag):
            calls.append(flag)
            return False

        with mock.patch.object(experiment, "_argv_has_flag", side_effect=legacy_flag):
            _applied, error = _apply(
                payload,
                args,
                ["experiment.py", "--sequential-bound", "pocock"],
                parser=None,
            )
        # 旧 mock 只接受一个参数：parser=None 路径不得传第二个参数。
        self.assertIsNone(error)
        self.assertIn("--sequential-boundary", calls)
        self.assertEqual(args.sequential_boundary, "obrien_fleming")

    def test_parser_is_forwarded_to_argv_has_flag(self):
        payload = self._payload()
        sentinel_parser = _fake_parser()
        args = _apply_args(sequential_boundary="pocock")
        calls: list[tuple[object, ...]] = []
        original = experiment._argv_has_flag

        def spy(flag, *rest):
            calls.append((flag, *rest))
            return original(flag, *rest)

        with mock.patch.object(experiment, "_argv_has_flag", side_effect=spy):
            _applied, error = _apply(
                payload,
                args,
                ["experiment.py", "--sequential-bound", "pocock"],
                parser=sentinel_parser,
            )
        self.assertIsNotNone(error)
        self.assertTrue(any(len(call) == 2 and call[1] is sentinel_parser for call in calls))


class FixA6ReadinessParserWiringTests(unittest.TestCase):
    """A6-1 集成：就绪度预检把 parser 传给预注册核对。"""

    @staticmethod
    def _payload() -> dict:
        payload = _example_payload()
        payload["stopping_rules"] = {"boundary_shape": "obrien_fleming"}
        return payload

    def test_build_report_forwards_parser_to_preregistration_gate(self):
        parser = _fake_parser()
        seen: list[object] = []
        dummy_gate = experiment._readiness_gate("dummy", "占位门", "pass", "ok")

        def fake_prereg_gate(args, report_state, parser=None):
            seen.append(parser)
            return dummy_gate

        with (
            mock.patch.object(
                experiment, "_readiness_hypothesis_gate", return_value=dummy_gate
            ),
            mock.patch.object(
                experiment, "_readiness_preregistration_gate", side_effect=fake_prereg_gate
            ),
            mock.patch.object(experiment, "_readiness_data_gate", return_value=dummy_gate),
            mock.patch.object(
                experiment, "_readiness_design_gate", return_value=(dummy_gate, None)
            ),
            mock.patch.object(
                experiment, "_readiness_budget_gate", return_value=(dummy_gate, None)
            ),
            mock.patch.object(experiment, "_readiness_pilot_gate", return_value=dummy_gate),
            mock.patch.object(experiment, "_readiness_source_gate", return_value=dummy_gate),
        ):
            report = experiment.build_design_readiness_report(
                argparse.Namespace(), parser=parser
            )
        self.assertEqual(seen, [parser])
        self.assertEqual(report["schema"], experiment._READINESS_SCHEMA)

    def test_readiness_preregistration_gate_rejects_abbreviated_conflict(self):
        payload = self._payload()
        parser = _fake_parser()
        args = _apply_args(
            preregistration="prereg.json",
            data_plan=None,
            sequential_boundary="pocock",
        )

        def git_output(*argv, **kwargs):
            if tuple(argv[:2]) == ("rev-parse", "HEAD"):
                return payload["frozen_commit"]
            return ""

        previous = sys.argv
        sys.argv = ["experiment.py", "--sequential-bound", "pocock"]
        try:
            with (
                mock.patch.object(
                    experiment,
                    "load_preregistration",
                    return_value=(payload, "f" * 64),
                ),
                mock.patch.object(experiment, "_git_output", side_effect=git_output),
                mock.patch.object(experiment, "_script_sha256", return_value="0" * 64),
                mock.patch.object(
                    experiment, "_source_tree_sha256", return_value="1" * 64
                ),
                mock.patch.object(
                    experiment,
                    "preregistration_frozen_commit_status",
                    return_value=True,
                ),
            ):
                gate = experiment._readiness_preregistration_gate(args, {}, parser=parser)
        finally:
            sys.argv = previous
        self.assertEqual(gate["status"], "fail")
        self.assertIn(
            "不一致",
            str(gate["details"].get("error")),
        )
        self.assertEqual(args.sequential_boundary, "pocock")


class FixA6RestrictedPermutationToleranceTests(unittest.TestCase):
    """A6-2：受限置换相对容差不得漏计正负抵消场景的翻转模式。"""

    def test_cancelling_near_zero_mean_counts_all_patterns(self):
        from exp.analysis.restricted_permutation import _exact_sign_flip_p_value

        p_value, total = _exact_sign_flip_p_value([1.0, 1e-16, -1.0])
        self.assertEqual(total, 8)
        self.assertEqual(p_value, 1.0)
        # 恒等翻转必须计入，p 值下界为 1/2^n。
        self.assertGreaterEqual(p_value, 1.0 / total)

    def test_tiny_same_sign_effects_still_detected(self):
        from exp.analysis.restricted_permutation import _exact_sign_flip_p_value

        p_value, total = _exact_sign_flip_p_value([1e-15, 1e-15, 1e-15, 1e-15])
        self.assertEqual(total, 16)
        self.assertAlmostEqual(p_value, 0.125)

    def test_zero_deltas_return_p_one(self):
        from exp.analysis.restricted_permutation import _exact_sign_flip_p_value

        p_value, total = _exact_sign_flip_p_value([0.0, 0.0, 0.0])
        self.assertEqual(total, 8)
        self.assertEqual(p_value, 1.0)

    def test_monte_carlo_uses_scale_based_tolerance(self):
        from exp.analysis.restricted_permutation import _monte_carlo_sign_flip_p_value

        p_value, draws = _monte_carlo_sign_flip_p_value(
            [1.0, 1e-16, -1.0],
            n_permutations=64,
            seed=7,
        )
        self.assertEqual(draws, 64)
        self.assertEqual(p_value, 1.0)


class FixA6ReadinessOverBudgetTests(unittest.TestCase):
    """A6-4：已显式豁免超预算时算力门必须 WARN 且摘要写明豁免。"""

    def test_over_budget_acknowledged_returns_warn_not_pass(self):
        args = argparse.Namespace(
            run_order="randomized",
            run_order_seed=7,
            allow_over_compute_budget=True,
            allow_over_memory_budget=False,
            preregistration=None,
            preregistration_record=None,
        )
        design = {
            "plan_id": "preview",
            "planned_runs": 2,
            "order_scheme": "randomized",
            "order_balance": {},
            "failure_policy": {},
            "training_budget": {
                "total_tokens": 100,
                "tokens_per_run": 50,
                "data_file": "corpus.txt",
                "wall_clock": {"available": True},
                "compute_budget": {
                    "declared_max_total_training_hours": 1.0,
                    "estimated_total_training_hours": 5.0,
                    "estimate_available": True,
                    "within_budget": False,
                },
                "memory_feasibility": {
                    "available": True,
                    "gate_enforced": True,
                    "within_budget": True,
                },
            },
            "budget_design": {
                "available": True,
                "feasible_within_budget": True,
                "actions": [],
            },
        }
        with mock.patch.object(experiment, "write_design_plan", return_value=design):
            gate, returned = experiment._readiness_budget_gate(
                args,
                {},
                [{"mode": "A", "seed": 1}, {"mode": "B", "seed": 1}],
            )
        self.assertEqual(gate["status"], "warn")
        self.assertIn("豁免", gate["summary"])
        self.assertIn("超预算", gate["summary"])
        self.assertNotIn("未超出预注册上限", gate["summary"])
        compute_budget = returned["training_budget"]["compute_budget"]
        self.assertFalse(compute_budget["within_budget"])
        self.assertTrue(compute_budget.get("acknowledged_over_budget"))


class FixA6AblationGapAllFailedTests(unittest.TestCase):
    """A6-5：无存活消融模式时，整模式数值失败仍标 failed 而非 missing。"""

    @staticmethod
    def _row(mode, seed, balance, status="ok"):
        return {
            "run": f"{mode}_b{balance}_s{seed}",
            "mode": mode,
            "seed": seed,
            "val_loss": 1.0,
            "balance_coef": balance,
            "numerical_status": status,
            "protocol": {"comparison_family": "neural", "data_sha256": "sha-abc"},
            "protocol_recorded_keys": [],
            "config": {
                "split_sha256": "split-a",
                "effective_train_sha256": "train-a",
                "data_sha256": "data-abc",
                "val_fraction": 0.1,
                "test_fraction": 0.1,
                "split_policy": "contiguous",
                "group_separator": [0],
            },
        }

    def _only_b_failed_rows(self):
        return [
            self._row("B", seed, balance, status="failed")
            for balance in (0.0, 0.01)
            for seed in (1, 2, 3, 4)
        ]

    def test_all_failed_b_without_surviving_ablation_mode_is_marked_failed(self):
        from exp.part_031_ablation_coverage import ablation_coverage
        from exp.analysis.ablation_gap_report import ablation_gap_report

        rows = self._only_b_failed_rows()
        coverage = ablation_coverage(rows=rows, factors=["mode", "balance_coef"])
        attributable = {
            entry["cell"]: (entry["attempted_runs"], entry["failed_runs"], entry["usable_runs"])
            for entry in coverage["numerical_attrition"]
        }
        self.assertEqual(attributable.get("B/b=off"), (4, 4, 0))
        self.assertEqual(attributable.get("B/b=on"), (4, 4, 0))

        report = ablation_gap_report(rows)
        self.assertEqual(report["summary"]["n_failed"], 2)
        self.assertEqual(report["gap_matrix"]["matrix"]["B"]["off"]["status"], "failed")
        self.assertEqual(report["gap_matrix"]["matrix"]["B"]["on"]["status"], "failed")
        self.assertEqual(
            report["gap_matrix"]["failed_cells"],
            [("B", "off"), ("B", "on")],
        )
        required_b = [
            entry for entry in report["required_runs"] if entry["mode"] == "B"
        ]
        self.assertTrue(all(entry["status"] == "failed" for entry in required_b))
        self.assertTrue(
            all("数值失败" in str(entry["reason"]) for entry in required_b)
        )


if __name__ == "__main__":
    unittest.main()
