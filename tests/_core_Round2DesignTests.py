"""Round 2 设计/预注册/就绪度/覆盖审计修复回归测试（2026-12-29）。

覆盖本轮已确认并修复的缺陷：

- Design1：``preregistration_record`` 落盘 ``time_to_quality`` /
  ``analysis_degrees_of_freedom``；``time_to_quality`` 分析端到端区分
  consistent / mismatch；
- Design2：``preregistration_analysis_coverage`` 按
  ``analysis_degrees_of_freedom`` 校验 ``declared_metrics`` 与
  ``declared_comparisons``，并把不可执行字段如实记入 not_enforced；
- Design3/4：显存超预算豁免、预算-功效协商冲突时，就绪度算力门返回
  WARN 并保留 actions；
- Design5：``plan_coverage`` 的等价界维度对 ``ok != True`` 的
  consistent 报告降为 partial/minor；
- Design6：factors 不含 mode 时，全部失败的延迟模式仍进入
  numerical_attrition；
- Design7：``preregistration_power_plan`` 兼容声明式
  power.equivalence_margin；``data_protocol_cli_setup`` 识别同义开关
  ``allow_eval_content_for_cleaning``；
- design_summary 对预算-功效协商冲突给出冻结前评审警告。
"""

from __future__ import annotations

import argparse
import copy
import json
import unittest
from pathlib import Path
from unittest import mock

from tests._core_support import experiment
from exp.analysis.ablation_gap_report import ablation_gap_report
from exp.analysis.plan_coverage import _equivalence_margin_dimension
from exp.analysis.time_to_quality import run_time_to_quality_analysis
from scripts import design_summary

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE_PATH = _REPO_ROOT / "preregistration.example.json"


def _example_payload() -> dict:
    return json.loads(_EXAMPLE_PATH.read_text(encoding="utf-8"))


class PreregistrationRecordRound2Tests(unittest.TestCase):
    """Design1：预注册记录必须落盘时间-质量与研究者自由度声明。"""

    @staticmethod
    def _record(payload: dict) -> dict:
        args = argparse.Namespace(
            mode="B",
            seed=42,
            data_sha256=payload["data"]["sha256"],
            seeds=None,
            test_ledger=None,
        )
        return experiment.preregistration_record(
            payload,
            "prereg.json",
            "f" * 64,
            [],
            args,
        )

    def test_record_persists_time_to_quality_and_adof(self):
        payload = _example_payload()
        payload["time_to_quality"] = {"basis": "absolute", "value": 0.5}
        payload["analysis_degrees_of_freedom"] = {
            "declared_metrics": ["val_loss"],
            "declared_comparisons": [["smelt", "B"]],
        }
        record = self._record(payload)
        self.assertEqual(record["time_to_quality"], payload["time_to_quality"])
        self.assertEqual(
            record["analysis_degrees_of_freedom"],
            payload["analysis_degrees_of_freedom"],
        )

    def test_time_to_quality_end_to_end_consistent(self):
        payload = _example_payload()
        payload["time_to_quality"] = {"basis": "absolute", "value": 0.5}
        record = self._record(payload)
        row = {
            "run": "r1",
            "mode": "B",
            "seed": 42,
            "val_loss": 0.4,
            "preregistration_record": record,
        }
        report = run_time_to_quality_analysis(
            [row],
            "val_loss",
            target=0.5,
            curve_reader=lambda _row, _metric: [(1.0, 0.4), (2.0, 0.3)],
        )
        self.assertEqual(report["preregistration"]["status"], "consistent")
        self.assertEqual(report["preregistration"]["n_consistent"], 1)

    def test_time_to_quality_end_to_end_mismatch(self):
        payload = _example_payload()
        payload["time_to_quality"] = {"basis": "absolute", "value": 0.5}
        record = self._record(payload)
        row = {
            "run": "r1",
            "mode": "B",
            "seed": 42,
            "val_loss": 0.4,
            "preregistration_record": record,
        }
        report = run_time_to_quality_analysis(
            [row],
            "val_loss",
            target=0.3,
            curve_reader=lambda _row, _metric: [(1.0, 0.4), (2.0, 0.3)],
        )
        self.assertEqual(report["preregistration"]["status"], "mismatch")
        self.assertEqual(report["preregistration"]["n_mismatch"], 1)
        self.assertTrue(
            any("不一致" in message for message in report["preregistration"]["advisories"])
        )


class AdofCoverageRound2Tests(unittest.TestCase):
    """Design2：analysis_degrees_of_freedom 在覆盖核对中按声明校验。"""

    @staticmethod
    def _payload(adof: dict | None) -> dict:
        payload = {
            "study_id": "smelt-isr-test",
            "frozen_commit": "a" * 40,
            "primary_metric": "val_loss",
            "common_step": 100,
            "min_effect": 0.01,
            "direction": "decrease",
            "baseline_mode": "smelt",
            "comparisons": [["smelt", "A"], ["smelt", "B"]],
            "seeds": [42, 43, 44],
            "budget_match": "smelt",
            "equivalence_margin": 0.01,
            "data": {
                "sha256": "b" * 64,
                "split_policy": "contiguous",
                "val_fraction": 0.1,
                "test_fraction": 0.1,
            },
        }
        if adof is not None:
            payload["analysis_degrees_of_freedom"] = adof
        return payload

    @staticmethod
    def _row(mode: str, seed: int) -> dict:
        return {
            "run": f"{mode}-{seed}",
            "mode": mode,
            "seed": seed,
            "deterministic": False,
            "execution_status": "completed",
            "protocol": {
                "data_sha256": "b" * 64,
                "split_policy": "contiguous",
                "val_fraction": 0.1,
                "test_fraction": 0.1,
            },
            "provenance": {
                "script_sha256": "c" * 64,
                "source_tree_sha256": "d" * 64,
            },
            "preregistration_record": {
                "study_id": "smelt-isr-test",
                "file_sha256": "e" * 64,
                "run_mode": mode,
                "run_seed": seed,
            },
        }

    @staticmethod
    def _rows(modes=("smelt", "A", "B")) -> list:
        return [AdofCoverageRound2Tests._row(mode, seed) for mode in modes for seed in (42, 43, 44)]

    def _coverage(self, payload: dict, rows: list, metric: str = "val_loss") -> dict:
        return experiment.preregistration_analysis_coverage(
            rows,
            payload,
            file_sha256="e" * 64,
            metric=metric,
            baseline_mode="smelt",
            common_step=100,
            equivalence_margin=0.01,
        )

    def test_declared_metrics_allows_analyzed_metric(self):
        payload = self._payload(
            {
                "declared_metrics": ["val_loss"],
                "declared_comparisons": [["smelt", "A"], ["smelt", "B"]],
            }
        )
        coverage = self._coverage(payload, self._rows())
        self.assertTrue(coverage["ok"], coverage["errors"])
        check = coverage["analysis_degrees_of_freedom_check"]
        self.assertTrue(check["metric_declared"])
        self.assertTrue(check["declared_comparisons_in_comparisons"])
        self.assertEqual(check["declared_comparisons_missing_arms"], [])

    def test_declared_metrics_rejects_out_of_set_metric(self):
        payload = self._payload(
            {
                "declared_metrics": ["val_accuracy"],
                "declared_comparisons": [["smelt", "A"]],
            }
        )
        coverage = self._coverage(payload, self._rows())
        self.assertFalse(coverage["ok"])
        self.assertTrue(
            any("declared_metrics" in error for error in coverage["errors"]),
            coverage["errors"],
        )
        self.assertFalse(coverage["analysis_degrees_of_freedom_check"]["metric_declared"])
        # 未在 declared_comparisons 声明的实际对比只给探索性 advisory，不判失败
        self.assertTrue(
            any("declared_comparisons" in advisory for advisory in coverage["advisories"])
        )

    def test_declared_comparisons_must_be_in_comparisons(self):
        payload = self._payload(
            {
                "declared_metrics": ["val_loss"],
                "declared_comparisons": [["smelt", "ngram"]],
            }
        )
        coverage = self._coverage(payload, self._rows())
        self.assertFalse(coverage["ok"])
        self.assertTrue(
            any(
                "declared_comparisons" in error and "未在 comparisons" in error
                for error in coverage["errors"]
            ),
            coverage["errors"],
        )

    def test_declared_comparisons_missing_arms_fail_coverage(self):
        payload = self._payload(
            {
                "declared_metrics": ["val_loss"],
                "declared_comparisons": [["smelt", "B"]],
            }
        )
        rows = self._rows(modes=("smelt", "A"))
        coverage = self._coverage(payload, rows)
        self.assertFalse(coverage["ok"])
        self.assertTrue(
            any("声明的确认性对比" in error for error in coverage["errors"]),
            coverage["errors"],
        )
        self.assertTrue(
            coverage["analysis_degrees_of_freedom_check"]["declared_comparisons_missing_arms"]
        )

    def test_unenforced_adof_fields_are_explicitly_recorded(self):
        payload = self._payload(
            {
                "declared_metrics": ["val_loss"],
                "declared_comparisons": [["smelt", "A"], ["smelt", "B"]],
                "window_policy": "common_step_window",
                "exclusion_policy": "predeclared_only",
                "subgroup_analysis": False,
            }
        )
        coverage = self._coverage(payload, self._rows())
        self.assertTrue(coverage["ok"], coverage["errors"])
        self.assertEqual(
            coverage["analysis_degrees_of_freedom_check"]["not_enforced"],
            ["window_policy", "exclusion_policy", "subgroup_analysis"],
        )

    def test_payload_without_adof_keeps_existing_behavior(self):
        coverage = self._coverage(self._payload(None), self._rows())
        self.assertTrue(coverage["ok"], coverage["errors"])
        self.assertFalse(coverage["analysis_degrees_of_freedom_check"]["declared"])


class ReadinessBudgetRound2Tests(unittest.TestCase):
    """Design3/4：显存超预算豁免与预算-功效协商冲突的就绪度结果。"""

    @staticmethod
    def _args(*, allow_over_memory_budget: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            run_order="randomized",
            run_order_seed=7,
            allow_over_compute_budget=False,
            allow_over_memory_budget=allow_over_memory_budget,
            preregistration=None,
            preregistration_record=None,
        )

    @staticmethod
    def _design(
        *,
        memory_within_budget: bool = True,
        budget_design_feasible: bool = True,
    ) -> dict:
        return {
            "plan_id": "preview",
            "planned_runs": 10,
            "order_scheme": "randomized",
            "order_balance": {},
            "failure_policy": {},
            "training_budget": {
                "total_tokens": 100,
                "tokens_per_run": 10,
                "data_file": "corpus.txt",
                "wall_clock": {
                    "available": True,
                    "estimated_total_training_hours": 9.0,
                },
                "compute_budget": {
                    "declared_max_total_training_hours": 10.0,
                    "estimated_total_training_hours": 9.0,
                    "estimate_available": True,
                    "within_budget": True,
                },
                "memory_feasibility": {
                    "available": True,
                    "gate_enforced": True,
                    "within_budget": memory_within_budget,
                    "binding_unit": "B",
                    "binding_planning_gib": 48.0,
                    "available_memory_gib": 16.0,
                    "available_source": "declared",
                },
            },
            "budget_design": {
                "available": True,
                "feasible_within_budget": budget_design_feasible,
                "affordable_seed_blocks": 7,
                "required_seed_blocks": 8,
                "actions": ["预算与功效需求冲突：..."],
            },
        }

    def _gate(self, design: dict, args: argparse.Namespace):
        plan = [{"mode": "A", "seed": index} for index in range(1, 11)]
        with mock.patch.object(experiment, "write_design_plan", return_value=design):
            return experiment._readiness_budget_gate(args, {}, plan)

    def test_memory_over_budget_exemption_returns_warn(self):
        args = self._args(allow_over_memory_budget=True)
        gate, returned = self._gate(
            self._design(memory_within_budget=False),
            args,
        )
        self.assertEqual(gate["status"], "warn")
        self.assertIn("显存", gate["summary"])
        self.assertIn("豁免", gate["summary"])
        self.assertTrue(any("--allow-over-memory-budget" in action for action in gate["actions"]))
        memory = returned["training_budget"]["memory_feasibility"]
        self.assertTrue(memory.get("acknowledged_over_memory_budget"))

    def test_budget_design_conflict_returns_warn_and_keeps_action(self):
        args = self._args()
        gate, _returned = self._gate(
            self._design(budget_design_feasible=False),
            args,
        )
        self.assertEqual(gate["status"], "warn")
        self.assertIn("预算", gate["summary"])
        self.assertIn("种子区组", gate["summary"])
        self.assertTrue(
            any("预算与功效需求冲突" in action for action in gate["actions"]),
            gate["actions"],
        )
        self.assertNotIn("未超出预注册上限", gate["summary"])

    def test_feasible_design_still_passes(self):
        gate, _returned = self._gate(self._design(), self._args())
        self.assertEqual(gate["status"], "pass")


class EquivalenceMarginDimensionRound2Tests(unittest.TestCase):
    """Design5：部分运行不可核对的 margin 报告不能记为 applied。"""

    def test_consistent_with_missing_runs_is_partial(self):
        dimension = _equivalence_margin_dimension(
            {
                "equivalence_margin_preregistration": {
                    "status": "consistent",
                    "ok": None,
                    "current_margin": 0.01,
                    "declared_values": [0.01],
                    "missing_runs": ["old_run"],
                    "invalid_runs": [],
                }
            }
        )
        self.assertEqual(dimension["status"], "partial")
        self.assertEqual(dimension["severity"], "minor")
        self.assertEqual(dimension["evidence"]["missing_runs"], ["old_run"])
        self.assertIn("old_run", dimension["message"])

    def test_consistent_with_invalid_runs_is_partial(self):
        dimension = _equivalence_margin_dimension(
            {
                "equivalence_margin_preregistration": {
                    "status": "consistent",
                    "ok": None,
                    "current_margin": 0.01,
                    "declared_values": [0.01],
                    "missing_runs": [],
                    "invalid_runs": ["bad_run"],
                }
            }
        )
        self.assertEqual(dimension["status"], "partial")
        self.assertIn("bad_run", dimension["message"])

    def test_consistent_ok_true_stays_applied(self):
        dimension = _equivalence_margin_dimension(
            {
                "equivalence_margin_preregistration": {
                    "status": "consistent",
                    "ok": True,
                    "current_margin": 0.01,
                    "declared_values": [0.01],
                }
            }
        )
        self.assertEqual(dimension["status"], "applied")
        self.assertEqual(dimension["severity"], "info")

    def test_legacy_consistent_without_ok_stays_applied(self):
        dimension = _equivalence_margin_dimension(
            {
                "equivalence_margin_preregistration": {
                    "status": "consistent",
                    "current_margin": 0.01,
                    "declared_values": [0.01],
                }
            }
        )
        self.assertEqual(dimension["status"], "applied")


class AblationCoverageRound2Tests(unittest.TestCase):
    """Design6：factors 不含 mode 时，全失败延迟模式仍需进入 failed。"""

    @staticmethod
    def _row(mode: str, seed: int, balance: float, status: str = "ok") -> dict:
        return {
            "run": f"{mode}_b{balance}_s{seed}",
            "mode": mode,
            "seed": seed,
            "val_loss": 1.0,
            "balance_coef": balance,
            "numerical_status": status,
            "protocol": {
                "comparison_family": "neural",
                "data_sha256": "sha-abc",
            },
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

    def _rows(self) -> list:
        rows = []
        for mode in ("local_base", "A"):
            for seed in (1, 2, 3, 4):
                rows.append(self._row(mode, seed, 0.0))
                rows.append(self._row(mode, seed, 0.01))
        for seed in (1, 2, 3, 4):
            rows.append(self._row("B", seed, 0.0, "failed"))
            rows.append(self._row("B", seed, 0.01, "failed"))
        return rows

    def test_failed_mode_is_kept_when_another_delayed_mode_survives(self):
        coverage = experiment.ablation_coverage(
            rows=self._rows(),
            factors=["balance_coef"],
        )
        self.assertEqual(coverage["expected_delayed_modes"], ["A", "B"])
        self.assertEqual(coverage["undeclared_project_modes"], [])
        self.assertFalse(coverage["partial"])
        b_entries = [entry for entry in coverage["numerical_attrition"] if entry.get("mode") == "B"]
        self.assertEqual(len(b_entries), 2)
        self.assertTrue(all(entry["failed_runs"] == 4 for entry in b_entries))
        self.assertTrue(all(entry["usable_runs"] == 0 for entry in b_entries))

    def test_gap_report_still_marks_b_failed(self):
        report = ablation_gap_report(self._rows())
        self.assertEqual(
            report["gap_matrix"]["matrix"]["B"]["off"]["status"],
            "failed",
        )
        self.assertEqual(
            report["gap_matrix"]["matrix"]["B"]["on"]["status"],
            "failed",
        )


class PowerPlanMarginFallbackRound2Tests(unittest.TestCase):
    """Design7：声明式 power.equivalence_margin 回退读取。"""

    def test_declaration_style_equivalence_margin_is_read(self):
        power = {
            "expected_seed_sd_relative": 0.05,
            "target_power": 0.8,
            "alpha": 0.05,
            "plan_equivalence": True,
            "equivalence_margin": 0.01,
        }
        plan = experiment.preregistration_power_plan(power, 0.02, 3, 1)
        self.assertEqual(plan["equivalence_margin_relative"], 0.01)
        self.assertTrue(plan["plan_equivalence"])
        self.assertIsInstance(plan.get("equivalence"), dict)

    def test_computed_relative_margin_keeps_priority(self):
        power = {
            "expected_seed_sd_relative": 0.05,
            "target_power": 0.8,
            "alpha": 0.05,
            "plan_equivalence": True,
            "equivalence_margin": 0.01,
            "equivalence_margin_relative": 0.02,
        }
        plan = experiment.preregistration_power_plan(power, 0.02, 3, 1)
        self.assertEqual(plan["equivalence_margin_relative"], 0.02)


class DataProtocolAliasRound2Tests(unittest.TestCase):
    """Design7：data_protocol_cli_setup 检查同义清洗开关。"""

    @staticmethod
    def _args(**overrides) -> argparse.Namespace:
        values = {
            "data": "unused.txt",
            "seq_len": 16,
            "split_policy": "contiguous",
            "val_fraction": 0.2,
            "test_fraction": 0.2,
            "group_separator": None,
            "time_order_manifest": None,
            "entity_manifest": None,
            "deduplicate_train_groups": False,
            "drop_train_shared_chunks": False,
            "drop_train_near_duplicate_groups": False,
            "near_duplicate_audit": False,
            "near_duplicate_threshold": 0.8,
            "near_duplicate_shingle_bytes": 8,
            "drop_train_corrupt_groups": False,
            "drop_train_corrupt_bytes": False,
            "drop_train_degenerate_groups": False,
            "drop_train_degenerate_runs": False,
            "clean_train_against_test": False,
            "allow_eval_content_for_cleaning": False,
            "domain_justification": None,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_alias_alone_requires_cleaning_switch(self):
        args = self._args(allow_eval_content_for_cleaning=True)
        with self.assertRaises(ValueError) as raised:
            experiment.data_protocol_cli_setup(args)
        self.assertIn("--clean-train-against-test", str(raised.exception))

    def test_alias_with_cleaning_switch_is_accepted(self):
        args = self._args(
            group_separator="<|doc|>",
            allow_eval_content_for_cleaning=True,
            deduplicate_train_groups=True,
        )
        separator, evidence = experiment.data_protocol_cli_setup(args)
        self.assertEqual(separator, b"<|doc|>")
        self.assertIsNone(evidence)


class DesignSummaryBudgetWarningRound2Tests(unittest.TestCase):
    """Design4：design_summary 对预算-功效协商冲突给出评审警告。"""

    @staticmethod
    def _plan(feasible: bool) -> dict:
        return {
            "plan_id": "a" * 64,
            "runs": [],
            "budget_design": {
                "available": True,
                "feasible_within_budget": feasible,
                "affordable_seed_blocks": 7,
                "required_seed_blocks": 8,
            },
        }

    def test_infeasible_budget_design_is_warned(self):
        warnings = design_summary.design_review_warnings(self._plan(False))
        self.assertTrue(
            any(
                "预算-功效协商" in warning and "feasible_within_budget=False" in warning
                for warning in warnings
            ),
            warnings,
        )

    def test_feasible_budget_design_has_no_budget_warning(self):
        warnings = design_summary.design_review_warnings(self._plan(True))
        self.assertFalse(any("预算-功效协商" in warning for warning in warnings))


if __name__ == "__main__":
    unittest.main()
