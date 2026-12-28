"""设计与预注册审计（2026-12）确认缺陷的回归测试。

覆盖本轮审计确认并修复的 5 个行为缺陷：

1. 预注册 ``stopping_rules.boundary_shape: null`` 被
   ``preregistration_apply`` 当成「声明了 None」，导致显式
   ``--sequential-boundary`` 被误判为冲突、未显式给出时又把
   默认边界覆盖成 None；
2. 显存可行性预检遗漏 ``Config.loop_depth``，smelt 运行按
   默认 r=2 估算激活显存；
3. 单臂/无跨臂对比的设计就绪度预检把空对比类型列表传给
   ``preregistration_power_plan``，因「planned_contrasts 不能为空」
   误报功效重算失败；
4. 设计摘要读取逐对比条目里不存在的 ``contrast_variance_factor``
   字段，方差乘子敏感性提示永不打印；
5. 奇数处理数的 Williams 顺序在 2n 行里任取起点，局部区组跨
   两个拉丁方取样会放大位置计数极差。

Run with: python -m unittest discover -s tests -v
"""

from tests._core_support import *

import argparse
import contextlib
import copy
import io
import json
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / "preregistration.example.json"


def _example_preregistration() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def _apply_args(*, sequential_boundary: str = "obrien_fleming") -> argparse.Namespace:
    return argparse.Namespace(
        primary_metric=None,
        hypothesis_direction=None,
        hypothesis_min_effect=None,
        hypothesis_baseline=None,
        common_step=None,
        budget_match=None,
        equivalence_margin=0.01,
        steps=2000,
        run_order="randomized",
        run_order_seed=1234,
        sequential_boundary=sequential_boundary,
        seeds=None,
        mode="B",
        statistical_baseline=False,
        resume=None,
        suite_ablation=False,
        ablation_modes=None,
        suite_modes=None,
        seed=42,
        evaluate_test=False,
    )


class AuditDesignBoundaryNullApplyTests(unittest.TestCase):
    """boundary_shape 显式 null 必须与缺省同义，不能覆盖命令行默认值。"""

    def _payload(self) -> dict:
        payload = _example_preregistration()
        payload["stopping_rules"]["boundary_shape"] = None
        return payload

    def test_schema_accepts_explicit_null_boundary_shape(self):
        self.assertIsNone(experiment.preregistration_schema_error(self._payload()))

    def test_apply_does_not_override_default_when_boundary_shape_is_null(self):
        payload = self._payload()
        args = _apply_args(sequential_boundary="obrien_fleming")
        with mock.patch.object(experiment, "_argv_has_flag", return_value=False):
            applied, error = experiment.preregistration_apply(
                args,
                payload,
                current_commit=payload["frozen_commit"],
                working_tree_dirty=False,
                current_script_sha256=None,
                current_source_tree_sha256=None,
                frozen_code_matches=True,
            )
        self.assertIsNone(error)
        self.assertNotIn("stopping_rules.boundary_shape", applied)
        self.assertEqual(args.sequential_boundary, "obrien_fleming")

    def test_apply_accepts_explicit_boundary_flag_when_prereg_is_null(self):
        payload = self._payload()
        args = _apply_args(sequential_boundary="pocock")

        def _has_flag(flag: str) -> bool:
            return flag == "--sequential-boundary"

        with mock.patch.object(experiment, "_argv_has_flag", side_effect=_has_flag):
            applied, error = experiment.preregistration_apply(
                args,
                payload,
                current_commit=payload["frozen_commit"],
                working_tree_dirty=False,
                current_script_sha256=None,
                current_source_tree_sha256=None,
                frozen_code_matches=True,
            )
        self.assertIsNone(error)
        self.assertNotIn("stopping_rules.boundary_shape", applied)
        self.assertEqual(args.sequential_boundary, "pocock")


class AuditDesignMemoryLoopDepthTests(unittest.TestCase):
    """显存可行性预检必须按 --loop-depth 估算 smelt 激活显存。"""

    def _memory_args(self, loop_depth: int) -> argparse.Namespace:
        return argparse.Namespace(
            loop_depth=loop_depth,
            mode="smelt",
            seq_len=16,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            n_experts=4,
            expert_hidden=16,
            top_k=2,
            k1=2,
            k2=2,
            dense_fnn_hidden=None,
            balance_coef=0.01,
            residual_scale=1.0,
            residual_scaling="paper",
            batch_size=2,
            grad_checkpoint=False,
            device="cpu",
            device_memory_gb=None,
            preregistration_record=None,
        )

    def test_reported_activation_matches_config_loop_depth(self):
        report = experiment.memory_feasibility_report(
            self._memory_args(4),
            [{"mode": "smelt", "seed": 1}],
        )
        cfg_r4 = experiment.Config(
            seq_len=16,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            n_experts=4,
            expert_hidden=16,
            top_k=2,
            k1=2,
            k2=2,
            loop_depth=4,
            mode="smelt",
            balance_coef=0.01,
            residual_scale=1.0,
            residual_scaling="paper",
        )
        expected_r4 = experiment.analytic_training_memory_bytes(
            cfg_r4,
            2,
            device_type="cpu",
            amp=False,
        )
        reported = report["per_unit"]["smelt"]
        self.assertEqual(reported["activation_bytes"], expected_r4["activation_bytes"])
        # 更长循环必须比默认 r=2 估算更高，而不是静默沿用默认值。
        cfg_r2 = experiment.Config(
            seq_len=16,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            n_experts=4,
            expert_hidden=16,
            top_k=2,
            k1=2,
            k2=2,
            loop_depth=2,
            mode="smelt",
            balance_coef=0.01,
            residual_scale=1.0,
            residual_scaling="paper",
        )
        r2 = experiment.analytic_training_memory_bytes(
            cfg_r2,
            2,
            device_type="cpu",
            amp=False,
        )
        self.assertGreater(reported["activation_bytes"], r2["activation_bytes"])


class AuditDesignReadinessSingleArmPowerTests(unittest.TestCase):
    """单臂设计的就绪度预检必须按预注册对比类型重算功效。"""

    def test_single_arm_readiness_does_not_report_power_recompute_failure(self):
        payload = _example_preregistration()
        args = argparse.Namespace(
            seeds=list(payload["seeds"]),
            mode="B",
            suite_modes=None,
            suite_ablation=False,
            suite_baseline_tuning=False,
            suite_cleaning_ablation=False,
            ablation_modes=None,
            ablation_mechanism_controls=False,
            suite_ablation_scales=False,
            balance_coef=0.01,
            allow_underpowered=False,
        )
        report_state = {
            "preregistration_payload": payload,
            "preregistration_file_sha256": "f" * 64,
            "preregistration_applied_fields": [],
        }
        gate, plan = experiment._readiness_design_gate(args, report_state)
        details = gate["details"]
        self.assertEqual(details.get("power_status"), "declared")
        self.assertNotIn("recompute_error", details)
        self.assertNotIn("先验功效重算失败", gate["summary"])
        self.assertIsNotNone(plan)

    def test_readiness_budget_gate_warns_when_compute_budget_was_not_declared(self):
        args = argparse.Namespace(
            run_order="randomized",
            run_order_seed=7,
            allow_over_compute_budget=False,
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
            },
            "budget_design": {
                "available": False,
                "unavailable_reason": "no_declared_budget",
            },
        }
        with mock.patch.object(experiment, "write_design_plan", return_value=design):
            gate, returned = experiment._readiness_budget_gate(
                args,
                {},
                [{"mode": "A", "seed": 1}, {"mode": "B", "seed": 1}],
            )
        self.assertIs(returned, design)
        self.assertEqual(gate["status"], "warn")
        self.assertIn("未声明", gate["summary"])


class AuditDesignSummaryVarianceHintTests(unittest.TestCase):
    """设计摘要的方差乘子敏感性提示必须读到逐对比条目的 variance_factor。"""

    def test_binding_contrast_variance_hint_is_printed(self):
        power = experiment.preregistration_power_plan(
            {
                "expected_seed_sd_relative": 0.01,
                "target_power": 0.8,
                "alpha": 0.05,
                "planned_comparisons": 2,
                "planned_contrasts": ["pairwise", "interaction"],
            },
            0.02,
            8,
            2,
        )
        self.assertEqual(power.get("binding_contrast"), "interaction")
        design = {
            "planned_runs": 16,
            "order_scheme": "randomized",
            "order_seed": 0,
            "plan_id": "a" * 12,
            "power": power,
            "training_budget": {},
            "failure_policy": "continue",
            "order_balance": {},
            "path": "/tmp/design_plan.json",
        }
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            experiment.print_design_summary(design)
        output = buffer.getvalue()
        self.assertIn("敏感性提示", output)
        self.assertIn("方差乘子为 2.0", output)


class AuditDesignWilliamsOddOrderTests(unittest.TestCase):
    """奇数处理数的 Williams 设计在局部区组数下仍需保持位置平衡。"""

    @staticmethod
    def _plan(seeds) -> list:
        return [
            {"mode": mode, "seed": seed} for seed in seeds for mode in ("A", "B", "C", "D", "E")
        ]

    def test_full_latin_square_block_count_is_position_balanced(self):
        ordered = experiment.order_sweep_plan(
            self._plan((1, 2, 3, 4, 5)),
            "williams",
            0,
        )
        balance = experiment.run_order_balance_report(ordered)
        self.assertEqual(balance["max_position_imbalance"], 0)
        self.assertTrue(balance["balanced"])

    def test_partial_odd_williams_block_count_stays_within_one(self):
        ordered = experiment.order_sweep_plan(
            self._plan((1, 2, 3, 4, 5, 6)),
            "williams",
            0,
        )
        balance = experiment.run_order_balance_report(ordered)
        self.assertLessEqual(balance["max_position_imbalance"], 1)


if __name__ == "__main__":
    unittest.main()
