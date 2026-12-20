"""Loop-depth (r) ablation: Config/成本模型/前向等价/协议接线回归测试。

`Config.loop_depth` 把 SMELT 的循环次数 r 从硬编码 2 变成可消融
因子（论文 3.1 节固定 r=2；`smelt @ r=1` 与 `base` 未循环基线
位级等价）。本模块锁定四类不变量：

1. 校验：仅 smelt 模式可偏离默认 2，范围 1..8；
2. 成本模型：每 token 执行次数随 r 线性放大，r=1 与 base 完全
   相等（等计算量口径的锚点）；
3. 前向：`smelt @ r=1` 与 `base` 同种子同初始化下逐位相等；
4. 协议：`loop_depth` 进入 comparison_protocol 与默认对比因子，
   旧运行回填 2；`--paper-cell` 预设固定 r=2。
"""

from _core_support import *
from _core_support import _tiny_config

# Reproducibility: Set random seeds
import random

import numpy as np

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


class LoopDepthAblationTests(unittest.TestCase):
    """loop_depth 因子的结构、成本与协议不变量。"""

    def test_default_loop_depth_is_paper_two(self):
        cfg = _tiny_config(mode="smelt")
        self.assertEqual(cfg.loop_depth, 2)
        self.assertEqual(cfg.loop_count, 2)
        # 论文 1/r 口径：r=2 → 循环内残差 1/2
        self.assertAlmostEqual(
            cfg.loop_residual_scale,
            cfg.residual_scale / 2.0,
        )

    def test_loop_count_follows_loop_depth_for_smelt_only(self):
        smelt_r3 = _tiny_config(mode="smelt", loop_depth=3)
        self.assertEqual(smelt_r3.loop_count, 3)
        self.assertAlmostEqual(
            smelt_r3.loop_residual_scale,
            smelt_r3.residual_scale / 3.0,
        )
        # 其它模式的循环结构由机制决定：base/dense=1、A/B 家族=2
        self.assertEqual(_tiny_config(mode="base").loop_count, 1)
        self.assertEqual(_tiny_config(mode="dense").loop_count, 1)
        self.assertEqual(_tiny_config(mode="A").loop_count, 2)
        self.assertEqual(_tiny_config(mode="B").loop_count, 2)

    def test_validation_rejects_loop_depth_outside_smelt(self):
        with self.assertRaises(ValueError):
            _tiny_config(mode="A", loop_depth=3)
        with self.assertRaises(ValueError):
            _tiny_config(mode="base", loop_depth=1)
        with self.assertRaises(ValueError):
            _tiny_config(mode="dense", loop_depth=3)

    def test_validation_rejects_invalid_loop_depth(self):
        for bad in (0, -1, 17):
            with self.assertRaises(ValueError):
                _tiny_config(mode="smelt", loop_depth=bad)
        with self.assertRaises(ValueError):
            _tiny_config(mode="smelt", loop_depth=True)

    def test_validation_accepts_degenerate_r1_control(self):
        cfg = _tiny_config(mode="smelt", loop_depth=1)
        cfg.validate()
        self.assertEqual(cfg.loop_count, 1)
        # paper 口径下 1/1 缩放退化为 residual_scale，与 base 的
        # 循环区域残差强度一致。
        self.assertAlmostEqual(
            cfg.loop_residual_scale,
            cfg.residual_scale,
        )

    def test_cost_profile_scales_linearly_with_loop_depth(self):
        # _tiny_config: n_layers=4 → pre=post=1, middle=2
        r2 = experiment.mode_cost_profile(_tiny_config(mode="smelt"))
        r3 = experiment.mode_cost_profile(
            _tiny_config(mode="smelt", loop_depth=3)
        )
        self.assertEqual(
            r3["attention_executions_per_token"],
            1 + 3 * 2 + 1,
        )
        self.assertEqual(
            r3["expert_assignments_per_token"],
            2 * (1 + 3 * 2 + 1),
        )
        self.assertEqual(
            r3["analytic_formula"]["attention_executions"],
            "pre + 3*middle + post",
        )
        # 每 token FLOPs 随 r 严格放大
        self.assertGreater(
            int(r3["analytic_flops_per_token"]),
            int(r2["analytic_flops_per_token"]),
        )

    def test_smelt_r1_cost_profile_equals_base(self):
        r1 = experiment.mode_cost_profile(
            _tiny_config(mode="smelt", loop_depth=1)
        )
        base = experiment.mode_cost_profile(_tiny_config(mode="base"))
        for key in (
            "attention_executions_per_token",
            "moe_passes_per_token",
            "router_calls_per_token",
            "expert_assignments_per_token",
            "analytic_flops_per_token",
        ):
            self.assertEqual(r1[key], base[key], key)

    def test_smelt_r1_forward_matches_base_bitwise(self):
        import torch

        common = {
            "vocab_size": 64,
            "seq_len": 8,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 4,
            "n_experts": 4,
            "expert_hidden": 16,
            "top_k": 2,
            "k1": 2,
            "k2": 2,
            "init_scheme": "name_hash",
        }
        x = torch.randint(0, 64, (2, 8))
        y = torch.randint(0, 64, (2, 8))
        experiment.set_seed(123)
        base_model = experiment.LanguageModel(
            experiment.Config(**common, mode="base")
        )
        experiment.set_seed(123)
        r1_model = experiment.LanguageModel(
            experiment.Config(**common, mode="smelt", loop_depth=1)
        )
        with torch.no_grad():
            base_out = base_model(x, y)
            r1_out = r1_model(x, y)
        self.assertTrue(
            torch.equal(base_out["logits"], r1_out["logits"])
        )
        self.assertTrue(torch.equal(base_out["loss"], r1_out["loss"]))

    def test_loop_depth_changes_forward_when_greater_than_one(self):
        import torch

        common = {
            "vocab_size": 64,
            "seq_len": 8,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 4,
            "n_experts": 4,
            "expert_hidden": 16,
            "top_k": 2,
            "k1": 2,
            "k2": 2,
            "init_scheme": "name_hash",
        }
        x = torch.randint(0, 64, (2, 8))
        y = torch.randint(0, 64, (2, 8))
        experiment.set_seed(123)
        r2_model = experiment.LanguageModel(
            experiment.Config(**common, mode="smelt")
        )
        experiment.set_seed(123)
        r3_model = experiment.LanguageModel(
            experiment.Config(**common, mode="smelt", loop_depth=3)
        )
        with torch.no_grad():
            r2_loss = r2_model(x, y)["loss"]
            r3_loss = r3_model(x, y)["loss"]
        self.assertFalse(torch.equal(r2_loss, r3_loss))

    def test_paper_preset_pins_loop_depth_two(self):
        preset = experiment.paper_preset("100M", 0, "smelt")
        self.assertEqual(preset["config"]["loop_depth"], 2)
        fidelity = experiment.paper_fidelity_report(
            experiment.Config(**preset["config"])
        )
        self.assertTrue(fidelity["checks"]["loop_twice"])

    def test_loop_depth_is_protocol_key_and_default_factor(self):
        self.assertIn(
            "loop_depth",
            experiment.COMPARISON_PROTOCOL_KEYS,
        )
        self.assertIn(
            "loop_depth",
            experiment.DEFAULT_COMPARISON_FACTORS,
        )

    def test_comparison_protocol_records_loop_depth(self):
        import argparse

        cfg = _tiny_config(mode="smelt", loop_depth=3)
        args = argparse.Namespace(
            lr=3e-4,
            warmup_steps=0,
            steps=100,
            weight_decay=0.1,
            grad_clip=1.0,
            batch_size=8,
        )
        protocol = experiment.build_comparison_protocol(cfg, args)
        self.assertEqual(protocol["loop_depth"], 3)
        self.assertEqual(protocol["loop_count"], 3)

    def test_legacy_protocol_payload_backfills_loop_depth_two(self):
        from exp.part_022_comparison_protocol import (
            experiment_protocol_from_payload,
        )

        payload = {
            "config": {
                "mode": "smelt",
                "lr": 3e-4,
                "top_k": 2,
                "k1": 2,
                "k2": 2,
            },
            "args": {"lr": 3e-4, "steps": 100},
        }
        protocol = experiment_protocol_from_payload(payload)
        self.assertEqual(protocol["loop_depth"], 2)

    def test_budget_match_dense_search_recommends_matched_width(self):
        cfg = _tiny_config(mode="dense")
        report = experiment.budget_match_report(
            cfg, "smelt", tolerance=0.1
        )
        self.assertIsNotNone(report["search"])
        search = report["search"]
        self.assertEqual(search["kind"], "dense_fnn_hidden")
        recommended = int(search["recommended_dense_fnn_hidden"])
        matched = experiment.mode_cost_profile(
            experiment.replace(cfg, dense_fnn_hidden=recommended)
        )
        baseline = experiment.mode_cost_profile(
            experiment.replace(cfg, mode="smelt")
        )
        expected_ratio = int(
            matched["analytic_flops_per_token"]
        ) / int(baseline["analytic_flops_per_token"])
        self.assertAlmostEqual(
            float(search["flops_ratio_at_recommendation"]),
            expected_ratio,
            places=6,
        )
        # 推荐宽度至少不劣于默认宽度（top_k * expert_hidden）的匹配度
        default_ratio = float(report["flops_ratio"])
        self.assertLessEqual(
            abs(float(search["flops_ratio_at_recommendation"]) - 1.0),
            abs(default_ratio - 1.0),
        )

    def test_routing_report_records_loop_depth(self):
        from exp.part_018_routing import RoutingProbe

        probe = RoutingProbe(
            _tiny_config(mode="smelt", loop_depth=3), batch_size=2
        )
        report = probe.build_report("val")
        self.assertEqual(report["loop_depth"], 3)
        notes = " ".join(str(note) for note in report["notes"])
        self.assertIn("loop_depth=3", notes)
