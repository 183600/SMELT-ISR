"""负对照系统回归测试：零权重控制与输入顺序控制。"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from exp.part_054_negative_controls import (
    run_input_shuffling_control,
    run_zero_weight_control,
)
from exp.analysis.extensions import run_negative_controls, format_negative_controls_summary


def _make_state_dict():
    """构造一个含匹配/不匹配零化模式键的假 state_dict。"""
    return {
        "layers.0.router.weight": torch.randn(8, 32),
        "layers.0.router2.weight": torch.randn(8, 32),
        "layers.0.experts.0.down.weight": torch.randn(16, 32),
        "layers.0.experts.0.expert_down2.weight": torch.randn(16, 32),
        "layers.0.merge_weight": torch.randn(32, 32),
        "layers.0.branch_attn.q_proj.weight": torch.randn(32, 32),
        "embedding.weight": torch.randn(256, 32),
        "lm_head.weight": torch.randn(32, 256),
    }


class ZeroWeightControlTests(unittest.TestCase):
    def test_matches_patterns_and_returns_plan(self):
        sd = _make_state_dict()
        result = run_zero_weight_control(state_dict=sd, metric="val_loss")
        self.assertTrue(result["applicable"])
        self.assertEqual(result["control_type"], "zero_weight")
        self.assertEqual(result["metric"], "val_loss")
        self.assertEqual(result["n_total_params"], 8)
        # 匹配 router2 / expert_down2 / merge_weight / branch_attn = 4 个键
        self.assertEqual(result["n_zeroed_params"], 4)
        self.assertGreater(result["n_zeroed_elements"], 0)
        matched = set(result["matched_keys"])
        self.assertIn("layers.0.router2.weight", matched)
        self.assertIn("layers.0.experts.0.expert_down2.weight", matched)
        self.assertIn("layers.0.merge_weight", matched)
        self.assertIn("layers.0.branch_attn.q_proj.weight", matched)
        # 不匹配 router.weight / embedding / lm_head
        self.assertNotIn("layers.0.router.weight", matched)
        self.assertNotIn("embedding.weight", matched)
        self.assertNotIn("lm_head.weight", matched)
        # 每个零化条目都有 num_params 与 norm_before
        for entry in result["zeroing_plan"]:
            self.assertIn("key", entry)
            self.assertIsInstance(entry["num_params"], int)
            self.assertGreater(entry["num_params"], 0)
            self.assertIsNotNone(entry["norm_before"])
        # application_steps 非空
        self.assertIsInstance(result["application_steps"], list)
        self.assertGreater(len(result["application_steps"]), 0)

    def test_custom_patterns(self):
        sd = _make_state_dict()
        result = run_zero_weight_control(
            state_dict=sd,
            metric="val_loss",
            weight_patterns=["embedding", "lm_head"],
        )
        self.assertTrue(result["applicable"])
        self.assertEqual(result["n_zeroed_params"], 2)
        matched = set(result["matched_keys"])
        self.assertIn("embedding.weight", matched)
        self.assertIn("lm_head.weight", matched)

    def test_empty_state_dict(self):
        result = run_zero_weight_control(state_dict={}, metric="val_loss")
        self.assertFalse(result["applicable"])
        self.assertEqual(result["control_type"], "zero_weight")
        self.assertIn("state_dict 为空", result["reason"])

    def test_no_matching_keys(self):
        sd = {
            "embedding.weight": torch.randn(256, 32),
            "lm_head.weight": torch.randn(32, 256),
        }
        result = run_zero_weight_control(
            state_dict=sd,
            metric="val_loss",
            weight_patterns=["router2", "expert_down2"],
        )
        self.assertFalse(result["applicable"])
        self.assertIn("未匹配任何零化模式", result["reason"])

    def test_checkpoint_path_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nonexistent.pt"
            result = run_zero_weight_control(
                checkpoint_path=str(missing), metric="val_loss"
            )
            self.assertFalse(result["applicable"])
            self.assertIn("无法加载检查点", result["reason"])

    def test_checkpoint_path_best_pt(self):
        """best.pt payload 含 'model' 键时应能提取 state_dict。"""
        sd = _make_state_dict()
        payload = {"model": sd, "step": 100}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best.pt"
            torch.save(payload, ckpt)
            result = run_zero_weight_control(
                checkpoint_path=str(ckpt), metric="val_loss"
            )
            self.assertTrue(result["applicable"])
            self.assertEqual(result["source"], str(ckpt))
            self.assertEqual(result["n_zeroed_params"], 4)

    def test_does_not_mutate_input(self):
        sd = _make_state_dict()
        before = {k: v.clone() for k, v in sd.items()}
        run_zero_weight_control(state_dict=sd, metric="val_loss")
        for k, v in sd.items():
            self.assertTrue(torch.equal(v, before[k]), f"{k} 被意外修改")


class InputShufflingControlTests(unittest.TestCase):
    def test_not_applicable_without_shuffle_input_switch(self):
        base_config = {
            "out": "/tmp/nonexistent_run",
            "data": "/tmp/corpus.txt",
            "mode": "smelt",
            "steps": 100,
        }
        result = run_input_shuffling_control(
            args=mock.MagicMock(),
            base_config=base_config,
            metric="val_loss",
        )
        # baseline 目录不存在 -> compare_runs 返回空 -> baseline_values 为空
        self.assertFalse(result["applicable"])
        self.assertEqual(result["control_type"], "input_shuffling")
        self.assertIn("无可用基线指标值", result["reason"])


class NegativeControlsIntegrationTests(unittest.TestCase):
    def test_zero_weight_control_not_applicable_when_no_ckpt(self):
        """rows 中路径不存在 best.pt 时，零权重控制标记不适用。"""
        rows = [
            {
                "run": "run1",
                "path": "/tmp/nonexistent_run1",
                "mode": "smelt",
                "balance_coef": 0.0,
                "val_loss": 2.5,
            },
            {
                "run": "run2",
                "path": "/tmp/nonexistent_run2",
                "mode": "smelt",
                "balance_coef": 0.01,
                "val_loss": 2.3,
            },
        ]
        contrasts = [
            {
                "baseline": "run1",
                "variant": "run2",
                "p_value": 0.01,
                "randomization_p_value": 0.02,
            }
        ]
        result = run_negative_controls(
            rows=rows,
            contrasts=contrasts,
            metric="val_loss",
            n_permutations=100,
        )
        self.assertTrue(result["available"])
        zwc = result.get("zero_weight_control")
        self.assertIsNotNone(zwc)
        self.assertFalse(zwc["applicable"])
        self.assertIn("best.pt", zwc["reason"])

    def test_format_includes_zero_weight_advisory(self):
        rows = [
            {
                "run": "run1",
                "path": "/tmp/nonexistent_run1",
                "mode": "smelt",
                "balance_coef": 0.0,
                "val_loss": 2.5,
            },
            {
                "run": "run2",
                "path": "/tmp/nonexistent_run2",
                "mode": "smelt",
                "balance_coef": 0.01,
                "val_loss": 2.3,
            },
        ]
        contrasts = [
            {
                "baseline": "run1",
                "variant": "run2",
                "p_value": 0.01,
                "randomization_p_value": 0.02,
            }
        ]
        result = run_negative_controls(
            rows=rows,
            contrasts=contrasts,
            metric="val_loss",
            n_permutations=100,
        )
        lines = format_negative_controls_summary(result)
        joined = "\n".join(lines)
        self.assertIn("零权重负对照", joined)


if __name__ == "__main__":
    unittest.main()
