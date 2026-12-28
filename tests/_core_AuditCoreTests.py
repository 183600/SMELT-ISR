"""Audit regression tests for core model/config/routing defects.

Classes are uniquely named so ``tests/test_core.py`` can aggregate them:
    from _core_AuditCoreTests import (
        AuditCorePaperCliAbbrevTests,
        AuditCoreRMSNormPrecisionTests,
    )
"""

from __future__ import annotations

import argparse
import sys
import unittest

import torch

from tests._core_support import experiment


class AuditCoreRMSNormPrecisionTests(unittest.TestCase):
    """RMSNorm 高精度路径：fp64 不得被静默降级为 fp32，半精度仍用 fp32 累加。"""

    def test_float64_forward_and_gradients_match_float64_reference(self):
        torch.manual_seed(0)
        norm = experiment.RMSNorm(8).double()
        x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        weight = norm.weight

        out = norm(x)
        self.assertEqual(out.dtype, torch.float64)

        x_ref = x.detach().clone().requires_grad_(True)
        weight_ref = weight.detach().clone().requires_grad_(True)
        reference = x_ref * torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + norm.eps)
        reference = reference * weight_ref
        # fp64 reference is ~1e-16 accurate; the old unconditional
        # `x.float()` path produced ~1.4e-7 absolute error here.
        torch.testing.assert_close(out, reference, rtol=1e-12, atol=1e-12)

        grad = torch.randn_like(out)
        out.backward(grad)
        reference.backward(grad)
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(weight.grad, weight_ref.grad, rtol=1e-12, atol=1e-12)

    def test_reduced_precision_inputs_still_accumulate_in_float32(self):
        torch.manual_seed(1)
        norm = experiment.RMSNorm(8)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(4, 8, dtype=dtype)
                out = norm(x)
                self.assertEqual(out.dtype, dtype)
                expected = (
                    (
                        x.float()
                        * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + norm.eps)
                    )
                    * norm.weight.float()
                ).to(dtype)
                torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)


class AuditCorePaperCliAbbrevTests(unittest.TestCase):
    """argparse 无歧义缩写（如 --d-mod / --mod / --step）不能被预设静默覆盖。"""

    @staticmethod
    def _namespace(**overrides):
        values = {
            "mode": "B",
            "paper_cell": None,
            "paper_arch": None,
            "paper_protocol": False,
            "lr_schedule": "cosine",
            "wsd_stable_steps": None,
            "wsd_final_lr_ratio": 0.1,
            "save_at_steps": None,
            "document_masks": False,
            "group_separator": None,
            "seq_len": 128,
            "d_model": 128,
            "n_heads": 4,
            "n_kv_heads": None,
            "n_layers": 8,
            "n_experts": 8,
            "expert_hidden": 256,
            "top_k": 2,
            "k1": 2,
            "k2": 2,
            "loop_depth": 2,
            "residual_scale": 1.0,
            "residual_scaling": "paper",
            "init_scheme": "name_hash",
            "steps": 2000,
            "batch_size": 32,
            "warmup_steps": 100,
            "eval_interval": 200,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    @staticmethod
    def _parser():
        parser = argparse.ArgumentParser(add_help=False)
        for option in (
            "--mode",
            "--paper-cell",
            "--paper-arch",
            "--paper-protocol",
            "--d-model",
            "--n-heads",
            "--n-kv-heads",
            "--n-layers",
            "--n-experts",
            "--expert-hidden",
            "--top-k",
            "--k1",
            "--k2",
            "--loop-depth",
            "--residual-scaling",
            "--residual-scale",
            "--seq-len",
            "--steps",
            "--batch-size",
            "--lr-schedule",
            "--save-at-steps",
            "--document-masks",
            "--group-separator",
        ):
            parser.add_argument(option)
        return parser

    def test_abbreviated_conflicting_model_flag_is_rejected(self):
        previous = sys.argv
        sys.argv = ["experiment.py", "--paper-cell", "200M:95", "--d-mod", "64"]
        try:
            args = self._namespace(paper_cell="200M:95", d_model=64)
            with self.assertRaises(SystemExit):
                experiment.apply_paper_cli(args, self._parser())
            # The preset must not have silently overwritten the explicit value.
            self.assertEqual(args.d_model, 64)
        finally:
            sys.argv = previous

    def test_abbreviated_explicit_mode_b_is_rejected(self):
        previous = sys.argv
        sys.argv = ["experiment.py", "--paper-cell", "200M:95", "--mod", "B"]
        try:
            args = self._namespace(paper_cell="200M:95", mode="B")
            with self.assertRaises(SystemExit):
                experiment.apply_paper_cli(args, self._parser())
            self.assertEqual(args.mode, "B")
        finally:
            sys.argv = previous

    def test_abbreviated_protocol_flag_is_not_overwritten(self):
        previous = sys.argv
        sys.argv = ["experiment.py", "--paper-protocol", "--step", "500"]
        try:
            args = self._namespace(paper_protocol=True, steps=500)
            experiment.apply_paper_cli(args, self._parser())
            # Explicit --step 500 (abbreviation of --steps) must win over the
            # 196075-step protocol default.
            self.assertEqual(args.steps, 500)
            self.assertEqual(args.batch_size, 256)
            self.assertEqual(args.wsd_stable_steps, 500)
        finally:
            sys.argv = previous

    def test_exact_conflicting_flag_still_rejected_with_real_parser(self):
        previous = sys.argv
        sys.argv = ["experiment.py", "--paper-cell", "200M:95", "--d-model", "64"]
        try:
            args = self._namespace(paper_cell="200M:95", d_model=64)
            with self.assertRaises(SystemExit):
                experiment.apply_paper_cli(args, self._parser())
            self.assertEqual(args.d_model, 64)
        finally:
            sys.argv = previous

    def test_parser_without_actions_keeps_exact_flag_detection(self):
        class _ParserStub:
            def error(self, message):
                raise SystemExit(message)

        previous = sys.argv
        sys.argv = ["experiment.py", "--paper-cell", "200M:95", "--d-model", "64"]
        try:
            args = self._namespace(paper_cell="200M:95", d_model=64)
            with self.assertRaises(SystemExit):
                experiment.apply_paper_cli(args, _ParserStub())
        finally:
            sys.argv = previous
