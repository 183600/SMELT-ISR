from tests._core_support import *
from tests._core_support import _load_experiment, _tiny_config

import copy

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


class CoreModelTests(unittest.TestCase):
    def test_config_rejects_invalid_integer_dimensions_at_construction(self):
        # Invalid dimensions must fail as configuration errors, not leak
        # ZeroDivisionError or accept bool as an integer.
        for kwargs in (
            {"n_heads": 0},
            {"n_heads": True},
            {"d_model": 0},
            {"n_kv_heads": True},
            {"n_kv_heads": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                experiment.Config(**kwargs)

    def test_dispatch_overflow_matches_reference_forward_and_gradients(self):
        cfg = _tiny_config(n_experts=4, top_k=2)
        dispatched = experiment.SparseMoE(cfg)
        reference = copy.deepcopy(dispatched)

        # 40 assignments: experts 0 and 1 each receive 15, exceeding the
        # computed capacity (14); experts 2 and 3 receive the remaining 5.
        top_indices = torch.tensor(
            [[0, 1]] * 15 + [[2, 3]] * 5,
            dtype=torch.long,
        )
        flat_dispatch = torch.randn(20, cfg.d_model, requires_grad=True)
        flat_reference = flat_dispatch.detach().clone().requires_grad_(True)
        counts = torch.bincount(
            top_indices.reshape(-1),
            minlength=cfg.n_experts,
        )

        actual = dispatched.dispatch(flat_dispatch, top_indices, counts)
        expected = torch.stack(
            [
                torch.stack(
                    [
                        reference.experts[int(top_indices[token, slot])](flat_reference[token])
                        for slot in range(top_indices.size(1))
                    ],
                    dim=0,
                )
                for token in range(top_indices.size(0))
            ],
            dim=0,
        )
        # Batched bmm and per-expert linear use different GEMM shapes/reduction
        # orders, so float32 gradients can differ by a few ulps (~1e-6); the
        # semantics are exact (float64 reproduces the reference to ~1e-14).
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(
            flat_dispatch.grad,
            flat_reference.grad,
            rtol=1e-4,
            atol=1e-5,
        )
        for index, (actual_expert, expected_expert) in enumerate(
            zip(dispatched.experts, reference.experts, strict=True)
        ):
            for (actual_name, actual_param), (expected_name, expected_param) in zip(
                actual_expert.named_parameters(),
                expected_expert.named_parameters(),
                strict=True,
            ):
                self.assertEqual(actual_name, expected_name)
                torch.testing.assert_close(
                    actual_param.grad,
                    expected_param.grad,
                    rtol=1e-4,
                    atol=1e-5,
                    msg=f"expert={index}, parameter={actual_name}",
                )

    def test_all_modes_forward_backward(self):
        for mode in (
            "base",
            "smelt",
            "A",
            "local_base",
            "local_base_k2",
            "B",
            "B_early",
            "dense",
        ):
            cfg = _tiny_config(mode=mode)
            model = experiment.LanguageModel(cfg)
            x = torch.randint(0, 256, (2, 16))
            y = torch.randint(0, 256, (2, 16))
            output = model(x, y)
            self.assertTrue(
                math.isfinite(output["loss"].item()),
                mode,
            )
            output["loss"].backward()
            if cfg.mode != "dense":
                grad = model.blocks[0].moe.router.weight.grad
                self.assertIsNotNone(grad, mode)
                self.assertTrue(bool(torch.isfinite(grad).all()), mode)

    def test_top1_router_receives_lm_gradient(self):
        cfg = _tiny_config(
            top_k=1,
            k1=1,
            k2=1,
            mode="base",
            balance_coef=0.0,
        )
        model = experiment.LanguageModel(cfg)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        output = model(x, y)
        output["loss"].backward()
        grad = model.blocks[0].moe.router.weight.grad
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_k1_one_equivalences(self):
        common = {
            "seq_len": 16,
            "d_model": 32,
            "n_heads": 4,
            "n_kv_heads": 2,
            "n_layers": 4,
            "n_experts": 4,
            "expert_hidden": 16,
        }
        x = torch.randint(0, 256, (2, 16))
        for left, right, cfg in (
            ("smelt", "B", {"top_k": 1, "k1": 1, "k2": 1}),
            ("local_base", "A", {"k1": 1, "k2": 2, "top_k": 2}),
        ):
            first = experiment.LanguageModel(experiment.Config(**common, **cfg, mode=left)).eval()
            second = experiment.LanguageModel(experiment.Config(**common, **cfg, mode=right)).eval()
            second.load_state_dict(first.state_dict())
            with torch.no_grad():
                a = first(x)["logits"]
                b = second(x)["logits"]
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    def test_gqa_forward_backward(self):
        cfg = _tiny_config(n_kv_heads=1)
        model = experiment.LanguageModel(cfg)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        output = model(x, y)
        output["loss"].backward()
        self.assertTrue(math.isfinite(output["loss"].item()))
        expected_kv_dim = cfg.effective_n_kv_heads * (cfg.d_model // cfg.n_heads)
        self.assertEqual(
            model.blocks[0].attn.k_proj.weight.shape[0],
            expected_kv_dim,
        )

    def test_delayed_merge_gate_is_applied_once(self):
        # A 的第一轮分支若先乘 gate，最终跨分支收缩又乘同一组
        # gate，会让专家贡献变成 p_i²·expert。这里用桩替换 MoE，
        # 只保留门控/合并路径：正确结果应为 x + Σ p_i·expert_i。
        cfg = _tiny_config(mode="A", k1=2, k2=2)
        block = experiment.TransformerBlock(cfg)
        block.attention_step = lambda x, scale=None, attn_mask=None: x
        block.norm_moe = torch.nn.Identity()

        def unmerged(x, top_k):
            if x.dim() == 3:
                experts = torch.tensor([[[[2.0, 0.0], [0.0, 4.0]]]])
                gates = torch.tensor([[[0.75, 0.25]]])
                return (
                    experts,
                    gates,
                    None,
                    torch.zeros(()),
                )
            experts = torch.zeros(*x.shape[:-1], 2, x.size(-1))
            gates = torch.full((*x.shape[:-1], 2), 0.5)
            return experts, gates, None, torch.zeros(())

        def merge(
            expert_outputs,
            top_weights,
            out_shape,
            residual=None,
            residual_scale=1.0,
        ):
            return residual

        block.moe.unmerged = unmerged
        block.moe.merge = merge
        output, _, _ = block.local_two_stage(
            torch.zeros(1, 1, 2),
            2,
            2,
            delayed=True,
        )
        torch.testing.assert_close(
            output[0, 0],
            torch.tensor([1.5, 1.0]),
        )

    def test_loop_residual_scaling(self):
        cfg = _tiny_config(residual_scaling="paper")
        self.assertAlmostEqual(cfg.loop_residual_scale, 0.5)
        global_cfg = _tiny_config(residual_scaling="global")
        self.assertAlmostEqual(global_cfg.loop_residual_scale, 1.0)
