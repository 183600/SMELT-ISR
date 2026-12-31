"""Round-3 模型/运行器/评估设计修复回归测试（T3-1…T3-5）。

覆盖：

- T3-1 评估设计 AR(1) 口径统一：``0 < rho < 0.3`` 时
  ``ci_inflation_at_required`` / ``realized.ci_inflation`` 报告实际
  ``sqrt(n/n_eff)``，低 rho 警告与 docstring 不再声称「不调整 / CI
  宽度不受影响」，且不再与 ``width_exceeds_design`` 自相矛盾；
- T3-2 054/055/056/057 子进程运行器补齐训练入口统一假设门参数
  （``--hypothesis <text>`` 或 ``--skip-hypothesis-check``），覆盖
  random-init、sensitivity、extended ablation、scaling 与 isoflops；
- T3-3 054 不把 ``dense_fnn_hidden=None`` 序列化成
  ``--dense-fnn-hidden None``，布尔开关不再写成 ``True/False`` 值；
- T3-4 058 跨数据集元分析/异质性/泛化按实际评估组件集合派生，
  ``ablation_modes=["A"]`` 全部显著时 overall 为 ``robust``，
  未评估组件不计入 ``n_components``；
- T3-5 056 缩放 ``n_experts`` 时同步 clamp ``top_k/k1/k2``，生成的
  所有 Config 均合法；``run_extended_ablation`` 在 spawn 前做
  Config 校验并披露被跳过的无效臂。

Run with: python -m pytest tests/_core_Round3ModelTests.py -q --no-cov
"""

from __future__ import annotations

import dataclasses
import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from tests._core_support import experiment

from exp.part_054_negative_controls import run_random_initialization_control
from exp.part_055_sensitivity_analysis import (
    _build_sensitivity_command,
    run_sensitivity_analysis,
)
from exp.part_056_enhanced_ablation import (
    build_experiment_command,
    build_extended_ablation_plan,
    run_extended_ablation,
)
from exp.part_057_scaling_laws import (
    find_compute_matched_config,
    run_isoflops_profiling,
    run_scaling_experiment,
)
from exp.part_058_cross_dataset import (
    analyze_cross_dataset_results,
    analyze_generalization,
    analyze_heterogeneity,
    run_meta_analysis,
)
from exp.part_074_evaluation_design import (
    _solve_required_windows,
    audit_evaluation_design_realized,
    plan_evaluation_windows,
)


class _Completed:
    def __init__(self, returncode=1, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _runner_base_config(root: Path, **overrides):
    """构造一份覆盖运行器继承键的基线配置（含 None 与布尔开关）。"""
    config = {
        "data": str(root / "corpus.txt"),
        "out": str(root / "out"),
        "steps": 1,
        "mode": "A",
        "batch_size": 4,
        "lr": 0.001,
        "warmup_steps": 1,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "seq_len": 8,
        "d_model": 16,
        "n_heads": 2,
        "n_kv_heads": 2,
        "n_layers": 4,
        "n_experts": 8,
        "expert_hidden": 8,
        "top_k": 8,
        "k1": 8,
        "k2": 8,
        "balance_coef": 0.01,
        "residual_scale": 1.0,
        "residual_scaling": "paper",
        "init_scheme": "name_hash",
        "dense_fnn_hidden": None,
        "document_masks": False,
        "allow_tf32": True,
        "grad_checkpoint": False,
        "compile": False,
        "amp_dtype": "torch.bfloat16",
        "device": "cpu",
    }
    config.update(overrides)
    return config


def _flag_value(command, flag):
    if flag not in command:
        return None
    index = command.index(flag)
    if index + 1 >= len(command):
        return None
    return command[index + 1]


class RunnerHypothesisGateTests(unittest.TestCase):
    """T3-2/T3-3：子进程命令的假设门与配置序列化。"""

    def test_random_initialization_control_passes_hypothesis_and_skips_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(
                root,
                hypothesis="延迟合并应降低验证损失",
            )
            args = types.SimpleNamespace(hypothesis="")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                result = run_random_initialization_control(
                    args, base_config, "val_loss", n_inits=1
                )
            self.assertFalse(result["applicable"])
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(
                _flag_value(command, "--hypothesis"),
                "延迟合并应降低验证损失",
            )
            self.assertNotIn("--skip-hypothesis-check", command)
            self.assertNotIn("None", command)
            self.assertNotIn("--dense-fnn-hidden", command)
            self.assertNotIn("--amp-dtype", command)
            # 布尔开关只输出 flag：True 写 flag，False 不写；
            # 不能出现字面量 "True"/"False" 作为值。
            self.assertIn("--allow-tf32", command)
            self.assertNotIn("--document-masks", command)
            self.assertNotIn("--grad-checkpoint", command)
            self.assertNotIn("--compile", command)
            self.assertNotIn("True", command)
            self.assertNotIn("False", command)

    def test_random_initialization_control_without_hypothesis_skips_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(root)
            args = types.SimpleNamespace(hypothesis="")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_random_initialization_control(args, base_config, "val_loss", n_inits=1)
            command = run_mock.call_args_list[0].args[0]
            self.assertIn("--skip-hypothesis-check", command)
            self.assertNotIn("--hypothesis", command)

    def test_random_initialization_control_uses_args_hypothesis_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(root)
            args = types.SimpleNamespace(hypothesis="来自 args 的假设")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_random_initialization_control(args, base_config, "val_loss", n_inits=1)
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(command, "--hypothesis"), "来自 args 的假设")

    def test_random_initialization_control_serializes_dense_fnn_hidden_int(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(
                root, mode="dense", dense_fnn_hidden=64, hypothesis="dense 对照"
            )
            args = types.SimpleNamespace(hypothesis="")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_random_initialization_control(args, base_config, "val_loss", n_inits=1)
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(command, "--dense-fnn-hidden"), "64")

    def test_sensitivity_command_builder_has_hypothesis_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _runner_base_config(root, hypothesis="敏感度假设")
            command = _build_sensitivity_command(
                config, seed=1, out_dir=str(root / "sens")
            )
            self.assertEqual(_flag_value(command, "--hypothesis"), "敏感度假设")
            self.assertNotIn("--skip-hypothesis-check", command)
            self.assertNotIn("None", command)
            self.assertNotIn("--dense-fnn-hidden", command)
            self.assertIn("--allow-tf32", command)
            self.assertNotIn("--document-masks", command)
            self.assertNotIn("True", command)
            self.assertNotIn("False", command)

            no_hypothesis = _build_sensitivity_command(
                _runner_base_config(root), seed=1, out_dir=str(root / "sens2")
            )
            self.assertIn("--skip-hypothesis-check", no_hypothesis)
            self.assertNotIn("--hypothesis", no_hypothesis)

            explicit = _build_sensitivity_command(
                _runner_base_config(root),
                seed=1,
                out_dir=str(root / "sens3"),
                hypothesis="显式假设",
            )
            self.assertEqual(_flag_value(explicit, "--hypothesis"), "显式假设")

    def test_run_sensitivity_analysis_child_gets_hypothesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = {
                "out": str(root / "out"),
                "data": str(root / "corpus.txt"),
                "mode": "A",
                "lr": 0.001,
                "batch_size": 4,
            }
            args = types.SimpleNamespace(hypothesis="敏感度运行假设")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                report = run_sensitivity_analysis(
                    args,
                    base_config,
                    hyperparameters=["lr"],
                    perturbation_factors=[1.0],
                    n_seeds=1,
                )
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(command, "--hypothesis"), "敏感度运行假设")
            self.assertEqual(report["base_config"], {"lr": 0.001})

    def test_extended_ablation_command_builder_has_hypothesis_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(root, hypothesis="扩展消融假设")
            run_spec = {
                "mode": "A",
                "balance_coef": 0.01,
                "n_experts": 4,
                "top_k": 4,
                "k1": 4,
                "k2": 4,
                "seed": 1,
            }
            command = build_experiment_command(
                run_spec, base_config, str(root / "ext")
            )
            self.assertEqual(_flag_value(command, "--hypothesis"), "扩展消融假设")
            self.assertNotIn("None", command)
            self.assertNotIn("--dense-fnn-hidden", command)
            self.assertIn("--allow-tf32", command)
            self.assertNotIn("True", command)

            skip_command = build_experiment_command(
                run_spec, _runner_base_config(root), str(root / "ext2")
            )
            self.assertIn("--skip-hypothesis-check", skip_command)
            self.assertNotIn("--hypothesis", skip_command)

            explicit_command = build_experiment_command(
                run_spec,
                _runner_base_config(root),
                str(root / "ext3"),
                hypothesis="显式扩展假设",
            )
            self.assertEqual(
                _flag_value(explicit_command, "--hypothesis"), "显式扩展假设"
            )

    def test_run_extended_ablation_child_commands_are_valid_and_gated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(
                root,
                ablation_modes=["A"],
                hypothesis="扩展消融总假设",
            )
            args = types.SimpleNamespace(seeds=[1], hypothesis="")
            with (
                mock.patch("subprocess.run", return_value=_Completed(0)) as run_mock,
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                report = run_extended_ablation(
                    args,
                    root / "ext",
                    base_config,
                    extended_factors=["n_experts"],
                )
            self.assertNotIn("skipped_invalid_arms", report)
            commands = [call.args[0] for call in run_mock.call_args_list]
            self.assertEqual(len(commands), 12)
            for command in commands:
                self.assertEqual(_flag_value(command, "--hypothesis"), "扩展消融总假设")
                self.assertNotIn("None", command)
                self.assertNotIn("--dense-fnn-hidden", command)
                n_experts = int(_flag_value(command, "--n-experts"))
                for flag in ("--top-k", "--k1", "--k2"):
                    value = int(_flag_value(command, flag))
                    self.assertGreaterEqual(value, 1)
                    self.assertLessEqual(value, n_experts, (flag, command))

    def test_scaling_experiment_child_gets_hypothesis_and_transport(self):
        experiment_configs = {
            "tiny": {
                "reference_flops": 100.0,
                "modes": {
                    "smelt": {
                        "mode": "smelt",
                        "d_model": 16,
                        "n_layers": 4,
                        "n_experts": 4,
                        "expert_hidden": 8,
                        "top_k": 2,
                        "k1": 2,
                        "k2": 2,
                        "seq_len": 8,
                        "n_heads": 2,
                        "n_kv_heads": 2,
                    }
                },
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(root, hypothesis="缩放律假设")
            args = types.SimpleNamespace(hypothesis="")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_scaling_experiment(
                    args,
                    base_config,
                    "val_loss",
                    experiment_configs,
                    n_seeds=1,
                    experiment_type="compute_matched",
                )
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(command, "--hypothesis"), "缩放律假设")
            self.assertNotIn("--skip-hypothesis-check", command)
            self.assertEqual(command.count("--out"), 1)
            expected_run_dir = Path(base_config["out"]) / (
                "scaling_compute_matched_tiny_smelt_seed0"
            )
            self.assertEqual(_flag_value(command, "--out"), str(expected_run_dir))
            self.assertEqual(command.count("--data"), 1)
            self.assertEqual(_flag_value(command, "--data"), base_config["data"])
            self.assertNotIn("None", command)

            # 无假设文本时显式跳过假设门。
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_scaling_experiment(
                    types.SimpleNamespace(hypothesis=""),
                    _runner_base_config(root),
                    "val_loss",
                    experiment_configs,
                    n_seeds=1,
                    experiment_type="compute_matched",
                )
            skip_command = run_mock.call_args_list[0].args[0]
            self.assertIn("--skip-hypothesis-check", skip_command)
            self.assertNotIn("--hypothesis", skip_command)

            # args 提供假设而 base_config 未提供时也要透传。
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_scaling_experiment(
                    types.SimpleNamespace(hypothesis="来自 args 的缩放假设"),
                    _runner_base_config(root),
                    "val_loss",
                    experiment_configs,
                    n_seeds=1,
                    experiment_type="compute_matched",
                )
            args_command = run_mock.call_args_list[0].args[0]
            self.assertEqual(
                _flag_value(args_command, "--hypothesis"), "来自 args 的缩放假设"
            )

    def test_isoflops_child_gets_hypothesis_without_overriding_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(root, hypothesis="IsoFLOPs 假设")
            args = types.SimpleNamespace(hypothesis="")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_isoflops_profiling(
                    args,
                    base_config,
                    "val_loss",
                    target_flops_list=[1e8],
                    modes=["smelt"],
                    n_seeds=1,
                )
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(command, "--hypothesis"), "IsoFLOPs 假设")
            self.assertNotIn("--skip-hypothesis-check", command)
            self.assertEqual(command.count("--out"), 1)
            expected_run_dir = Path(base_config["out"]) / "isoflops_smelt_flops1e+08_seed0"
            self.assertEqual(_flag_value(command, "--out"), str(expected_run_dir))
            self.assertEqual(command.count("--data"), 1)
            self.assertEqual(_flag_value(command, "--data"), base_config["data"])
            self.assertNotIn("None", command)

            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_isoflops_profiling(
                    types.SimpleNamespace(hypothesis=""),
                    _runner_base_config(root),
                    "val_loss",
                    target_flops_list=[1e8],
                    modes=["smelt"],
                    n_seeds=1,
                )
            skip_command = run_mock.call_args_list[0].args[0]
            self.assertIn("--skip-hypothesis-check", skip_command)
            self.assertNotIn("--hypothesis", skip_command)

    def test_scaling_matching_ignores_non_config_base_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(root, mode="A")
            config_fields = {
                field.name for field in dataclasses.fields(experiment.Config)
            }
            target_config = {
                key: value
                for key, value in base_config.items()
                if key in config_fields
            }
            target_config["k1"] = 2
            target_config["k2"] = 2
            target_flops = experiment.mode_cost_profile(
                experiment.Config(**target_config)
            )["analytic_flops_per_token"]

            matched = find_compute_matched_config(
                base_config, target_flops, "A", tolerance=0.001
            )
            # base_config 含 data/out/steps/hypothesis 等非 Config 键：
            # 旧实现每个候选都在 Config(**test_config) 处 TypeError 被
            # 吞掉，永远返回未匹配的基线 k1=k2=8。
            matched_kwargs = {
                key: value for key, value in matched.items() if key in config_fields
            }
            matched_flops = experiment.mode_cost_profile(
                experiment.Config(**matched_kwargs)
            )["analytic_flops_per_token"]
            self.assertLessEqual(
                abs(matched_flops - target_flops) / target_flops, 0.001
            )
            self.assertNotEqual((matched["k1"], matched["k2"]), (8, 8))
            self.assertEqual(matched["data"], base_config["data"])

            args = types.SimpleNamespace(hypothesis="")
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_isoflops_profiling(
                    args,
                    base_config,
                    "val_loss",
                    target_flops_list=[target_flops],
                    modes=["A"],
                    n_seeds=1,
                )
            command = run_mock.call_args_list[0].args[0]
            k1 = int(_flag_value(command, "--k1"))
            k2 = int(_flag_value(command, "--k2"))
            self.assertNotEqual((k1, k2), (8, 8))
            command_config = dict(target_config)
            command_config["k1"] = k1
            command_config["k2"] = k2
            command_flops = experiment.mode_cost_profile(
                experiment.Config(**command_config)
            )["analytic_flops_per_token"]
            self.assertLessEqual(
                abs(command_flops - target_flops) / target_flops, 0.2
            )
            self.assertTrue(
                "--hypothesis" in command or "--skip-hypothesis-check" in command
            )
            self.assertEqual(command.count("--out"), 1)


def _component_entry(component, mean_effect, se=0.005, status="supported"):
    return {
        "component": component,
        "status": status,
        "primary": {
            "status": status,
            "reason": None,
            "evidence": [
                {
                    "effect_name": "delayed_merge_main",
                    "mean_effect": mean_effect,
                    "se": se,
                    "significant": True,
                    "p_value_holm": 0.01,
                    "n_pairs": 3,
                }
            ],
        },
    }


def _per_dataset(components_by_dataset):
    return {
        dataset: {
            "verdicts": {
                "applicable": True,
                "components": [
                    _component_entry(name, effect, se)
                    for name, effect, se in components
                ],
            }
        }
        for dataset, components in components_by_dataset.items()
    }


class CrossDatasetComponentTests(unittest.TestCase):
    """T3-4：跨数据集分析按实际评估组件集合派生。"""

    @staticmethod
    def _only_a_and_balance():
        return _per_dataset(
            {
                "ds1": [
                    ("delayed_merge_A", -0.05, 0.005),
                    ("balance_loss", -0.01, 0.005),
                ],
                "ds2": [
                    ("delayed_merge_A", -0.04, 0.004),
                    ("balance_loss", -0.008, 0.004),
                ],
                "ds3": [
                    ("delayed_merge_A", -0.06, 0.006),
                    ("balance_loss", -0.012, 0.006),
                ],
            }
        )

    def test_ablation_modes_a_all_significant_is_robust(self):
        per_dataset = self._only_a_and_balance()
        meta = run_meta_analysis(per_dataset, "val_loss", ablation_modes=["A"])
        self.assertEqual(meta["overall"]["n_components"], 2)
        self.assertEqual(meta["overall"]["significant_fixed"], 2)
        self.assertEqual(meta["overall"]["verdict"], "robust")
        self.assertEqual(list(meta["components"]), ["delayed_merge_A", "balance_loss"])
        self.assertNotIn("delayed_merge_B", meta["components"])
        self.assertEqual(meta["missing_components"], [])
        self.assertEqual(
            meta["overall"]["declared_components"],
            ["delayed_merge_A", "balance_loss"],
        )

    def test_no_modes_passed_derives_actual_components_and_flags_missing(self):
        per_dataset = self._only_a_and_balance()
        meta = run_meta_analysis(per_dataset, "val_loss")
        self.assertEqual(meta["overall"]["n_components"], 2)
        self.assertEqual(meta["overall"]["verdict"], "robust")
        self.assertNotIn("delayed_merge_B", meta["components"])
        self.assertIn("delayed_merge_B", meta["missing_components"])
        self.assertTrue(
            any("delayed_merge_B" in advisory for advisory in meta["advisories"])
        )
        heterogeneity = analyze_heterogeneity(per_dataset, "val_loss")
        self.assertEqual(heterogeneity["overall"]["n_components"], 2)
        self.assertNotIn("delayed_merge_B", heterogeneity["components"])
        generalization = analyze_generalization(per_dataset, "val_loss")
        self.assertEqual(generalization["overall"]["components_total"], 2)
        self.assertEqual(generalization["overall"]["n_components"], 2)
        self.assertEqual(generalization["overall"]["verdict"], "consistent")

    def test_default_full_set_behavior_preserved(self):
        per_dataset = _per_dataset(
            {
                "ds1": [
                    ("delayed_merge_A", -0.05, 0.005),
                    ("delayed_merge_B", -0.04, 0.005),
                    ("balance_loss", -0.01, 0.005),
                ],
                "ds2": [
                    ("delayed_merge_A", -0.04, 0.004),
                    ("delayed_merge_B", -0.03, 0.004),
                    ("balance_loss", -0.008, 0.004),
                ],
                "ds3": [
                    ("delayed_merge_A", -0.06, 0.006),
                    ("delayed_merge_B", -0.05, 0.006),
                    ("balance_loss", -0.012, 0.006),
                ],
            }
        )
        meta = run_meta_analysis(per_dataset, "val_loss")
        self.assertEqual(meta["overall"]["n_components"], 3)
        self.assertEqual(meta["overall"]["verdict"], "robust")
        self.assertEqual(
            list(meta["components"]),
            ["delayed_merge_A", "delayed_merge_B", "balance_loss"],
        )
        self.assertEqual(meta["missing_components"], [])
        heterogeneity = analyze_heterogeneity(per_dataset, "val_loss")
        self.assertEqual(
            list(heterogeneity["components"]),
            ["delayed_merge_A", "delayed_merge_B", "balance_loss"],
        )
        generalization = analyze_generalization(per_dataset, "val_loss")
        self.assertEqual(generalization["overall"]["components_total"], 3)
        self.assertEqual(generalization["overall"]["verdict"], "consistent")

    def test_missing_declared_component_not_counted(self):
        per_dataset = _per_dataset(
            {
                "ds1": [("delayed_merge_A", -0.05, 0.005)],
                "ds2": [("delayed_merge_A", -0.04, 0.004)],
                "ds3": [("delayed_merge_A", -0.06, 0.006)],
            }
        )
        meta = run_meta_analysis(per_dataset, "val_loss", ablation_modes=["A"])
        self.assertEqual(meta["overall"]["n_components"], 1)
        self.assertEqual(meta["overall"]["verdict"], "robust")
        self.assertEqual(meta["missing_components"], ["balance_loss"])
        self.assertIn("balance_loss", " ".join(meta["advisories"]))
        heterogeneity = analyze_heterogeneity(
            per_dataset, "val_loss", ablation_modes=["A"]
        )
        self.assertEqual(heterogeneity["overall"]["n_components"], 1)
        self.assertIn("balance_loss", " ".join(heterogeneity["advisories"]))
        generalization = analyze_generalization(
            per_dataset, "val_loss", ablation_modes=["A"]
        )
        self.assertEqual(generalization["overall"]["components_total"], 1)
        self.assertEqual(generalization["overall"]["verdict"], "consistent")
        self.assertIn("balance_loss", " ".join(generalization["advisories"]))

    def test_insufficient_datasets_component_excluded_from_overall(self):
        per_dataset = _per_dataset(
            {
                "ds1": [
                    ("delayed_merge_A", -0.05, 0.005),
                    ("balance_loss", -0.01, 0.005),
                ],
                "ds2": [("delayed_merge_A", -0.04, 0.004)],
                "ds3": [("delayed_merge_A", -0.06, 0.006)],
            }
        )
        meta = run_meta_analysis(per_dataset, "val_loss", ablation_modes=["A"])
        self.assertEqual(meta["overall"]["n_components"], 1)
        self.assertEqual(meta["overall"]["verdict"], "robust")
        self.assertIn("balance_loss", meta["overall"]["insufficient_components"])
        self.assertIn("balance_loss", " ".join(meta["advisories"]))

    def test_analyze_cross_dataset_results_passes_ablation_modes(self):
        with (
            mock.patch.object(
                experiment, "run_meta_analysis", wraps=run_meta_analysis
            ) as meta_spy,
            mock.patch.object(
                experiment, "analyze_heterogeneity", wraps=analyze_heterogeneity
            ) as het_spy,
            mock.patch.object(
                experiment, "analyze_generalization", wraps=analyze_generalization
            ) as gen_spy,
        ):
            report = analyze_cross_dataset_results(
                [], ["ds1"], "val_loss", ablation_modes=["A"]
            )
        self.assertEqual(meta_spy.call_args.kwargs.get("ablation_modes"), ["A"])
        self.assertEqual(het_spy.call_args.kwargs.get("ablation_modes"), ["A"])
        self.assertEqual(gen_spy.call_args.kwargs.get("ablation_modes"), ["A"])
        self.assertIn("meta_analysis", report)


class ExtendedAblationPlanTests(unittest.TestCase):
    """T3-5：n_experts 缩放时路由参数 clamp 与 Config 校验。"""

    @staticmethod
    def _config_from_plan(base_config, run_spec):
        fields = {field.name for field in dataclasses.fields(experiment.Config)}
        effective = {key: value for key, value in base_config.items() if key in fields}
        effective.update(
            {
                key: value
                for key, value in run_spec.items()
                if key != "seed" and key in fields
            }
        )
        return experiment.Config(**effective)

    def test_scaled_n_experts_clamps_routing_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_config = _runner_base_config(Path(tmp))
        plan = build_extended_ablation_plan(
            seeds=[1],
            base_config=base_config,
            ablation_modes=["A"],
            extended_factors=["n_experts"],
        )
        self.assertEqual(len(plan), 12)
        arm_values = set()
        for entry in plan:
            config = self._config_from_plan(base_config, entry)
            n_experts = entry["n_experts"]
            arm_values.add(n_experts)
            self.assertLessEqual(config.top_k, n_experts)
            self.assertLessEqual(config.k1, n_experts)
            self.assertLessEqual(config.k2, n_experts)
            if n_experts == 4:
                # 0.5× 臂必须显式把 top_k/k1/k2 压到 4。
                self.assertEqual(entry["top_k"], 4)
                self.assertEqual(entry["k1"], 4)
                self.assertEqual(entry["k2"], 4)
        self.assertEqual(arm_values, {4, 8, 16})

    def test_common_n_experts_64_plan_generates_all_arms_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_config = _runner_base_config(
                Path(tmp), n_experts=64, top_k=8, k1=8, k2=8
            )
        plan = build_extended_ablation_plan(
            seeds=[1],
            base_config=base_config,
            ablation_modes=["A"],
            extended_factors=["n_experts"],
        )
        self.assertEqual(len(plan), 12)
        self.assertEqual({entry["n_experts"] for entry in plan}, {32, 64, 128})
        for entry in plan:
            self._config_from_plan(base_config, entry)
            # 常见配置 (64,8) 无需 clamp，计划条目保持原样。
            self.assertNotIn("top_k", entry)

    def test_run_extended_ablation_skips_invalid_config_before_spawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _runner_base_config(
                root,
                ablation_modes=["A"],
                n_experts=0,
                top_k=2,
                k1=2,
                k2=2,
            )
            args = types.SimpleNamespace(seeds=[1], hypothesis="")
            with (
                mock.patch("subprocess.run", return_value=_Completed(0)) as run_mock,
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                report = run_extended_ablation(
                    args, root / "ext", base_config, extended_factors=[]
                )
            run_mock.assert_not_called()
            skipped = report.get("skipped_invalid_arms", [])
            self.assertEqual(len(skipped), 4)
            self.assertTrue(
                all("n_experts" in item["reason"] or "top_k" in item["reason"] for item in skipped)
            )
            self.assertTrue(any("跳过" in advisory for advisory in report["advisories"]))


def _ar1_losses(n=400, phi=0.5, seed=7, mean=2.0):
    """与 EvaluationDesign 测试同分布的平稳 AR(1) 窗口损失。"""
    generator = torch.Generator().manual_seed(seed)
    sigma = 1.0
    stationary_sd = sigma / math.sqrt(1.0 - phi * phi)
    values = torch.empty(n).normal_(mean, stationary_sd, generator=generator)
    noise = torch.empty(n).normal_(0.0, sigma, generator=generator)
    for index in range(1, n):
        values[index] = (
            mean + phi * (values[index - 1] - mean) + math.sqrt(1.0 - phi * phi) * noise[index]
        )
    return values.tolist()


class EvaluationDesignAR1UnificationTests(unittest.TestCase):
    """T3-1：规划/实测审计的 AR(1) 膨胀因子统一披露。"""

    def test_plan_ci_inflation_matches_actual_sqrt_ratio(self):
        for rho in (0.0, 0.1, 0.2, 0.3, 0.5):
            with self.subTest(rho=rho):
                plan = plan_evaluation_windows(
                    1_000_000, 128, 32, 0.01, 0.05, rho
                )
                self.assertTrue(plan["achievable"])
                required = plan["required_windows"]
                effective = plan["effective_windows_at_required"]
                expected = (
                    math.sqrt(required / effective) if effective < required else 1.0
                )
                self.assertAlmostEqual(
                    plan["ci_inflation_at_required"], expected, places=8
                )
                if rho > 0.0:
                    self.assertGreater(plan["ci_inflation_at_required"], 1.0)
                    self.assertLess(
                        plan["expected_ci_half_width_no_adjustment"],
                        plan["expected_ci_half_width_at_required"],
                    )
                else:
                    self.assertEqual(plan["ci_inflation_at_required"], 1.0)

    def test_solve_required_windows_subthreshold_inflation_is_explicit(self):
        solution = _solve_required_windows(
            available_starts=200,
            target_ci_width=0.06,
            sd_relative=0.2,
            rho1=0.1,
            confidence=0.95,
            min_effective_windows=2.0,
        )
        self.assertTrue(solution["achievable"])
        self.assertEqual(solution["required_windows"], 56)
        effective = solution["effective_windows_at_required"]
        self.assertLess(effective, 56)
        self.assertAlmostEqual(
            solution["ci_inflation_at_required"],
            math.sqrt(56.0 / effective),
            places=8,
        )
        self.assertGreater(solution["ci_inflation_at_required"], 1.0)
        self.assertAlmostEqual(
            solution["ci_inflation_at_required"], 1.1055415967851334, places=6
        )

    def test_plan_ar1_note_does_not_claim_subthreshold_no_adjustment(self):
        plan = plan_evaluation_windows(1_000_000, 128, 32, 0.01, 0.05, 0.1)
        note = plan["ar1_model"]["note"]
        self.assertIn("提示阈值", note)
        self.assertIn("sqrt(n/n_eff)", note)
        self.assertNotIn("不调整", note)
        self.assertNotIn("低于阈值时不调整", note)

    def test_below_threshold_realized_inflation_and_warning_consistent(self):
        losses = _ar1_losses(n=400, phi=0.2, seed=7)
        block = {
            "target_ci_width": 10.0,
            "pilot_window_sd_relative": 0.5,
            "pilot_lag1_autocorrelation": 0.0,
            "confidence": 0.95,
            "min_effective_windows": 3.0,
        }
        audit = audit_evaluation_design_realized(
            block, losses, available_starts=100_000
        )
        realized = audit["realized"]
        self.assertGreater(realized["lag1_autocorrelation"], 0.0)
        self.assertLess(realized["lag1_autocorrelation"], 0.3)
        self.assertGreater(realized["ci_inflation"], 1.0)
        self.assertAlmostEqual(
            realized["ci_inflation"],
            math.sqrt(len(losses) / realized["effective_windows"]),
            places=9,
        )
        self.assertEqual(audit["status"], "consistent")
        self.assertIn("记录备查", audit["warnings"][0])
        self.assertIn("提示阈值", audit["warnings"][0])
        joined = " ".join(audit["warnings"])
        self.assertNotIn("CI 宽度不受影响", joined)
        self.assertNotIn("不会调整", joined)

    def test_subthreshold_drift_does_not_contradict_width_exceeds_design(self):
        losses = _ar1_losses(n=400, phi=0.2, seed=7)
        block = {
            "target_ci_width": 0.01,
            "pilot_window_sd_relative": 0.05,
            "pilot_lag1_autocorrelation": 0.0,
            "confidence": 0.95,
            "min_effective_windows": 3.0,
        }
        audit = audit_evaluation_design_realized(
            block, losses, available_starts=100_000
        )
        self.assertLess(audit["realized"]["lag1_autocorrelation"], 0.3)
        self.assertGreater(audit["realized"]["lag1_autocorrelation"], 0.0)
        self.assertEqual(audit["status"], "width_exceeds_design")
        joined = " ".join(audit["warnings"])
        self.assertIn("记录备查", joined)
        self.assertGreater(audit["realized"]["ci_inflation"], 1.0)
        # 低 rho 警告不得再声称 CI 宽度不受影响（与 width_exceeds_design
        # 互斥的旧文案已删除）。
        self.assertNotIn("CI 宽度不受影响", joined)
        self.assertNotIn("不会调整", joined)

    def test_cross_threshold_autocorrelation_still_flagged(self):
        losses = _ar1_losses(n=400, phi=0.5, seed=7)
        block = {
            "target_ci_width": 10.0,
            "pilot_window_sd_relative": 0.5,
            "pilot_lag1_autocorrelation": 0.0,
            "confidence": 0.95,
            "min_effective_windows": 3.0,
        }
        audit = audit_evaluation_design_realized(
            block, losses, available_starts=100_000
        )
        self.assertGreaterEqual(audit["realized"]["lag1_autocorrelation"], 0.3)
        self.assertEqual(audit["status"], "autocorrelation_exceeds_design")
        self.assertFalse(audit["ok"])
        self.assertGreater(audit["realized"]["ci_inflation"], 1.0)


if __name__ == "__main__":
    unittest.main()
