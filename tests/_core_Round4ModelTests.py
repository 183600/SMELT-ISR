"""Round-4 T3 模型/运行器修复回归测试。

覆盖：
- T3-1 scaling/isoflops 子进程 CLI 白名单：真实 args/config 映射下只透传
  CLI 接受的训练配置键，过滤运行时元数据与 vocab_size/document_separator，
  列表/字典值不按 str 透传；真实 ``--steps 1`` 子命令可被 argparse 接受并跑通；
- T3-2 053/054/055/056/058/057 子进程透传 ``loop_depth`` 与 ``k1``/``k2``；
- T3-3 扩展消融 clamp/去重/空扩展因子显式披露；
- T3-4 新种子均值 95% 预测区间计入 sqrt(1+1/S)；
- T3-5 Pareto R² 按全部有效点计算，不再 2 点前沿恒为 1.0；
- T3-6 rho=-1 在 CLI 与 schema/planner 统一为 [-1, 1]。

Run with: python -m pytest tests/_core_Round4ModelTests.py -q --no-cov
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests._core_support import experiment

from exp.part_024_window_comparison import _window_variance_components
from exp.part_053_multi_scale_ablation import (
    _COMMON_RUNNER_INHERITED_KEYS,
    _append_inherited_config_options,
    _training_cli_option_keys,
)
from exp.part_053_pareto import _r_squared, pareto_frontier_analysis
from exp.part_054_negative_controls import run_random_initialization_control
from exp.part_055_sensitivity_analysis import _build_sensitivity_command
from exp.part_056_enhanced_ablation import (
    build_experiment_command,
    build_extended_ablation_plan,
    build_extended_ablation_plan_details,
    run_extended_ablation,
)
from exp.part_057_scaling_laws import run_isoflops_profiling, run_scaling_experiment
from exp.part_058_cross_dataset import run_ablation_on_dataset
from exp.part_074_evaluation_design import (
    evaluation_design_mode_error,
    evaluation_design_schema_error,
    plan_evaluation_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Completed:
    def __init__(self, returncode=1, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _flag_value(command, flag):
    if flag not in command:
        return None
    index = command.index(flag)
    if index + 1 >= len(command):
        return None
    return command[index + 1]


def _assert_no_repeated_transport_flag(testcase, command, flag):
    testcase.assertEqual(command.count(flag), 1, (flag, command))


def _run_like_config(root: Path, **overrides):
    """一份接近真实运行 args 的基线（含运行时元数据/列表值，用于过滤测试）。"""
    config = {
        "data": str(root / "corpus.txt"),
        "out": str(root / "out"),
        "steps": 1,
        "mode": "smelt",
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
        "top_k": 2,
        "k1": 2,
        "k2": 2,
        "loop_depth": 3,
        "balance_coef": 0.01,
        "residual_scale": 1.0,
        "residual_scaling": "paper",
        "init_scheme": "name_hash",
        "dense_fnn_hidden": None,
        "document_masks": False,
        "group_separator": None,
        "eval_interval": 10,
        "eval_batches": 1,
        "early_stop_patience": 0,
        "early_stop_min_delta": 0.0,
        "amp_dtype": None,
        "device": "cpu",
        "allow_tf32": False,
        "grad_checkpoint": False,
        "compile": False,
        "skip_sanity_check": True,
        "skip_efficiency": True,
        "skip_routing_analysis": True,
        "allow_data_leakage": True,
        "hypothesis": "",
        "skip_hypothesis_check": True,
        # 运行时元数据 / 列表值：只能被过滤，绝不能进入子命令。
        "data_sha256": "deadbeef" * 8,
        "paper_fidelity": {"paper": "smelt", "ok": True},
        "paper_preset_report": {"scale": "100M"},
        "cost_profile": {"analytic_flops_per_token": 1234},
        "equivalence_margin_explicit": True,
        "ngram_alpha_grid": [0.25, 0.5, 1.0],
        "design_assignment": {"block": 1},
        "scale_guard": {"scale_tier": "prototype"},
    }
    config.update(overrides)
    return config


def _config_mapping(**overrides):
    """config.json["config"] 形态的 Config 映射（含无 CLI 选项字段）。"""
    mapping = {
        "vocab_size": 256,
        "seq_len": 8,
        "d_model": 16,
        "n_heads": 2,
        "n_kv_heads": 2,
        "n_layers": 4,
        "n_experts": 8,
        "expert_hidden": 8,
        "top_k": 2,
        "k1": 2,
        "k2": 2,
        "loop_depth": 3,
        "mode": "smelt",
        "dense_fnn_hidden": None,
        "balance_coef": 0.01,
        "residual_scale": 1.0,
        "residual_scaling": "paper",
        "document_masks": False,
        "document_separator": None,
        "init_scheme": "name_hash",
    }
    mapping.update(overrides)
    return mapping


def _write_corpus(path: Path, size: int = 1200) -> Path:
    rng = random.Random(4)
    payload = bytes(rng.randrange(256) for _ in range(size))
    path.write_bytes(payload)
    return path


class ScalingCliWhitelistTests(unittest.TestCase):
    """T3-1：scaling/isoflops 子命令只透传真实 CLI 训练配置键。"""

    def _assert_common_context_forwarded(self, command):
        self.assertEqual(_flag_value(command, "--loop-depth"), "3")
        self.assertEqual(_flag_value(command, "--batch-size"), "4")
        self.assertEqual(_flag_value(command, "--lr"), "0.001")
        self.assertEqual(_flag_value(command, "--device"), "cpu")
        self.assertEqual(_flag_value(command, "--k1"), "2")
        self.assertEqual(_flag_value(command, "--k2"), "2")
        # store_true 开关只出现裸 flag，不能写成 --flag True。
        self.assertIn("--skip-sanity-check", command)
        self.assertIn("--skip-efficiency", command)
        self.assertIn("--skip-routing-analysis", command)
        self.assertIn("--allow-data-leakage", command)
        self.assertNotIn("True", command)
        self.assertNotIn("False", command)
        self.assertNotIn("None", command)
        for forbidden in (
            "--vocab-size",
            "--document-separator",
            "--data-sha256",
            "--paper-fidelity",
            "--paper-preset-report",
            "--cost-profile",
            "--equivalence-margin-explicit",
            "--ngram-alpha-grid",
            "--design-assignment",
            "--scale-guard",
        ):
            self.assertNotIn(forbidden, command)

    def test_training_cli_option_keys_union(self):
        keys = _training_cli_option_keys()
        self.assertIn("loop_depth", keys)
        self.assertIn("batch_size", keys)
        self.assertIn("lr", keys)
        self.assertIn("device", keys)
        self.assertIn("skip_sanity_check", keys)
        self.assertNotIn("vocab_size", keys)
        self.assertNotIn("document_separator", keys)
        self.assertNotIn("data_sha256", keys)
        self.assertNotIn("paper_fidelity", keys)
        # 公共继承键全部在允许集合中。
        self.assertTrue(set(_COMMON_RUNNER_INHERITED_KEYS) <= set(keys))

    def test_scaling_config_from_run_config_filters_non_cli_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            config = _config_mapping()
            # 配置映射里混入运行时元数据，仍不得透传。
            config["data_sha256"] = "deadbeef"
            config["paper_fidelity"] = {"paper": "smelt"}
            config["cost_profile"] = {"analytic_flops_per_token": 1}
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_scaling_experiment(
                    args=types.SimpleNamespace(hypothesis="", seeds=[1]),
                    base_config=base_config,
                    metric="val_loss",
                    experiment_configs={
                        "tiny": {
                            "reference_flops": 1000.0,
                            "modes": {"smelt": config},
                        }
                    },
                    n_seeds=1,
                    experiment_type="compute_matched",
                )
            command = run_mock.call_args_list[0].args[0]
            self._assert_common_context_forwarded(command)
            self.assertEqual(_flag_value(command, "--mode"), "smelt")
            _assert_no_repeated_transport_flag(self, command, "--data")
            _assert_no_repeated_transport_flag(self, command, "--out")
            _assert_no_repeated_transport_flag(self, command, "--mode")

    def test_isoflops_args_base_config_filters_runtime_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_isoflops_profiling(
                    args=types.SimpleNamespace(hypothesis=""),
                    base_config=base_config,
                    metric="val_loss",
                    target_flops_list=[100000],
                    modes=["smelt"],
                    n_seeds=1,
                )
            command = run_mock.call_args_list[0].args[0]
            self._assert_common_context_forwarded(command)
            self.assertEqual(_flag_value(command, "--mode"), "smelt")
            _assert_no_repeated_transport_flag(self, command, "--data")
            _assert_no_repeated_transport_flag(self, command, "--out")
            _assert_no_repeated_transport_flag(self, command, "--mode")

    def test_real_steps1_child_commands_pass_argparse_and_run(self):
        """真实执行 scaling 与 isoflops 生成的 --steps 1 子命令，必须 exit 0。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = _write_corpus(root / "corpus.txt")
            base_config = _run_like_config(root, data=str(corpus))
            config = _config_mapping()
            # 两份命令都通过 mock 捕获后真实执行，避免 runner 内部再跑多组。
            captured = []

            def _fake(cmd, **kwargs):
                captured.append(list(cmd))
                return _Completed(0)

            with (
                mock.patch("subprocess.run", side_effect=_fake),
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                run_scaling_experiment(
                    args=types.SimpleNamespace(hypothesis="", seeds=[1]),
                    base_config=base_config,
                    metric="val_loss",
                    experiment_configs={
                        "tiny": {
                            "reference_flops": 1000.0,
                            "modes": {"smelt": config},
                        }
                    },
                    n_seeds=1,
                    experiment_type="compute_matched",
                )
            scaling_command = captured[0]
            self._assert_common_context_forwarded(scaling_command)

            captured.clear()
            with (
                mock.patch("subprocess.run", side_effect=_fake),
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                run_isoflops_profiling(
                    args=types.SimpleNamespace(hypothesis=""),
                    base_config=base_config,
                    metric="val_loss",
                    target_flops_list=[100000],
                    modes=["smelt"],
                    n_seeds=1,
                )
            isoflops_command = captured[0]
            self._assert_common_context_forwarded(isoflops_command)

            for label, command in (
                ("scaling", scaling_command),
                ("isoflops", isoflops_command),
            ):
                with self.subTest(child=label):
                    self.assertEqual(_flag_value(command, "--steps"), "1")
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        cwd=str(REPO_ROOT),
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode,
                        0,
                        f"{label} 真实子命令失败；stderr tail:\n"
                        + "\n".join(result.stderr.strip().splitlines()[-8:]),
                    )
                    self.assertNotIn("unrecognized arguments", result.stderr)
                    self.assertNotIn("invalid choice", result.stderr)
                    self.assertNotIn("invalid int value", result.stderr)


class LoopDepthForwardingTests(unittest.TestCase):
    """T3-2：所有 runner 透传 loop_depth（以及 056 的 k1/k2 继承）。"""

    def test_053_multi_scale_forwards_loop_depth_and_k1k2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            args = types.SimpleNamespace(
                seeds=[1],
                steps=1,
                data=base_config["data"],
                hypothesis="",
                **{
                    key: value
                    for key, value in base_config.items()
                    if key not in ("data", "steps", "hypothesis")
                },
            )
            captured = []
            with (
                mock.patch(
                    "subprocess.run",
                    side_effect=lambda cmd, **kw: (captured.append(list(cmd)), _Completed(1))[1],
                ),
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                experiment.run_multi_scale_ablation(
                    args,
                    root / "multi",
                    scales=[
                        {"name": "tiny", "d_model": 16, "n_layers": 4, "n_experts": 4, "top_k": 2}
                    ],
                    ablation_modes=["A"],
                )
            command = captured[0]
            self.assertEqual(_flag_value(command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(command, "--k1"), "2")
            self.assertEqual(_flag_value(command, "--k2"), "2")
            # scale_config 的尺度参数仍生效，不能被 base_config 覆盖。
            self.assertEqual(_flag_value(command, "--n-experts"), "4")
            self.assertEqual(_flag_value(command, "--top-k"), "2")

    def test_054_random_init_forwards_loop_depth_and_k1k2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_random_initialization_control(
                    types.SimpleNamespace(hypothesis=""),
                    base_config,
                    "val_loss",
                    n_inits=1,
                )
            command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(command, "--k1"), "2")
            self.assertEqual(_flag_value(command, "--k2"), "2")

    def test_055_sensitivity_command_forwards_loop_depth_and_k1k2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            command = _build_sensitivity_command(base_config, 1, str(root / "sens"))
            self.assertEqual(_flag_value(command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(command, "--k1"), "2")
            self.assertEqual(_flag_value(command, "--k2"), "2")
            perturbed = dict(base_config, k1=4, k2=3)
            command2 = _build_sensitivity_command(perturbed, 1, str(root / "sens2"))
            self.assertEqual(_flag_value(command2, "--k1"), "4")
            self.assertEqual(_flag_value(command2, "--k2"), "3")
            self.assertEqual(_flag_value(command2, "--loop-depth"), "3")

    def test_056_extended_ablation_forwards_loop_depth_k1k2_unless_overridden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            run_spec = {"mode": "A", "balance_coef": 0.01, "seed": 1}
            command = build_experiment_command(run_spec, base_config, str(root / "ext"))
            self.assertEqual(_flag_value(command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(command, "--k1"), "2")
            self.assertEqual(_flag_value(command, "--k2"), "2")

            overridden = dict(run_spec, k1=1, k2=4)
            command2 = build_experiment_command(overridden, base_config, str(root / "ext2"))
            self.assertEqual(_flag_value(command2, "--k1"), "1")
            self.assertEqual(_flag_value(command2, "--k2"), "4")
            self.assertEqual(_flag_value(command2, "--loop-depth"), "3")

    def test_058_cross_dataset_forwards_loop_depth_and_k1k2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            base_config["ablation_modes"] = ["A"]
            captured = []
            with mock.patch(
                "subprocess.run",
                side_effect=lambda cmd, **kw: (captured.append(list(cmd)), _Completed(1))[1],
            ):
                run_ablation_on_dataset(
                    args=types.SimpleNamespace(hypothesis=""),
                    base_config=base_config,
                    dataset_name="d1",
                    dataset_path=base_config["data"],
                    ablation_modes=["A"],
                    n_seeds=1,
                )
            command = captured[0]
            self.assertEqual(_flag_value(command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(command, "--k1"), "2")
            self.assertEqual(_flag_value(command, "--k2"), "2")
            # balance_coef 是逐臂因子，不能被 base_config 的 0.01 覆盖。
            self.assertEqual(_flag_value(command, "--balance-coef"), "0.0")

    def test_057_scaling_and_isoflops_inherit_loop_depth_k1k2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_config = _run_like_config(root)
            # scaling config 缺 loop_depth/k1/k2：应从 base_config 继承。
            config = _config_mapping()
            del config["loop_depth"]
            del config["k1"]
            del config["k2"]
            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_scaling_experiment(
                    args=types.SimpleNamespace(hypothesis="", seeds=[1]),
                    base_config=base_config,
                    metric="val_loss",
                    experiment_configs={
                        "tiny": {
                            "reference_flops": 1000.0,
                            "modes": {"smelt": config},
                        }
                    },
                    n_seeds=1,
                    experiment_type="compute_matched",
                )
            scaling_command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(scaling_command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(scaling_command, "--k1"), "2")
            self.assertEqual(_flag_value(scaling_command, "--k2"), "2")

            with mock.patch("subprocess.run", return_value=_Completed(1)) as run_mock:
                run_isoflops_profiling(
                    args=types.SimpleNamespace(hypothesis=""),
                    base_config=base_config,
                    metric="val_loss",
                    target_flops_list=[100000],
                    modes=["smelt"],
                    n_seeds=1,
                )
            isoflops_command = run_mock.call_args_list[0].args[0]
            self.assertEqual(_flag_value(isoflops_command, "--loop-depth"), "3")
            self.assertEqual(_flag_value(isoflops_command, "--k1"), "2")
            self.assertEqual(_flag_value(isoflops_command, "--k2"), "2")


class ExtendedAblationDisclosureTests(unittest.TestCase):
    """T3-3：clamp/去重/空扩展因子显式披露。"""

    def _base(self, root: Path, **overrides):
        config = {
            "data": str(root / "corpus.txt"),
            "out": str(root / "out"),
            "steps": 1,
            "n_experts": 8,
            "top_k": 8,
            "k1": 8,
            "k2": 8,
            "d_model": 16,
            "n_heads": 2,
            "n_kv_heads": 2,
            "n_layers": 4,
            "expert_hidden": 8,
            "seq_len": 8,
            "balance_coef": 0.01,
            "mode": "A",
            "residual_scaling": "paper",
            "residual_scale": 1.0,
            "init_scheme": "name_hash",
        }
        config.update(overrides)
        return config

    def test_top_k_factor_clamp_and_dedup_disclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._base(Path(tmp))
            plan, disclosure = build_extended_ablation_plan_details(
                seeds=[1],
                base_config=base,
                ablation_modes=["A"],
                extended_factors=["top_k"],
            )
        # base top_k=8, n_experts=8: 16 被 clamp 成 8 后与 8 水平重复去重。
        self.assertEqual(len(plan), 8)
        self.assertEqual(disclosure["generated_factor_levels"]["top_k"], [4, 8, 16])
        self.assertTrue(disclosure["clamped_arms"])
        self.assertTrue(disclosure["dropped_duplicate_arms"])
        self.assertEqual(disclosure["n_requested_arms"], 12)
        self.assertEqual(disclosure["n_planned_arms"], 8)
        self.assertGreaterEqual(len(disclosure["clamped_arms"]), 4)
        self.assertGreaterEqual(len(disclosure["dropped_duplicate_arms"]), 4)
        for item in disclosure["dropped_duplicate_arms"]:
            self.assertEqual(item["effective_run_spec"].get("top_k", 8), 8)

    def test_empty_extended_factor_disclosed_in_plan_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = self._base(root, ablation_modes=["A"])
            plan, disclosure = build_extended_ablation_plan_details(
                seeds=[1],
                base_config=base,
                ablation_modes=["A"],
                extended_factors=["k1"],
            )
            self.assertEqual(len(plan), 4)  # 无可用水平时退回 base 2×2
            self.assertEqual(disclosure["empty_extended_factors"], ["k1"])
            self.assertEqual(disclosure["generated_factor_levels"]["k1"], [])

            args = types.SimpleNamespace(seeds=[1], hypothesis="")
            with (
                mock.patch("subprocess.run", return_value=_Completed(1)),
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                analysis = run_extended_ablation(
                    args,
                    root / "ext",
                    base,
                    extended_factors=["k1"],
                )
            self.assertIn("plan_disclosure", analysis)
            self.assertEqual(analysis["plan_disclosure"]["empty_extended_factors"], ["k1"])
            joined = " ".join(analysis["advisories"])
            self.assertIn("k1", joined)
            self.assertIn("没有任何可用水平", joined)

    def test_run_extended_ablation_reports_clamped_and_dropped_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = self._base(root, ablation_modes=["A"])
            args = types.SimpleNamespace(seeds=[1], hypothesis="")
            with (
                mock.patch("subprocess.run", return_value=_Completed(1)),
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                analysis = run_extended_ablation(
                    args,
                    root / "ext",
                    base,
                    extended_factors=["top_k"],
                )
            disclosure = analysis["plan_disclosure"]
            self.assertTrue(disclosure["clamped_arms"])
            self.assertTrue(disclosure["dropped_duplicate_arms"])
            joined = " ".join(analysis["advisories"])
            self.assertIn("clamp", joined)
            self.assertIn("去重丢弃", joined)

    def test_common_n_experts_plan_remains_valid_and_undisclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = self._base(root, n_experts=64, top_k=8, k1=8, k2=8)
            plan, disclosure = build_extended_ablation_plan(
                seeds=[1],
                base_config=base,
                ablation_modes=["A"],
                extended_factors=["n_experts"],
                return_details=True,
            )
        self.assertEqual(len(plan), 12)
        self.assertEqual(disclosure["clamped_arms"], [])
        self.assertEqual(disclosure["dropped_duplicate_arms"], [])
        self.assertEqual(disclosure["empty_extended_factors"], [])


class WindowPredictionIntervalTests(unittest.TestCase):
    """T3-4：new_seed_mean_prediction_interval_95 计入 sqrt(1+1/S)。"""

    def test_prediction_interval_width_includes_mean_estimation_error(self):
        per_seed = {
            1: [1.0, 2.0, 3.0, 4.0, 5.0],
            2: [2.0, 3.0, 4.0, 5.0, 6.0],
            3: [0.0, 1.0, 2.0, 3.0, 4.0],
        }
        components = _window_variance_components(per_seed)
        interval = components["new_seed_mean_prediction_interval_95"]
        seed_var = components["variance_components_single_observation"]["seed"]
        error_var = components["variance_components_single_observation"]["interaction"]
        seed_count = components["n_seeds"]
        window_count = components["n_windows"]
        critical = interval["t_critical"]
        base_sd = math.sqrt(seed_var + error_var / float(window_count))
        old_half_width = critical * base_sd
        corrected_half_width = critical * base_sd * math.sqrt(1.0 + 1.0 / float(seed_count))
        width = interval["high"] - interval["low"]
        self.assertAlmostEqual(width, 2.0 * corrected_half_width, places=9)
        self.assertGreater(width, 2.0 * old_half_width)
        self.assertIn("sqrt(1+1/S)", interval["note"])

    def test_too_few_seeds_does_not_emit_prediction_interval(self):
        components = _window_variance_components({1: [1.0, 2.0], 2: [2.0, 3.0]})
        self.assertNotIn("new_seed_mean_prediction_interval_95", components)


class ParetoR2Tests(unittest.TestCase):
    """T3-5：R² 在前沿拟合、全部有效点评估。"""

    def test_r_squared_uses_all_points_not_only_frontier(self):
        # 前沿为 0 (loss=1.0, flops=20) 与 1 (loss=2.0, flops=10)；
        # 点 2 (loss=1.0, flops=25) 被点 0 支配（同性能更高成本）。
        frontier_contrasts = [
            {"val_loss_at_common_step": 1.0, "flops_per_forward": 20.0},
            {"val_loss_at_common_step": 2.0, "flops_per_forward": 10.0},
            {"val_loss_at_common_step": 1.0, "flops_per_forward": 25.0},
        ]
        first = pareto_frontier_analysis(frontier_contrasts)
        self.assertEqual(first["pareto_indices"], [0, 1])
        self.assertEqual(first["r_squared_n_points"], 3)
        self.assertNotAlmostEqual(first["r_squared"], 1.0, places=6)
        self.assertEqual(
            first["r_squared_basis"],
            "frontier_linear_fit_evaluated_on_all_valid_points",
        )

        changed = [dict(item) for item in frontier_contrasts]
        changed[2]["val_loss_at_common_step"] = 1.2
        second = pareto_frontier_analysis(changed)
        self.assertEqual(second["pareto_indices"], [0, 1])
        self.assertNotAlmostEqual(
            first["r_squared"],
            second["r_squared"],
            places=9,
            msg="改变被支配点应改变按全部点计算的 R²",
        )
        # 旧实现只拟合 2 个前沿点，两个输入都会得到 1.0。
        self.assertLess(first["r_squared"], 1.0)
        self.assertLess(second["r_squared"], 1.0)

    def test_direct_r_squared_respects_all_points(self):
        base = _r_squared([1.0, 2.0], [10.0, 20.0], [1.0, 2.0, 2.5], [10.0, 20.0, 15.0])
        self.assertEqual(
            base, _r_squared([1.0, 2.0], [10.0, 20.0], [1.0, 2.0, 2.5], [10.0, 20.0, 15.0])
        )
        self.assertLess(base, 0.5)
        changed = _r_squared([1.0, 2.0], [10.0, 20.0], [1.0, 2.0, 2.2], [10.0, 20.0, 15.0])
        self.assertNotAlmostEqual(base, changed, places=9)

    def test_single_frontier_point_r_squared_zero(self):
        result = pareto_frontier_analysis(
            [
                {"val_loss_at_common_step": 1.0, "flops_per_forward": 50.0},
                {"val_loss_at_common_step": 2.0, "flops_per_forward": 100.0},
            ]
        )
        self.assertEqual(result["pareto_indices"], [0])
        self.assertEqual(result["r_squared"], 0.0)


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
    return types.SimpleNamespace(**values)


class EvalDesignRhoMinusOneTests(unittest.TestCase):
    """T3-6：rho=-1 在 CLI/schema/planner 统一为 [-1, 1]。"""

    def test_cli_accepts_minus_one_and_rejects_below(self):
        self.assertIsNone(evaluation_design_mode_error(_planner_args(eval_design_pilot_lag1=-1.0)))
        error = evaluation_design_mode_error(_planner_args(eval_design_pilot_lag1=-1.0001))
        self.assertIsNotNone(error)
        self.assertIn("必须落在", error)
        self.assertIn("[-1, 1]", error)

    def test_schema_and_planner_accept_minus_one(self):
        block = {
            "target_ci_width": 0.05,
            "pilot_window_sd_relative": 0.2,
            "pilot_lag1_autocorrelation": -1.0,
        }
        self.assertIsNone(evaluation_design_schema_error(block))
        plan = plan_evaluation_windows(100000, 128, 32, 0.05, 0.2, -1.0)
        self.assertTrue(plan["achievable"])
        self.assertEqual(plan["ci_inflation_at_required"], 1.0)

    def test_positive_target_width_still_strictly_positive(self):
        error = evaluation_design_mode_error(_planner_args(eval_design_target_ci_width=0.0))
        self.assertIsNotNone(error)
        self.assertIn("(> 0]", error)


if __name__ == "__main__":
    unittest.main()
