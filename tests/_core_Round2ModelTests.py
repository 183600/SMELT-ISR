"""Round 2 model/routing/scaling-law/CLI regression tests."""

from tests._core_support import *
from tests._core_support import _tiny_config

import subprocess
import sys
import types


class _Completed:
    def __init__(self, returncode=0, stderr=""):
        self.returncode = returncode
        self.stdout = ""
        self.stderr = stderr


class ModelRound2RoutingGuardTests(unittest.TestCase):
    def test_dense_mode_routing_interventions_is_skipped_without_forwarding(self):
        cfg = _tiny_config(
            mode="dense",
            d_model=16,
            n_heads=2,
            n_kv_heads=1,
            n_layers=4,
            n_experts=3,
            expert_hidden=8,
            seq_len=8,
        )
        model = experiment.LanguageModel(cfg)

        class _ExplodingDataset:
            def fixed_eval_batch(self, *args, **kwargs):
                raise AssertionError("dense 路由干预守卫不应读取评估批次")

        with mock.patch.object(
            experiment,
            "_intervention_eval",
            side_effect=AssertionError("dense 模式不应执行 E+2 次前向"),
        ) as intervention_eval:
            report = experiment.analyze_routing_interventions(
                model,
                _ExplodingDataset(),
                batch_size=2,
                batches=2,
                device=torch.device("cpu"),
                amp_dtype=None,
                seed=1,
            )

        intervention_eval.assert_not_called()
        self.assertFalse(report["applicable"])
        self.assertIn("dense", report["skipped"])
        self.assertEqual(report["batches_evaluated"], 0)
        self.assertEqual(report["interventions"], {"routing_shuffle": {}, "expert_drop": {}})
        self.assertNotIn("baseline", report)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            experiment.print_routing_interventions(report)
        self.assertIn("跳过", output.getvalue())

    def test_routing_intervention_comparison_ignores_skipped_reports(self):
        skipped_payload = {
            "mode": "dense",
            "applicable": False,
            "skipped": "dense 基线没有 MoE 路由，无 RQ4 干预对象",
            "batches_evaluated": 0,
            "interventions": {"routing_shuffle": {}, "expert_drop": {}},
        }
        report = experiment.routing_intervention_comparison_report(
            [
                {
                    "run": "dense_seed1",
                    "mode": "dense",
                    "seed": 1,
                    "routing_interventions": skipped_payload,
                }
            ]
        )
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "no_routing_interventions")


class ModelRound2CliOptionTests(unittest.TestCase):
    def _assert_clean_command(self, command):
        self.assertNotIn("--amp-dtype", command)
        self.assertNotIn("False", command)
        self.assertNotIn("True", command)
        self.assertIn("--device", command)
        self.assertEqual(command[command.index("--device") + 1], "cpu")
        # 训练入口统一假设门：子命令必须提供假设或显式跳过，
        # 否则真实运行会在参数解析后的假设检查处失败。
        self.assertTrue(
            "--hypothesis" in command or "--skip-hypothesis-check" in command,
            command,
        )

    def test_cli_option_serialization_handles_store_true_and_amp_dtype(self):
        command = []
        for key, value in (
            ("document_masks", False),
            ("document_masks", True),
            ("allow_tf32", None),
            ("allow_tf32", "false"),
            ("grad_checkpoint", "true"),
            ("compile", 0),
            ("amp_dtype", "torch.bfloat16"),
            ("device", "cpu"),
            ("n_kv_heads", 2),
        ):
            experiment._append_cli_option(command, key, value)
        self.assertEqual(
            command,
            [
                "--document-masks",
                "--grad-checkpoint",
                "--device",
                "cpu",
                "--n-kv-heads",
                "2",
            ],
        )

    def test_run_multi_scale_ablation_builds_parseable_child_options(self):
        args = types.SimpleNamespace(
            seeds=[1],
            data="/tmp/round2_corpus.txt",
            steps=2,
            batch_size=2,
            lr=0.001,
            warmup_steps=1,
            weight_decay=0.0,
            grad_clip=1.0,
            seq_len=8,
            n_heads=2,
            n_kv_heads=2,
            expert_hidden=8,
            k1=2,
            k2=2,
            residual_scale=1.0,
            residual_scaling="paper",
            document_masks=False,
            group_separator=None,
            eval_interval=1,
            eval_batches=1,
            early_stop_patience=0,
            early_stop_min_delta=0.0,
            amp_dtype="torch.bfloat16",
            device="cpu",
            allow_tf32=False,
            grad_checkpoint=False,
            compile=False,
            compare_metric="val_loss",
        )
        scales = [{"name": "tiny", "d_model": 16, "n_layers": 4, "n_experts": 4, "top_k": 2}]
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch("subprocess.run", return_value=_Completed()) as run_mock,
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                report = experiment.run_multi_scale_ablation(
                    args,
                    Path(tmp) / "multi_scale",
                    scales=scales,
                    ablation_modes=["A"],
                )
            self.assertIn("per_scale", report)
            commands = [call.args[0] for call in run_mock.call_args_list]
            self.assertEqual(len(commands), 4)
            for command in commands:
                self._assert_clean_command(command)
                self.assertNotIn("--document-masks", command)
                self.assertNotIn("--allow-tf32", command)
                self.assertNotIn("--grad-checkpoint", command)
                self.assertNotIn("--compile", command)
                self.assertIn("--d-model", command)
                self.assertEqual(command[command.index("--d-model") + 1], "16")

    def test_run_multi_scale_ablation_emits_enabled_switches_without_values(self):
        args = types.SimpleNamespace(
            seeds=[1],
            data="/tmp/round2_corpus.txt",
            steps=2,
            batch_size=2,
            lr=0.001,
            warmup_steps=1,
            weight_decay=0.0,
            grad_clip=1.0,
            seq_len=8,
            n_heads=2,
            n_kv_heads=2,
            expert_hidden=8,
            k1=2,
            k2=2,
            residual_scale=1.0,
            residual_scaling="paper",
            document_masks=True,
            group_separator=None,
            eval_interval=1,
            eval_batches=1,
            early_stop_patience=0,
            early_stop_min_delta=0.0,
            amp_dtype="torch.bfloat16",
            device="cpu",
            allow_tf32=True,
            grad_checkpoint=False,
            compile=True,
            compare_metric="val_loss",
        )
        scales = [{"name": "tiny", "d_model": 16, "n_layers": 4, "n_experts": 4, "top_k": 2}]
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch("subprocess.run", return_value=_Completed()) as run_mock,
                mock.patch.object(experiment, "compare_runs", return_value=[]),
            ):
                experiment.run_multi_scale_ablation(
                    args,
                    Path(tmp) / "multi_scale_true",
                    scales=scales,
                    ablation_modes=["A"],
                )
            commands = [call.args[0] for call in run_mock.call_args_list]
            self.assertTrue(commands)
            for command in commands:
                self._assert_clean_command(command)
                for flag in ("--document-masks", "--allow-tf32", "--compile"):
                    self.assertIn(flag, command)
                    self.assertNotIn("True", command)
                self.assertNotIn("--grad-checkpoint", command)

    def test_run_ablation_on_dataset_builds_parseable_child_options(self):
        base_config = {
            "out": "unused",
            "data": "/tmp/round2_corpus.txt",
            "steps": 2,
            "batch_size": 2,
            "lr": 0.001,
            "warmup_steps": 1,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "seq_len": 8,
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 4,
            "n_experts": 4,
            "expert_hidden": 8,
            "top_k": 2,
            "k1": 2,
            "k2": 2,
            "residual_scale": 1.0,
            "residual_scaling": "paper",
            "n_kv_heads": 2,
            "init_scheme": "name_hash",
            "dense_fnn_hidden": None,
            "document_masks": False,
            "group_separator": None,
            "eval_interval": 1,
            "eval_batches": 1,
            "early_stop_patience": 0,
            "early_stop_min_delta": 0.0,
            "amp_dtype": "torch.bfloat16",
            "device": "cpu",
            "allow_tf32": False,
            "grad_checkpoint": False,
            "compile": False,
            "balance_coef": 0.01,
        }
        with tempfile.TemporaryDirectory() as tmp:
            base_config["out"] = str(Path(tmp) / "cross_dataset")
            with mock.patch("subprocess.run", return_value=_Completed()) as run_mock:
                paths = experiment.run_ablation_on_dataset(
                    None,
                    base_config,
                    "ds1",
                    "/tmp/round2_corpus.txt",
                    ablation_modes=["A"],
                    n_seeds=1,
                )
            self.assertEqual(len(paths), 4)
            commands = [call.args[0] for call in run_mock.call_args_list]
            for command in commands:
                self._assert_clean_command(command)
                self.assertNotIn("--document-masks", command)
                self.assertNotIn("--allow-tf32", command)
                self.assertNotIn("--grad-checkpoint", command)
                self.assertNotIn("--compile", command)
                self.assertIn("--d-model", command)
                self.assertIn("--init-scheme", command)
                self.assertEqual(command[command.index("--init-scheme") + 1], "name_hash")
                self.assertNotIn("--dense-fnn-hidden", command)


class ModelRound2ScalingLawTests(unittest.TestCase):
    @staticmethod
    def _scales():
        return [
            {"name": "S1", "d_model": 16, "n_layers": 4, "n_experts": 4, "top_k": 2},
            {"name": "S2", "d_model": 32, "n_layers": 4, "n_experts": 4, "top_k": 2},
            {"name": "S3", "d_model": 64, "n_layers": 4, "n_experts": 4, "top_k": 2},
        ]

    def test_analyze_scaling_laws_recovers_log_log_power_law(self):
        scales = self._scales()
        compute = experiment._scale_compute_proxy(scales)
        per_scale = {}
        for scale in scales:
            name = scale["name"]
            value = 10.0 * (compute[name] ** -0.5)
            per_scale[name] = {
                "coverage": {"expected_delayed_modes": ["A"]},
                "mode_metric_means": {"A": value, "local_base": value},
            }
        laws = experiment.analyze_scaling_laws(per_scale, scales, metric="val_loss")
        for mode in ("A", "local_base"):
            law = laws[mode]
            self.assertTrue(law["available"])
            self.assertEqual(law["fit"], "log_log_power_law")
            self.assertFalse(law["higher_is_better"])
            self.assertAlmostEqual(law["scaling_exponent"], -0.5, places=9)
            self.assertAlmostEqual(law["r_squared"], 1.0, places=9)
            self.assertEqual(law["n_scales"], 3)
            self.assertEqual(law["skipped"], [])

    def test_fit_scaling_law_handles_negative_loss_improvement_effects(self):
        scales = self._scales()
        compute = experiment._scale_compute_proxy(scales)
        effects = {scale["name"]: -(compute[scale["name"]] ** 0.25) for scale in scales}
        report = experiment.fit_scaling_law(effects, scales, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertEqual(report["fit"], "log_log_power_law")
        self.assertEqual(report["effect_basis"], "abs(mean_effect)")
        self.assertAlmostEqual(report["scaling_exponent"], 0.25, places=9)
        self.assertAlmostEqual(report["r_squared"], 1.0, places=9)
        self.assertEqual(report["skipped"], [])
        for name in effects:
            point = report["points"][name]
            self.assertLess(point["effect"], 0.0)
            self.assertGreater(point["improvement"], 0.0)
            self.assertEqual(point["direction"], "improvement")

    def test_fit_scaling_law_records_skipped_reasons(self):
        scales = self._scales()
        report = experiment.fit_scaling_law(
            {"S1": -1.0, "S2": 0.0, "S3": 4.0, "missing": 2.0},
            scales,
            metric="val_loss",
        )
        self.assertFalse(report["available"])
        reasons = {item["reason"] for item in report["skipped"]}
        self.assertIn("zero_effect", reasons)
        self.assertIn("unknown_scale", reasons)

    def test_analyze_scaling_laws_records_nonpositive_metric_skips(self):
        scales = self._scales()
        compute = experiment._scale_compute_proxy(scales)
        per_scale = {
            "S1": {
                "coverage": {"expected_delayed_modes": ["A"]},
                "mode_metric_means": {"A": 10.0 * compute["S1"] ** -0.5},
            },
            "S2": {
                "coverage": {"expected_delayed_modes": ["A"]},
                "mode_metric_means": {"A": -2.0},
            },
            "S3": {
                "coverage": {"expected_delayed_modes": ["A"]},
                "mode_metric_means": {"A": 10.0 * compute["S3"] ** -0.5},
            },
        }
        laws = experiment.analyze_scaling_laws(per_scale, scales, metric="val_loss")
        # 2 个正点不足 3 个 -> 明确标不可用并记录非正点原因
        self.assertFalse(laws["A"]["available"])
        reasons = {item["reason"] for item in laws["A"]["skipped"]}
        self.assertIn("non_positive_metric_for_log_log", reasons)

        per_scale["S4"] = {
            "coverage": {"expected_delayed_modes": ["A"]},
            "mode_metric_means": {"A": 10.0 * (compute["S1"] * 4) ** -0.5},
        }
        scales4 = [
            *scales,
            {"name": "S4", "d_model": 128, "n_layers": 4, "n_experts": 4, "top_k": 2},
        ]
        compute4 = experiment._scale_compute_proxy(scales4)
        per_scale["S4"]["mode_metric_means"]["A"] = 10.0 * compute4["S4"] ** -0.5
        laws4 = experiment.analyze_scaling_laws(per_scale, scales4, metric="val_loss")
        self.assertTrue(laws4["A"]["available"])
        self.assertEqual(laws4["A"]["n_scales"], 3)
        self.assertAlmostEqual(laws4["A"]["scaling_exponent"], -0.5, places=9)
        skipped_reasons = {item["reason"] for item in laws4["A"]["skipped"]}
        self.assertIn("non_positive_metric_for_log_log", skipped_reasons)


class ModelRound2CliModeConflictTests(unittest.TestCase):
    def test_source_mode_rejects_repro_package_flags(self):
        args = types.SimpleNamespace(
            print_source_fingerprint=True,
            export_repro_package=["/tmp/some_run"],
            repro_package_format="zip",
            repro_package_out="reproducibility_package",
        )
        error = experiment.source_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("--export-repro-package", error)

        args_only_format = types.SimpleNamespace(
            print_source_fingerprint=True,
            repro_package_format="tar.gz",
            repro_package_out="reproducibility_package",
        )
        error_format = experiment.source_mode_error(args_only_format)
        self.assertIsNotNone(error_format)
        self.assertIn("--repro-package-format", error_format)

    def test_source_mode_alone_is_allowed(self):
        args = types.SimpleNamespace(print_source_fingerprint=True)
        self.assertIsNone(experiment.source_mode_error(args))

    def test_repro_package_mode_rejects_source_flags(self):
        normal = types.SimpleNamespace(
            export_repro_package=["/tmp/some_run"],
            repro_package_format="zip",
            repro_package_out="reproducibility_package",
        )
        self.assertIsNone(experiment.repro_package_mode_error(normal))
        for source_override in (
            {"print_source_fingerprint": True},
            {"check_source": "/tmp/run"},
        ):
            args = types.SimpleNamespace(
                export_repro_package=["/tmp/some_run"],
                repro_package_format="zip",
                repro_package_out="reproducibility_package",
                **source_override,
            )
            error = experiment.repro_package_mode_error(args)
            self.assertIsNotNone(error)
            self.assertTrue(
                "--print-source-fingerprint" in error or "--check-source" in error,
                error,
            )

    def test_cli_rejects_source_and_repro_package_together(self):
        repo_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [
                sys.executable,
                "experiment.py",
                "--print-source-fingerprint",
                "--export-repro-package",
                "/tmp/round2_no_such_run",
                "--repro-package-out",
                "/tmp/round2_no_such_out",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--export-repro-package", completed.stderr)


class ModelRound2MetricCategoryTests(unittest.TestCase):
    def test_metric_categories_use_real_curve_mean_metric_name(self):
        loss_based = experiment.METRIC_CATEGORIES["loss_based"]
        self.assertNotIn("_curve_mean_metric", loss_based)
        self.assertIn(experiment._CURVE_MEAN_METRIC, loss_based)
        self.assertEqual(experiment._CURVE_MEAN_METRIC, "val_loss_curve_mean_to_common_step")
