"""清洗消融套件（--suite-cleaning-ablation，2026-12-10 批次）的回归测试。

覆盖：
- 臂构造（坐标式单因子设计、参数受控、读取范围修饰符）；
- 运行计划（标签唯一、显式 CLI、mode/balance 受控、确定性）；
- 启动前校验（无清洗、kind 声明、预注册不适用）；
- 因子声明（变化开关 + 派生指纹，参数不进因子）；
- strip_sweep_args 扩展（extra_* 旗标剥离、默认行为不变）；
- 分析报告（臂摘要、计划内对比、Holm 家族、受控变量核对、
  失败/缺种子的处理）；
- 删除量回读（final 记录的 data_processing 段）；
- CLI 接线（argparse 校验、--plan-design 产出 cleaning_ablation 计划）。
"""

from tests._core_support import *
from tests._core_support import _load_experiment

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _suite_args(**overrides):
    values = {
        "seeds": [1, 2, 3],
        "mode": "B",
        "balance_coef": 0.01,
        "preregistration": None,
        "cleaning_ablation_kinds": None,
        "deduplicate_train_groups": True,
        "drop_train_shared_chunks": False,
        "drop_train_near_duplicate_groups": True,
        "near_duplicate_threshold": 0.9,
        "near_duplicate_shingle_bytes": 8,
        "clean_train_against_test": False,
        "drop_train_corrupt_groups": False,
        "drop_train_corrupt_bytes": False,
        "drop_train_degenerate_groups": False,
        "drop_train_degenerate_runs": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class CleaningAblationArmTests(unittest.TestCase):
    """坐标式单因子臂构造。"""

    def test_single_kind_arms_deduplicate_full(self):
        arms = experiment.cleaning_ablation_arm_configs(
            _suite_args(drop_train_near_duplicate_groups=False)
        )
        self.assertEqual([arm["arm"] for arm in arms], ["noclean", "full"])

    def test_multi_kind_arms_include_single_factor_arms(self):
        arms = experiment.cleaning_ablation_arm_configs(_suite_args())
        self.assertEqual(
            [arm["arm"] for arm in arms],
            ["noclean", "full", "dedup_only", "near_dup_only"],
        )

    def test_noclean_config_all_off_with_declared_params(self):
        arms = experiment.cleaning_ablation_arm_configs(_suite_args())
        noclean = arms[0]["cleaning"]
        for dest in experiment._CLEANING_KIND_BOOL_DESTS:
            self.assertFalse(noclean[dest])
        # 数值参数在所有臂保持声明值（协议受控），而不是回退默认。
        self.assertEqual(noclean["near_duplicate_threshold"], 0.9)
        self.assertEqual(noclean["near_duplicate_shingle_bytes"], 8)
        self.assertFalse(noclean["clean_train_against_test"])

    def test_full_config_matches_declaration(self):
        args = _suite_args(clean_train_against_test=True)
        arms = experiment.cleaning_ablation_arm_configs(args)
        full = arms[1]["cleaning"]
        self.assertTrue(full["deduplicate_train_groups"])
        self.assertTrue(full["drop_train_near_duplicate_groups"])
        self.assertTrue(full["clean_train_against_test"])
        self.assertEqual(full["near_duplicate_threshold"], 0.9)

    def test_single_kind_config_only_enables_that_kind(self):
        args = _suite_args(clean_train_against_test=True)
        arms = experiment.cleaning_ablation_arm_configs(args)
        by_arm = {arm["arm"]: arm["cleaning"] for arm in arms}
        dedup_only = by_arm["dedup_only"]
        self.assertTrue(dedup_only["deduplicate_train_groups"])
        self.assertFalse(dedup_only["drop_train_near_duplicate_groups"])
        # 跨 split 清洗的读取范围修饰符跟随声明。
        self.assertTrue(dedup_only["clean_train_against_test"])
        near_dup_only = by_arm["near_dup_only"]
        self.assertTrue(near_dup_only["drop_train_near_duplicate_groups"])
        self.assertTrue(near_dup_only["clean_train_against_test"])

    def test_scope_independent_kind_forces_scope_off(self):
        args = _suite_args(
            clean_train_against_test=True,
            drop_train_corrupt_groups=True,
            drop_train_degenerate_runs=True,
        )
        arms = experiment.cleaning_ablation_arm_configs(args)
        by_arm = {arm["arm"]: arm["cleaning"] for arm in arms}
        self.assertFalse(by_arm["corrupt_groups_only"]["clean_train_against_test"])
        self.assertFalse(by_arm["degenerate_runs_only"]["clean_train_against_test"])


class CleaningAblationPlanTests(unittest.TestCase):
    """运行计划：标签、显式 CLI 与确定性。"""

    def test_plan_labels_unique_and_crossed_with_seeds(self):
        plan = experiment.build_cleaning_ablation_plan(_suite_args())
        labels = [item["label"] for item in plan]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len(plan), 4 * 3)
        for arm_tag in ("noclean", "full", "dedup_only", "near_dup_only"):
            arm_labels = {f"{arm_tag}_seed{seed}" for seed in (1, 2, 3)}
            self.assertTrue(arm_labels.issubset(set(labels)))

    def test_plan_entries_carry_mode_and_balance(self):
        plan = experiment.build_cleaning_ablation_plan(_suite_args())
        for item in plan:
            self.assertEqual(item["mode"], "B")
            self.assertEqual(item["balance_coef"], 0.01)
            self.assertIn(item["seed"], (1, 2, 3))

    def test_extra_cli_rebuilds_cleaning_flags(self):
        plan = experiment.build_cleaning_ablation_plan(_suite_args())
        by_arm = {
            item["label"].rsplit("_seed", 1)[0]: item["extra_cli"]
            for item in plan
            if item["seed"] == 1
        }
        self.assertEqual(
            by_arm["noclean"],
            ["--near-duplicate-threshold", "0.9", "--near-duplicate-shingle-bytes", "8"],
        )
        self.assertEqual(
            by_arm["dedup_only"],
            [
                "--deduplicate-train-groups",
                "--near-duplicate-threshold",
                "0.9",
                "--near-duplicate-shingle-bytes",
                "8",
            ],
        )
        self.assertEqual(
            by_arm["full"],
            [
                "--deduplicate-train-groups",
                "--drop-train-near-duplicate-groups",
                "--near-duplicate-threshold",
                "0.9",
                "--near-duplicate-shingle-bytes",
                "8",
            ],
        )

    def test_extra_cli_scope_only_when_declared(self):
        plan = experiment.build_cleaning_ablation_plan(_suite_args(clean_train_against_test=True))
        by_arm = {item["cleaning_arm"]: item["extra_cli"] for item in plan if item["seed"] == 1}
        self.assertNotIn("--clean-train-against-test", by_arm["noclean"])
        self.assertIn("--clean-train-against-test", by_arm["dedup_only"])
        self.assertIn("--clean-train-against-test", by_arm["full"])

    def test_plan_is_deterministic(self):
        first = experiment.build_cleaning_ablation_plan(_suite_args())
        second = experiment.build_cleaning_ablation_plan(_suite_args())
        self.assertEqual(first, second)


class CleaningAblationCliErrorTests(unittest.TestCase):
    """启动前校验。"""

    def test_no_cleaning_enabled_is_rejected(self):
        message = experiment.cleaning_ablation_cli_error(
            _suite_args(
                deduplicate_train_groups=False,
                drop_train_near_duplicate_groups=False,
            )
        )
        self.assertIsNotNone(message)
        self.assertIn("至少启用一种训练集清洗", message)

    def test_unknown_kind_is_rejected(self):
        message = experiment.cleaning_ablation_cli_error(
            _suite_args(cleaning_ablation_kinds=["dedup", "bogus"])
        )
        self.assertIsNotNone(message)
        self.assertIn("bogus", message)

    def test_declared_kinds_must_cover_enabled(self):
        message = experiment.cleaning_ablation_cli_error(
            _suite_args(cleaning_ablation_kinds=["dedup"])
        )
        self.assertIsNotNone(message)
        self.assertIn("near_dup", message)

    def test_preregistration_is_refused(self):
        message = experiment.cleaning_ablation_cli_error(_suite_args(preregistration="prereg.json"))
        self.assertIsNotNone(message)
        self.assertIn("--preregistration", message)

    def test_valid_configuration_passes(self):
        self.assertIsNone(experiment.cleaning_ablation_cli_error(_suite_args()))


class CleaningAblationFactorKeysTests(unittest.TestCase):
    """因子声明：变化开关 + 派生指纹；参数不进因子。"""

    def test_factors_contain_varying_flags_and_derived_prints(self):
        factors = experiment.cleaning_ablation_factor_keys(_suite_args())
        self.assertIn("deduplicate_train_groups", factors)
        self.assertIn("drop_train_near_duplicate_groups", factors)
        self.assertIn("split_sha256", factors)
        self.assertIn("effective_train_sha256", factors)

    def test_near_duplicate_params_stay_controlled(self):
        factors = experiment.cleaning_ablation_factor_keys(_suite_args())
        self.assertNotIn("near_duplicate_threshold", factors)
        self.assertNotIn("near_duplicate_shingle_bytes", factors)

    def test_unchanged_kind_flags_are_not_factors(self):
        factors = experiment.cleaning_ablation_factor_keys(
            _suite_args(drop_train_corrupt_groups=False)
        )
        self.assertNotIn("drop_train_corrupt_groups", factors)

    def test_scope_in_factors_only_when_declared(self):
        self.assertNotIn(
            "clean_train_against_test",
            experiment.cleaning_ablation_factor_keys(_suite_args()),
        )
        self.assertIn(
            "clean_train_against_test",
            experiment.cleaning_ablation_factor_keys(_suite_args(clean_train_against_test=True)),
        )

    def test_factors_are_valid_factor_spec(self):
        factors = experiment.cleaning_ablation_factor_keys(_suite_args())
        parsed = experiment.parse_factor_spec(",".join(factors))
        self.assertEqual(parsed, factors)


class StripSweepArgsExtraFlagsTests(unittest.TestCase):
    """strip_sweep_args 的 extra_* 扩展与既有行为不变。"""

    def test_extra_bool_and_value_flags_are_stripped(self):
        argv = [
            "--data",
            "corpus.txt",
            "--deduplicate-train-groups",
            "--drop-train-near-duplicate-groups",
            "--near-duplicate-threshold",
            "0.9",
            "--near-duplicate-shingle-bytes=8",
            "--group-separator",
            "<|doc|>",
        ]
        stripped = experiment.strip_sweep_args(
            argv,
            extra_bool_flags=experiment._CLEANING_ABLATION_BOOL_FLAGS,
            extra_single_value_flags=experiment._CLEANING_ABLATION_VALUE_FLAGS,
        )
        self.assertEqual(
            stripped,
            ["--data", "corpus.txt", "--group-separator", "<|doc|>"],
        )

    def test_default_call_keeps_cleaning_flags(self):
        argv = ["--data", "corpus.txt", "--deduplicate-train-groups", "--seed", "1"]
        self.assertEqual(
            experiment.strip_sweep_args(argv),
            ["--data", "corpus.txt", "--deduplicate-train-groups"],
        )

    def test_standard_flags_unchanged(self):
        argv = [
            "--data",
            "corpus.txt",
            "--seeds",
            "1",
            "2",
            "--mode",
            "B",
            "--suite-ablation",
            "--steps",
            "10",
        ]
        self.assertEqual(
            experiment.strip_sweep_args(argv),
            ["--data", "corpus.txt", "--steps", "10"],
        )


class HolmAdjustTests(unittest.TestCase):
    def test_holm_step_down_monotone_family(self):
        adjusted = experiment._holm_adjust([0.01, 0.02, 0.04])
        self.assertEqual(adjusted, [0.03, 0.04, 0.04])

    def test_holm_caps_at_one(self):
        self.assertEqual(experiment._holm_adjust([0.9, 0.8]), [1.0, 1.0])

    def test_holm_empty_family(self):
        self.assertEqual(experiment._holm_adjust([]), [])


class _AnalysisBase(unittest.TestCase):
    """分析器测试的公共夹具：合成 rows 与计划。"""

    maxDiff = None

    @staticmethod
    def _base_protocol():
        # 与 COMPARISON_PROTOCOL_KEYS 逐键同值的合成协议：
        # 受控变量检查在缺记录键上会单独列出，这里全部显式提供。
        return {key: f"const-{key}" for key in experiment.COMPARISON_PROTOCOL_KEYS}

    def _rows_and_plan(
        self,
        seeds=(1, 2, 3),
        metric_values=None,
        protocol_override=None,
    ):
        args = _suite_args()
        plan = experiment.build_cleaning_ablation_plan(args)
        metric_values = metric_values or {}
        protocol_override = protocol_override or {}
        rows = []
        for item in plan:
            arm = item["cleaning_arm"]
            seed = item["seed"]
            protocol = self._base_protocol()
            protocol.update(dict(item["cleaning"]))
            protocol.update(protocol_override.get(item["label"], {}))
            rows.append(
                {
                    "run": item["label"],
                    "path": f"/tmp/nonexistent/{item['label']}",
                    "seed": seed,
                    "val_loss": metric_values.get(arm, {}).get(seed, 5.0),
                    "protocol": protocol,
                    "protocol_recorded_keys": sorted(protocol),
                }
            )
        return rows, plan, args


class CleaningAblationAnalysisTests(_AnalysisBase):
    def test_report_structure_and_contrasts(self):
        values = {
            "noclean": {1: 5.0, 2: 4.9, 3: 5.1},
            "dedup_only": {1: 5.0, 2: 4.9, 3: 5.1},
            "near_dup_only": {1: 4.8, 2: 4.8, 3: 4.9},
            "full": {1: 4.8, 2: 4.8, 3: 4.9},
        }
        rows, plan, args = self._rows_and_plan(metric_values=values)
        report = experiment.analyze_cleaning_ablation(rows, plan, args, metric="val_loss")
        self.assertEqual(report["schema"], "smelt-isr/cleaning-ablation/v1")
        self.assertEqual(report["enabled_kinds"], ["dedup", "near_dup"])
        self.assertEqual(
            sorted(report["arms"]),
            ["dedup_only", "full", "near_dup_only", "noclean"],
        )
        self.assertEqual(
            [contrast["name"] for contrast in report["contrasts"]],
            [
                "full_vs_noclean",
                "dedup_only_vs_noclean",
                "near_dup_only_vs_noclean",
            ],
        )
        full_contrast = report["contrasts"][0]
        self.assertAlmostEqual(full_contrast["mean_difference"], -0.16666666666666666)
        self.assertEqual(full_contrast["n_pairs"], 3)
        self.assertEqual(full_contrast["n_better"], 3)
        self.assertEqual(full_contrast["n_worse"], 0)
        self.assertIn("p_value_holm", full_contrast)
        self.assertIn("significant_holm", full_contrast)
        self.assertIn("wilcoxon", full_contrast)
        # dedup 臂与 noclean 完全相同：配对差值全零，t 检验退化。
        dedup_contrast = report["contrasts"][1]
        self.assertEqual(dedup_contrast["mean_difference"], 0.0)
        self.assertEqual(dedup_contrast["paired_t"]["p_value"], 1.0)

    def test_holm_family_covers_all_contrasts(self):
        rows, plan, args = self._rows_and_plan()
        report = experiment.analyze_cleaning_ablation(rows, plan, args, metric="val_loss")
        self.assertEqual(len(report["contrasts"]), 3)
        for contrast in report["contrasts"]:
            self.assertGreaterEqual(
                contrast["p_value_holm"],
                contrast["paired_t"]["p_value"],
            )

    def test_single_kind_full_arm_doubles_as_only_arm(self):
        args = _suite_args(drop_train_near_duplicate_groups=False)
        plan = experiment.build_cleaning_ablation_plan(args)
        rows = []
        protocol = self._base_protocol()
        protocol.update(dict(plan[0]["cleaning"]))
        for label, item in zip(
            ("noclean_seed1", "full_seed1", "noclean_seed2", "full_seed2"),
            plan,
            strict=False,
        ):
            row_protocol = dict(protocol)
            row_protocol.update(dict(item["cleaning"]))
            rows.append(
                {
                    "run": label,
                    "path": f"/tmp/nonexistent/{label}",
                    "seed": item["seed"],
                    "val_loss": 5.0 + 0.1 * item["seed"],
                    "protocol": row_protocol,
                    "protocol_recorded_keys": sorted(row_protocol),
                }
            )
        report = experiment.analyze_cleaning_ablation(rows, plan, args, metric="val_loss")
        names = [contrast["name"] for contrast in report["contrasts"]]
        # 只启用一种清洗：总效应与单因子效应是同一次对比，不重复
        # 计入 Holm 家族。
        self.assertEqual(names, ["dedup_only_vs_noclean"])
        self.assertEqual(len(report["arms"]), 2)

    def test_missing_seed_is_disclosed(self):
        rows, plan, args = self._rows_and_plan()
        rows = [row for row in rows if row["run"] != "full_seed3"]
        report = experiment.analyze_cleaning_ablation(rows, plan, args, metric="val_loss")
        full_contrast = report["contrasts"][0]
        self.assertEqual(full_contrast["n_pairs"], 2)
        self.assertIn(3, full_contrast["missing_seeds"])
        self.assertEqual(report["arms"]["full"]["n"], 2)

    def test_controlled_variable_violation_is_reported(self):
        rows, plan, args = self._rows_and_plan(
            protocol_override={
                "full_seed1": {"lr": 0.001},
                "full_seed2": {"lr": 0.002},
                "full_seed3": {"lr": 0.001},
                "noclean_seed1": {"lr": 0.001},
                "noclean_seed2": {"lr": 0.001},
                "noclean_seed3": {"lr": 0.001},
                "dedup_only_seed1": {"lr": 0.001},
                "dedup_only_seed2": {"lr": 0.001},
                "dedup_only_seed3": {"lr": 0.001},
                "near_dup_only_seed1": {"lr": 0.001},
                "near_dup_only_seed2": {"lr": 0.001},
                "near_dup_only_seed3": {"lr": 0.001},
            }
        )
        report = experiment.analyze_cleaning_ablation(rows, plan, args, metric="val_loss")
        self.assertFalse(report["controlled_variables"]["ok"])
        violated = {violation["key"] for violation in report["controlled_variables"]["violations"]}
        self.assertIn("lr", violated)

    def test_deletion_section_present_per_arm(self):
        rows, plan, args = self._rows_and_plan()
        report = experiment.analyze_cleaning_ablation(rows, plan, args, metric="val_loss")
        for entry in report["arms"].values():
            self.assertIn("deletion", entry)
            self.assertEqual(entry["deletion"]["n_runs"], 3)
            self.assertEqual(entry["deletion"]["n_available"], 0)


class CleaningDeletionRecordTests(unittest.TestCase):
    """删除量回读：final 记录的 data_processing 段。"""

    def test_reads_dropped_bytes_from_final_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            record = {
                "step": "final",
                "data_processing": {
                    "cleaning_kinds": ["dedup"],
                    "dropped_train_bytes": 80,
                    "effective_train_bytes": 600,
                    "retained_train_fraction": 0.88,
                    "dropped_bytes_by_reason": {
                        "dedup": 80,
                        "near_dup": 40,
                    },
                },
            }
            (run_dir / "metrics.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            payload = experiment._cleaning_deletion_record(str(run_dir))
            self.assertTrue(payload["available"])
            self.assertEqual(payload["dropped_train_bytes"], 80)
            self.assertEqual(payload["effective_train_bytes"], 600)
            self.assertEqual(payload["dropped_bytes_by_reason"], {"dedup": 80, "near_dup": 40})

    def test_missing_run_directory_is_unavailable(self):
        payload = experiment._cleaning_deletion_record("/tmp/definitely-missing-run-dir")
        self.assertFalse(payload["available"])
        self.assertIsNone(payload["dropped_train_bytes"])

    def test_final_record_without_processing_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "metrics.jsonl").write_text(
                json.dumps({"step": "final"}) + "\n", encoding="utf-8"
            )
            payload = experiment._cleaning_deletion_record(str(run_dir))
            self.assertFalse(payload["available"])


class CleaningAblationCliWiringTests(unittest.TestCase):
    """argparse 接线：互斥、必填与 --plan-design 产出。"""

    maxDiff = None

    @classmethod
    def _run_cli(cls, *tokens):
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(
            [sys.executable, "experiment.py", *tokens],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_help_exposes_new_flags(self):
        result = self._run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--suite-cleaning-ablation", result.stdout)
        self.assertIn("--cleaning-ablation-kinds", result.stdout)

    def test_suite_requires_cleaning(self):
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--seeds",
            "1",
            "2",
            "3",
            "--suite-cleaning-ablation",
            "--plan-design",
            "--skip-hypothesis-check",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("至少启用一种训练集清洗", result.stderr)

    def test_kinds_flag_requires_suite(self):
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--cleaning-ablation-kinds",
            "dedup",
            "--plan-design",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--cleaning-ablation-kinds", result.stderr)

    def test_suite_requires_seeds(self):
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--suite-cleaning-ablation",
            "--deduplicate-train-groups",
            "--group-separator",
            "<|doc|>",
            "--skip-hypothesis-check",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--seeds", result.stderr)

    def test_suite_exclusive_with_other_suites(self):
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--seeds",
            "1",
            "2",
            "3",
            "--suite-ablation",
            "--ablation-mechanism-controls",
            "--suite-cleaning-ablation",
            "--deduplicate-train-groups",
            "--group-separator",
            "<|doc|>",
            "--skip-hypothesis-check",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("只能同时使用一个", result.stderr)

    def test_suite_refuses_preregistration(self):
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--seeds",
            "1",
            "2",
            "3",
            "--suite-cleaning-ablation",
            "--deduplicate-train-groups",
            "--group-separator",
            "<|doc|>",
            "--preregistration",
            "preregistration.example.json",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--preregistration", result.stderr)

    def test_suite_rejects_compare_factors_override(self):
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--seeds",
            "1",
            "2",
            "3",
            "--suite-cleaning-ablation",
            "--deduplicate-train-groups",
            "--group-separator",
            "<|doc|>",
            "--compare-factors",
            "mode,seed",
            "--plan-design",
            "--skip-hypothesis-check",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--compare-factors", result.stderr)

    def test_plan_design_writes_cleaning_ablation_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan"
            corpus = Path(tmp) / "corpus.txt"
            docs = [
                b"alpha beta gamma delta epsilon",
                b"alpha beta gamma delta epsilon",
                b"one two three four five six seven",
                b"completely different content here now",
            ]
            corpus.write_bytes(b"\n<|doc|>\n".join(docs))
            result = self._run_cli(
                "--data",
                str(corpus),
                "--out",
                str(out),
                "--seeds",
                "1",
                "2",
                "3",
                "--suite-cleaning-ablation",
                "--deduplicate-train-groups",
                "--drop-train-near-duplicate-groups",
                "--near-duplicate-threshold",
                "0.9",
                "--group-separator",
                "<|doc|>",
                "--mode",
                "B",
                "--steps",
                "10",
                "--plan-design",
                "--skip-hypothesis-check",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan_path = out / "design_plan.json"
            self.assertTrue(plan_path.is_file())
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["kind"], "cleaning_ablation")
            self.assertEqual(payload["planned_runs"], 12)
            labels = {run["label"] for run in payload["runs"]}
            self.assertEqual(len(labels), 12)
            first = payload["runs"][0]
            self.assertIn("cleaning_arm", first)
            self.assertIn("cleaning", first)
            self.assertIn("extra_cli", first)
            # 近重复参数在所有臂显式同值（受控），清洗开关逐臂重建。
            self.assertIn("--near-duplicate-threshold", first["extra_cli"])

    def test_suite_refuses_underpowered_seeds(self):
        # --plan-design 豁免最低种子数；正式运行入口不豁免。
        result = self._run_cli(
            "--data",
            "corpus.txt",
            "--out",
            "runs/x",
            "--seeds",
            "1",
            "2",
            "--suite-cleaning-ablation",
            "--deduplicate-train-groups",
            "--group-separator",
            "<|doc|>",
            "--skip-hypothesis-check",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("至少需要 3", result.stderr)
