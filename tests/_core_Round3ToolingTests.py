"""Round 3 CLI / 工具链 / 复现包修复回归测试（task-12）。

覆盖第三轮审计 T5-1..T5-9 与 mainflow 侧 T6-1/T6-2/T6-4：

- T5-1：复现包归档实际包含 ``source_tree.tar``，``package_meta`` 如实披露
  包含状态与 SHA-256（git 不可用时不得声称包含）；
- T5-2：resume 在计算 ``paper_fidelity`` 之前恢复 ``batch_size``，不重复写
  ``--batch-size`` 的续跑不再被记为 ``protocol_batch_256=false``；
- T5-3：``--suite-ablation`` 不再被 CLI 硬门拒绝（文档中的 opt-in 语义），
  缺机制对照臂时仍由报告层把延迟合并归因判为 blocked；
- T5-4/T5-7/AR(1)：文档中的 ``experiment.py`` 命令可执行、``loop_depth``
  上限 16 的文档口径、``--eval-design-pilot-lag1`` 的 AR(1) 新语义；
- T5-5：``--export-repro-package`` 坏输入退出 2 且无 traceback，缺
  ``config.json`` 的空目录不再产出零证据归档；
- T5-6：``strip_sweep_args`` 识别 argparse 无歧义缩写（如 ``--suite-mod``、
  ``--ablation-mod``、``--allow-underp``）；
- T5-8：只读入口（源码指纹/清单/审计/环境核对/复现包）拒绝
  ``--paper-protocol`` / ``--paper-arch``，``--paper-cell`` 行为不变；
- T5-9：``scripts/analyze_selection.py`` 对非列表/损坏 contrasts 写出
  「不可用」报告而不是 TypeError；
- T6-1：mainflow 按统一身份键去重 ``contrasts + reference_contrasts``，
  扩展分析不重复计入同一对比并在报告披露跳过数量；
- T6-4：``--data-methodology-audit`` 触发的负对照也被覆盖审计记为 applied；
- T6-2：mainflow 设置/恢复 ``args.equivalence_margin_explicit``（命令行显式、
  预注册补齐、resume 恢复），避免默认 0.01 被当成预注册声明。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from scripts import analyze_selection, check_doc_references
from tests._core_support import _load_experiment

experiment = _load_experiment()
_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLI_DOC = _REPO_ROOT / "docs" / "cli_reference.md"
_CONFIG_DEFAULTS_DOC = _REPO_ROOT / "docs" / "config_defaults.md"
_DESIGN_NOTES_DOC = _REPO_ROOT / "docs" / "design_notes.md"
_DECISION_TREE_DOC = _REPO_ROOT / "docs" / "experiment_decision_tree.md"
_ABLATION_GUIDE_DOC = _REPO_ROOT / "docs" / "comparative_ablation_guide.md"
_REPRO_DOC = _REPO_ROOT / "docs" / "reproducibility" / "index.md"
_MAINFLOW_DIR = _REPO_ROOT / "exp" / "mainflow"

mainflow_part_000 = importlib.import_module("exp.mainflow.part_000")


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    """在进程内跑一次 experiment.main()，返回 (exit_code, stdout, stderr)。"""
    stdout, stderr = io.StringIO(), io.StringIO()
    old_argv = sys.argv
    sys.argv = ["experiment.py", *argv]
    code = 0
    try:
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                experiment.main()
            except SystemExit as exc:
                if isinstance(exc.code, int):
                    code = exc.code
                elif exc.code is None:
                    code = 0
                else:
                    code = 1
    finally:
        sys.argv = old_argv
    return code, stdout.getvalue(), stderr.getvalue()


def _write_repro_run_dir(root: Path, name: str = "smelt_seed42") -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    config = {
        "hypothesis": "延迟合并降低验证损失",
        "research_question": "RQ1",
        "run_metadata": {
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "script_sha256": "a" * 64,
            "source_tree_sha256": "b" * 64,
            "git_commit": "c" * 40,
            "command": "python experiment.py --mode B --seeds 42",
        },
        "environment": {
            "schema": "smelt-isr/environment/v1",
            "environment_id": "d" * 64,
            "file": "environment.json",
            "file_sha256": "e" * 64,
        },
        "data": {
            "sha256": "f" * 64,
            "split_policy": "contiguous",
            "val_fraction": 0.05,
            "test_fraction": 0.05,
        },
        "comparison_protocol_sha256": "g" * 64,
        "preregistration": {
            "study_id": "smelt-isr-rq1",
            "file_sha256": "h" * 64,
            "frozen_commit": "c" * 40,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        '{"step": 1, "val_loss": 1.2}\n{"step": 2, "val_loss": 1.1}\n',
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps({"schema": "smelt-isr/environment/v1", "environment_id": "d" * 64}),
        encoding="utf-8",
    )
    return run_dir


def _write_compare_run(
    root: Path,
    mode: str,
    seed: int,
    base: float,
    slope: float,
) -> Path:
    """构造可被 --compare 读取的最小运行目录（3 个种子保证配对统计可算）。"""
    run_dir = root / f"{mode}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "config": {"mode": mode, "seq_len": 16},
        "args": {"mode": mode, "seed": seed, "lr": 1e-3, "steps": 100},
        "comparison_protocol": {"comparison_family": "neural", "mode": mode},
        "n_params": 1000,
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    records = [
        {
            "step": float(step),
            "val_loss": 3.0 + base + slope * (seed - 1) + 0.004 * seed * seed + 0.01 * step / 10.0,
        }
        for step in (10, 20, 30, 40, 50)
    ]
    final_val = 2.5 + base + slope * (seed - 1) + 0.004 * seed * seed
    records.append(
        {
            "step": "final",
            "val_loss": final_val,
            "seed": seed,
            "selected_model": "best_val",
            "numerical_integrity_ok": True,
        }
    )
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _compare_run_dirs(root: Path) -> list[str]:
    return [
        str(_write_compare_run(root, mode, seed, base, slope))
        for mode, base, slope in (("A", 0.0, 0.02), ("B", -0.20, -0.03))
        for seed in (41, 42, 43)
    ]


def _tiny_training_argv(out_dir: Path, *extra: str) -> list[str]:
    return [
        "--data",
        str(_REPO_ROOT / "corpus.txt"),
        "--mode",
        "B",
        "--seq-len",
        "8",
        "--d-model",
        "32",
        "--n-layers",
        "4",
        "--n-experts",
        "4",
        "--top-k",
        "2",
        "--eval-interval",
        "1",
        "--eval-batches",
        "1",
        "--save-interval",
        "1",
        "--seed",
        "42",
        "--lr",
        "0.001",
        "--warmup-steps",
        "1",
        "--allow-data-leakage",
        "--torch-threads",
        "1",
        "--skip-hypothesis-check",
        "--skip-sanity-check",
        "--skip-efficiency",
        "--skip-routing-analysis",
        "--bad-cases",
        "0",
        "--out",
        str(out_dir),
        *extra,
    ]


class ReproPackageRound3Tests(unittest.TestCase):
    """T5-1 / T5-5：source_tree.tar 实际入包并在 meta 如实披露；坏输入拒绝。"""

    def test_git_archive_is_included_and_hashed_when_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_repro_run_dir(root)
            out_dir = root / "out"
            payload = b"fake-source-tree-tar-bytes"

            def fake_archive(dest: Path) -> bool:
                dest.write_bytes(payload)
                return True

            with mock.patch.object(experiment, "_git_archive_into", side_effect=fake_archive):
                archive = experiment.export_reproducibility_package([run_dir], out_dir)

            names = experiment.list_package_contents(archive)
            self.assertIn("source_tree.tar", names)
            with zipfile.ZipFile(archive) as zipf:
                meta = json.loads(zipf.read("package_meta.json"))
                archived = zipf.read("source_tree.tar")
            self.assertEqual(archived, payload)
            self.assertIs(meta["git_available"], True)
            self.assertIs(meta["git_archive_included"], True)
            self.assertEqual(meta["source_tree_tar_name"], "source_tree.tar")
            self.assertEqual(
                meta["source_tree_tar_sha256"],
                hashlib.sha256(payload).hexdigest(),
            )

    def test_unavailable_git_archive_is_disclosed_not_claimed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_repro_run_dir(root)
            out_dir = root / "out"
            with mock.patch.object(experiment, "_git_archive_into", return_value=False):
                archive = experiment.export_reproducibility_package([run_dir], out_dir)

            names = experiment.list_package_contents(archive)
            self.assertNotIn("source_tree.tar", names)
            with zipfile.ZipFile(archive) as zipf:
                meta = json.loads(zipf.read("package_meta.json"))
            self.assertIs(meta["git_available"], False)
            self.assertIs(meta["git_archive_included"], False)
            self.assertIsNone(meta["source_tree_tar_sha256"])
            self.assertIsNone(meta["source_tree_tar_name"])

    def test_real_export_meta_matches_archive_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_repro_run_dir(root)
            archive = experiment.export_reproducibility_package([run_dir], root / "out")
            names = experiment.list_package_contents(archive)
            with zipfile.ZipFile(archive) as zipf:
                meta = json.loads(zipf.read("package_meta.json"))
                tar_member = zipf.read("source_tree.tar") if "source_tree.tar" in names else None
            self.assertEqual("source_tree.tar" in names, bool(meta["git_archive_included"]))
            self.assertEqual(meta["git_available"], meta["git_archive_included"])
            if meta["git_archive_included"]:
                self.assertEqual(
                    meta["source_tree_tar_sha256"],
                    hashlib.sha256(tar_member).hexdigest(),
                )
            else:
                self.assertIsNone(meta["source_tree_tar_sha256"])

    def test_export_rejects_missing_config_or_empty_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(ValueError) as empty_error:
                experiment.export_reproducibility_package([empty], root / "out")
            self.assertIn("config.json", str(empty_error.exception))

            corrupt = root / "corrupt"
            corrupt.mkdir()
            (corrupt / "config.json").write_text("not-json", encoding="utf-8")
            with self.assertRaises(ValueError) as corrupt_error:
                experiment.export_reproducibility_package([corrupt], root / "out2")
            self.assertIn("config.json", str(corrupt_error.exception))

            with self.assertRaises(ValueError) as missing_error:
                experiment.export_reproducibility_package([root / "missing"], root / "out3")
            self.assertIn("运行目录不存在", str(missing_error.exception))

    def test_cli_bad_export_input_exits_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = root / "empty"
            empty.mkdir()
            cases = (
                (root / "no_such_dir", root / "out_missing"),
                (empty, root / "out_empty"),
            )
            for run_dir, out_dir in cases:
                with self.subTest(run_dir=run_dir.name):
                    code, _stdout, stderr = _run_main(
                        [
                            "--export-repro-package",
                            str(run_dir),
                            "--repro-package-out",
                            str(out_dir),
                        ]
                    )
                    self.assertEqual(code, 2)
                    self.assertIn("--export-repro-package 失败", stderr)
                    self.assertNotIn("Traceback", stderr)
                    self.assertFalse(out_dir.exists())


class ReadOnlyGuardPaperFlagTests(unittest.TestCase):
    """T5-8：只读入口互斥清单补上 --paper-protocol / --paper-arch。"""

    def test_mode_error_functions_reject_paper_protocol_and_arch(self):
        cases = (
            (
                "source",
                experiment.source_mode_error,
                argparse.Namespace(print_source_fingerprint=True),
            ),
            (
                "manifest",
                experiment.manifest_mode_error,
                argparse.Namespace(write_manifest="runs/x"),
            ),
            (
                "audit",
                experiment.audit_mode_error,
                argparse.Namespace(audit_run="runs/x"),
            ),
            (
                "environment",
                experiment.environment_mode_error,
                argparse.Namespace(check_environment="runs/x"),
            ),
            (
                "repro",
                experiment.repro_package_mode_error,
                argparse.Namespace(export_repro_package=["runs/x"]),
            ),
        )
        for name, check, namespace in cases:
            for attribute, value, flag in (
                ("paper_protocol", True, "--paper-protocol"),
                ("paper_arch", "smelt", "--paper-arch"),
                ("paper_cell", "200M:95", "--paper-cell"),
            ):
                with self.subTest(entry=name, flag=flag):
                    setattr(namespace, attribute, value)
                    error = check(namespace)
                    self.assertIsNotNone(error)
                    self.assertIn(flag, error)
                    delattr(namespace, attribute)

    def test_source_fingerprint_cli_rejects_paper_flags(self):
        for flag in (
            ["--paper-protocol"],
            ["--paper-arch", "smelt"],
            ["--paper-cell", "200M:95"],
        ):
            with self.subTest(flag=flag):
                code, stdout, stderr = _run_main(["--print-source-fingerprint", *flag])
                self.assertEqual(code, 2)
                self.assertIn(flag[0], stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertNotIn('"sha256"', stdout)


class SweepArgAbbreviationTests(unittest.TestCase):
    """T5-6：sweep 子进程参数剥离与 argparse 缩写口径一致。"""

    def test_unambiguous_abbreviations_are_stripped(self):
        stripped = experiment.strip_sweep_args(
            [
                "--data",
                "corpus.txt",
                "--suite-mod",
                "smelt",
                "--seeds",
                "1",
                "2",
                "--ablation-mod",
                "A",
                "B",
                "--allow-underp",
                "--steps",
                "10",
            ]
        )
        self.assertEqual(stripped, ["--data", "corpus.txt", "--steps", "10"])

    def test_equals_form_abbreviation_is_stripped(self):
        self.assertEqual(
            experiment.strip_sweep_args(
                ["--data", "corpus.txt", "--suite-mod=smelt", "--steps", "10"]
            ),
            ["--data", "corpus.txt", "--steps", "10"],
        )

    def test_ambiguous_prefix_is_not_stripped(self):
        argv = ["--data", "corpus.txt", "--se", "1", "2", "--steps", "10"]
        self.assertEqual(experiment.strip_sweep_args(argv), argv)

    def test_parser_option_strings_drive_abbreviation_resolution(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--data")
        parser.add_argument("--steps", type=int)
        parser.add_argument("--suite-modes", nargs="+")
        parser.add_argument("--ablation-modes", nargs="+")
        parser.add_argument("--allow-underpowered", action="store_true")
        argv = [
            "--data",
            "corpus.txt",
            "--suite-mod",
            "A",
            "B",
            "--allow-underp",
            "--steps",
            "10",
        ]
        self.assertEqual(
            experiment.strip_sweep_args(argv, parser=parser),
            ["--data", "corpus.txt", "--steps", "10"],
        )
        # 全量选项表里缩写有歧义时不得剥离（argparse 本身会拒绝该缩写）。
        ambiguous = ["--data", "corpus.txt", "--suite-mod", "A", "--steps", "10"]
        self.assertEqual(
            experiment.strip_sweep_args(
                ambiguous,
                option_strings=(
                    "--data",
                    "--steps",
                    "--suite-modes",
                    "--suite-modes-extra",
                ),
            ),
            ambiguous,
        )


class SuiteAblationOptInTests(unittest.TestCase):
    """T5-3：--suite-ablation 不再被 CLI 拒绝；报告层仍阻断机制归因。"""

    def test_plan_design_runs_without_mechanism_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ablation"
            code, stdout, stderr = _run_main(
                [
                    "--data",
                    str(_REPO_ROOT / "corpus.txt"),
                    "--out",
                    str(out_dir),
                    "--seeds",
                    "42",
                    "43",
                    "44",
                    "--suite-ablation",
                    "--ablation-modes",
                    "A",
                    "B",
                    "--hypothesis",
                    "各设计各自有用",
                    "--rq",
                    "RQ1",
                    "--plan-design",
                    "--steps",
                    "20",
                ]
            )
            self.assertEqual(code, 0, stderr[-2000:])
            self.assertIn("[ablation] [warn]", stdout)
            self.assertIn("--ablation-mechanism-controls", stdout)
            self.assertNotIn("error:", stderr)
            plan_path = out_dir / "design_plan.json"
            self.assertTrue(plan_path.is_file())
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            runs = plan["runs"]
            self.assertEqual(len(runs), 18)
            self.assertEqual({run["mode"] for run in runs}, {"A", "B", "local_base"})

    def test_missing_mechanism_controls_blocks_report_attribution(self):
        rows = []
        for mode in ("local_base", "A", "B"):
            for balance in (0.0, 0.01):
                for seed in (41, 42, 43, 44):
                    rows.append(
                        {
                            "run": f"{mode}_{balance}_{seed}",
                            "mode": mode,
                            "balance_coef": balance,
                            "seed": seed,
                            "val_loss": 1.0 + 0.001 * seed,
                        }
                    )
        aggregates = experiment.aggregate_runs(rows, ["mode", "balance_coef"])
        mechanism = experiment.mechanism_control_report(
            aggregates,
            ["mode", "balance_coef"],
            "val_loss",
        )
        self.assertEqual(mechanism["schemes"]["A"]["status"], "missing_control")
        self.assertEqual(mechanism["schemes"]["B"]["status"], "missing_control")

        def effect(name: str) -> dict:
            return {
                "effect_name": name,
                "delayed_mode": "A",
                "claim": "supports_component",
                "mean_effect": -0.2,
                "p_value_holm": 0.01,
                "significant": True,
                "equivalent": False,
                "n_pairs": 6,
                "fragility": {"verdict": "stable"},
                "attrition_bounds": {"verdict": "complete_cases"},
            }

        factorial = {
            "applicable": True,
            "metric": "val_loss",
            "effects": [
                effect("delayed_merge_main"),
                effect("delayed_merge_at_balance_off"),
                effect("delayed_merge_at_balance_on"),
            ],
            "incomplete_designs": [],
            "confounded_designs": [],
            "controlled_variables_ok": True,
        }
        coverage = {
            "expected_delayed_modes": ["A"],
            "project_delayed_modes": ["A"],
            "common_step_sensitivity": {"applicable": False},
        }
        verdicts = experiment.ablation_component_verdicts(
            factorial,
            coverage,
            mechanism=mechanism,
        )
        component = next(
            item for item in verdicts["components"] if item["component"] == "delayed_merge_A"
        )
        self.assertEqual(component["status"], "blocked")
        self.assertTrue(any("单因素机制对照" in reason for reason in component["reasons"]))
        self.assertTrue(any("单因素机制对照" in blocker for blocker in verdicts["blockers"]))


class DocAndLoopDepthConsistencyTests(unittest.TestCase):
    """T5-4 / T5-7 / AR(1)：文档命令可执行、loop_depth 上限 16、AR(1) 口径一致。"""

    def test_loop_depth_cap_is_sixteen_and_docs_agree(self):
        self.assertEqual(experiment._MAX_LOOP_DEPTH, 16)
        valid = experiment.Config(
            mode="smelt",
            loop_depth=16,
            seq_len=16,
            d_model=32,
            n_heads=2,
            n_kv_heads=2,
            n_layers=4,
            n_experts=4,
            expert_hidden=8,
            top_k=2,
        )
        valid.validate()
        with self.assertRaises(ValueError):
            experiment.Config(
                mode="smelt",
                loop_depth=17,
                seq_len=16,
                d_model=32,
                n_heads=2,
                n_kv_heads=2,
                n_layers=4,
                n_experts=4,
                expert_hidden=8,
                top_k=2,
            )

        config_doc = _CONFIG_DEFAULTS_DOC.read_text(encoding="utf-8")
        self.assertIn("上限 16", config_doc)
        self.assertNotIn("上限 8", config_doc)
        for path, phrase in (
            (_ABLATION_GUIDE_DOC, "可改，上限 16"),
            (_DESIGN_NOTES_DOC, "上限 16"),
            (_DECISION_TREE_DOC, "上限 16"),
            (_DECISION_TREE_DOC, "消融可扫 1..16"),
        ):
            text = path.read_text(encoding="utf-8")
            self.assertIn(phrase, text, path)
            self.assertNotIn("上限 8", text, path)

    def test_doc_commands_and_wording_are_valid(self):
        repro_doc = _REPRO_DOC.read_text(encoding="utf-8")
        self.assertNotIn("--allow-tf32 false", repro_doc)
        self.assertNotIn("--cpu-threads", repro_doc)
        self.assertIn("--torch-threads 32", repro_doc)
        self.assertIn("--repro-package-out reproducibility_package\n", repro_doc)
        self.assertNotIn("--repro-package-out reproducibility_package.zip", repro_doc)

        tree_doc = _DECISION_TREE_DOC.read_text(encoding="utf-8")
        self.assertNotIn("--routing-intervention-modes", tree_doc)
        self.assertIn("--routing-interventions", tree_doc)

        cli_doc = _CLI_DOC.read_text(encoding="utf-8")
        guide_doc = _ABLATION_GUIDE_DOC.read_text(encoding="utf-8")
        self.assertIn("显式 opt-in", cli_doc)
        self.assertIn("缺省时套件仍运行但报告把机制归因判为", cli_doc)
        self.assertIn("CLI 不会因为缺少它而拒绝", guide_doc)
        self.assertIn("报告级硬门", guide_doc)

        # AR(1)：设计层对任何 0<rho<1 折算并披露实际膨胀因子；0.3 仅是
        # 分析层提示阈值。旧的「低于 0.3 时按无调整规划」不得残留。
        lag1_row = next(
            line for line in cli_doc.splitlines() if line.startswith("| `--eval-design-pilot-lag1`")
        )
        self.assertIn("0<ρ̂1<1", lag1_row)
        self.assertNotIn("低于 0.3 时按无调整规划", lag1_row)
        mainflow_text = (_MAINFLOW_DIR / "part_000.py").read_text(encoding="utf-8")
        self.assertNotIn("低于 0.3 时按无调整规划", mainflow_text)
        self.assertIn("设计层对任何 0<ρ̂1<1", mainflow_text)

    def test_doc_references_gate_passes(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = check_doc_references.main(["--root", str(_REPO_ROOT)])
        self.assertEqual(code, 0, stderr.getvalue())


class AnalyzeSelectionMalformedTests(unittest.TestCase):
    """T5-9：结构损坏的 contrasts/reference 不得抛 TypeError。"""

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        old_argv = sys.argv
        sys.argv = ["analyze_selection.py", *argv]
        try:
            with (
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = analyze_selection.main()
        finally:
            sys.argv = old_argv
        return code, stdout.getvalue(), stderr.getvalue()

    def test_malformed_contrast_containers_degrade_to_unavailable_report(self):
        cases = (
            {"contrasts": 5},
            {"reference_contrasts": "bad", "contrasts": [1, "x", {"baseline": "A"}]},
            {"contrasts": {"a": 1}, "reference_contrasts": None},
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, payload in enumerate(cases):
                with self.subTest(index=index):
                    source = root / f"bad_{index}.json"
                    source.write_text(json.dumps(payload), encoding="utf-8")
                    out = root / f"bad_{index}.out.json"
                    code, _stdout, stderr = self._run(
                        [
                            "--from-json",
                            str(source),
                            "--out",
                            str(out),
                            "--n-permutations",
                            "100",
                        ]
                    )
                    self.assertEqual(code, 0, stderr)
                    self.assertNotIn("Traceback", stderr)
                    self.assertTrue(out.is_file())
                    result = json.loads(out.read_text(encoding="utf-8"))
                    self.assertIs(result["report"]["available"], False)
                    self.assertIn("reason", result["report"])

    def test_missing_or_corrupt_input_still_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_code, _stdout, missing_stderr = self._run(
                ["--from-json", str(root / "missing.json")]
            )
            self.assertEqual(missing_code, 2)
            self.assertIn("找不到输入文件", missing_stderr)

            corrupt = root / "corrupt.json"
            corrupt.write_text("{not json", encoding="utf-8")
            corrupt_code, _stdout, corrupt_stderr = self._run(["--from-json", str(corrupt)])
            self.assertEqual(corrupt_code, 2)
            self.assertIn("无法解析为 JSON", corrupt_stderr)


class CompareDedupAndCoverageTests(unittest.TestCase):
    """T6-1 / T6-4：重复对比去重披露；data-methodology-audit 的负对照计入覆盖。"""

    def test_compare_baseline_overlap_is_deduped_and_coverage_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = _compare_run_dirs(root)
            report_path = root / "report.json"
            code, stdout, stderr = _run_main(
                [
                    "--compare",
                    *dirs,
                    "--compare-factors",
                    "mode",
                    "--compare-baseline",
                    "A",
                    "--compare-report",
                    str(report_path),
                    "--meta-analysis",
                    "--data-methodology-audit",
                    "--negative-control-permutations",
                    "100",
                    "--skip-hypothesis-check",
                ]
            )
            self.assertEqual(code, 0, stderr[-2000:])
            report = json.loads(report_path.read_text(encoding="utf-8"))

            dedup = report["contrast_deduplication"]
            self.assertEqual(dedup["n_contrasts_input"], 2)
            self.assertEqual(dedup["n_contrasts_unique"], 1)
            self.assertEqual(dedup["n_duplicates_skipped"], 1)
            self.assertEqual(len(dedup["duplicates_skipped"]), 1)
            skipped = dedup["duplicates_skipped"][0]
            self.assertEqual(skipped["family"], "baseline")
            self.assertEqual(skipped["kept_family"], "single_factor")
            self.assertIn("[contrast-dedup]", stdout)

            # 与分析流程的 family_overlap 诊断同口径。
            overlap = report.get("family_overlap") or {}
            self.assertEqual(overlap.get("n_duplicate_contrasts_skipped"), 1)
            self.assertIs(overlap.get("reconciled"), True)

            # 唯一对比数=1：元分析不可用（k=1），不得 k=2 重复计入。
            meta = report["meta_analysis"]
            self.assertIs(meta.get("available"), False)
            self.assertIn("至少需要 2 个套件", str(meta.get("reason")))
            self.assertEqual(meta.get("k"), 1)

            # 扩展分析（负对照）只看到去重后的 1 个对比。
            negative = report["negative_controls"]
            self.assertIs(negative.get("available"), True)
            self.assertEqual(negative.get("n_contrasts_checked"), 1)

            coverage = report["analysis_plan_coverage"]
            self.assertIs(
                coverage["enabled_extensions"]["negative_controls"],
                True,
            )
            dimension = next(
                item for item in coverage["dimensions"] if item.get("key") == "negative_controls"
            )
            self.assertEqual(dimension["status"], "applied")
            self.assertNotIn("没有负对照", str(dimension.get("message")))
            self.assertNotIn("[MISSING/minor] 负对照与置换零分布", stdout)

    def test_compare_without_overlap_or_audit_keeps_expected_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = _compare_run_dirs(root)
            report_path = root / "report.json"
            code, _stdout, stderr = _run_main(
                [
                    "--compare",
                    *dirs,
                    "--compare-factors",
                    "mode",
                    "--compare-report",
                    str(report_path),
                    "--skip-hypothesis-check",
                ]
            )
            self.assertEqual(code, 0, stderr[-2000:])
            report = json.loads(report_path.read_text(encoding="utf-8"))
            dedup = report["contrast_deduplication"]
            self.assertEqual(dedup["n_contrasts_input"], 1)
            self.assertEqual(dedup["n_duplicates_skipped"], 0)
            self.assertEqual(dedup["duplicates_skipped"], [])
            self.assertNotIn("negative_controls", report)
            coverage = report["analysis_plan_coverage"]
            self.assertIs(
                coverage["enabled_extensions"]["negative_controls"],
                False,
            )
            dimension = next(
                item for item in coverage["dimensions"] if item.get("key") == "negative_controls"
            )
            self.assertEqual(dimension["status"], "missing")
            self.assertIn("没有负对照", str(dimension.get("message")))


class EquivalenceMarginExplicitTests(unittest.TestCase):
    """T6-2：mainflow 的 args.equivalence_margin_explicit 接口与 resume 恢复。"""

    @classmethod
    def setUpClass(cls):
        cls._default_margin = experiment._DEFAULT_EQUIVALENCE_MARGIN
        mainflow_part_000._DEFAULT_EQUIVALENCE_MARGIN = cls._default_margin
        mainflow_part_000.deduplicate_family_members = experiment.deduplicate_family_members

    def test_early_flag_follows_explicit_cli_with_abbreviations(self):
        base = [
            "--data",
            str(_REPO_ROOT / "corpus.txt"),
            "--mode",
            "B",
            "--skip-hypothesis-check",
            "--steps",
            "1",
        ]
        for extra, expected in (
            ([], False),
            (["--equivalence-margin", "0.01"], True),
            (["--equivalence-marg", "0.02"], True),
            (["--equivalence-m", "0.03"], True),
        ):
            with self.subTest(extra=extra):
                captured: dict[str, object] = {}

                def fake_source_mode_error(args, captured=captured):
                    captured["flag"] = args.equivalence_margin_explicit
                    return "stop-after-early-flag"

                with mock.patch.object(
                    experiment,
                    "source_mode_error",
                    fake_source_mode_error,
                ):
                    code, _stdout, stderr = _run_main([*base, *extra])
                self.assertEqual(code, 2)
                self.assertIn("stop-after-early-flag", stderr)
                self.assertIs(captured["flag"], expected)

    def test_preregistration_applied_margin_sets_flag(self):
        for applied, expected in (
            (["equivalence_margin"], True),
            (["power.equivalence_margin"], True),
            (["min_effect", "equivalence_margin"], True),
            (["min_effect"], False),
            ([], False),
        ):
            with self.subTest(applied=applied), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                prereg_file = root / "prereg.json"
                prereg_file.write_text("{}", encoding="utf-8")
                captured: dict[str, object] = {}

                def fake_load(_path):
                    return (
                        {
                            "frozen_commit": "deadbeef",
                            "study_id": "test-study",
                            "seeds": [42],
                        },
                        "sha",
                    )

                def fake_apply(_args, _payload, _applied=applied, **_kwargs):
                    return list(_applied), None

                def fake_record(*args, _captured=captured, **kwargs):
                    args_obj = args[4] if len(args) > 4 else kwargs.get("args")
                    _captured["flag"] = args_obj.equivalence_margin_explicit
                    raise SystemExit(0)

                with (
                    mock.patch.object(experiment, "load_preregistration", fake_load),
                    mock.patch.object(experiment, "preregistration_apply", fake_apply),
                    mock.patch.object(experiment, "preregistration_record", fake_record),
                ):
                    code, _stdout, stderr = _run_main(
                        [
                            "--data",
                            str(_REPO_ROOT / "corpus.txt"),
                            "--mode",
                            "B",
                            "--out",
                            str(root / "out"),
                            "--preregistration",
                            str(prereg_file),
                            "--skip-hypothesis-check",
                            "--steps",
                            "1",
                        ]
                    )
                self.assertEqual(code, 0, stderr[-1000:])
                self.assertIs(captured["flag"], expected)

    def test_restore_helper_from_saved_args_and_config(self):
        def namespace(*, margin: float = 0.01, explicit: bool = False):
            return argparse.Namespace(
                equivalence_margin=margin,
                equivalence_margin_explicit=explicit,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) 检查点 args 里的显式标记直接恢复。
            args = namespace()
            mainflow_part_000._restore_equivalence_margin_explicit(
                args,
                {"equivalence_margin_explicit": True, "equivalence_margin": 0.01},
                root,
            )
            self.assertIs(args.equivalence_margin_explicit, True)

            # 2) 旧检查点无非默认等价界（0.02）→ 视为显式声明。
            args = namespace()
            mainflow_part_000._restore_equivalence_margin_explicit(
                args,
                {"equivalence_margin": 0.02},
                root,
            )
            self.assertIs(args.equivalence_margin_explicit, True)

            # 3) 旧检查点只有默认 0.01 且无 config → 保持默认（不冒充声明）。
            args = namespace()
            mainflow_part_000._restore_equivalence_margin_explicit(
                args,
                {"equivalence_margin": 0.01},
                root,
            )
            self.assertIs(args.equivalence_margin_explicit, False)

            # 4) 当前命令行显式 True 不得被旧检查点 False 降级。
            args = namespace(explicit=True)
            mainflow_part_000._restore_equivalence_margin_explicit(
                args,
                {"equivalence_margin_explicit": False, "equivalence_margin": 0.01},
                root,
            )
            self.assertIs(args.equivalence_margin_explicit, True)

            config_cases = (
                ({"args": {"equivalence_margin_explicit": True}}, True),
                (
                    {"hypothesis_preregistration": {"equivalence_margin_explicit": True}},
                    True,
                ),
                (
                    {"hypothesis_preregistration": {"equivalence_margin": 0.02}},
                    True,
                ),
                (
                    {"preregistration": {"applied_fields": ["power.equivalence_margin"]}},
                    True,
                ),
                (
                    {
                        "args": {"equivalence_margin_explicit": False},
                        "hypothesis_preregistration": {"equivalence_margin": 0.01},
                    },
                    False,
                ),
            )
            for payload, expected in config_cases:
                with self.subTest(payload=payload):
                    (root / "config.json").write_text(
                        json.dumps(payload),
                        encoding="utf-8",
                    )
                    args = namespace()
                    mainflow_part_000._restore_equivalence_margin_explicit(
                        args,
                        {},
                        root,
                    )
                    self.assertIs(args.equivalence_margin_explicit, expected)

    def test_saved_margin_declared_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIs(
                mainflow_part_000._saved_equivalence_margin_was_declared(
                    {"equivalence_margin_explicit": True, "equivalence_margin": 0.01},
                    root,
                ),
                True,
            )
            # 新版检查点明确记录 False 时以检查点为准，不回退到旧 config。
            self.assertIs(
                mainflow_part_000._saved_equivalence_margin_was_declared(
                    {"equivalence_margin_explicit": False, "equivalence_margin": 0.02},
                    root,
                ),
                False,
            )
            self.assertIs(
                mainflow_part_000._saved_equivalence_margin_was_declared(
                    {"equivalence_margin": 0.02},
                    root,
                ),
                True,
            )
            self.assertIs(
                mainflow_part_000._saved_equivalence_margin_was_declared(
                    {"equivalence_margin": 0.01},
                    root,
                ),
                False,
            )
            (root / "config.json").write_text(
                json.dumps({"hypothesis_preregistration": {"equivalence_margin_explicit": True}}),
                encoding="utf-8",
            )
            self.assertIs(
                mainflow_part_000._saved_equivalence_margin_was_declared({}, root),
                True,
            )

    def test_equivalence_margin_explicit_from_applied_helper(self):
        self.assertIs(
            mainflow_part_000._equivalence_margin_explicit_from_applied(["equivalence_margin"]),
            True,
        )
        self.assertIs(
            mainflow_part_000._equivalence_margin_explicit_from_applied(
                ["power.equivalence_margin"]
            ),
            True,
        )
        self.assertIs(
            mainflow_part_000._equivalence_margin_explicit_from_applied(["min_effect"]),
            False,
        )
        self.assertIs(
            mainflow_part_000._equivalence_margin_explicit_from_applied(None, True),
            True,
        )


class ResumeBatchAndMarginEndToEndTests(unittest.TestCase):
    """T5-2 + T6-2 端到端：续跑恢复 batch 与等价界显式标记。"""

    def test_resume_batch_size_ordering_and_margin_declaration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            # 初始运行：batch=256，等价界仅 argparse 默认 0.01（未声明）。
            code, _stdout, stderr = _run_main(
                _tiny_training_argv(
                    out_dir,
                    "--batch-size",
                    "256",
                    "--steps",
                    "1",
                )
            )
            self.assertEqual(code, 0, stderr[-2000:])
            initial = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(initial["args"]["batch_size"], 256)
            self.assertIs(initial["args"]["equivalence_margin_explicit"], False)
            initial_prereg = initial["hypothesis_preregistration"]
            self.assertIs(initial_prereg["equivalence_margin_explicit"], False)
            self.assertIsNone(initial_prereg["equivalence_margin"])
            self.assertEqual(initial_prereg["equivalence_margin_source"], "default")

            # 续跑 1：不重复写 --batch-size，但显式声明新等价界 0.02。
            # 原运行的 0.01 只是默认值：不得把旧默认恢复进来，也不得把
            # 它记成预注册声明；batch 仍必须按检查点恢复为 256。
            code, stdout, stderr = _run_main(
                _tiny_training_argv(
                    out_dir,
                    "--steps",
                    "1",
                    "--resume",
                    str(out_dir / "last.pt"),
                    "--equivalence-margin",
                    "0.02",
                )
            )
            self.assertEqual(code, 0, stderr[-2000:])
            self.assertIn("resume restored batch_size 32 -> 256", stdout)
            self.assertIn("[equiv] [warn]", stdout)
            self.assertNotIn("resume restored equivalence_margin", stdout)
            resumed = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed["args"]["batch_size"], 256)
            self.assertEqual(resumed["comparison_protocol"]["batch_size"], 256)
            self.assertEqual(resumed["training_trace"]["batch_size"], 256)
            fidelity = resumed["paper_fidelity"]
            self.assertIs(fidelity["protocol_checks"]["protocol_batch_256"], True)
            self.assertNotIn("protocol_batch_256", fidelity["deviations"])
            self.assertIs(resumed["args"]["equivalence_margin_explicit"], True)
            self.assertEqual(resumed["args"]["equivalence_margin"], 0.02)
            resumed_prereg = resumed["hypothesis_preregistration"]
            self.assertIs(resumed_prereg["equivalence_margin_explicit"], True)
            self.assertEqual(resumed_prereg["equivalence_margin"], 0.02)
            self.assertEqual(resumed_prereg["equivalence_margin_source"], "explicit")

            # 续跑 2：不再传 --batch-size / --equivalence-margin；显式声明
            # 的 0.02 必须从检查点恢复（不被默认 0.01 覆盖）。
            code, stdout, stderr = _run_main(
                _tiny_training_argv(
                    out_dir,
                    "--steps",
                    "1",
                    "--resume",
                    str(out_dir / "last.pt"),
                )
            )
            self.assertEqual(code, 0, stderr[-2000:])
            self.assertIn("resume restored batch_size 32 -> 256", stdout)
            self.assertIn("resume restored equivalence_margin 0.01 -> 0.02", stdout)
            final = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(final["args"]["batch_size"], 256)
            self.assertIs(final["args"]["equivalence_margin_explicit"], True)
            self.assertEqual(final["args"]["equivalence_margin"], 0.02)
            final_prereg = final["hypothesis_preregistration"]
            self.assertIs(final_prereg["equivalence_margin_explicit"], True)
            self.assertEqual(final_prereg["equivalence_margin"], 0.02)
            self.assertIs(final["paper_fidelity"]["protocol_checks"]["protocol_batch_256"], True)


if __name__ == "__main__":
    unittest.main()
