"""Round 4 CLI / 工具链修复回归测试（T5 发现 1-5）。

覆盖第四轮审计 T5 的确认缺陷：

- `--pcurve` 必须配合 `--compare`，`--pcurve-holm` 必须配合 `--pcurve`；
  同类缺口 `--sequential-boundary`、`--negative-control-permutations`、
  `--bayesian-prior-scale` 不得在缺少触发开关时静默失效；
- 只读/归档/核对入口全局互斥：audit / environment / manifest /
  gen-preregistration / source-fingerprint 与 export-repro-package 等
  组合时必须在任何入口执行前 exit 2，不得先执行一个再静默忽略另一个；
- 复现包生成的 `reproduce_analysis.py` 中 `--check-environment` 示例
  必须带必填运行目录参数；
- `docs/json_schemas.md §3` 顶层字段表与实际 comparison_analysis.json
  结构一致（去掉已漂移为顶层不存在的字段，标注正确路径）。
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from exp import _helpers
from tests._core_support import _load_experiment

experiment = _load_experiment()
_REPO_ROOT = Path(__file__).resolve().parents[1]
_JSON_SCHEMAS_DOC = _REPO_ROOT / "docs" / "json_schemas.md"
_CORPUS = _REPO_ROOT / "corpus.txt"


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


def _write_run_dir(root: Path, name: str = "smelt_seed42") -> Path:
    """构造最小运行目录（供只读入口/复现包测试使用）。"""
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "config_schema": "smelt-isr/run-config/v1",
        "config": {"mode": "B", "seq_len": 16},
        "args": {"mode": "B", "seed": 42},
        "run_metadata": {
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "script_sha256": "a" * 64,
            "source_tree_sha256": "b" * 64,
            "git_commit": "c" * 40,
            "command": "python experiment.py --mode B --seed 42",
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
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        '{"step": 1, "val_loss": 1.2}\n{"step": "final", "val_loss": 1.1}\n',
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps({"schema": "smelt-isr/environment/v1", "environment_id": "d" * 64}),
        encoding="utf-8",
    )
    return run_dir


class ExtensionDependencyTests(unittest.TestCase):
    """发现 1：--compare 扩展参数缺少依赖校验。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls._root = Path(cls._tmp.name)
        cls._runs = _compare_run_dirs(cls._root / "runs")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_pcurve_holm_alone_is_rejected(self) -> None:
        code, _stdout, stderr = _run_main(["--compare", *self._runs, "--pcurve-holm"])
        self.assertEqual(code, 2)
        self.assertIn("--pcurve", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_pcurve_without_compare_is_rejected_before_training(self) -> None:
        out_dir = self._root / "pcurve_train_out"
        code, _stdout, stderr = _run_main(
            [
                "--data",
                str(self._root / "no_such_corpus.txt"),
                "--out",
                str(out_dir),
                "--pcurve",
                "--skip-hypothesis-check",
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("--compare", stderr)
        self.assertNotIn("Traceback", stderr)
        self.assertFalse(out_dir.exists())

    def test_sequential_boundary_requires_sequential_testing(self) -> None:
        code, _stdout, stderr = _run_main(
            ["--compare", *self._runs, "--sequential-boundary", "pocock"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--sequential-testing", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_negative_control_permutations_require_trigger(self) -> None:
        code, _stdout, stderr = _run_main(
            ["--compare", *self._runs, "--negative-control-permutations", "50"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--negative-controls", stderr)
        self.assertIn("--data-methodology-audit", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_bayesian_prior_scale_requires_bayesian(self) -> None:
        code, _stdout, stderr = _run_main(
            ["--compare", *self._runs, "--bayesian-prior-scale", "0.3"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--bayesian", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_valid_extension_combination_still_runs(self) -> None:
        report_path = self._root / "valid_extensions.json"
        code, stdout, stderr = _run_main(
            [
                "--compare",
                *self._runs,
                "--pcurve",
                "--pcurve-holm",
                "--sequential-testing",
                "--sequential-boundary",
                "pocock",
                "--negative-controls",
                "--negative-control-permutations",
                "50",
                "--bayesian",
                "--bayesian-prior-scale",
                "0.3",
                "--compare-report",
                str(report_path),
            ]
        )
        self.assertEqual(code, 0, stderr[-2000:])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("pcurve", report)
        self.assertIn("sequential_analysis", report)
        self.assertIn("negative_controls", report)
        self.assertIn("bayesian_analysis", report)
        self.assertEqual(report["pcurve"].get("use_holm_corrected"), True)
        self.assertEqual(report["sequential_analysis"].get("boundary"), "pocock")
        self.assertIn("[p-curve]", stdout)

    def test_permutations_allowed_with_data_methodology_audit(self) -> None:
        report_path = self._root / "negative_controls_methodology.json"
        code, _stdout, stderr = _run_main(
            [
                "--compare",
                *self._runs,
                "--data-methodology-audit",
                "--negative-control-permutations",
                "50",
                "--compare-report",
                str(report_path),
            ]
        )
        self.assertEqual(code, 0, stderr[-2000:])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("negative_controls", report)


class ReadOnlyEntryMutexTests(unittest.TestCase):
    """发现 2：只读/归档入口互斥（此前先执行的入口会静默忽略后者）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._run = _write_run_dir(self._root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assert_rejected(self, argv: list[str], *expected: str) -> str:
        code, _stdout, stderr = _run_main(argv)
        self.assertEqual(code, 2, stderr[-2000:])
        self.assertNotIn("Traceback", stderr)
        for token in expected:
            self.assertIn(token, stderr)
        return stderr

    def test_audit_and_export_repro_package_rejected(self) -> None:
        pkg = self._root / "pkg_audit_export"
        self._assert_rejected(
            [
                "--audit-run",
                str(self._run),
                "--export-repro-package",
                str(self._run),
                "--repro-package-out",
                str(pkg),
            ],
            "--audit-run",
            "--export-repro-package",
            "不能同时使用",
        )
        self.assertFalse((pkg / "reproducibility_package.zip").exists())

    def test_environment_and_export_repro_package_rejected(self) -> None:
        pkg = self._root / "pkg_env_export"
        self._assert_rejected(
            [
                "--check-environment",
                str(self._run),
                "--export-repro-package",
                str(self._run),
                "--repro-package-out",
                str(pkg),
            ],
            "--check-environment",
            "--export-repro-package",
            "不能同时使用",
        )
        self.assertFalse((pkg / "reproducibility_package.zip").exists())

    def test_manifest_and_export_repro_package_rejected(self) -> None:
        pkg = self._root / "pkg_manifest_export"
        self._assert_rejected(
            [
                "--write-manifest",
                str(self._run),
                "--export-repro-package",
                str(self._run),
                "--repro-package-out",
                str(pkg),
            ],
            "--write-manifest",
            "--export-repro-package",
            "不能同时使用",
        )
        self.assertFalse((self._run / "artifact_manifest.json").exists())
        self.assertFalse((pkg / "reproducibility_package.zip").exists())

    def test_generation_and_audit_or_export_conflict(self) -> None:
        template = self._root / "prereg_template.json"
        self._assert_rejected(
            [
                "--gen-preregistration",
                str(template),
                "--audit-run",
                str(self._run),
                "--data",
                str(_CORPUS),
            ],
            "--gen-preregistration",
            "--audit-run",
            "不能同时使用",
        )
        self.assertFalse(template.exists())

        template2 = self._root / "prereg_template2.json"
        pkg = self._root / "pkg_export_genprereg"
        self._assert_rejected(
            [
                "--export-repro-package",
                str(self._run),
                "--repro-package-out",
                str(pkg),
                "--gen-preregistration",
                str(template2),
                "--data",
                str(_CORPUS),
            ],
            "--export-repro-package",
            "--gen-preregistration",
            "不能同时使用",
        )
        self.assertFalse(template2.exists())
        self.assertFalse((pkg / "reproducibility_package.zip").exists())

    def test_export_repro_package_rejects_training_parameters(self) -> None:
        out_dir = self._root / "should_not_be_created"
        self._assert_rejected(
            [
                "--export-repro-package",
                str(self._run),
                "--repro-package-out",
                str(self._root / "pkg_export_out"),
                "--out",
                str(out_dir),
            ],
            "--export-repro-package",
            "--out",
        )
        self.assertFalse(out_dir.exists())

        self._assert_rejected(
            [
                "--export-repro-package",
                str(self._run),
                "--repro-package-out",
                str(self._root / "pkg_export_data"),
                "--data",
                str(_CORPUS),
            ],
            "--export-repro-package",
            "--data",
        )

    def test_source_fingerprint_and_write_data_manifest_conflict(self) -> None:
        manifest_path = self._root / "data_manifest.json"
        self._assert_rejected(
            [
                "--print-source-fingerprint",
                "--write-data-manifest",
                str(manifest_path),
            ],
            "--print-source-fingerprint",
            "--write-data-manifest",
            "不能同时使用",
        )
        self.assertFalse(manifest_path.exists())

    def test_mode_error_helpers_include_readonly_entries(self) -> None:
        import argparse

        export_args = ["/tmp/run"]
        self.assertIn(
            "--export-repro-package",
            experiment.manifest_mode_error(
                argparse.Namespace(write_manifest="run", export_repro_package=export_args)
            ),
        )
        self.assertIn(
            "--export-repro-package",
            experiment.audit_mode_error(
                argparse.Namespace(audit_run="run", export_repro_package=export_args)
            ),
        )
        self.assertIn(
            "--export-repro-package",
            experiment.environment_mode_error(
                argparse.Namespace(check_environment="run", export_repro_package=export_args)
            ),
        )
        self.assertIn(
            "--data",
            experiment.repro_package_mode_error(
                argparse.Namespace(export_repro_package=export_args, data="corpus.txt")
            ),
        )
        self.assertIn(
            "--out",
            experiment.repro_package_mode_error(
                argparse.Namespace(export_repro_package=export_args, out="out")
            ),
        )

        pair = argparse.Namespace(
            print_source_fingerprint=True,
            write_data_manifest="manifest.json",
        )
        self.assertIn("不能同时使用", _helpers.read_only_entry_conflict_error(pair))
        single = argparse.Namespace(print_source_fingerprint=True, write_data_manifest=None)
        self.assertIsNone(_helpers.read_only_entry_conflict_error(single))


class ReproduceScriptCommandTests(unittest.TestCase):
    """发现 5：生成的 reproduce_analysis.py 中 --check-environment 示例。"""

    def test_check_environment_example_has_required_run_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_run_dir(root)
            pkg_dir = root / "pkg"
            code, _stdout, stderr = _run_main(
                [
                    "--export-repro-package",
                    str(run_dir),
                    "--repro-package-out",
                    str(pkg_dir),
                ]
            )
            self.assertEqual(code, 0, stderr[-2000:])
            archive = pkg_dir / "reproducibility_package.zip"
            self.assertTrue(archive.is_file())
            extract_dir = root / "extract"
            extract_dir.mkdir()
            with zipfile.ZipFile(archive) as zipf:
                script = zipf.read("reproduce_analysis.py").decode("utf-8")
                zipf.extractall(extract_dir)
            # 源码里字符串用相邻字面量换行拼接，运行时才会合并成一行；
            # 直接执行生成的脚本，断言打印出的命令带必填运行目录参数。
            completed = subprocess.run(
                [sys.executable, str(extract_dir / "reproduce_analysis.py"), str(extract_dir)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            self.assertIn(
                "--check-environment <某一运行目录> --check-environment-strict",
                completed.stdout,
            )
            self.assertIn("--check-environment <某一运行目录>", script)
            self.assertIn("--check-environment-strict", script)
            self.assertNotIn(
                "--check-environment --check-environment-strict",
                script,
            )


class JsonSchemasDocTests(unittest.TestCase):
    """发现 4：docs/json_schemas.md §3 顶层字段表与实际报告结构一致。"""

    @staticmethod
    def _section_three() -> str:
        text = _JSON_SCHEMAS_DOC.read_text(encoding="utf-8")
        start = text.index("## 3. comparison_analysis.json")
        end = text.index("单对比记录核心字段")
        return text[start:end]

    @staticmethod
    def _table_keys(section: str) -> set[str]:
        keys: set[str] = set()
        for line in section.splitlines():
            stripped = line.strip()
            if not stripped.startswith("| `"):
                continue
            first_cell = stripped.split("|")[1]
            key = first_cell.strip().strip("`")
            if key:
                keys.add(key)
        return keys

    def test_top_level_table_drops_drifted_fields(self) -> None:
        top_level = self._table_keys(self._section_three())
        for drifted in (
            "result_verdicts",
            "design",
            "significance_family_size",
            "alpha_bonferroni",
            "mde_80_bonferroni",
            "seeds_to_detect_bonferroni",
            "null_results",
            "sequential_verdict",
        ):
            self.assertNotIn(drifted, top_level, drifted)
        for expected in (
            "contrasts",
            "aggregates",
            "result_extensions",
            "analysis_plan_coverage",
            "run_order",
            "failure_rates",
            "sequential_analysis",
        ):
            self.assertIn(expected, top_level, expected)

    def test_drifted_fields_are_documented_in_correct_location(self) -> None:
        text = _JSON_SCHEMAS_DOC.read_text(encoding="utf-8")
        section = self._section_three()
        self.assertIn("result_extensions.result_verdicts", section)
        self.assertIn("sequential_verdict", section)
        # 归入「单对比记录核心字段」的检验家族字段。
        core_start = text.index("单对比记录核心字段")
        core = text[core_start:]
        for field in (
            "significance_family_size",
            "alpha_bonferroni",
            "mde_80_bonferroni",
            "seeds_to_detect_bonferroni",
        ):
            self.assertIn(f"| `{field}` |", core, field)


if __name__ == "__main__":
    unittest.main()
