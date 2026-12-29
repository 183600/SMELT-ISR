"""2026-12-29 审计修复（Lead 批次）回归测试。

覆盖：
- ``as_finite_float`` 对超出 float 表示范围的整数的容错（历史报告
  中单个超大整数不能让整份效应量校准崩溃）；
- ``--compare`` 数值选项显式传 0 时不再被 ``or default`` 静默替换成
  默认值，而是交给范围校验报错；
- ``--sequential-looks K`` 真正进入序贯边界计算（此前被忽略、按
  种子数计算）；
- ``--trajectory-alpha`` 显式出现即启用轨迹分析（默认值 0.05 不再
  被误判成「未启用」），且仍然强制 ``--compare`` 依赖与互斥。
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._core_support import *
from tests._core_support import _load_experiment

experiment = _load_experiment()
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_compare_run(root: Path, mode: str, seed: int, offset: float) -> Path:
    """构造一个可供 ``--compare`` 读取的最小运行目录。"""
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
            "val_loss": 3.0 + offset + 0.005 * seed - 0.02 * step / 10.0,
            "optimizer_steps": step,
        }
        for step in (10, 20, 30, 40, 50)
    ]
    records.append(
        {
            "step": "final",
            "val_loss": 2.5 + offset + 0.005 * seed,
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


def _run_compare_cli(extra_args: list[str], *, seeds: int = 4) -> tuple[int, str, dict | None]:
    """在同一进程内运行一次 ``--compare`` CLI，返回 (退出码, stderr, 报告)。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dirs = [
            str(_write_compare_run(root, mode, seed, offset))
            for mode, offset in (("A", 0.0), ("B", -0.2))
            for seed in range(1, seeds + 1)
        ]
        report_path = root / "report.json"
        argv = [
            "experiment.py",
            "--compare",
            *dirs,
            "--compare-factors",
            "mode",
            "--compare-baseline",
            "A",
            "--compare-report",
            str(report_path),
            *extra_args,
        ]
        old_argv = sys.argv
        stderr = io.StringIO()
        exit_code = 0
        try:
            sys.argv = argv
            with (
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    experiment.main()
                except SystemExit as exc:
                    exit_code = int(exc.code) if isinstance(exc.code, int) else 1
        finally:
            sys.argv = old_argv
        report = (
            json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
        )
        return exit_code, stderr.getvalue(), report


class FixLeadCoercionOverflowTests(unittest.TestCase):
    """外部 JSON 中的超大整数必须折叠为缺失，不能抛 OverflowError。"""

    def test_huge_integer_folds_to_none(self):
        from exp.analysis._coerce import as_finite_float

        self.assertIsNone(as_finite_float(10**400))
        self.assertIsNone(as_finite_float(-(10**400)))
        self.assertEqual(as_finite_float(10**300), 1e300)
        self.assertIsNone(as_finite_float(True))

    def test_effect_calibration_tolerates_huge_hedges_g(self):
        from exp.analysis.effect_calibration import run_effect_size_calibration

        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / "history.json"
            history.write_text(
                json.dumps(
                    {
                        "metric": "val_loss",
                        "contrasts": [
                            {"baseline": "a", "variant": "b", "hedges_g": 10**400},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            report = run_effect_size_calibration([], historical_reports=[history])
        # 单个损坏条目被跳过并记录来源，而不是让整轮分析崩溃。
        self.assertFalse(report["available"])
        self.assertTrue(
            any(str(entry.get("source")) == str(history) for entry in report["unreadable_sources"])
        )


class FixLeadCliValidationTests(unittest.TestCase):
    """数值选项显式传 0 必须进入范围校验，不能被 ``or default`` 吞掉。"""

    def _assert_cli_rejects(self, args: list[str], expected: str) -> None:
        old_argv = sys.argv
        stderr = io.StringIO()
        try:
            sys.argv = ["experiment.py", "--compare", "x", "y", *args]
            with (
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                experiment.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(expected, stderr.getvalue())

    def test_zero_seed_stability_min_seeds_is_rejected(self):
        self._assert_cli_rejects(
            ["--seed-stability", "--seed-stability-min-seeds", "0"],
            "--seed-stability-min-seeds 至少为",
        )

    def test_zero_seed_stability_max_splits_is_rejected(self):
        self._assert_cli_rejects(
            ["--seed-stability", "--seed-stability-max-splits", "0"],
            "--seed-stability-max-splits 至少为 1",
        )

    def test_zero_bootstrap_replicates_is_rejected(self):
        self._assert_cli_rejects(
            ["--bootstrap-diagnostics", "--bootstrap-diagnostics-replicates", "0"],
            "--bootstrap-diagnostics-replicates 至少为",
        )

    def test_zero_curve_phenotype_grid_is_rejected(self):
        self._assert_cli_rejects(
            ["--curve-phenotype", "--curve-phenotype-grid", "0"],
            "--curve-phenotype-grid 必须落在",
        )


class FixLeadSequentialLooksTests(unittest.TestCase):
    """``--sequential-looks K`` 必须真正改变序贯边界，而不是被忽略。"""

    def test_explicit_sequential_looks_changes_n_looks_and_boundary(self):
        exit_code, stderr, report = _run_compare_cli(
            ["--sequential-testing", "--sequential-looks", "10"]
        )
        self.assertEqual(exit_code, 0, stderr)
        assert report is not None
        sequential = report["sequential_analysis"]
        self.assertEqual(sequential["n_looks"], 10)
        expected = experiment.compute_sequential_boundaries(
            10, 0.05, "obrien_fleming"
        )[-1]["critical_p"]
        self.assertAlmostEqual(sequential["critical_p_final"], expected)

    def test_default_n_looks_falls_back_to_seed_count(self):
        exit_code, stderr, report = _run_compare_cli(["--sequential-testing"])
        self.assertEqual(exit_code, 0, stderr)
        assert report is not None
        # 4 个种子 × 2 臂：未显式给查看次数时按出现的不同种子数保守假设。
        self.assertEqual(report["sequential_analysis"]["n_looks"], 4)

    def test_zero_sequential_looks_is_rejected(self):
        old_argv = sys.argv
        stderr = io.StringIO()
        try:
            sys.argv = [
                "experiment.py",
                "--compare",
                "x",
                "--sequential-testing",
                "--sequential-looks",
                "0",
            ]
            with (
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                experiment.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--sequential-looks", stderr.getvalue())


class FixLeadTrajectoryAlphaTests(unittest.TestCase):
    """``--trajectory-alpha`` 显式出现即启用轨迹分析。"""

    def test_explicit_default_alpha_enables_trajectory_analysis(self):
        exit_code, stderr, report = _run_compare_cli(
            ["--trajectory-alpha", "0.05"],
            seeds=3,
        )
        self.assertEqual(exit_code, 0, stderr)
        assert report is not None
        self.assertIn("trajectory_analysis", report)
        self.assertTrue(report["trajectory_analysis"]["available"])

    def test_trajectory_and_alpha_are_mutually_exclusive(self):
        old_argv = sys.argv
        stderr = io.StringIO()
        try:
            sys.argv = [
                "experiment.py",
                "--compare",
                "x",
                "--trajectory",
                "--trajectory-alpha",
                "0.05",
            ]
            with (
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                experiment.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("互斥", stderr.getvalue())

    def test_trajectory_alpha_requires_compare(self):
        old_argv = sys.argv
        stderr = io.StringIO()
        try:
            sys.argv = [
                "experiment.py",
                "--data",
                "corpus.txt",
                "--trajectory-alpha",
                "0.1",
            ]
            with (
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                experiment.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--compare", stderr.getvalue())


class FixLeadMainflowAbbrevPreregistrationTests(unittest.TestCase):
    """mainflow 必须把 parser 传入预注册核对，argparse 缩写不能绕过冲突拒绝。"""

    def test_abbreviated_step_conflict_is_rejected_in_training_preregistration(self):
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True
        ).strip()
        payload = json.loads(
            (_REPO_ROOT / "preregistration.example.json").read_text(encoding="utf-8")
        )
        payload["frozen_commit"] = head

        def _fake_git(*args, **kwargs):
            if args == ("rev-parse", "HEAD"):
                return head
            return ""

        with tempfile.TemporaryDirectory() as tmp:
            prereg_path = Path(tmp) / "prereg.json"
            prereg_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            old_argv = sys.argv
            stderr = io.StringIO()
            try:
                sys.argv = [
                    "experiment.py",
                    "--data",
                    "corpus.txt",
                    "--mode",
                    "B",
                    "--out",
                    str(Path(tmp) / "run"),
                    "--preregistration",
                    str(prereg_path),
                    "--step",
                    "2300",
                    "--skip-hypothesis-check",
                ]
                with (
                    mock.patch.object(experiment, "_git_output", side_effect=_fake_git),
                    contextlib.redirect_stderr(stderr),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    experiment.main()
            finally:
                sys.argv = old_argv
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("命令行 steps=2300", stderr.getvalue())
        self.assertIn("不一致", stderr.getvalue())

    def test_abbreviated_sequential_boundary_conflict_is_rejected_in_compare_prereg(self):
        prereg_path = _REPO_ROOT / "preregistration.example.json"
        exit_code, stderr, _report = _run_compare_cli(
            [
                "--compare-preregistration",
                str(prereg_path),
                "--sequential-testing",
                "--sequential-bound",
                "pocock",
            ],
            seeds=2,
        )
        self.assertEqual(exit_code, 2)
        self.assertIn("stopping_rules.boundary_shape", stderr)
        self.assertIn("不一致", stderr)


if __name__ == "__main__":
    unittest.main()
