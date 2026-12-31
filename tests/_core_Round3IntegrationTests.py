"""第三轮集成审计修复回归测试（T6-2 / T6-3 / T6-5）。

覆盖：

- **T6-2 默认等价界不再冒充预注册声明**：只有命令行显式给出
  ``--equivalence-margin`` 或预注册文件声明/补齐时才写入
  ``hypothesis_preregistration.equivalence_margin``；未声明时
  ``equivalence_margin_preregistration`` 为 ``unverifiable``，CLI 不打印
  「等价界预注册: OK」，``analysis_plan_coverage.equivalence_margin``
  不标 ``applied``；显式声明保持 ``consistent``，事后放宽仍判
  ``widened_post_hoc``。
- **T6-3 设计就绪度门顺序**：``build_design_readiness_report`` 先执行
  预注册门（``preregistration_apply``）再评估假设门，使预注册声明的
  ``primary_metric`` 对假设门可见；与训练入口的拒绝口径一致。
- **T6-5 轨迹分析不可用原因与覆盖审计**：逐运行验证点不足时明确报
  「验证点不足」并输出 ``excluded_runs``；``plan_coverage`` 保留并审计
  ``trajectory_analysis``，对未识别扩展键显式披露而非静默丢弃。

Run with: python -m unittest tests._core_Round3IntegrationTests -v
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from exp.analysis import (
    analysis_plan_coverage,
    format_coverage_summary,
    format_trajectory_summary,
    run_trajectory_analysis,
)
from exp.analysis.plan_coverage import (
    _EXTENSION_KEYS,
    _equivalence_margin_dimension,
)
from tests._core_support import experiment

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE_PREREG_PATH = _REPO_ROOT / "preregistration.example.json"
_UTC_ISO = "2026-01-01T00:00:00+00:00"
_MISSING = object()


# ---------------------------------------------------------------------------
# 运行目录 / 配置构造辅助
# ---------------------------------------------------------------------------


def _write_run_dir(
    root: Path,
    name: str,
    mode: str,
    seed: int,
    *,
    prereg: object = _MISSING,
    val_points: int = 0,
    val_loss: float | None = None,
    comparison_protocol: bool = True,
) -> Path:
    """写出最小运行目录（config.json + metrics.jsonl）。

    ``val_points > 0`` 时写出对应数量的周期验证记录（用于轨迹分析）；
    始终写一条 ``final`` 记录供 ``compare_runs``/对比分析使用。
    """
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, object] = {
        "config": {"mode": mode, "seed": seed},
        "args": {"mode": mode, "seed": seed},
    }
    if comparison_protocol:
        config["comparison_protocol"] = {
            "comparison_family": "neural",
            "mode": mode,
        }
    if prereg is not _MISSING:
        config["hypothesis_preregistration"] = prereg
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False),
        encoding="utf-8",
    )
    offset = 0.15 if mode == "B" else 0.0
    records: list[dict[str, object]] = []
    for index in range(val_points):
        step = 10 * (index + 1)
        records.append(
            {
                "step": step,
                "val_loss": 2.0 + offset - 0.005 * step + 0.001 * seed,
            }
        )
    final_loss = (
        float(val_loss)
        if val_loss is not None
        else 2.0 + offset + 0.01 * seed
    )
    records.append(
        {
            "step": "final",
            "val_loss": final_loss,
            "val_token_accuracy": 0.5,
            "seed": seed,
            "early_stopped": False,
            "trained_steps": 100,
            "optimizer_steps": 100,
            "selected_step": 100,
            "selected_model": "best_val",
            "nonfinite_events": 0,
            "numerical_stop": False,
            "numerical_polluted": False,
            "prior_numerical_stop": False,
            "numerical_integrity_ok": True,
            "run_completed_utc": _UTC_ISO,
        }
    )
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _config_args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "hypothesis": "验证损失降低 2%",
        "rq": "RQ1",
        "skip_hypothesis_check": False,
        "data": "corpus.txt",
        "seed": 42,
        "batch_size": 4,
        "equivalence_margin": 0.01,
        "primary_metric": None,
        "hypothesis_direction": None,
        "hypothesis_min_effect": None,
        "hypothesis_baseline": None,
        "resume": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _write_config(
    out_dir: Path,
    args: argparse.Namespace,
    *,
    timestamp: str = _UTC_ISO,
) -> dict:
    """调用真实 ``write_run_config``（只 mock 与等价界无关的重型辅助）。"""
    with (
        mock.patch.object(
            experiment,
            "build_comparison_protocol",
            return_value={"mode": "A"},
        ),
        mock.patch.object(experiment, "build_scale_guard", return_value=None),
        mock.patch.object(
            experiment,
            "write_run_environment_record",
            return_value=None,
        ),
    ):
        experiment.write_run_config(
            out_dir,
            experiment.Config(),
            args,
            100,
            {"timestamp_utc": timestamp},
            None,
        )
    return json.loads((out_dir / "config.json").read_text(encoding="utf-8"))


def _preregistration_payload() -> dict:
    payload = json.loads(_EXAMPLE_PREREG_PATH.read_text(encoding="utf-8"))
    payload["primary_metric"] = "val_loss"
    return payload


def _readiness_args(hypothesis: str) -> argparse.Namespace:
    return argparse.Namespace(
        primary_metric=None,
        hypothesis_direction=None,
        hypothesis_min_effect=None,
        hypothesis_baseline=None,
        common_step=None,
        budget_match=None,
        equivalence_margin=0.01,
        steps=2000,
        seeds=None,
        seed=42,
        mode="B",
        sequential_boundary=None,
        statistical_baseline=False,
        run_order=None,
        run_order_seed=None,
        resume=None,
        evaluate_test=False,
        hypothesis=hypothesis,
        rq="RQ1",
        compare=None,
        final_test_comparison=None,
        sanity_only=False,
        skip_hypothesis_check=False,
        plan_design=False,
        preregistration="prereg.json",
        data_plan=None,
        data="corpus.txt",
        out="out",
        design_pilot_runs=None,
    )


# ---------------------------------------------------------------------------
# T6-2：等价界显式性
# ---------------------------------------------------------------------------


class EquivalenceMarginRecordingTests(unittest.TestCase):
    """T6-2：默认等价界不能被记录成训练前声明。"""

    def test_default_margin_is_not_recorded_as_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _config_args()  # equivalence_margin_explicit 缺失 => False
            config = _write_config(Path(tmp), args)
        hypothesis_prereg = config["hypothesis_preregistration"]
        self.assertIsNone(hypothesis_prereg["equivalence_margin"])
        self.assertFalse(hypothesis_prereg["equivalence_margin_explicit"])
        self.assertEqual(hypothesis_prereg["equivalence_margin_source"], "default")

    def test_explicit_margin_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _config_args(
                equivalence_margin=0.02,
                equivalence_margin_explicit=True,
            )
            config = _write_config(Path(tmp), args)
        hypothesis_prereg = config["hypothesis_preregistration"]
        self.assertEqual(hypothesis_prereg["equivalence_margin"], 0.02)
        self.assertTrue(hypothesis_prereg["equivalence_margin_explicit"])
        self.assertEqual(hypothesis_prereg["equivalence_margin_source"], "explicit")

    def test_preregistration_applied_margin_is_marked_as_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = _config_args(
                equivalence_margin=0.005,
                equivalence_margin_explicit=True,
                preregistration_record={"applied_fields": ["power.equivalence_margin"]},
            )
            config = _write_config(Path(tmp), args)
        hypothesis_prereg = config["hypothesis_preregistration"]
        self.assertEqual(hypothesis_prereg["equivalence_margin"], 0.005)
        self.assertTrue(hypothesis_prereg["equivalence_margin_explicit"])
        self.assertEqual(
            hypothesis_prereg["equivalence_margin_source"],
            "preregistration",
        )

    def test_resume_preserves_declared_margin_but_not_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            declared_dir = root / "declared"
            declared_dir.mkdir()
            _write_config(
                declared_dir,
                _config_args(
                    equivalence_margin=0.02,
                    equivalence_margin_explicit=True,
                ),
            )
            # 续跑未重新声明：继承原运行已声明的 0.02，而不是默认 0.01。
            with contextlib.redirect_stdout(io.StringIO()):
                resumed = _write_config(
                    declared_dir,
                    _config_args(resume="checkpoint.pt"),
                    timestamp="2026-01-01T00:01:00+00:00",
                )
            self.assertEqual(
                resumed["hypothesis_preregistration"]["equivalence_margin"],
                0.02,
            )
            self.assertTrue(
                resumed["hypothesis_preregistration"]["equivalence_margin_explicit"]
            )

            default_dir = root / "default"
            default_dir.mkdir()
            _write_config(default_dir, _config_args())
            with contextlib.redirect_stdout(io.StringIO()):
                resumed_default = _write_config(
                    default_dir,
                    _config_args(resume="checkpoint.pt"),
                    timestamp="2026-01-01T00:01:00+00:00",
                )
            self.assertIsNone(
                resumed_default["hypothesis_preregistration"]["equivalence_margin"]
            )
            self.assertFalse(
                resumed_default["hypothesis_preregistration"][
                    "equivalence_margin_explicit"
                ]
            )
            self.assertEqual(
                resumed_default["hypothesis_preregistration"][
                    "equivalence_margin_source"
                ],
                "default",
            )

    def test_declared_margin_helper_handles_explicit_legacy_and_prereg(self):
        helper = experiment._declared_equivalence_margin_from_config
        # 新记录：只有显式标记为 True 才进入声明。
        self.assertIsNone(
            helper(
                {"equivalence_margin": 0.01, "equivalence_margin_explicit": False},
                None,
            )
        )
        self.assertEqual(
            helper(
                {"equivalence_margin": 0.02, "equivalence_margin_explicit": True},
                None,
            ),
            0.02,
        )
        # 旧记录缺少显式标记：默认值 0.01 无法与声明区分 => 不采纳。
        self.assertIsNone(helper({"equivalence_margin": 0.01}, None))
        # 旧记录非默认值（旧代码只有显式传参才会出现）=> 采纳。
        self.assertEqual(helper({"equivalence_margin": 0.02}, None), 0.02)
        # 外部预注册记录能证明声明过 => 采纳（即使值恰为默认 0.01）。
        self.assertEqual(
            helper(
                {"equivalence_margin": 0.01},
                {"applied_fields": ["equivalence_margin"]},
            ),
            0.01,
        )
        self.assertEqual(
            helper(
                {"equivalence_margin": 0.01},
                {"power": {"equivalence": {"margin_relative": 0.01}}},
            ),
            0.01,
        )


class EquivalenceMarginComparePipelineTests(unittest.TestCase):
    """T6-2：对比报告 / CLI / 覆盖审计对声明与默认值的区分。"""

    @staticmethod
    def _rows(root: Path, margin: object, explicit: bool) -> list[dict]:
        paths = []
        for mode in ("A", "B"):
            for seed in (42, 43, 44):
                prereg = {
                    "equivalence_margin": margin,
                    "equivalence_margin_explicit": explicit,
                    "equivalence_margin_source": "explicit" if explicit else "default",
                }
                run_dir = _write_run_dir(
                    root,
                    f"{mode}_s{seed}",
                    mode,
                    seed,
                    prereg=prereg,
                )
                paths.append(str(run_dir))
        return experiment.compare_runs(paths)

    def test_default_only_runs_are_unverifiable_and_not_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(Path(tmp), None, False)
            for row in rows:
                self.assertIsNone(row["hypothesis_equivalence_margin"])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analysis = experiment.print_comparison_analysis(
                    rows,
                    factors=["mode"],
                    baseline_mode="A",
                    metric="val_loss",
                    equivalence_margin=0.01,
                )
            rendered = output.getvalue()
        margin = analysis["equivalence_margin_preregistration"]
        self.assertEqual(margin["status"], "unverifiable")
        self.assertIsNot(margin["ok"], True)
        self.assertEqual(margin["declared_values"], [])
        self.assertEqual(
            margin["missing_runs"],
            ["A_s42", "A_s43", "A_s44", "B_s42", "B_s43", "B_s44"],
        )
        # 没有声明就不能打印「等价界预注册: OK」，必须给出探索性警告。
        self.assertNotIn("等价界预注册: OK", rendered)
        self.assertIn("没有任何运行记录训练前声明的等价界", rendered)
        coverage = analysis_plan_coverage(analysis)
        dimension = {
            item["key"]: item for item in coverage["dimensions"]
        }["equivalence_margin"]
        self.assertNotEqual(dimension["status"], "applied")
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "minor")

    def test_explicit_runs_remain_consistent_and_widened_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows(Path(tmp), 0.01, True)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analysis = experiment.print_comparison_analysis(
                    rows,
                    factors=["mode"],
                    baseline_mode="A",
                    metric="val_loss",
                    equivalence_margin=0.01,
                )
            rendered = output.getvalue()
            wide_output = io.StringIO()
            with contextlib.redirect_stdout(wide_output):
                widened = experiment.print_comparison_analysis(
                    rows,
                    factors=["mode"],
                    baseline_mode="A",
                    metric="val_loss",
                    equivalence_margin=0.02,
                )
        margin = analysis["equivalence_margin_preregistration"]
        self.assertEqual(margin["status"], "consistent")
        self.assertTrue(margin["ok"])
        self.assertIn("等价界预注册: OK", rendered)
        coverage = analysis_plan_coverage(analysis)
        dimension = {
            item["key"]: item for item in coverage["dimensions"]
        }["equivalence_margin"]
        self.assertEqual(dimension["status"], "applied")
        self.assertEqual(dimension["severity"], "info")

        widened_margin = widened["equivalence_margin_preregistration"]
        self.assertEqual(widened_margin["status"], "widened_post_hoc")
        self.assertTrue(widened_margin["widened_post_hoc"])
        self.assertIs(widened_margin["ok"], False)

    def test_unverifiable_margin_dimension_never_claims_applied(self):
        dimension = _equivalence_margin_dimension(
            {
                "equivalence_margin_preregistration": {
                    "status": "unverifiable",
                    "ok": None,
                    "current_margin": 0.01,
                    "declared_values": [],
                    "missing_runs": ["A_seed42", "B_seed42"],
                    "invalid_runs": [],
                }
            }
        )
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "minor")
        self.assertIn("A_seed42", dimension["evidence"]["missing_runs"])
        self.assertIn("未显式传 --equivalence-margin", dimension["message"])
        self.assertNotIn("与训练前预注册值一致", dimension["message"])


# ---------------------------------------------------------------------------
# T6-3：设计就绪度门顺序
# ---------------------------------------------------------------------------


class ReadinessGateOrderingTests(unittest.TestCase):
    """T6-3：预注册门必须先把声明字段写进 args，再评估假设门。"""

    def _report(self, hypothesis: str) -> dict:
        payload = _preregistration_payload()
        parser = None
        args = _readiness_args(hypothesis)
        dummy = experiment._readiness_gate("dummy", "占位门", "pass", "ok")

        def fake_git_output(*argv, **kwargs):
            if tuple(argv[:2]) == ("rev-parse", "HEAD"):
                return payload["frozen_commit"]
            return ""

        previous_argv = sys.argv
        sys.argv = ["experiment.py"]
        try:
            with (
                mock.patch.object(
                    experiment,
                    "load_preregistration",
                    return_value=(copy.deepcopy(payload), "f" * 64),
                ),
                mock.patch.object(
                    experiment,
                    "_git_output",
                    side_effect=fake_git_output,
                ),
                mock.patch.object(
                    experiment,
                    "_script_sha256",
                    return_value="0" * 64,
                ),
                mock.patch.object(
                    experiment,
                    "_source_tree_sha256",
                    return_value="1" * 64,
                ),
                mock.patch.object(
                    experiment,
                    "preregistration_frozen_commit_status",
                    return_value=True,
                ),
                mock.patch.object(
                    experiment,
                    "_readiness_data_gate",
                    return_value=dummy,
                ),
                mock.patch.object(
                    experiment,
                    "_readiness_design_gate",
                    return_value=(dummy, None),
                ),
                mock.patch.object(
                    experiment,
                    "_readiness_budget_gate",
                    return_value=(dummy, None),
                ),
                mock.patch.object(
                    experiment,
                    "_readiness_pilot_gate",
                    return_value=dummy,
                ),
                mock.patch.object(
                    experiment,
                    "_readiness_source_gate",
                    return_value=dummy,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                report = experiment.build_design_readiness_report(
                    args,
                    parser=parser,
                )
        finally:
            sys.argv = previous_argv
        return report

    def test_hypothesis_gate_sees_prereg_applied_metric_and_fails(self):
        report = self._report("smoke test")
        gates = {gate["gate"]: gate for gate in report["gates"]}
        self.assertEqual(report["verdict"], "not_ready")
        self.assertEqual(report["blocking_gates"], ["hypothesis"])
        # 门顺序：预注册门先于假设门。
        gate_names = [gate["gate"] for gate in report["gates"]]
        self.assertLess(
            gate_names.index("preregistration"),
            gate_names.index("hypothesis"),
        )
        hypothesis_gate = gates["hypothesis"]
        self.assertEqual(hypothesis_gate["status"], "fail")
        self.assertEqual(hypothesis_gate["details"]["primary_metric"], "val_loss")
        self.assertIn(
            "primary_metric",
            hypothesis_gate["details"]["preregistration_applied_fields"],
        )
        self.assertTrue(
            any(
                "--primary-metric=val_loss 没有在 --hypothesis 文本中被点名"
                in error
                for error in hypothesis_gate["details"]["errors"]
            )
        )
        # 训练入口对同一组 args 的拒绝口径与就绪度一致。
        applied_args = _readiness_args("smoke test")
        self.assertIsNotNone(
            experiment.hypothesis_preregistration_error(
                argparse.Namespace(
                    **{
                        **vars(applied_args),
                        "primary_metric": "val_loss",
                    }
                )
            )
        )

    def test_hypothesis_gate_passes_when_hypothesis_names_metric(self):
        report = self._report("验证损失相对基线降低 2%")
        gates = {gate["gate"]: gate for gate in report["gates"]}
        self.assertEqual(report["verdict"], "ready")
        self.assertEqual(report["blocking_gates"], [])
        hypothesis_gate = gates["hypothesis"]
        self.assertEqual(hypothesis_gate["status"], "pass")
        self.assertIn("预注册补齐判定口径", hypothesis_gate["summary"])
        self.assertEqual(hypothesis_gate["details"]["primary_metric"], "val_loss")
        self.assertEqual(hypothesis_gate["details"]["direction"], "decrease")


# ---------------------------------------------------------------------------
# T6-5：轨迹分析不可用原因 + 覆盖审计
# ---------------------------------------------------------------------------


class TrajectoryExclusionTests(unittest.TestCase):
    """T6-5：不可用原因与 excluded_runs 必须准确反映逐运行过滤口径。"""

    def test_two_validation_points_reports_scarcity_not_common_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for mode in ("A", "B"):
                for seed in (42, 43, 44):
                    run_dir = _write_run_dir(
                        root,
                        f"{mode}_s{seed}",
                        mode,
                        seed,
                        val_points=2,
                    )
                    rows.append(
                        {
                            "run": run_dir.name,
                            "mode": mode,
                            "seed": seed,
                            "path": str(run_dir),
                        }
                    )
            report = run_trajectory_analysis(rows)
            rendered = "\n".join(format_trajectory_summary(report))
        self.assertFalse(report["available"])
        self.assertIn("逐运行验证点不足", report["reason"])
        self.assertNotIn("共同种子不足（0 < 2）", report["reason"])
        self.assertEqual(report["raw_common_seeds"], [42, 43, 44])
        self.assertEqual(report["n_common_seeds"], 0)
        self.assertEqual(len(report["excluded_runs"]), 6)
        self.assertTrue(
            all(
                item["reason"] == "insufficient_curve_points"
                and item["n_validation_points"] == 2
                for item in report["excluded_runs"]
            )
        )
        self.assertEqual(
            report["exclusion_summary"]["insufficient_curve_points"],
            6,
        )
        self.assertIn("已排除运行: 6 个", rendered)
        self.assertIn("周期验证点仅 2 个", rendered)
        json.dumps(report, allow_nan=False)

    def test_three_validation_points_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for mode in ("A", "B"):
                for seed in (42, 43, 44):
                    run_dir = _write_run_dir(
                        root,
                        f"{mode}_s{seed}",
                        mode,
                        seed,
                        val_points=3,
                    )
                    rows.append(
                        {
                            "run": run_dir.name,
                            "mode": mode,
                            "seed": seed,
                            "path": str(run_dir),
                        }
                    )
            report = run_trajectory_analysis(rows)
        self.assertTrue(report["available"], report.get("reason"))
        self.assertEqual(report["n_common_seeds"], 3)
        self.assertEqual(report["common_seeds"], [42, 43, 44])
        self.assertEqual(report["excluded_runs"], [])
        self.assertEqual(report["exclusion_summary"]["insufficient_curve_points"], 0)
        json.dumps(report, allow_nan=False)

    def test_missing_metric_and_unreadable_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for mode in ("A", "B"):
                for seed in (42, 43):
                    if mode == "A":
                        run_dir = _write_run_dir(
                            root,
                            f"{mode}_s{seed}",
                            mode,
                            seed,
                            val_points=3,
                        )
                        path = str(run_dir)
                    else:
                        path = str(root / f"missing_{mode}_{seed}")
                    rows.append(
                        {
                            "run": f"{mode}_s{seed}",
                            "mode": mode,
                            "seed": seed,
                            "path": path,
                        }
                    )
            report = run_trajectory_analysis(rows, metric="val_macro_f1")
        self.assertFalse(report["available"])
        self.assertEqual(report["raw_common_seeds"], [42, 43])
        self.assertEqual(
            report["exclusion_summary"],
            {
                "insufficient_curve_points": 0,
                "missing_metric": 2,
                "unreadable": 2,
            },
        )
        reasons = {item["run"]: item["reason"] for item in report["excluded_runs"]}
        self.assertEqual(reasons["A_s42"], "missing_metric")
        self.assertEqual(reasons["B_s42"], "unreadable")
        self.assertIn("指标未在周期验证中写出", report["reason"])
        self.assertIn("曲线不可读", report["reason"])

    def test_genuine_common_seed_shortage_keeps_common_seed_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_dir = _write_run_dir(root, "A_s42", "A", 42, val_points=3)
            b_dir = _write_run_dir(root, "B_s43", "B", 43, val_points=3)
            rows = [
                {"run": "A_s42", "mode": "A", "seed": 42, "path": str(a_dir)},
                {"run": "B_s43", "mode": "B", "seed": 43, "path": str(b_dir)},
            ]
            report = run_trajectory_analysis(rows)
        self.assertFalse(report["available"])
        self.assertIn("共同种子不足（0 < 2）", report["reason"])
        self.assertEqual(report["excluded_runs"], [])


class TrajectoryCoverageTests(unittest.TestCase):
    """T6-5：覆盖审计保留并审计 trajectory_analysis，未识别扩展显式披露。"""

    @staticmethod
    def _available_analysis() -> dict:
        return {
            "metric": "val_loss",
            "n_runs": 6,
            "contrasts": [],
            "reference_contrasts": [],
            "trajectory_analysis": {
                "available": True,
                "baseline_mode": "A",
                "variant_mode": "B",
                "n_common_seeds": 3,
                "n_common_steps": 3,
                "common_steps": [10, 20, 30],
                "first_significant_step": None,
                "excluded_runs": [],
                "exclusion_summary": {
                    "insufficient_curve_points": 0,
                    "missing_metric": 0,
                    "unreadable": 0,
                },
            },
        }

    def _dimension(self, coverage: dict) -> dict:
        return {
            item["key"]: item for item in coverage["dimensions"]
        }["trajectory_analysis"]

    def test_enabled_extensions_keeps_and_audits_trajectory(self):
        coverage = analysis_plan_coverage(
            self._available_analysis(),
            enabled_extensions={"trajectory_analysis": True},
        )
        self.assertIn("trajectory_analysis", _EXTENSION_KEYS)
        self.assertTrue(coverage["enabled_extensions"]["trajectory_analysis"])
        dimension = self._dimension(coverage)
        self.assertEqual(dimension["status"], "applied")
        self.assertEqual(dimension["severity"], "info")
        self.assertEqual(dimension["evidence"]["n_common_seeds"], 3)

    def test_unavailable_trajectory_is_not_evaluable_with_reason(self):
        analysis = self._available_analysis()
        analysis["trajectory_analysis"] = {
            "available": False,
            "reason": "逐运行验证点不足（每个运行至少需要 3 个周期验证点）",
            "excluded_runs": [{"run": "A_s42", "reason": "insufficient_curve_points"}],
            "exclusion_summary": {"insufficient_curve_points": 1},
        }
        coverage = analysis_plan_coverage(
            analysis,
            enabled_extensions={"trajectory_analysis": True},
        )
        dimension = self._dimension(coverage)
        self.assertEqual(dimension["status"], "not_evaluable")
        self.assertEqual(dimension["severity"], "minor")
        self.assertIn("验证点不足", dimension["message"])
        self.assertEqual(dimension["evidence"]["n_excluded_runs"], 1)

    def test_absent_trajectory_is_minor_missing_gap(self):
        coverage = analysis_plan_coverage(
            {"metric": "val_loss", "n_runs": 6, "contrasts": [], "reference_contrasts": []},
            enabled_extensions={"trajectory_analysis": False},
        )
        dimension = self._dimension(coverage)
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "minor")
        self.assertIn("--trajectory", dimension["remedy"])

    def test_unknown_extension_keys_are_preserved_as_unaudited(self):
        coverage = analysis_plan_coverage(
            self._available_analysis(),
            enabled_extensions={
                "trajectory_analysis": True,
                "future_extension": True,
            },
        )
        self.assertEqual(coverage["unaudited_extensions"], ["future_extension"])
        self.assertTrue(coverage["enabled_extensions"]["future_extension"])
        self.assertTrue(coverage["enabled_extensions"]["trajectory_analysis"])
        rendered = "\n".join(format_coverage_summary(coverage))
        self.assertIn("[unaudited]", rendered)
        self.assertIn("future_extension", rendered)

    def test_mainflow_enabled_extensions_keys_are_all_audited(self):
        text = (_REPO_ROOT / "exp" / "mainflow" / "part_000.py").read_text(
            encoding="utf-8"
        )
        start = text.index("enabled_extensions = {")
        end = text.index("\n        }", start) + len("\n        }")
        block = text[start:end]
        keys = set(re.findall(r'^\s*"([a-z_]+)":', block, flags=re.MULTILINE))
        self.assertIn("trajectory_analysis", keys)
        self.assertIn("negative_controls", keys)
        self.assertTrue(
            keys <= set(_EXTENSION_KEYS),
            f"mainflow 传入但未被覆盖审计的扩展键: {sorted(keys - set(_EXTENSION_KEYS))}",
        )


if __name__ == "__main__":
    unittest.main()
