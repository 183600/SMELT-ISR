"""A5 审计修复回归：预注册 null 口径、脚本错误处理与阈值校验。

覆盖 A5 批次确认的缺陷：

- ``FixA5PreregistrationAdofNullTests``：``analysis_degrees_of_freedom: null``
  原先被 JSON Schema 接受、被 Python 校验器拒绝，且一致性门漏检；
- ``FixA5PlotCompareInputHandlingTests``：``plot_compare.py`` 在输入缺失/
  损坏或输出目录不可写时抛 traceback（退出码 1），应打印 ``[error]`` 并
  返回退出码 2；
- ``FixA5ThresholdValidationTests``：``check_benchmark_contamination.py``
  与 ``summarize_effective_train_data.py`` 的阈值参数接受 NaN/越界值并
  静默关闭硬门，应返回退出码 2；
- ``FixA5MetaSensitivityDocTests``：``meta_sensitivity.py`` 的用法示例
  不应再宣传不存在的 ``--effect-key``。
"""

from tests._core_support import *

import contextlib
import copy
import io
import sys
import tempfile
from pathlib import Path
from unittest import mock

import exp
import scripts.check_benchmark_contamination as contamination_script
import scripts.summarize_effective_train_data as effective_data_script
from scripts import plot_compare
from exp.analysis.preregistration_schema_consistency import (
    preregistration_schema_consistency_errors,
    preregistration_schema_field_sets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "preregistration.v1.json"
EXAMPLE_PATH = REPO_ROOT / "preregistration.example.json"


def _load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


class FixA5PreregistrationAdofNullTests(unittest.TestCase):
    """``analysis_degrees_of_freedom: null`` 必须在两侧按同一口径接受。"""

    def setUp(self):
        self.schema = _load_json(SCHEMA_PATH)
        self.example = _load_json(EXAMPLE_PATH)

    def _null_payload(self):
        payload = copy.deepcopy(self.example)
        payload["analysis_degrees_of_freedom"] = None
        return payload

    def test_schema_accepts_null_block(self):
        try:
            import jsonschema
        except ImportError:  # pragma: no cover - 依赖缺失时跳过行为校验
            self.skipTest("jsonschema 未安装，跳过 schema 行为校验")
        errors = list(jsonschema.Draft7Validator(self.schema).iter_errors(self._null_payload()))
        self.assertEqual(errors, [], f"schema 应接受 analysis_degrees_of_freedom=null: {errors}")

    def test_python_validator_treats_null_block_as_absent(self):
        self.assertIsNone(exp.preregistration_schema_error(self._null_payload()))

    def test_consistency_gate_reports_no_drift_for_null_example(self):
        messages = preregistration_schema_consistency_errors(self.schema, self.example)
        self.assertEqual(
            messages,
            [],
            "schema 与 Python 校验器应一致:\n" + "\n".join(messages),
        )

    def test_non_object_non_null_value_still_rejected(self):
        payload = copy.deepcopy(self.example)
        payload["analysis_degrees_of_freedom"] = ["declared_metrics"]
        error = exp.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("analysis_degrees_of_freedom 必须是对象", str(error))

    def test_reverse_drift_schema_disallowing_null_is_detected(self):
        broken = copy.deepcopy(self.schema)
        broken["properties"]["analysis_degrees_of_freedom"]["type"] = "object"
        messages = preregistration_schema_field_sets(broken)
        joined = "\n".join(messages)
        self.assertTrue(messages, "schema 收紧为不允许 null 时一致性门必须报漂移")
        self.assertIn("analysis_degrees_of_freedom", joined)

    def test_reverse_drift_adof_field_set_mismatch_is_detected(self):
        broken = copy.deepcopy(self.schema)
        del broken["properties"]["analysis_degrees_of_freedom"]["properties"][
            "subgroup_definitions"
        ]
        messages = preregistration_schema_field_sets(broken)
        joined = "\n".join(messages)
        self.assertIn("analysis_degrees_of_freedom.properties", joined)
        self.assertIn("subgroup_definitions", joined)

    def test_reverse_drift_extra_required_field_is_detected(self):
        broken = copy.deepcopy(self.schema)
        broken["properties"]["analysis_degrees_of_freedom"]["required"] = ["declared_metrics"]
        messages = preregistration_schema_field_sets(broken)
        joined = "\n".join(messages)
        self.assertIn("analysis_degrees_of_freedom.required", joined)


class FixA5PlotCompareInputHandlingTests(unittest.TestCase):
    """plot_compare.py 的输入/输出错误必须转为 [error] + 退出码 2。"""

    def setUp(self):
        if plot_compare.plt is None:
            self.skipTest("matplotlib 未安装，plot_compare 不会进入输入读取分支")

    def _run(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["plot_compare.py", *argv]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = plot_compare.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_missing_contrasts_csv_returns_2_with_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _stdout, stderr = self._run(
                [
                    "--contrasts",
                    str(Path(tmp) / "missing.csv"),
                    "--out-dir",
                    str(Path(tmp) / "figures"),
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("[error]", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_missing_aggregates_csv_returns_2_with_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _stdout, stderr = self._run(
                [
                    "--aggregates",
                    str(Path(tmp) / "missing-aggregates.csv"),
                    "--out-dir",
                    str(Path(tmp) / "figures"),
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("[error]", stderr)

    def test_corrupt_selection_json_returns_2_with_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp) / "selection.json"
            payload.write_text("{bad json", encoding="utf-8")
            code, _stdout, stderr = self._run(
                ["--selection", str(payload), "--out-dir", str(Path(tmp) / "figures")]
            )
        self.assertEqual(code, 2)
        self.assertIn("[error]", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_non_object_selection_json_returns_2_with_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp) / "selection.json"
            payload.write_text("[]", encoding="utf-8")
            code, _stdout, stderr = self._run(
                ["--selection", str(payload), "--out-dir", str(Path(tmp) / "figures")]
            )
        self.assertEqual(code, 2)
        self.assertIn("--selection 必须是 JSON 对象", stderr)

    def test_output_dir_colliding_with_file_returns_2_with_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            contrasts = Path(tmp) / "contrasts.csv"
            contrasts.write_text(
                "family,baseline,variant,delta,ci95_low,ci95_high,significant\n"
                "baseline,A,B,-0.1,-0.2,0.0,False\n",
                encoding="utf-8",
            )
            blocked = Path(tmp) / "not-a-directory"
            blocked.write_text("occupied", encoding="utf-8")
            code, _stdout, stderr = self._run(
                ["--contrasts", str(contrasts), "--out-dir", str(blocked)]
            )
        self.assertEqual(code, 2)
        self.assertIn("[error]", stderr)
        self.assertNotIn("Traceback", stderr)


class FixA5ThresholdValidationTests(unittest.TestCase):
    """两个可选硬门的阈值必须拒绝 NaN/Inf/越界值（退出码 2）。"""

    def _run(self, module, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", [module.__name__, *argv]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = module.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_contamination_rejects_non_finite_and_out_of_range_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            benchmark = Path(tmp) / "benchmark.txt"
            corpus.write_bytes(b"a" * 512)
            benchmark.write_bytes(b"b" * 512)
            for value in ("nan", "inf", "-0.5", "1.5"):
                with self.subTest(value=value):
                    code, _stdout, stderr = self._run(
                        contamination_script,
                        [
                            "--corpus",
                            str(corpus),
                            "--benchmark",
                            str(benchmark),
                            "--out",
                            str(Path(tmp) / "report.json"),
                            "--fail-above-train-coverage",
                            value,
                        ],
                    )
                    self.assertEqual(code, 2, f"{value}: {stderr}")
                    self.assertIn("--fail-above-train-coverage", stderr)
                    self.assertIn("[error]", stderr)

    def test_contamination_accepts_boundary_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            benchmark = Path(tmp) / "benchmark.txt"
            corpus.write_bytes(b"a" * 512)
            benchmark.write_bytes(b"b" * 512)
            for value in ("0.0", "1.0"):
                with self.subTest(value=value):
                    code, _stdout, stderr = self._run(
                        contamination_script,
                        [
                            "--corpus",
                            str(corpus),
                            "--benchmark",
                            str(benchmark),
                            "--out",
                            str(Path(tmp) / f"report-{value}.json"),
                            "--fail-above-train-coverage",
                            value,
                        ],
                    )
                    self.assertEqual(code, 0, stderr)

    def _write_effective_config(self, tmp: str) -> Path:
        run_dir = Path(tmp) / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_audit": {
                "content_chunks": {
                    "per_split": {"train": {"chunks": 100, "unique_chunks": 50}},
                    "cross_split": {},
                }
            }
        }
        (run_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")
        return run_dir

    def test_effective_data_rejects_non_finite_and_out_of_range_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_effective_config(tmp)
            for value in ("nan", "inf", "-0.1", "1.5"):
                with self.subTest(value=value):
                    code, _stdout, stderr = self._run(
                        effective_data_script,
                        [
                            str(run_dir),
                            "--out",
                            str(Path(tmp) / "effective.json"),
                            "--fail-below-unique-fraction",
                            value,
                        ],
                    )
                    self.assertEqual(code, 2, f"{value}: {stderr}")
                    self.assertIn("--fail-below-unique-fraction", stderr)
                    self.assertIn("[error]", stderr)

    def test_effective_data_boundary_thresholds_follow_measured_fraction(self):
        # 构造有效唯一占比 0.5 的最小 data_audit。
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_effective_config(tmp)
            for value, expected in (("0.4", 0), ("0.6", 1), ("0.0", 0), ("1.0", 1)):
                with self.subTest(value=value):
                    code, _stdout, stderr = self._run(
                        effective_data_script,
                        [
                            str(run_dir),
                            "--out",
                            str(Path(tmp) / f"effective-{value}.json"),
                            "--fail-below-unique-fraction",
                            value,
                        ],
                    )
                    self.assertEqual(code, expected, stderr)


class FixA5MetaSensitivityDocTests(unittest.TestCase):
    """meta_sensitivity.py 的用法示例不得宣传不存在的 --effect-key。"""

    def test_usage_docstring_has_no_phantom_flag(self):
        source = (REPO_ROOT / "scripts" / "meta_sensitivity.py").read_text(encoding="utf-8")
        self.assertNotIn("--effect-key", source)


if __name__ == "__main__":
    unittest.main()
