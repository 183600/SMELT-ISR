"""Round 2 工具链 / 文档 / 质量门修复的回归测试。

覆盖：

- ``docs/cli_reference.md`` 围栏闭合与 ``check_doc_references`` 的未闭合围栏门；
- ``check_coverage_ratchet.py --strict-target`` 不复用基线容差；
- ``plot_compare.py`` 跳过的图不得报告「已写入」、结构损坏 selection 退出 2；
- ``summarize_effective_train_data.py`` 非法 ``--seeds`` 退出 2；
- ``check_readme_consistency.py`` 读取 ``codemeta.json`` 版本，且 codemeta 含 scipy；
- 预注册 JSON Schema 对 ``budget_match: null`` 与延迟合并对照的约束与 Python
  校验器/一致性门一致；
- ``docs/json_schemas.md`` §7 预注册字段表保持连续且字段口径正确。
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import (
    check_coverage_ratchet,
    check_doc_references,
    check_readme_consistency,
    plot_compare,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_DOC = REPO_ROOT / "docs" / "cli_reference.md"
JSON_SCHEMAS_DOC = REPO_ROOT / "docs" / "json_schemas.md"
SCHEMA_PATH = REPO_ROOT / "schemas" / "preregistration.v1.json"
EXAMPLE_PATH = REPO_ROOT / "preregistration.example.json"
CODEMETA_PATH = REPO_ROOT / "codemeta.json"


class Round2DocReferenceFenceTests(unittest.TestCase):
    """``cli_reference.md`` 的围栏必须闭合，且 12.2 节起必须进入扫描范围。"""

    def test_real_cli_reference_fences_are_balanced_and_sections_scanned(self):
        self.assertEqual(check_doc_references.fence_structure_errors(CLI_DOC), [])
        active = check_doc_references.active_lines(CLI_DOC.read_text(encoding="utf-8"))
        joined = "\n".join(active)
        self.assertIn("### 12.2 设计与准备阶段工具", joined)
        self.assertIn("scripts/device_allocation.py", joined)
        self.assertIn("--export-data-lineage", joined)

    def test_unclosed_fence_is_reported_as_gate_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "bad.md").write_text(
                "正文\n\n```bash\npython scripts/x.py --flag\n",
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = check_doc_references.main(["--root", tmp])
        self.assertEqual(code, 1)
        self.assertIn("未闭合", stderr.getvalue())
        self.assertIn("bad.md", stderr.getvalue())

    def test_balanced_fence_still_reports_dangling_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "ok.md").write_text(
                "```\n[x](missing.md)\n```\n正文 [gone](gone.md)\n",
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = check_doc_references.main(["--root", tmp])
        self.assertEqual(code, 1)
        self.assertIn("gone.md", stderr.getvalue())
        self.assertNotIn("missing.md", stderr.getvalue())


class Round2CoverageRatchetTargetTests(unittest.TestCase):
    """``--strict-target`` 必须是真正严格的目标门，基线容差保持不变。"""

    def _run(
        self,
        *,
        covered: int,
        baseline: float = 59.95,
        target: str = "80",
        strict: bool = True,
        total: int = 10_000,
    ) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            coverage_path = Path(tmp) / "coverage.xml"
            baseline_path = Path(tmp) / "baseline.json"
            coverage_path.write_text(
                f'<coverage lines-valid="{total}" lines-covered="{covered}"></coverage>',
                encoding="utf-8",
            )
            baseline_path.write_text(
                json.dumps({"measured_percent": baseline}),
                encoding="utf-8",
            )
            argv = [
                "--coverage",
                str(coverage_path),
                "--baseline",
                str(baseline_path),
                "--target",
                target,
            ]
            if strict:
                argv.append("--strict-target")
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = check_coverage_ratchet.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_strict_target_rejects_below_target_within_old_tolerance(self):
        # 79.96% 距 80% 仅 0.04 个百分点（旧实现因复用 0.05 容差而通过）。
        code, _stdout, stderr = self._run(covered=7996)
        self.assertEqual(code, 1)
        self.assertIn("尚未达到目标覆盖率 80.00%", stderr)

    def test_strict_target_accepts_exact_target(self):
        code, _stdout, stderr = self._run(covered=8000)
        self.assertEqual(code, 0, stderr)

    def test_non_strict_target_still_reports_hint_without_failing(self):
        code, stdout, stderr = self._run(covered=7996, strict=False)
        self.assertEqual(code, 0, stderr)
        self.assertIn("提示:", stdout)

    def test_baseline_ratchet_tolerance_is_preserved(self):
        # 49.97% 对 50.00% 基线落在 0.05 容差内：仍应通过基线棘轮
        # （目标 80% 未开启严格门，只提示）。
        code, stdout, stderr = self._run(
            covered=4997,
            baseline=50.0,
            strict=False,
        )
        self.assertEqual(code, 0, stderr)
        self.assertIn("棘轮基线已通过", stdout)


class Round2PlotCompareTests(unittest.TestCase):
    """跳过的图不得谎报已写入；结构损坏 selection 必须退出 2。"""

    def _run(self, argv: list[str], *, plt: object) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["plot_compare.py", *argv]),
            mock.patch.object(plot_compare, "plt", plt),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = plot_compare.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_skipped_plots_are_not_reported_as_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            contrasts = Path(tmp) / "contrasts.csv"
            contrasts.write_text(
                "family,baseline,variant,delta,ci95_low,ci95_high,significant,confounded\n"
                "baseline,A,B,,,,\n",
                encoding="utf-8",
            )
            aggregates = Path(tmp) / "aggregates.csv"
            aggregates.write_text(
                "cell,metric_mean,metric_ci95_low,metric_ci95_high\ncellA,,,\n",
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "figures"
            code, stdout, stderr = self._run(
                [
                    "--contrasts",
                    str(contrasts),
                    "--aggregates",
                    str(aggregates),
                    "--out-dir",
                    str(out_dir),
                ],
                plt=mock.MagicMock(),
            )
            self.assertEqual(code, 0, stderr)
            self.assertIn("跳过森林图", stdout)
            self.assertIn("跳过聚合图", stdout)
            self.assertNotIn("已写入", stdout)
            self.assertEqual(list(out_dir.iterdir()), [])

    def test_forest_returns_true_when_plot_is_written(self):
        rows = [
            {
                "family": "baseline",
                "baseline": "A",
                "variant": "B",
                "delta": "-0.5",
                "ci95_low": "-0.7",
                "ci95_high": "-0.3",
                "significant": "true",
                "confounded": "false",
            }
        ]
        figure, axis = mock.MagicMock(), mock.MagicMock()
        fake = mock.MagicMock()
        fake.subplots.return_value = (figure, axis)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plot_compare, "plt", fake):
            written = plot_compare._plot_forest(rows, "val_loss", Path(tmp) / "forest.png", 160)
        self.assertTrue(written)
        self.assertTrue(figure.savefig.called)

    def test_aggregates_returns_true_when_plot_is_written(self):
        rows = [
            {
                "cell": "A",
                "metric_mean": "1.0",
                "metric_ci95_low": "0.9",
                "metric_ci95_high": "1.1",
            }
        ]
        figure, axis = mock.MagicMock(), mock.MagicMock()
        fake = mock.MagicMock()
        fake.subplots.return_value = (figure, axis)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plot_compare, "plt", fake):
            written = plot_compare._plot_aggregates(
                rows, "val_loss", Path(tmp) / "aggregates.png", 160
            )
        self.assertTrue(written)
        self.assertTrue(figure.savefig.called)

    def test_malformed_selection_structure_returns_2_without_traceback(self):
        # bin_edges 是字符串数组、counts 是数字数组：len 匹配后进入
        # (edges[0] + edges[1]) / 2 时触发 TypeError。
        payload = {
            "report": {
                "groups": [
                    {
                        "available_group": True,
                        "null_max_histogram": {
                            "bin_edges": ["a", "b"],
                            "counts": [1],
                        },
                        "observed_best_effect": None,
                        "winner_stability": {},
                    }
                ]
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            selection = Path(tmp) / "selection.json"
            selection.write_text(json.dumps(payload), encoding="utf-8")
            fake = mock.MagicMock()
            fake.subplots.return_value = (
                mock.MagicMock(),
                (mock.MagicMock(), mock.MagicMock()),
            )
            code, _stdout, stderr = self._run(
                [
                    "--selection",
                    str(selection),
                    "--out-dir",
                    str(Path(tmp) / "figures"),
                ],
                plt=fake,
            )
        self.assertEqual(code, 2)
        self.assertIn("[error]", stderr)
        self.assertNotIn("Traceback", stderr)


class Round2EffectiveSeedsValidationTests(unittest.TestCase):
    """``summarize_effective_train_data.py --seeds`` 非正整数必须退出 2。"""

    @classmethod
    def setUpClass(cls):
        import scripts.summarize_effective_train_data as effective_train_data

        cls.module = effective_train_data

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", [self.module.__name__, *argv]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = self.module.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_zero_and_negative_seeds_are_rejected_as_input_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "effective.json"
            for value in ("0", "-1"):
                with self.subTest(value=value):
                    code, stdout, stderr = self._run(
                        [str(Path(tmp) / "run"), "--seeds", value, "--out", str(out)]
                    )
                    self.assertEqual(code, 2, stderr)
                    self.assertIn("--seeds", stderr)
                    self.assertNotIn("汇总已写入", stdout)

    def test_positive_seeds_still_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "config.json").write_text(
                json.dumps(
                    {
                        "data_audit": {
                            "content_chunks": {
                                "per_split": {"train": {"chunks": 100, "unique_chunks": 80}}
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            code, stdout, stderr = self._run(
                [str(run_dir), "--seeds", "4", "--out", str(Path(tmp) / "effective.json")]
            )
        self.assertEqual(code, 0, stderr)
        self.assertIn("维持同功效所需种子数", stdout)


class Round2ReadmeCodemetaTests(unittest.TestCase):
    """README 声明版本与 pyproject/CITATION/codemeta 同步，门必须核对 codemeta。"""

    def test_mismatched_codemeta_version_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            codemeta = Path(tmp) / "codemeta.json"
            codemeta.write_text(
                json.dumps({"version": "9.9.9"}, ensure_ascii=False),
                encoding="utf-8",
            )
            with mock.patch.object(check_readme_consistency, "CODEMETA", codemeta):
                warnings = check_readme_consistency.check_consistency(strict=True)
        self.assertTrue(
            any("codemeta.json 版本 9.9.9" in warning for warning in warnings),
            warnings,
        )

    def test_missing_codemeta_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing-codemeta.json"
            with mock.patch.object(check_readme_consistency, "CODEMETA", missing):
                warnings = check_readme_consistency.check_consistency(strict=True)
        codemeta_warnings = [warning for warning in warnings if warning.startswith("codemeta.json")]
        self.assertEqual(len(codemeta_warnings), 1, warnings)
        self.assertIn("缺失", codemeta_warnings[0])

    def test_real_codemeta_version_matches_pyproject(self):
        warnings = check_readme_consistency.check_consistency(strict=True)
        self.assertFalse(
            [warning for warning in warnings if "codemeta.json" in warning],
            warnings,
        )

    def test_codemeta_requirements_include_scipy(self):
        payload = json.loads(CODEMETA_PATH.read_text(encoding="utf-8"))
        requirements = payload.get("softwareRequirements") or []
        self.assertTrue(
            any(str(item).startswith("scipy") for item in requirements),
            requirements,
        )


class Round2JsonSchemasDocsTests(unittest.TestCase):
    """``docs/json_schemas.md`` §7 字段表不得被正文打断，关键字段口径要正确。"""

    @staticmethod
    def _section7() -> str:
        text = JSON_SCHEMAS_DOC.read_text(encoding="utf-8")
        return text.split("## 7. preregistration.json", 1)[1].split("## 8. environment.json", 1)[0]

    def test_section7_field_table_is_contiguous(self):
        blocks: list[list[str]] = []
        current: list[str] = []
        for line in self._section7().splitlines():
            if line.startswith("|"):
                current.append(line)
            elif current:
                blocks.append(current)
                current = []
        if current:
            blocks.append(current)
        self.assertEqual(len(blocks), 1, "§7 预注册字段表被正文打断，出现多个表格块")
        self.assertTrue(blocks[0][0].startswith("| 字段 | 类型 | 必填 |"))

    def test_section7_corrects_notes_and_budget_match_rows(self):
        section = self._section7()
        self.assertIn("| `notes` | 字符串 | 否 |", section)
        self.assertIn("| `metadata` | 对象 | 否 |", section)
        self.assertIn("| `budget_match` | 字符串\\|null | 是（值可为 null） |", section)

    def test_section1_data_row_does_not_claim_data_audit_fields(self):
        text = JSON_SCHEMAS_DOC.read_text(encoding="utf-8")
        self.assertIn(
            "`label_coverage`、逐 split 的 `effective_bytes`/`effective_windows` 在 `data_audit` 中",
            text,
        )


class Round2PreregistrationBudgetMatchTests(unittest.TestCase):
    """``budget_match: null`` 与延迟合并对照的约束两侧同口径，一致性门覆盖。"""

    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        cls.example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    def _schema_errors(self, payload: dict) -> list[str]:
        try:
            import jsonschema
        except ImportError as error:  # pragma: no cover - dev 依赖缺失时跳过
            raise unittest.SkipTest(f"jsonschema 未安装: {error}") from error
        validator = jsonschema.Draft7Validator(self.schema)
        return [issue.message for issue in validator.iter_errors(payload)]

    def test_schema_rejects_budget_match_null_with_delayed_merge_comparisons(self):
        payload = copy.deepcopy(self.example)
        payload["budget_match"] = None
        self.assertTrue(self._schema_errors(payload))

    def test_schema_accepts_budget_match_null_without_delayed_merge_comparisons(self):
        payload = copy.deepcopy(self.example)
        payload["budget_match"] = None
        payload["comparisons"] = [["smelt", "base"]]
        self.assertEqual(self._schema_errors(payload), [])

    def test_python_validator_matches_schema_on_budget_match_null(self):
        import exp

        delayed = copy.deepcopy(self.example)
        delayed["budget_match"] = None
        error = exp.preregistration_schema_error(delayed)
        self.assertIsNotNone(error)
        self.assertIn("budget_match=null", str(error))

        no_delayed = copy.deepcopy(self.example)
        no_delayed["budget_match"] = None
        no_delayed["comparisons"] = [["smelt", "base"]]
        self.assertIsNone(exp.preregistration_schema_error(no_delayed))

    def test_consistency_gate_reports_no_drift(self):
        from exp.analysis.preregistration_schema_consistency import (
            preregistration_schema_consistency_errors,
        )

        self.assertEqual(
            preregistration_schema_consistency_errors(self.schema, self.example),
            [],
        )


if __name__ == "__main__":
    unittest.main()
