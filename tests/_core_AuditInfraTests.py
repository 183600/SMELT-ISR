"""Infrastructure / scripts / quality-gate audit regression tests.

Covers hand-written infrastructure code that is not part of the exec-split
model: standalone scripts, quality gates and their failure modes.

Each class targets a specific audited defect with a minimal reproduction
that failed before the corresponding fix:

- ``AuditInfraPlotCompareTests``: CSV producer writes lowercase booleans
  (``true``/``false``) while the forest plot required ``"True"`` (all
  significant contrasts rendered hollow); confounded rows must be skipped.
- ``AuditInfraCoverageRatchetTests``: a ``NaN`` / boolean / out-of-range
  baseline silently disabled the coverage ratchet (measured 50% vs baseline
  60% exited 0); non-finite ``--target`` was accepted too.
- ``AuditInfraSchemaGateTests``: an empty schema directory returned success
  (gate failed open) and an empty ``$id`` passed validation.
- ``AuditInfraDeviceAllocationTests``: ``mode_imbalance_lower_bound`` counted
  only how many blocks contained a mode, understating the unavoidable spread
  when a seed block contains several runs of the same mode.
- ``AuditInfraValidationScriptTests``: ``validate_config.py`` hardcoded
  ``sys.path.insert(0, ".")`` and crashed outside the repo root; standalone
  validators keep their documented exit-code contracts.
- ``AuditInfraRegistryTests``: whitespace-only ``--identifier`` was treated as
  external registration evidence and suppressed the self-attestation warning.
- ``AuditInfraReplicationLadderTests``: a prior preregistration without
  ``study_id`` made ``"" in text`` match all prose, raising a false pooling
  violation.
- ``AuditInfraDesignSummaryTests``: review warnings keyed treatment identity
  on ``mode`` alone, falsely flagging tuning plans as pseudo-replication while
  missing incomplete blocks.
"""

from __future__ import annotations

from tests._core_support import *

import csv
import subprocess

import scripts.check_coverage_ratchet as coverage_ratchet
import scripts.check_doc_references as doc_references
import scripts.check_schemas as schema_gate
import scripts.validate_analysis_preregistration as analysis_preregistration
import scripts.validate_preregistration as preregistration_validator
from scripts import design_summary
from scripts import device_allocation
from scripts import plot_compare
from scripts import preregistration_registry
from scripts import replication_ladder

REPO_ROOT = Path(__file__).resolve().parents[1]


def _short_run(block, seed, position, label, mode="smelt", **extra):
    """设计计划 run 条目构造器（额外字段用于调参/消融处理轴）。"""
    entry = {
        "block": block,
        "seed": seed,
        "position_in_block": position,
        "label": label,
        "mode": mode,
    }
    entry.update(extra)
    return entry


class AuditInfraPlotCompareTests(unittest.TestCase):
    """森林图消费 ``--compare-csv`` 的布尔列必须与产出方同口径。"""

    class _FakeAxis:
        def __init__(self):
            self.errorbars = []

        def errorbar(self, x, y, xerr=None, fmt=None, markerfacecolor=None, **kwargs):
            self.errorbars.append(
                {
                    "x": x,
                    "y": y,
                    "xerr": xerr,
                    "fmt": fmt,
                    "markerfacecolor": markerfacecolor,
                }
            )

        def annotate(self, *args, **kwargs):
            return None

        def axvline(self, *args, **kwargs):
            return None

        def set_yticks(self, *args, **kwargs):
            return None

        def set_yticklabels(self, *args, **kwargs):
            return None

        def invert_yaxis(self):
            return None

        def set_xlabel(self, *args, **kwargs):
            return None

        def set_title(self, *args, **kwargs):
            return None

        def legend(self, *args, **kwargs):
            return None

    class _FakeFigure:
        def tight_layout(self):
            return None

        def savefig(self, *args, **kwargs):
            return None

    class _FakePlt:
        def __init__(self):
            self.axis = AuditInfraPlotCompareTests._FakeAxis()
            self.figure = AuditInfraPlotCompareTests._FakeFigure()

        def subplots(self, *args, **kwargs):
            return self.figure, self.axis

        def Line2D(self, *args, **kwargs):
            return types.SimpleNamespace()

        def close(self, figure):
            return None

    def _analysis(self):
        return {
            "metric": "val_loss",
            "contrasts": [
                {
                    "baseline": "smelt",
                    "variant": "A",
                    "delta": -0.05,
                    "ci95_low": -0.09,
                    "ci95_high": -0.01,
                    "significant": True,
                    "confounded": False,
                },
                {
                    "baseline": "smelt",
                    "variant": "B",
                    "delta": 0.01,
                    "ci95_low": -0.02,
                    "ci95_high": 0.04,
                    "significant": False,
                    "confounded": False,
                },
                {
                    "baseline": "smelt",
                    "variant": "C_confounded",
                    "delta": -0.2,
                    "ci95_low": -0.3,
                    "ci95_high": -0.1,
                    "significant": True,
                    "confounded": True,
                },
            ],
            "aggregates": [],
        }

    def test_forest_marks_lowercase_true_significant_and_skips_confounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "contrasts.csv"
            experiment.write_comparison_csv_files(csv_path, self._analysis())
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            # 产出方契约：布尔写成小写 true/false；消费方必须按同一语义读。
            self.assertEqual(rows[0]["significant"], "true")
            self.assertEqual(rows[1]["significant"], "false")
            fake = self._FakePlt()
            with mock.patch.object(plot_compare, "plt", fake):
                plot_compare._plot_forest(rows, "val_loss", Path(tmp) / "forest.png", 160)
            self.assertEqual(len(fake.axis.errorbars), 2, "混杂对比必须跳过")
            self.assertNotEqual(fake.axis.errorbars[0]["markerfacecolor"], "none", "显著对比应实心")
            self.assertEqual(fake.axis.errorbars[1]["markerfacecolor"], "none", "不显著对比应空心")

    def test_forest_still_accepts_hand_written_capitalized_booleans(self):
        rows = [
            {
                "family": "baseline",
                "baseline": "smelt",
                "variant": "A",
                "delta": "-0.5",
                "ci95_low": "-0.7",
                "ci95_high": "-0.3",
                "significant": "True",
                "confounded": "",
            }
        ]
        fake = self._FakePlt()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plot_compare, "plt", fake):
            plot_compare._plot_forest(rows, "val_loss", Path(tmp) / "forest.png", 160)
        self.assertEqual(len(fake.axis.errorbars), 1)
        self.assertNotEqual(fake.axis.errorbars[0]["markerfacecolor"], "none")

    def test_csv_truthy_handles_common_spellings(self):
        for truthy in (True, "true", "True", "TRUE", " 1 ", "yes"):
            self.assertTrue(plot_compare._csv_truthy(truthy), truthy)
        for falsy in (False, "false", "False", "", None, "0", "no"):
            self.assertFalse(plot_compare._csv_truthy(falsy), falsy)


class AuditInfraCoverageRatchetTests(unittest.TestCase):
    """覆盖率棘轮门不得被 NaN/bool/越界基线静默关闭。"""

    _XML = (
        '<?xml version="1.0" ?>\n'
        '<coverage version="7.18.0" timestamp="1" lines-valid="100" lines-covered="50" '
        'line-rate="0.5" branches-valid="0" branches-covered="0" branch-rate="0" '
        'complexity="0"><packages/></coverage>\n'
    )

    def _run(self, baseline_text, *, xml_text=None, target=None):
        with tempfile.TemporaryDirectory() as tmp:
            coverage_path = Path(tmp) / "coverage.xml"
            baseline_path = Path(tmp) / "baseline.json"
            coverage_path.write_text(xml_text or self._XML, encoding="utf-8")
            baseline_path.write_text(baseline_text, encoding="utf-8")
            argv = [
                "--coverage",
                str(coverage_path),
                "--baseline",
                str(baseline_path),
            ]
            if target is not None:
                argv.extend(["--target", target])
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = coverage_ratchet.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_nan_baseline_is_rejected_instead_of_silently_passing(self):
        code, _stdout, stderr = self._run('{"measured_percent": NaN}')
        self.assertEqual(code, 2)
        self.assertIn("measured_percent", stderr)

    def test_boolean_and_out_of_range_baselines_are_rejected(self):
        for payload in ('{"measured_percent": true}', '{"measured_percent": 120}'):
            code, _stdout, _stderr = self._run(payload)
            self.assertEqual(code, 2, payload)

    def test_non_finite_target_is_rejected(self):
        code, _stdout, stderr = self._run('{"measured_percent": 50.0}', target="nan")
        self.assertEqual(code, 2)
        self.assertIn("--target", stderr)

    def test_real_regression_still_fails(self):
        code, stdout, stderr = self._run('{"measured_percent": 60.0}')
        self.assertEqual(code, 1)
        self.assertIn("覆盖率实测 50.00%", stdout)
        self.assertIn("低于基线", stderr)

    def test_passing_baseline_still_passes(self):
        code, stdout, _stderr = self._run('{"measured_percent": 50.0}')
        self.assertEqual(code, 0)
        self.assertIn("棘轮基线已通过", stdout)

    def test_inconsistent_coverage_line_counts_are_rejected(self):
        xml = self._XML.replace('lines-covered="50"', 'lines-covered="101"')
        code, _stdout, stderr = self._run('{"measured_percent": 50.0}', xml_text=xml)
        self.assertEqual(code, 2)
        self.assertIn("不自洽", stderr)


_VALID_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://smelt-isr.dev/schemas/example.json",
    "title": "Example",
    "type": "object",
}

_REGISTRY_PREREG = {
    "study_id": "smelt-isr-confirm-001",
    "frozen_commit": "309a97dbbe0c827748114d96336f5e4d21a9d8ec",
}

_LADDER_NEXT = {
    "study_id": "smelt-isr-confirm-002",
    "frozen_commit": "309a97dbbe0c827748114d96336f5e4d21a9d8ec",
    "primary_metric": "val_loss_at_common_step",
    "common_step": 2000,
    "min_effect": 0.01,
    "direction": "decrease",
    "baseline_mode": "smelt",
    "budget_match": "smelt",
    "comparisons": [["smelt", "B"]],
    "seeds": [52, 53, 54, 55, 56, 57],
    "notes": "independent replication with fresh seeds",
}


class AuditInfraSchemaGateTests(unittest.TestCase):
    """check-schemas 门：空目录/空必需字段必须失败，不能用告警放过。"""

    def _run(self, directory):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = schema_gate.main([str(directory)])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_empty_schema_directory_fails_instead_of_passing(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _stdout, stderr = self._run(tmp)
        self.assertEqual(code, 1)
        self.assertIn("未发现 *.json", stderr)

    def test_valid_schema_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "example.json").write_text(json.dumps(_VALID_SCHEMA), encoding="utf-8")
            code, stdout, stderr = self._run(tmp)
        self.assertEqual(code, 0, stderr)
        self.assertIn("1 个 JSON Schema 文件通过校验", stdout)

    def test_blank_id_and_duplicate_ids_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            blank = dict(_VALID_SCHEMA, **{"$id": "   "})
            (Path(tmp) / "blank.json").write_text(json.dumps(blank), encoding="utf-8")
            code, _stdout, stderr = self._run(tmp)
            self.assertEqual(code, 1)
            self.assertIn("非空字符串", stderr)
            (Path(tmp) / "blank.json").unlink()
            for name in ("one.json", "two.json"):
                (Path(tmp) / name).write_text(json.dumps(_VALID_SCHEMA), encoding="utf-8")
            code, _stdout, stderr = self._run(tmp)
            self.assertEqual(code, 1)
            self.assertIn("重复", stderr)


class AuditInfraDeviceAllocationTests(unittest.TestCase):
    """区组粒度下界必须按区组内同模式运行数加权。"""

    def _allocation(self, runs, devices, strategy="round_robin"):
        plan = {"plan_id": "p1", "runs": runs}
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "design_plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            return device_allocation.build_allocation(plan_path, devices, strategy, 0)

    def test_mode_lower_bound_counts_runs_inside_a_block(self):
        runs = [
            {"label": "smelt_lr_a", "mode": "smelt", "block": 1, "order_index": 1},
            {"label": "smelt_lr_b", "mode": "smelt", "block": 1, "order_index": 2},
            {"label": "A_seed2", "mode": "A", "block": 2, "order_index": 3},
        ]
        for strategy in ("round_robin", "lpt"):
            allocation = self._allocation(runs, ["gpu0", "gpu1"], strategy)
            balance = allocation["balance"]
            self.assertEqual(balance["mode_count_max_imbalance"], {"A": 1, "smelt": 2})
            divisibility = balance["divisibility"]
            # 两个 smelt 运行同属区组 1，整块落到一台设备 => 任何分配都
            # 躲不开 smelt 的 (2,0) 极差 2，下界不能报 1。
            self.assertEqual(
                divisibility["mode_imbalance_lower_bound"],
                {"A": 1, "smelt": 2},
                strategy,
            )
            self.assertEqual(divisibility["run_imbalance_lower_bound"], 1)

    def test_balanced_plan_still_reports_zero_lower_bounds(self):
        runs = [
            {"label": "smelt_s1", "mode": "smelt", "block": 1, "order_index": 1},
            {"label": "A_s1", "mode": "A", "block": 1, "order_index": 2},
            {"label": "smelt_s2", "mode": "smelt", "block": 2, "order_index": 3},
            {"label": "A_s2", "mode": "A", "block": 2, "order_index": 4},
        ]
        allocation = self._allocation(runs, ["gpu0", "gpu1"])
        divisibility = allocation["balance"]["divisibility"]
        self.assertEqual(divisibility["mode_imbalance_lower_bound"], {"A": 0, "smelt": 0})
        self.assertEqual(divisibility["run_imbalance_lower_bound"], 0)


class AuditInfraValidationScriptTests(unittest.TestCase):
    """独立校验脚本的路径与退出码契约。"""

    def test_validate_config_works_from_any_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "validate_config.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Validation passed", proc.stdout)

    def test_validate_analysis_preregistration_contract(self):
        valid = {
            "planned_metrics": ["val_loss_at_common_step"],
            "planned_contrasts": [["smelt", "A"]],
            "decision_rule": "Holm-adjusted paired t at alpha=0.05",
        }
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(analysis_preregistration.main([str(good)]), 0)

            duplicate = Path(tmp) / "duplicate.json"
            duplicate.write_text(
                json.dumps({**valid, "planned_contrasts": [["A", "smelt"], ["smelt", "A"]]}),
                encoding="utf-8",
            )
            self.assertEqual(analysis_preregistration.main([str(duplicate)]), 1)

            unknown = Path(tmp) / "unknown.json"
            unknown.write_text(json.dumps({**valid, "plan_metrics": []}), encoding="utf-8")
            self.assertEqual(analysis_preregistration.main([str(unknown)]), 1)

            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            self.assertEqual(analysis_preregistration.main([str(broken)]), 1)

    def test_validate_preregistration_accepts_example_and_rejects_damaged(self):
        schema = REPO_ROOT / "schemas" / "preregistration.v1.json"
        example = REPO_ROOT / "preregistration.example.json"
        self.assertEqual(preregistration_validator.main([str(example), str(schema)]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            damaged = Path(tmp) / "damaged.json"
            damaged.write_text(json.dumps({"study_id": "x"}), encoding="utf-8")
            self.assertEqual(preregistration_validator.main([str(damaged), str(schema)]), 1)

    def test_doc_reference_gate_detects_dangling_and_ignores_fences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "schemas").mkdir()
            (root / "schemas" / "real.json").write_text("{}", encoding="utf-8")
            (root / "docs" / "ok.md").write_text(
                "See [schema](../schemas/real.json#frag) and `schemas/real.json`.\n",
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(doc_references.main(["--root", tmp]), 0)
            (root / "docs" / "bad.md").write_text(
                "See [gone](missing.md) and `docs/gone.md`.\n"
                "```\n[x](fenced-missing.md)\n`docs/fenced-missing.md`\n```\n",
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = doc_references.main(["--root", tmp])
            self.assertEqual(code, 1)
            self.assertIn("missing.md", stderr.getvalue())
            self.assertIn("docs/gone.md", stderr.getvalue())
            self.assertNotIn("fenced-missing", stderr.getvalue())


class AuditInfraRegistryTests(unittest.TestCase):
    """注册锚点：空白外部标识不能被当成外部注册证据。"""

    def _stamp_and_verify(self, identifier, url=None):
        with tempfile.TemporaryDirectory() as tmp:
            prereg = Path(tmp) / "prereg.json"
            prereg.write_text(json.dumps(_REGISTRY_PREREG), encoding="utf-8")
            stamp = preregistration_registry.build_stamp(prereg, identifier, url, None)
            registry_path = Path(tmp) / "registry.json"
            registry_path.write_text(json.dumps(stamp), encoding="utf-8")
            report = preregistration_registry.verify_stamp(prereg, registry_path, None)
            return stamp, report

    def test_whitespace_identifier_is_local_and_warns(self):
        stamp, report = self._stamp_and_verify("   ", "  ")
        self.assertEqual(stamp["registry"]["kind"], "local")
        self.assertIsNone(stamp["registry"]["identifier"])
        self.assertIsNone(stamp["registry"]["url"])
        self.assertTrue(report["ok"])
        self.assertEqual(report["registry_kind"], "local")
        self.assertEqual(
            [warning["reason"] for warning in report["warnings"]],
            ["no_external_identifier"],
        )

    def test_real_identifier_remains_external_without_warning(self):
        stamp, report = self._stamp_and_verify("10.5281/zenodo.123456")
        self.assertEqual(stamp["registry"]["kind"], "external")
        self.assertEqual(stamp["registry"]["identifier"], "10.5281/zenodo.123456")
        self.assertTrue(report["ok"])
        self.assertEqual(report["registry_kind"], "external")
        self.assertEqual(report["warnings"], [])


class AuditInfraReplicationLadderTests(unittest.TestCase):
    """复制阶梯：上一阶段缺 study_id 时不能把任意文本误判为「引用」。"""

    def _report(self, prior):
        with tempfile.TemporaryDirectory() as tmp:
            prior_path = Path(tmp) / "prior.json"
            next_path = Path(tmp) / "next.json"
            prior_path.write_text(json.dumps(prior), encoding="utf-8")
            next_path.write_text(json.dumps(_LADDER_NEXT), encoding="utf-8")
            return replication_ladder.build_check_report(
                next_path, prior_path, None, "replication", False
            )

    def _prior(self, **overrides):
        payload = {
            "study_id": "smelt-isr-confirm-001",
            "frozen_commit": "abc123",
            "primary_metric": "val_loss_at_common_step",
            "direction": "decrease",
            "seeds": [42, 43, 44, 45, 46, 47],
        }
        payload.update(overrides)
        return payload

    def test_missing_prior_study_id_does_not_trigger_false_pooling_violation(self):
        prior = self._prior()
        prior.pop("study_id")
        report = self._report(prior)
        reasons = [problem["reason"] for problem in report["problems"]]
        self.assertNotIn("pooling_referenced_without_meta_declaration", reasons)
        self.assertTrue(report["ok"], report["problems"])

    def test_real_prior_reference_without_meta_declaration_is_still_flagged(self):
        prior = self._prior()
        report = self._report(prior)
        # 默认 notes 不含上一阶段 study_id => 不触发 L4。
        self.assertTrue(report["ok"], report["problems"])
        referencing = dict(
            _LADDER_NEXT,
            notes="延续 smelt-isr-confirm-001 的队列，把两轮种子拼进同一个均值",
        )
        with tempfile.TemporaryDirectory() as tmp:
            prior_path = Path(tmp) / "prior.json"
            next_path = Path(tmp) / "next.json"
            prior_path.write_text(json.dumps(prior), encoding="utf-8")
            next_path.write_text(json.dumps(referencing), encoding="utf-8")
            flagged = replication_ladder.build_check_report(
                next_path, prior_path, None, "replication", False
            )
        self.assertFalse(flagged["ok"])
        self.assertIn(
            "pooling_referenced_without_meta_declaration",
            [problem["reason"] for problem in flagged["problems"]],
        )


class AuditInfraDesignSummaryTests(unittest.TestCase):
    """设计评审摘要：处理单元身份必须覆盖全部处理轴，而非只看 mode。"""

    @staticmethod
    def _tuning_runs(complete=True):
        runs = []
        for block, seed in ((1, 42), (2, 43)):
            runs.append(
                _short_run(block, seed, 1, f"lr1e-5_s{seed}", tuning_axis="lr", tuning_value=1e-5)
            )
            if complete or block == 1:
                runs.append(
                    _short_run(
                        block, seed, 2, f"lr1e-4_s{seed}", tuning_axis="lr", tuning_value=1e-4
                    )
                )
            runs.append(_short_run(block, seed, 3, f"base_s{seed}", tuning_axis="base"))
        return runs

    @staticmethod
    def _relevant(warnings):
        return [warning for warning in warnings if "重复" in warning or "区组" in warning]

    def test_valid_tuning_plan_is_not_flagged_as_pseudo_replication(self):
        warnings = design_summary.design_review_warnings({"runs": self._tuning_runs(complete=True)})
        self.assertEqual(self._relevant(warnings), [])

    def test_incomplete_block_missing_one_tuning_arm_is_flagged(self):
        warnings = design_summary.design_review_warnings(
            {"runs": self._tuning_runs(complete=False)}
        )
        relevant = self._relevant(warnings)
        self.assertEqual(len(relevant), 1, relevant)
        self.assertIn("区组 2 的处理集与主区组不一致", relevant[0])
        # 缺的是 block 2 未包含的 lr=1e-4 臂（_tuning_runs 只给 block 1 加了它）。
        self.assertIn("tuning_axis=lr,tuning_value=0.0001", relevant[0])

    def test_true_pseudo_replication_is_still_flagged(self):
        runs = [
            _short_run(1, 42, 1, "smelt_seed42_a"),
            _short_run(2, 42, 2, "smelt_seed42_b"),
        ]
        warnings = design_summary.design_review_warnings({"runs": runs})
        relevant = self._relevant(warnings)
        self.assertEqual(len(relevant), 1, relevant)
        self.assertIn("重复的（处理单元, 种子）", relevant[0])
        self.assertIn("seed=42", relevant[0])

    def test_render_is_deterministic_for_same_plan(self):
        plan = {"runs": self._tuning_runs(complete=True), "plan_id": "0" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "design_plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            payload, digest = design_summary.load_plan(path)
            first = design_summary.render_design_summary(payload, path, digest)
            second = design_summary.render_design_summary(payload, path, digest)
        self.assertEqual(first, second)
        self.assertIn("设计评审摘要", first)

    def test_render_uses_actual_budget_and_pilot_ucb_field_names(self):
        plan = {
            "plan_id": "0" * 64,
            "runs": self._tuning_runs(complete=True),
            "budget_design": {
                "available": True,
                "feasible_within_budget": False,
                "actions": ["raise budget"],
            },
            "pilot_evidence": {
                "uncertainty": {
                    "by_confidence_level": {
                        "0.95": {
                            "paired_sd_relative": 0.12,
                            "attrition_rate": 0.4,
                        }
                    }
                }
            },
        }
        text = design_summary.render_design_summary(
            plan,
            Path("design_plan.json"),
            "a" * 64,
        )
        self.assertIn("预算不足", text)
        self.assertIn("raise budget", text)
        self.assertIn("| 0.95 | 0.12 | 0.4 |", text)


if __name__ == "__main__":
    unittest.main()
