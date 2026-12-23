"""主审计与预注册复审（2026-12）确认缺陷的回归测试。

每个测试类对应复审清单里的一个已确认缺陷，防止同类问题回归：

1. ``--design-pilot-runs`` 把真实试点运行判为不可比：规划/预检路径
   看到的 ``selection_metric`` 仍是 argparse 默认的 ``None``；
2. 等价界声明在 ``power`` 块时，JSON Schema、Python 校验器与
   ``preregistration_apply`` 读法不一致；
3. 就绪度预算门把原始预注册块（而非训练入口的计算记录）交给设计
   计划，把可行设计报成「预算与功效需求冲突」；
4. 特性关闭时的方法学键（种子/margin）被分析覆盖核对与数据计划
   差异无条件比较；
5. ``comparison_analysis.json`` 的 ``preregistration_detail`` 读取
   覆盖核对从不产出的键；
6. 研究账本核对的两处边界输入（末条记录缺哈希、备注含 U+2028）；
7. JSON Schema 拒绝 Python 校验器视为「未声明」的可选子键显式 null；
8. 复现包把续跑后的 ``run_metadata``（最后一次续跑）当作溯源；
9. 多因子对比的结论卡片丢失研究问题标签；
10. 就绪度建议的序号被加了两次；
11. ``--trajectory`` 把对比条目而不是运行行交给轨迹分析。

Run with: python -m unittest discover -s tests -v
"""

from tests._core_support import *
from tests._core_support import _tiny_config

import argparse
import copy
import hashlib
import io
import json
import subprocess
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from exp.analysis.preregistration_schema_consistency import _sample_payloads
from exp.part_051_repro_package import (
    _collect_run_evidence,
    _environment_id_from_config,
    export_reproducibility_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "preregistration.v1.json"
EXAMPLE_PATH = REPO_ROOT / "preregistration.example.json"


def _example_preregistration() -> dict:
    """仓库示例预注册文件的深拷贝（两侧校验都通过的基准载荷）。"""
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def _schema_errors(payload: dict) -> list:
    """JSON Schema 侧的判定（错误消息列表，空列表表示接受）。"""
    try:
        import jsonschema
    except ImportError as error:  # pragma: no cover - 依赖缺失时跳过
        raise unittest.SkipTest("jsonschema 未安装，跳过 Schema 行为对照") from error
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft7Validator(schema)
    return [error.message for error in validator.iter_errors(payload)]


# ---------------------------------------------------------------------------
# 1. 试点可比性协议里的选型/早停指标
# ---------------------------------------------------------------------------


class PilotSelectionMetricDefaultTests(unittest.TestCase):
    """规划/预检路径必须看到与真实运行相同的生效选型指标。"""

    def _recorded_pilot_protocol(self) -> dict:
        """真实运行写入 comparison_protocol 的协议（训练入口已解析选型指标）。"""
        run_args = argparse.Namespace(
            lr=1e-3,
            warmup_steps=1,
            steps=2,
            weight_decay=0.0,
            grad_clip=1.0,
            batch_size=1,
            selection_metric="val_loss",
        )
        return experiment.build_comparison_protocol(_tiny_config(), run_args)

    def test_unset_selection_metric_resolves_to_the_training_default(self):
        protocol = self._recorded_pilot_protocol()
        self.assertEqual(protocol["selection_metric"], "val_loss")
        # --plan-design / --design-readiness：预注册主指标是派生指标，
        # args.selection_metric 仍是 argparse 默认的 None。
        plan_args = argparse.Namespace(selection_metric=None)
        prereg = {"primary_metric": "val_loss_at_common_step"}
        expected = experiment._pilot_expected_comparability_protocol(
            plan_args,
            prereg,
            "val_loss_at_common_step",
            20,
        )
        # 修复前期望值是 None，真实完成的试点运行被判为不可比。
        self.assertEqual(expected["selection_metric"], "val_loss")
        item = experiment._pilot_comparability_item(
            "selection_metric",
            "evaluation",
            "blocking",
            expected,
            [
                {
                    "run": "pilot",
                    "protocol": protocol,
                    "protocol_recorded_keys": sorted(protocol),
                }
            ],
        )
        self.assertEqual(item["status"], "match")

    def test_default_follows_a_selectable_primary_metric(self):
        expected = experiment._pilot_expected_comparability_protocol(
            argparse.Namespace(selection_metric=None),
            {"primary_metric": "val_macro_f1"},
            "val_macro_f1",
            20,
        )
        self.assertEqual(expected["selection_metric"], "val_macro_f1")

    def test_explicit_selection_metric_is_kept(self):
        expected = experiment._pilot_expected_comparability_protocol(
            argparse.Namespace(selection_metric="val_token_accuracy"),
            {"primary_metric": "val_loss_at_common_step"},
            "val_loss_at_common_step",
            20,
        )
        self.assertEqual(expected["selection_metric"], "val_token_accuracy")

    def test_missing_attribute_stays_unrecorded(self):
        expected = experiment._pilot_expected_comparability_protocol(
            argparse.Namespace(),
            {},
            "val_loss",
            None,
        )
        # args 上没有该属性时保持缺失（not_recorded），不能凭空造期望值。
        self.assertNotIn("selection_metric", expected)


# ---------------------------------------------------------------------------
# 2. 等价界声明在 power 块
# ---------------------------------------------------------------------------


class EquivalenceMarginPowerBlockTests(unittest.TestCase):
    """等价界可声明在顶层或 power 块（顶层优先），所有读者口径一致。"""

    def _payload(self, margin, *, plan_equivalence=False, acknowledged=False) -> dict:
        payload = _example_preregistration()
        payload.pop("equivalence_margin")
        payload["power"]["equivalence_margin"] = margin
        payload["power"]["plan_equivalence"] = plan_equivalence
        if acknowledged:
            payload["power"]["underpowered_acknowledged"] = True
            payload["power"]["justification"] = "回归测试用的功效不足说明"
        return payload

    def _apply(self, payload: dict, **args_attributes):
        args = argparse.Namespace(mode="B", **args_attributes)
        applied, error = experiment.preregistration_apply(
            args,
            copy.deepcopy(payload),
            current_commit=payload["frozen_commit"],
            working_tree_dirty=False,
        )
        return args, applied, error

    def test_schema_and_python_accept_margin_declared_only_in_power_block(self):
        payload = self._payload(0.005, plan_equivalence=True, acknowledged=True)
        self.assertIsNone(experiment.preregistration_schema_error(copy.deepcopy(payload)))
        self.assertEqual(_schema_errors(payload), [])

    def test_apply_uses_power_block_margin_when_top_level_is_absent(self):
        # 修复前 apply 只读顶层：power 块里的界永远到不了运行里。
        args, applied, error = self._apply(self._payload(0.005))
        self.assertIsNone(error)
        self.assertEqual(args.equivalence_margin, 0.005)
        self.assertIn("power.equivalence_margin", applied)

    def test_top_level_margin_wins_when_both_are_declared(self):
        payload = _example_preregistration()
        payload["power"]["equivalence_margin"] = 0.005
        args, applied, error = self._apply(payload)
        self.assertIsNone(error)
        self.assertEqual(args.equivalence_margin, payload["equivalence_margin"])
        self.assertIn("equivalence_margin", applied)
        self.assertNotIn("power.equivalence_margin", applied)

    def test_explicit_cli_margin_follows_respect_explicit_semantics(self):
        payload = self._payload(0.005)
        argv = ["experiment.py", "--equivalence-margin", "0.02"]
        with mock.patch.object(sys, "argv", argv):
            _args, applied, error = self._apply(payload, equivalence_margin=0.02)
        # 命令行显式给出冲突值：拒绝启动，且不算「由文件补齐」。
        self.assertIsNotNone(error)
        self.assertIn("power.equivalence_margin", error)
        self.assertNotIn("power.equivalence_margin", applied)
        # 显式给出且与预注册一致：不报冲突，也不算「由文件补齐」。
        argv = ["experiment.py", "--equivalence-margin", "0.005"]
        with mock.patch.object(sys, "argv", argv):
            _args, applied, error = self._apply(payload, equivalence_margin=0.005)
        self.assertIsNone(error)
        self.assertNotIn("power.equivalence_margin", applied)

    def test_power_block_margin_wider_than_min_effect_is_rejected(self):
        # 修复前该规则只读顶层，power 块里宽于 min_effect 的界会被接受。
        error = experiment.preregistration_schema_error(self._payload(0.5))
        self.assertIsNotNone(error)
        self.assertIn("equivalence_margin", error)
        self.assertIn("min_effect", error)
        # 顶层已声明时顶层优先：power 块的取值不再参与该约束。
        payload = _example_preregistration()
        payload["power"]["equivalence_margin"] = 0.5
        self.assertIsNone(experiment.preregistration_schema_error(payload))

    def test_power_block_null_margin_means_not_declared(self):
        payload = self._payload(None, plan_equivalence=True)
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("equivalence_margin", error)
        self.assertTrue(_schema_errors(payload))

    def test_consistency_samples_cover_the_power_block_margin(self):
        labels = {
            label for label, _payload, _accepted in _sample_payloads(_example_preregistration())
        }
        self.assertIn("等价界只声明在 power 块", labels)


# ---------------------------------------------------------------------------
# 3. 就绪度预算门的预览记录
# ---------------------------------------------------------------------------


def _readiness_payload() -> dict:
    payload = _example_preregistration()
    payload["compute_budget"] = {"max_total_training_hours": 100000.0}
    return payload


def _preview_record_captured_by_gate(payload: dict, args: argparse.Namespace) -> dict:
    """运行就绪度预算门，截获它交给 write_design_plan 的预注册记录。"""
    captured = {}

    def _capture(out_root, ordered, scheme, order_seed, gate_args, **kwargs):
        captured["record"] = copy.deepcopy(gate_args.preregistration_record)
        return {
            "plan_id": "capture",
            "planned_runs": len(ordered),
            "order_scheme": scheme,
        }

    plan = [{"mode": mode, "seed": seed} for seed in (42, 43, 44) for mode in ("A", "B")]
    report_state = {
        "preregistration_payload": payload,
        "preregistration_file_sha256": "f" * 64,
        "preregistration_applied_fields": ["primary_metric"],
    }
    with mock.patch.object(experiment, "write_design_plan", _capture):
        experiment._readiness_budget_gate(args, report_state, plan)
    return captured["record"]


class ReadinessBudgetGateRecordTests(unittest.TestCase):
    """就绪度预算门交给设计计划的必须是训练入口同一口径的计算记录。"""

    def test_preview_record_is_the_computed_preregistration_record(self):
        payload = _readiness_payload()
        args = argparse.Namespace(preregistration="prereg.json")
        record = _preview_record_captured_by_gate(payload, args)
        # 训练入口写入 config.json / 传给设计计划的记录。
        expected = experiment.preregistration_record(
            payload,
            "prereg.json",
            "f" * 64,
            ["primary_metric"],
            args,
        )
        self.assertEqual(record, expected)
        # power 块是重算过的功效计划，而不是原始声明。
        self.assertEqual(record["power"]["min_effect_relative"], payload["min_effect"])
        self.assertIsInstance(record["power"]["required_seeds_with_attrition"], int)

    def test_budget_negotiation_sees_the_power_requirement(self):
        payload = _readiness_payload()
        record = _preview_record_captured_by_gate(
            payload,
            argparse.Namespace(preregistration="prereg.json"),
        )
        wall_clock = {"available": True, "estimated_total_training_hours": 0.2}
        feasible = experiment.plan_budget_design(
            record["power"],
            record,
            wall_clock,
            len(payload["seeds"]),
        )
        self.assertEqual(
            feasible["required_seed_blocks"],
            record["power"]["required_seeds_with_attrition"],
        )
        self.assertTrue(feasible["feasible_within_budget"])
        # 对照：原始预注册块的 power 没有重算字段，协商读不到功效需求。
        raw = experiment.plan_budget_design(
            payload["power"],
            payload,
            wall_clock,
            len(payload["seeds"]),
        )
        self.assertIsNone(raw["required_seed_blocks"])
        self.assertFalse(raw["feasible_within_budget"])


# ---------------------------------------------------------------------------
# 4. 特性关闭时的方法学键
# ---------------------------------------------------------------------------


def _methodology_args(**overrides) -> argparse.Namespace:
    base = {
        "data_methodology_audit": False,
        "shift_null_permutations": None,
        "shift_null_seed": None,
        "train_drift_blocks": None,
        "group_length_diagnostics": None,
        "near_dup_threshold_sensitivity": None,
        "near_dup_containment_audit": None,
        "near_dup_sensitivity_margin": None,
        "resplit_count": None,
        "resplit_sensitivity_audit": False,
        "resplit_seed": None,
        "time_order_evidence": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _coverage_payload(declared: dict) -> dict:
    return {
        "study_id": "s",
        "comparisons": [["A", "B"]],
        "seeds": [1, 2, 3],
        "primary_metric": "val_loss",
        "baseline_mode": "A",
        "common_step": 10,
        "data": {
            "sha256": "a" * 64,
            "split_policy": "contiguous",
            "val_fraction": 0.1,
            "test_fraction": 0.1,
            "methodology_extensions": declared,
        },
    }


def _coverage_rows(settings: dict) -> list:
    rows = []
    for mode in ("A", "B"):
        for seed in (1, 2, 3):
            rows.append(
                {
                    "run": f"{mode}-{seed}",
                    "mode": mode,
                    "seed": seed,
                    "protocol": {
                        "data_sha256": "a" * 64,
                        "split_policy": "contiguous",
                        "val_fraction": 0.1,
                        "test_fraction": 0.1,
                        **settings,
                    },
                    "preregistration_record": {
                        "study_id": "s",
                        "run_mode": mode,
                        "run_seed": seed,
                    },
                }
            )
    return rows


def _expected_data_block(payload: dict, settings: dict) -> dict:
    """数据计划里的 preregistration_data_block：方法论扩展取生效设置。"""
    return {
        **payload["data"],
        "methodology_extensions": {
            key: settings[key] for key in experiment._DATA_METHODOLOGY_SETTING_DEFAULTS
        },
    }


class ConditionalMethodologyKeyTests(unittest.TestCase):
    """分析覆盖核对与数据计划差异沿用训练门的三条「特性关闭则不核对」。"""

    _CONDITIONAL_KEYS = ("shift_null_seed", "near_dup_sensitivity_margin", "resplit_seed")

    def test_keys_are_skipped_when_the_feature_is_off(self):
        cases = (
            ("shift_null_seed", {"shift_null_seed": 7}),
            ("near_dup_sensitivity_margin", {"near_dup_sensitivity_margin": 0.4}),
            ("resplit_seed", {"resplit_seed": 7}),
        )
        for key, overrides in cases:
            with self.subTest(key=key):
                args = _methodology_args(**overrides)
                settings = experiment.data_methodology_effective_settings(args)
                # 参照：训练入口的门在特性关闭时不比较该键。
                self.assertIsNone(experiment.preregistration_methodology_extensions_error({}, args))
                payload = _coverage_payload({})
                coverage = experiment.preregistration_analysis_coverage(
                    _coverage_rows(settings),
                    payload,
                    metric="val_loss",
                    baseline_mode="A",
                    common_step=10,
                )
                self.assertEqual(coverage["data_mismatches"], [])
                self.assertTrue(coverage["ok"], coverage["errors"])
                differences = experiment.data_plan_differences(
                    payload["data"],
                    _expected_data_block(payload, settings),
                )
                self.assertEqual(differences, [])

    def test_mismatches_are_still_reported_when_the_feature_is_on(self):
        args = _methodology_args(
            shift_null_permutations=8,
            shift_null_seed=9,
            near_dup_threshold_sensitivity=True,
            near_dup_sensitivity_margin=0.2,
            resplit_count=4,
            resplit_seed=11,
        )
        settings = experiment.data_methodology_effective_settings(args)
        declared = {
            "shift_null_permutations": 8,
            "shift_null_seed": 1,
            "near_dup_threshold_sensitivity": True,
            "near_dup_sensitivity_margin": 0.1,
            "resplit_count": 4,
            "resplit_seed": 1,
        }
        payload = _coverage_payload(declared)
        coverage = experiment.preregistration_analysis_coverage(
            _coverage_rows(settings),
            payload,
            metric="val_loss",
            baseline_mode="A",
            common_step=10,
        )
        mismatched = {item["field"] for item in coverage["data_mismatches"]}
        differences = experiment.data_plan_differences(
            payload["data"],
            _expected_data_block(payload, settings),
        )
        fields = {item["field"] for item in differences}
        for key in self._CONDITIONAL_KEYS:
            self.assertIn(f"methodology_extensions.{key}", mismatched)
            self.assertIn(f"data.methodology_extensions.{key}", fields)
        self.assertFalse(coverage["ok"])

    def test_corrupt_resplit_count_is_treated_as_off(self):
        # 与 shift_null_permutations 同一宽松口径：损坏值折叠为 0，
        # 不让原生异常炸掉整份覆盖核对。
        args = _methodology_args(resplit_seed=7)
        settings = experiment.data_methodology_effective_settings(args)
        settings["resplit_count"] = {"bad": 1}
        coverage = experiment.preregistration_analysis_coverage(
            _coverage_rows(settings),
            _coverage_payload({"resplit_count": 0}),
            metric="val_loss",
            baseline_mode="A",
            common_step=10,
        )
        self.assertNotIn(
            "methodology_extensions.resplit_seed",
            {item["field"] for item in coverage["data_mismatches"]},
        )


# ---------------------------------------------------------------------------
# 5 + 11. comparison_analysis.json 的预注册摘要与轨迹分析（CLI 端到端）
# ---------------------------------------------------------------------------

_COMPARE_STUDY = "scratch-main-audit-compare"
_COMPARE_DATA_SHA = "a" * 64
_COMPARE_REPORT_CACHE: dict = {}


def _compare_preregistration() -> dict:
    return {
        "study_id": _COMPARE_STUDY,
        "frozen_commit": "abc1234",
        "primary_metric": "val_loss",
        "common_step": 300,
        "min_effect": 0.01,
        "direction": "decrease",
        "baseline_mode": "A",
        "comparisons": [["A", "B"]],
        "seeds": [1, 2, 3],
        "budget_match": None,
        "data": {
            "sha256": _COMPARE_DATA_SHA,
            "split_policy": "contiguous",
            "val_fraction": 0.1,
            "test_fraction": 0.1,
        },
        "equivalence_margin": 0.01,
    }


def _write_compare_run(root: Path, name: str, mode: str, seed: int, prereg_sha: str) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    config = {
        "config": {"mode": mode, "seed": seed},
        "args": {"mode": mode, "seed": seed},
        "comparison_protocol": {
            "data_sha256": _COMPARE_DATA_SHA,
            "split_policy": "contiguous",
            "val_fraction": 0.1,
            "test_fraction": 0.1,
            "selection_metric": "val_loss",
        },
        "preregistration": {
            "study_id": _COMPARE_STUDY,
            "file_sha256": prereg_sha,
            "run_mode": mode,
            "run_seed": seed,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    records = [
        {"step": 100 * (index + 1), "val_loss": 2.0 - 0.1 * index + 0.01 * seed}
        for index in range(6)
    ]
    records.append({"step": "final", "val_loss": records[-1]["val_loss"]})
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )
    return run_dir


def _compare_report_with_preregistration() -> dict:
    """跑一次 ``--compare --compare-preregistration --trajectory`` 并缓存报告。

    子进程导入 ``exp`` 很慢，同一份报告供缺陷 5 与缺陷 11 的测试共用。
    返回 ``{"report": comparison_analysis.json, "stdout": 终端输出}``。
    """
    if "report" not in _COMPARE_REPORT_CACHE:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg_path = root / "prereg.json"
            prereg_path.write_text(
                json.dumps(_compare_preregistration(), ensure_ascii=False),
                encoding="utf-8",
            )
            prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
            run_dirs = [
                _write_compare_run(root, f"{mode}_seed{seed}", mode, seed, prereg_sha)
                for mode in ("A", "B")
                for seed in (1, 2, 3)
            ]
            report_path = root / "comparison_analysis.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "experiment.py",
                    "--compare",
                    *[str(path) for path in run_dirs],
                    "--compare-preregistration",
                    str(prereg_path),
                    "--compare-baseline",
                    "A",
                    "--compare-metric",
                    "val_loss",
                    "--common-step",
                    "300",
                    "--equivalence-margin",
                    "0.01",
                    "--trajectory",
                    "--compare-report",
                    str(report_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=900,
            )
            assert result.returncode == 0, result.stderr
            _COMPARE_REPORT_CACHE["report"] = json.loads(report_path.read_text(encoding="utf-8"))
            _COMPARE_REPORT_CACHE["stdout"] = result.stdout
    return _COMPARE_REPORT_CACHE


class CompareReportPreregistrationDetailTests(unittest.TestCase):
    """``preregistration_detail`` 必须映射覆盖核对真正产出的键。"""

    def test_fully_covered_analysis_is_summarised_as_matching(self):
        report = _compare_report_with_preregistration()["report"]
        coverage = report["preregistration_coverage"]
        self.assertTrue(coverage["ok"], coverage["errors"])
        detail = report["preregistration_detail"]
        self.assertEqual(detail["study_id"], _COMPARE_STUDY)
        self.assertTrue(detail["ok"])
        for key in (
            "missing_comparisons",
            "missing_seed_cells",
            "extra_seed_cells",
            "preregistration_mismatches",
            "data_mismatches",
        ):
            self.assertEqual(detail[key], [], key)
        # 修复前读取的是覆盖核对从不产出的键：一份完整覆盖且与预注册
        # 一致的分析会被写成 study_id_match=False /
        # comparison_arms_present=False。
        for stale in ("study_id_match", "comparison_arms_present", "seed_coverage_summary"):
            self.assertNotIn(stale, detail)
        self.assertNotIn("protocol_mismatches", detail)


class TrajectoryCliWiringTests(unittest.TestCase):
    """``--trajectory`` 必须拿到带 mode/path/seed 的运行行。"""

    def test_trajectory_report_is_available_from_the_cli(self):
        run = _compare_report_with_preregistration()
        trajectory = run["report"]["trajectory_analysis"]
        # 修复前传入的是对比条目（没有 mode/path/seed），恒报不可用。
        self.assertTrue(trajectory["available"], trajectory.get("reason"))
        self.assertNotIn("不足两个不同的模式", run["stdout"])
        self.assertEqual(trajectory["metric"], "val_loss")
        # 模式对优先取分析基线（--compare-baseline）与首个其它模式。
        self.assertEqual(trajectory["baseline_mode"], "A")
        self.assertEqual(trajectory["variant_mode"], "B")
        self.assertTrue(trajectory["cells"])


# ---------------------------------------------------------------------------
# 6. 账本核对的两处边界输入
# ---------------------------------------------------------------------------


class ResearchLedgerEdgeTests(unittest.TestCase):
    """账本核对不能先于报告抛异常，也不能被备注里的行分隔符打断。"""

    def test_verify_reports_missing_hash_on_last_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "history.jsonl"
            experiment.design_history_append(ledger, "plan_frozen", note="first")
            experiment.design_history_append(ledger, "note", note="second")
            # 删掉末条记录的指纹（哈希链与行号本身保持完好）。
            lines = ledger.read_text(encoding="utf-8").split("\n")
            last = json.loads(lines[-2])
            last.pop("record_sha256")
            lines[-2] = json.dumps(last, ensure_ascii=False)
            ledger.write_text("\n".join(lines), encoding="utf-8")
            # 修复前这里抛 KeyError('record_sha256')，调用方拿不到核对报告。
            report = experiment.design_history_verify(ledger, check_refs=False)
            self.assertFalse(report["ok"])
            self.assertEqual(len(report["issues"]), 1, report["issues"])
            self.assertIn("record_sha256", report["issues"][0])
            self.assertEqual(report["records"], 2)
            self.assertEqual(report["head_sha256"], "")
            # 断链账本拒绝继续追加。
            with self.assertRaises(ValueError):
                experiment.design_history_append(ledger, "note", note="after tamper")

    def test_notes_with_unicode_line_separators_keep_the_ledger_usable(self):
        for separator in ("\u2028", "\u2029", "\u0085"):
            with self.subTest(separator=hex(ord(separator))), tempfile.TemporaryDirectory() as tmp:
                ledger = Path(tmp) / "history.jsonl"
                first = experiment.design_history_append(
                    ledger,
                    "note",
                    note=f"行分隔符{separator}写在备注里",
                )
                report = experiment.design_history_verify(ledger, check_refs=False)
                self.assertTrue(report["ok"], report["issues"])
                self.assertEqual(report["records"], 1)
                self.assertEqual(report["head_sha256"], first["record_sha256"])
                # 修复前追加会因「第 1 行不是合法 JSON」失败。
                second = experiment.design_history_append(ledger, "note", note="next")
                self.assertEqual(second["index"], 1)
                report = experiment.design_history_verify(ledger, check_refs=False)
                self.assertTrue(report["ok"], report["issues"])
                self.assertEqual(report["records"], 2)

    def test_corrupt_line_is_still_reported_with_its_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "history.jsonl"
            experiment.design_history_append(ledger, "note", note="first")
            with ledger.open("a", encoding="utf-8") as handle:
                handle.write("{not json\n")
            # 真正损坏的行仍被拒绝，且行号与按 "\n" 分行的口径一致。
            report = experiment.design_history_verify(ledger, check_refs=False)
            self.assertFalse(report["ok"])
            self.assertTrue(
                any("第 2 行不是合法 JSON" in issue for issue in report["issues"]),
                report["issues"],
            )
            with self.assertRaises(ValueError) as context:
                experiment.design_history_append(ledger, "note", note="after corrupt line")
            self.assertIn("第 2 行不是合法 JSON", str(context.exception))


# ---------------------------------------------------------------------------
# 7. JSON Schema 对可选子键显式 null 的判定
# ---------------------------------------------------------------------------

_NULLABLE_SUB_KEYS = (
    ("stopping_rules", "interim_look_steps"),
    ("stopping_rules", "boundary_shape"),
    ("stopping_rules", "extension_requires_new_preregistration"),
    ("exclusion_criteria", "exclusion_rules"),
    ("exclusion_criteria", "note"),
    ("meta_analysis", "alpha"),
    ("meta_analysis", "note"),
    ("analysis_degrees_of_freedom", "declared_metrics"),
    ("analysis_degrees_of_freedom", "declared_comparisons"),
    ("analysis_degrees_of_freedom", "window_policy"),
    ("analysis_degrees_of_freedom", "exclusion_policy"),
    ("analysis_degrees_of_freedom", "subgroup_analysis"),
    ("analysis_degrees_of_freedom", "subgroup_definitions"),
    ("time_to_quality", "note"),
    ("power", "justification"),
    ("power", "equivalence_margin"),
)
_NULLABLE_DATA_KEYS = ("entity_manifest_sha256", "time_order_manifest_sha256")


class SchemaOptionalNullTests(unittest.TestCase):
    """Python 视为「未声明」的显式 null，JSON Schema 必须同样接受。"""

    def test_optional_sub_keys_accept_explicit_null_on_both_sides(self):
        for block, key in _NULLABLE_SUB_KEYS:
            with self.subTest(block=block, key=key):
                payload = _example_preregistration()
                payload[block][key] = None
                self.assertIsNone(experiment.preregistration_schema_error(copy.deepcopy(payload)))
                self.assertEqual(_schema_errors(payload), [])

    def test_data_manifest_fingerprints_accept_explicit_null(self):
        for key in _NULLABLE_DATA_KEYS:
            with self.subTest(key=key):
                payload = _example_preregistration()
                payload["data"][key] = None
                self.assertIsNone(experiment.preregistration_schema_error(copy.deepcopy(payload)))
                self.assertEqual(_schema_errors(payload), [])

    def test_null_is_not_confused_with_invalid_values(self):
        # 放行的只有 null：非法取值仍被两侧拒绝，条件约束不受影响。
        cases = (
            ("stopping_rules", "boundary_shape", "linear"),
            ("stopping_rules", "interim_look_steps", [0]),
            ("meta_analysis", "alpha", 1.5),
        )
        for block, key, value in cases:
            with self.subTest(block=block, key=key):
                payload = _example_preregistration()
                payload[block][key] = value
                self.assertIsNotNone(experiment.preregistration_schema_error(payload))
                self.assertTrue(_schema_errors(payload))
        # underpowered_acknowledged=true 时，null 的 justification 仍被拒绝。
        payload = _example_preregistration()
        payload["power"]["underpowered_acknowledged"] = True
        payload["power"]["justification"] = None
        self.assertIsNotNone(experiment.preregistration_schema_error(payload))
        self.assertTrue(_schema_errors(payload))
        # 全零占位的清单指纹仍被拒绝。
        payload = _example_preregistration()
        payload["data"]["entity_manifest_sha256"] = "0" * 64
        self.assertIsNotNone(experiment.preregistration_schema_error(payload))
        self.assertTrue(_schema_errors(payload))

    def test_schema_consistency_check_covers_the_nullable_sub_keys(self):
        from exp.analysis.preregistration_schema_consistency import (
            preregistration_schema_consistency_errors,
        )

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(
            preregistration_schema_consistency_errors(schema, _example_preregistration()),
            [],
        )


# ---------------------------------------------------------------------------
# 8. 复现包溯源
# ---------------------------------------------------------------------------


# 续跑后的 config.json 同时带两份元数据：run_metadata 是最后一次续跑
# 重写的，original_run_metadata 是最初一次运行的快照。
_ORIGINAL_RUN_METADATA = {
    "timestamp_utc": "2026-01-01T00:00:00+00:00",
    "script_sha256": "a" * 64,
    "source_tree_sha256": "b" * 64,
    "git_commit": "c" * 40,
    "command": "python experiment.py --mode B --seed 42",
}
_RESUME_RUN_METADATA = {
    "timestamp_utc": "2026-02-02T00:00:00+00:00",
    "script_sha256": "d" * 64,
    "source_tree_sha256": "e" * 64,
    "git_commit": "f" * 40,
    "command": "python experiment.py --resume runs/B_seed42",
}


class ReproPackageResumeProvenanceTests(unittest.TestCase):
    """续跑后的运行，复现包的溯源仍取最初一次运行的快照。"""

    _ORIGINAL = _ORIGINAL_RUN_METADATA
    _RESUME = _RESUME_RUN_METADATA

    def _write_run(self, root: Path, config: dict) -> Path:
        run_dir = root / "B_seed42"
        run_dir.mkdir()
        (run_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False),
            encoding="utf-8",
        )
        return run_dir

    def test_summary_uses_the_original_run_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_run(
                Path(tmp),
                {"run_metadata": self._RESUME, "original_run_metadata": self._ORIGINAL},
            )
            summary = _collect_run_evidence(run_dir)["summary"]
            # 修复前取的是最后一次续跑的 run_metadata。
            self.assertEqual(summary["run_started_utc"], self._ORIGINAL["timestamp_utc"])
            self.assertEqual(summary["command"], self._ORIGINAL["command"])
            self.assertEqual(summary["git_commit"], self._ORIGINAL["git_commit"])
            self.assertEqual(summary["script_sha256"], self._ORIGINAL["script_sha256"])
            self.assertEqual(summary["source_tree_sha256"], self._ORIGINAL["source_tree_sha256"])

    def test_summary_without_original_snapshot_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._write_run(Path(tmp), {"run_metadata": self._RESUME})
            summary = _collect_run_evidence(run_dir)["summary"]
            self.assertEqual(summary["git_commit"], self._RESUME["git_commit"])

    def test_environment_id_falls_back_to_the_original_metadata(self):
        resumed = {
            "run_metadata": {**self._RESUME, "environment": {"environment_id": "1" * 64}},
            "original_run_metadata": {
                **self._ORIGINAL,
                "environment": {"environment_id": "2" * 64},
            },
        }
        # 没有顶层 environment 记录时才回退到元数据里的环境身份。
        self.assertEqual(_environment_id_from_config(resumed), "2" * 64)
        self.assertEqual(
            _environment_id_from_config({"run_metadata": resumed["run_metadata"]}),
            "1" * 64,
        )

    def test_exported_summary_json_reports_the_original_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._write_run(
                root,
                {"run_metadata": self._RESUME, "original_run_metadata": self._ORIGINAL},
            )
            archive = export_reproducibility_package([run_dir], root / "out", format="zip")
            with zipfile.ZipFile(archive) as bundle:
                summary = json.loads(bundle.read("runs/B_seed42/summary.json"))
            self.assertEqual(summary["git_commit"], self._ORIGINAL["git_commit"])


# ---------------------------------------------------------------------------
# 9. 结论卡片的研究问题标签
# ---------------------------------------------------------------------------

# mode → 研究问题标签（来自各运行登记的 --rq）。
_CARD_RQ = {"A": ["RQ1"], "B": ["RQ2"], "smelt": ["RQ1", "RQ3"]}


class ConclusionCardModeTagTests(unittest.TestCase):
    """多因子对比的卡片按实验单元的 mode 挂研究问题标签。"""

    _BASELINE_LABEL = "mode=smelt, balance_coef=0.02"
    _VARIANT_LABEL = "mode=A, balance_coef=0.02"

    def _card(self, analysis: dict, baseline: str, variant: str) -> dict:
        contrast = {
            "baseline": baseline,
            "variant": variant,
            "factor": "mode",
            "significant": True,
        }
        return experiment.conclusion_card_payload(analysis, contrast, "single_factor", _CARD_RQ)

    def test_multi_factor_labels_keep_rq_tags(self):
        analysis = {
            "aggregates": [
                {"label": self._BASELINE_LABEL, "keys": {"mode": "smelt", "balance_coef": 0.02}},
                {"label": self._VARIANT_LABEL, "keys": {"mode": "A", "balance_coef": 0.02}},
            ]
        }
        card = self._card(analysis, self._BASELINE_LABEL, self._VARIANT_LABEL)
        # 修复前按第一个 "=" 切分得到 "A, balance_coef=0.02"，查不到标签。
        self.assertEqual(card["rq"], ["RQ1", "RQ3"])

    def test_mode_pair_in_label_is_parsed_without_aggregates(self):
        card = self._card({}, self._BASELINE_LABEL, self._VARIANT_LABEL)
        self.assertEqual(card["rq"], ["RQ1", "RQ3"])

    def test_aggregate_keys_win_over_label_parsing(self):
        # 聚合记录的 keys["mode"] 是权威值，标签解析只作回退。
        analysis = {
            "aggregates": [
                {"label": self._VARIANT_LABEL, "keys": {"mode": "B", "balance_coef": 0.02}}
            ]
        }
        card = self._card(analysis, self._VARIANT_LABEL, self._BASELINE_LABEL)
        self.assertEqual(card["rq"], ["RQ1", "RQ2", "RQ3"])

    def test_single_factor_label_keeps_working(self):
        card = self._card({}, "mode=smelt", "mode=B")
        self.assertEqual(card["rq"], ["RQ1", "RQ2", "RQ3"])


# ---------------------------------------------------------------------------
# 10. 就绪度建议的序号
# ---------------------------------------------------------------------------


class ReadinessRecommendationNumberingTests(unittest.TestCase):
    """建议行只带一次序号。"""

    def test_suggestions_are_numbered_once(self):
        report = {
            "gates": [],
            "blocking_gates": [],
            "warning_gates": [],
            "verdict": "not_ready",
            "next_actions": ["增加种子", "修正预注册"],
            "context": {},
        }
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            experiment.print_design_readiness(report)
        suggestions = [
            line.strip()
            for line in buffer.getvalue().splitlines()
            if "增加种子" in line or "修正预注册" in line
        ]
        # 修复前打印成「1. 1. 增加种子」。
        self.assertEqual(suggestions, ["1. 增加种子", "2. 修正预注册"])


if __name__ == "__main__":
    unittest.main()
