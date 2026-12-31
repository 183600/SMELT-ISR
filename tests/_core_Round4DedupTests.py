"""Round-4 T4 修复回归测试：下游去重与预注册 Schema 残留漂移。

覆盖 Round-4 T4 报告确认的发现：

- **F1 去重未贯穿下游**：3c15628 的家族重叠去重只覆盖统计判定与扩展
  分析输入；``plan_coverage``、零结果登记/报告摘要、结论卡仍遍历
  ``contrasts + reference_contrasts``，同一唯一对比被计两次。
  - ``report_unique_contrasts`` 提供与 ``family_overlap`` /
    ``contrast_deduplication`` 一致的报告级唯一对比 helper；
  - ``plan_coverage`` 的 power/meta/null_results 计数与 labels 不再重复；
  - 零结果摘要表、``null_results_registry.jsonl`` 与终端/报告条数一致；
  - 结论卡按唯一对比生成，``n_cards``/``verdict_counts`` 不重复计数，
    共享对比在卡片/index 披露 ``family_overlap_shared`` 与并集家族规模；
  - ``family_membership_key`` / ``cells_key`` 现有签名与行为保持不变
    （T1 下游导入依赖）；
- **F2 预注册残留漂移**：``power.underpowered_acknowledged=true`` 的
  ``justification`` 用 ``pattern: "\\S"`` 与 Python ``strip()`` 判空对齐；
  ``stopping_rules.max_total_runs < len(seeds)`` 与 ``common_step`` 非整数
  类型作为 Python-only 约束补 description 声明、一致性门样例与结构检查；
  ``scripts/validate_preregistration.py`` 在 Schema 通过后补跑 Python 权威
  校验器，避免 schema-only 放行训练入口会拒绝的文件。

Run with: python -m pytest tests/_core_Round4DedupTests.py -q --no-cov
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

experiment = _load_experiment()

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "preregistration.v1.json"
_EXAMPLE_PATH = _REPO_ROOT / "preregistration.example.json"


def _require_jsonschema():
    try:
        import jsonschema
    except ImportError as exc:  # pragma: no cover - 依赖缺失时跳过 schema 行为校验
        raise unittest.SkipTest("jsonschema 未安装，跳过 schema 行为校验") from exc
    return jsonschema


def _load_json(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _comparison_row(mode, seed, val_loss):
    return {
        "run": f"{mode}_{seed}",
        "mode": mode,
        "seed": seed,
        "val_loss": val_loss,
        "protocol": {"comparison_family": "neural", "data_sha256": "sha-r4"},
        "protocol_recorded_keys": ["comparison_family", "data_sha256"],
    }


def _three_mode_overlap_report():
    """3 模式 smelt/A/B + ``--compare-baseline A``：3 唯一对比 + 2 基线重复。

    所有对比均不显著且不等价（等价界极小）→ 3 个零结果；``smelt→A``
    与 ``A→B`` 同时出现在单因子与基线直接家族（前者反方向）。
    """
    seeds = [41, 42, 43, 44, 45]
    base = [3.00, 3.01, 2.98, 3.02, 2.99]
    d_a = [-0.17, -0.04, -0.10, -0.04, -0.15]
    d_b = [0.05, -0.08, 0.02, -0.06, 0.04]
    rows = []
    for mode, values in (
        ("smelt", base),
        ("A", [b + d for b, d in zip(base, d_a, strict=True)]),
        ("B", [b + d for b, d in zip(base, d_b, strict=True)]),
    ):
        for seed, value in zip(seeds, values, strict=True):
            rows.append(_comparison_row(mode, seed, value))
    with contextlib.redirect_stdout(io.StringIO()):
        report = experiment.print_comparison_analysis(
            rows,
            factors=["mode"],
            baseline_mode="A",
            metric="val_loss",
            equivalence_margin=0.0001,
        )
    return report


class ReportUniqueContrastsRound4Tests(unittest.TestCase):
    """F1：报告级唯一对比 helper 与既有 family helper 契约。"""

    def test_report_unique_contrasts_dedupes_reference_and_flagged_entries(self):
        single = {
            "baseline": "mode=A",
            "variant": "mode=B",
            "factor": "mode",
            "cells": ["mode=A", "mode=B"],
            "metric": "val_loss",
        }
        reversed_duplicate = {
            "baseline": "mode=B",
            "variant": "mode=A",
            "factor": "mode",
            "cells": ["mode=B", "mode=A"],
            "metric": "val_loss",
        }
        flagged_duplicate = dict(single, family_overlap_shared=True)
        baseline_only = {
            "baseline": "mode=A",
            "variant": "mode=C",
            "factor": "mode",
            "cells": ["mode=A", "mode=C"],
            "metric": "val_loss",
        }
        report = {
            "metric": "val_loss",
            "contrasts": [single],
            "reference_contrasts": [reversed_duplicate, flagged_duplicate, baseline_only],
        }
        unique = experiment.report_unique_contrasts(report)
        self.assertEqual(len(unique), 2)
        self.assertIs(unique[0], single)
        self.assertIs(unique[1], baseline_only)

    def test_report_unique_contrasts_handles_missing_or_damaged_sections(self):
        contrast = {"baseline": "smelt", "variant": "A", "metric": "val_loss"}
        self.assertEqual(
            experiment.report_unique_contrasts({"contrasts": [contrast]}),
            [contrast],
        )
        self.assertEqual(experiment.report_unique_contrasts({}), [])
        self.assertEqual(
            experiment.report_unique_contrasts({"contrasts": "bad", "reference_contrasts": None}),
            [],
        )
        # 缺少任何可识别身份的条目原样保留（不能误删证据）。
        opaque = {"note": "hand-built"}
        self.assertEqual(
            experiment.report_unique_contrasts({"contrasts": [opaque], "reference_contrasts": []}),
            [opaque],
        )

    def test_family_membership_key_and_cells_key_contract_preserved(self):
        from exp import part_076_comparison_family as family_module

        self.assertIs(experiment.family_membership_key, family_module.family_membership_key)
        self.assertIs(experiment.cells_key, family_module.cells_key)

        left = {"baseline": "mode=smelt", "variant": "mode=A", "factor": "mode"}
        right = {"baseline": "mode=A", "variant": "mode=smelt", "factor": "mode"}
        other_factor = {
            "baseline": "mode=smelt",
            "variant": "mode=A",
            "factor": "balance_coef",
        }
        self.assertEqual(
            family_module.family_membership_key(left, "val_loss"),
            family_module.family_membership_key(right, "val_loss"),
        )
        self.assertNotEqual(
            family_module.family_membership_key(left, "val_loss"),
            family_module.family_membership_key(other_factor, "val_loss"),
        )
        self.assertEqual(
            family_module.cells_key({"cells": ["b", "a"]}),
            ("a", "b"),
        )
        dedup = family_module.deduplicate_family_members([left], [right], metric="val_loss")
        self.assertEqual(dedup["n_duplicates_skipped"], 1)
        self.assertEqual(len(dedup["unique"]), 1)


class DownstreamDedupRound4Tests(unittest.TestCase):
    """F1：覆盖审计、零结果登记与结论卡使用唯一对比。"""

    @classmethod
    def setUpClass(cls):
        cls.report = _three_mode_overlap_report()

    def _coverage(self):
        from exp.analysis.plan_coverage import analysis_plan_coverage

        return analysis_plan_coverage(
            self.report,
            preregistration_coverage=None,
            enabled_extensions={"meta_analysis": False},
        )

    def _dimension(self, coverage, key):
        return next(item for item in coverage["dimensions"] if item.get("key") == key)

    def test_report_fixture_has_overlap_and_unique_contrasts(self):
        overlap = self.report.get("family_overlap") or {}
        self.assertTrue(overlap.get("has_overlap"))
        self.assertTrue(overlap.get("reconciled"))
        self.assertEqual(overlap.get("n_duplicate_contrasts_skipped"), 2)
        self.assertEqual(overlap.get("union_family_size"), 3)
        self.assertEqual(len(self.report["contrasts"]), 3)
        self.assertEqual(len(self.report["reference_contrasts"]), 2)

    def test_plan_coverage_power_meta_and_null_counts_use_unique_contrasts(self):
        coverage = self._coverage()
        power = self._dimension(coverage, "power")
        self.assertEqual(power["evidence"]["n_evaluated"], 3)
        underpowered = power["evidence"]["underpowered"]
        self.assertEqual(len(underpowered), 3)
        self.assertEqual(len(set(underpowered)), 3)
        self.assertNotIn("mode=A→mode=smelt", " ".join(underpowered))

        meta = self._dimension(coverage, "meta_analysis")
        self.assertEqual(meta["evidence"]["n_contrasts"], 3)
        self.assertIn("3 个对比", meta["message"])
        self.assertNotIn("5 个对比", meta["message"])

        nulls = self._dimension(coverage, "null_results")
        self.assertEqual(nulls["evidence"]["n_null_results"], 3)
        labels = nulls["evidence"]["labels"]
        self.assertEqual(len(labels), 3)
        self.assertEqual(len(set(labels)), 3)
        self.assertIn("3 个零结果", nulls["message"])

    def test_plan_coverage_keeps_unique_baseline_only_contrasts(self):
        from exp.analysis.plan_coverage import analysis_plan_coverage

        single = {
            "baseline": "mode=A",
            "variant": "mode=B",
            "factor": "mode",
            "power_at_effect": 0.4,
            "significant": False,
            "equivalent": False,
        }
        baseline_only = {
            "baseline": "mode=A",
            "variant": "mode=C",
            "factor": "mode",
            "power_at_effect": 0.9,
            "significant": True,
            "equivalent": False,
        }
        duplicate = dict(single, family_overlap_shared=True)
        analysis = {
            "metric": "val_loss",
            "contrasts": [single],
            "reference_contrasts": [duplicate, baseline_only],
        }
        coverage = analysis_plan_coverage(analysis, enabled_extensions={"meta_analysis": False})
        power = self._dimension(coverage, "power")
        self.assertEqual(power["evidence"]["n_evaluated"], 2)
        self.assertEqual(len(power["evidence"]["underpowered"]), 1)
        meta = self._dimension(coverage, "meta_analysis")
        self.assertEqual(meta["evidence"]["n_contrasts"], 2)

    def test_null_result_rows_and_registry_match_unique_contrast_count(self):
        rows = experiment._comparison_null_result_rows(self.report)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["label"] for row in rows}), 3)

        with tempfile.TemporaryDirectory() as tmp:
            experiment._write_null_results_registry(Path(tmp), self.report)
            registry_rows = [
                json.loads(line)
                for line in (Path(tmp) / "null_results_registry.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
        self.assertEqual(len(registry_rows), 3)
        pairs = {(row["baseline"], row["variant"]) for row in registry_rows}
        self.assertEqual(len(pairs), 3)

    def test_report_markdown_zero_result_table_and_registry_do_not_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison_analysis.json"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.write_comparison_report_file(path, self.report)
            registry_lines = (
                (Path(tmp) / "null_results_registry.jsonl")
                .read_text(encoding="utf-8")
                .strip()
                .splitlines()
            )
            markdown = path.with_suffix(".md").read_text(encoding="utf-8")
        self.assertEqual(len(registry_lines), 3)
        section = markdown.split("## 零结果显性登记")[1].split("## ")[0]
        table_rows = [line for line in section.splitlines() if line.startswith("| mode=")]
        self.assertEqual(len(table_rows), 3)
        self.assertEqual(len(set(table_rows)), 3)

    def test_conclusion_cards_are_generated_once_per_unique_contrast(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = experiment.write_conclusion_cards(Path(tmp), self.report)
            index = _load_json(Path(result["index_path"]))
            card_files = sorted(path.name for path in Path(tmp).glob("*.json"))
            card_payloads = [_load_json(Path(tmp) / entry["json"]) for entry in index["cards"]]
            markdowns = [
                (Path(tmp) / entry["markdown"]).read_text(encoding="utf-8")
                for entry in index["cards"]
            ]
        self.assertEqual(result["n_cards"], 3)
        self.assertEqual(len(index["cards"]), 3)
        self.assertEqual(index["n_cards"], 3)
        self.assertEqual(index["n_unique_contrasts"], 3)
        self.assertEqual(index["n_duplicate_contrasts_skipped"], 2)
        self.assertEqual(sum(index["verdict_counts"].values()), 3)
        self.assertEqual(len(card_files), 4)  # 3 张卡片 JSON + index.json
        self.assertFalse(any("__baseline_family" in name for name in card_files))
        shared_cards = [
            card for card in card_payloads if (card.get("family_overlap") or {}).get("shared")
        ]
        self.assertEqual(len(shared_cards), 2)
        for card in shared_cards:
            self.assertIs(card["contrast"]["family_overlap_shared"], True)
            self.assertEqual(
                set(card["family_overlap"]["families"]),
                {"single_factor", "baseline"},
            )
            self.assertEqual(card["family_overlap"]["effective_family_size"], 3)
        self.assertTrue(any("family_overlap_shared=True" in text for text in markdowns))
        self.assertTrue(any("家族重叠" in text for text in markdowns))

    def test_conclusion_cards_keep_baseline_family_for_unique_baseline_only(self):
        report = {
            "metric": "val_loss",
            "equivalence_margin": 0.01,
            "n_runs": 6,
            "contrasts": [
                {
                    "baseline": "mode=A",
                    "variant": "mode=B",
                    "factor": "mode",
                    "significant": False,
                    "equivalent": False,
                    "delta": -0.1,
                    "verdict": "improvement",
                }
            ],
            "reference_contrasts": [
                {
                    "baseline": "mode=A",
                    "variant": "mode=C",
                    "factor": "mode",
                    "significant": True,
                    "equivalent": False,
                    "delta": -0.2,
                    "verdict": "improvement",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = experiment.write_conclusion_cards(Path(tmp), report)
            index = _load_json(Path(result["index_path"]))
            paths = [entry["json"] for entry in index["cards"]]
            baseline_cards = [
                _load_json(Path(tmp) / entry["json"])
                for entry in index["cards"]
                if entry["family"] == "baseline"
            ]
        self.assertEqual(result["n_cards"], 2)
        self.assertEqual(index["n_duplicate_contrasts_skipped"], 0)
        self.assertEqual(len(paths), 2)
        self.assertTrue(any("__baseline_family" in name for name in paths))
        self.assertEqual(len(baseline_cards), 1)
        self.assertNotIn("family_overlap", baseline_cards[0])

    def test_card_payload_family_overlap_is_optional_and_forward_compatible(self):
        contrast = {
            "baseline": "mode=A",
            "variant": "mode=B",
            "factor": "mode",
            "significant": False,
            "equivalent": False,
        }
        plain = experiment.conclusion_card_payload({}, contrast, "single_factor", {})
        self.assertNotIn("family_overlap", plain)
        self.assertNotIn("family_overlap_shared", plain["contrast"])

        shared = experiment.conclusion_card_payload(
            {},
            contrast,
            "single_factor",
            {},
            family_overlap={
                "families": ["single_factor", "baseline"],
                "shared": True,
                "effective_family_size": 1,
            },
        )
        self.assertIs(shared["contrast"]["family_overlap_shared"], True)
        self.assertEqual(
            shared["contrast"]["family_overlap_families"],
            ["single_factor", "baseline"],
        )
        self.assertIs(shared["family_overlap"]["shared"], True)


class PreregistrationResidualDriftRound4Tests(unittest.TestCase):
    """F2：预注册 Schema / Python 校验器残留漂移的回归防护。"""

    @classmethod
    def setUpClass(cls):
        cls.schema = _load_json(_SCHEMA_PATH)
        cls.example = _load_json(_EXAMPLE_PATH)

    def test_whitespace_justification_rejected_by_both_validators(self):
        jsonschema = _require_jsonschema()
        payload = copy.deepcopy(self.example)
        payload["power"]["underpowered_acknowledged"] = True
        payload["power"]["justification"] = "   "
        validator = jsonschema.Draft7Validator(self.schema)
        schema_errors = [error.message for error in validator.iter_errors(payload)]
        self.assertTrue(schema_errors)
        self.assertTrue(
            any("does not match" in message or "pattern" in message for message in schema_errors)
        )
        self.assertIsNotNone(experiment.preregistration_schema_error(copy.deepcopy(payload)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ws_justification.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                experiment.load_preregistration(path)

        valid = copy.deepcopy(self.example)
        valid["power"]["underpowered_acknowledged"] = True
        valid["power"]["justification"] = "预算有限，先按当前种子探索"
        self.assertEqual([error.message for error in validator.iter_errors(valid)], [])
        self.assertIsNone(experiment.preregistration_schema_error(copy.deepcopy(valid)))

    def test_new_python_only_constraints_documented_and_sampled(self):
        jsonschema = _require_jsonschema()
        from exp.analysis.preregistration_schema_consistency import (
            _python_only_constraint_samples,
            _python_only_payloads,
            _schema_description_text,
            _schema_rule_drift_messages,
        )

        self.assertEqual(_schema_rule_drift_messages(self.schema), [])
        payloads = _python_only_payloads(self.example)
        samples = _python_only_constraint_samples(self.example)
        sample_by_label = {sample["label"]: sample for sample in samples}
        validator = jsonschema.Draft7Validator(self.schema)
        expected = {
            "max_total_runs": (
                "stopping_rules.max_total_runs 小于 seeds 数量（跨字段约束）",
                "max_total_runs",
                "seeds",
            ),
            "common_step_type": (
                "common_step 为 JSON 浮点值（非整数类型）",
                "common_step",
                "正整数",
            ),
        }
        for payload_key, (label, error_marker_a, error_marker_b) in expected.items():
            payload = payloads[payload_key]
            self.assertEqual(
                [error.message for error in validator.iter_errors(payload)],
                [],
                f"{payload_key} 应仅在 Python 侧拒绝（Draft-07 无法表达）",
            )
            python_error = experiment.preregistration_schema_error(copy.deepcopy(payload))
            self.assertIsNotNone(python_error)
            self.assertIn(error_marker_a, str(python_error))
            self.assertIn(error_marker_b, str(python_error))
            sample = sample_by_label[label]
            description = _schema_description_text(self.schema, sample["schema_description_path"])
            for marker in sample["documentation_markers"]:
                self.assertIn(marker, description)
            for marker in sample["python_error_markers"]:
                self.assertIn(marker, str(python_error))

    def test_structural_check_detects_missing_justification_pattern(self):
        from exp.analysis.preregistration_schema_consistency import _schema_rule_drift_messages

        broken = copy.deepcopy(self.schema)
        removed = False
        for rule in broken.get("allOf", []):
            condition_power = (
                rule.get("if", {}).get("properties", {}).get("power", {})
                if isinstance(rule, dict)
                else {}
            )
            acknowledged = condition_power.get("properties", {}).get(
                "underpowered_acknowledged", {}
            )
            if isinstance(acknowledged, dict) and acknowledged.get("const") is True:
                justification = (
                    rule.get("then", {})
                    .get("properties", {})
                    .get("power", {})
                    .get("properties", {})
                    .get("justification", {})
                )
                if isinstance(justification, dict):
                    justification.pop("pattern", None)
                    removed = True
        self.assertTrue(removed)
        messages = _schema_rule_drift_messages(broken)
        self.assertTrue(
            any("justification" in message and "pattern" in message for message in messages),
            messages,
        )

    def test_validate_preregistration_script_runs_python_validator(self):
        from exp.analysis.preregistration_schema_consistency import _python_only_payloads

        payloads = _python_only_payloads(self.example)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_payload = copy.deepcopy(payloads["steps"])
            # 恢复一个合法（无 power）预注册文件：Schema 与 Python 都应接受。
            valid_payload["steps"] = valid_payload["common_step"]
            valid_path = root / "valid.json"
            valid_path.write_text(json.dumps(valid_payload, ensure_ascii=False), encoding="utf-8")
            drift_payloads = {
                "max_total_runs": payloads["max_total_runs"],
                "common_step_type": payloads["common_step_type"],
            }
            drift_paths = {}
            for name, payload in drift_payloads.items():
                path = root / f"{name}.json"
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                drift_paths[name] = path

            import scripts.validate_preregistration as validator_script

            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(validator_script.main([str(valid_path)]), 0)
                for name, path in drift_paths.items():
                    self.assertEqual(
                        validator_script.main([str(path)]),
                        1,
                        f"{name}: Schema 接受但 Python 校验器应拒绝，脚本必须返回 1",
                    )


if __name__ == "__main__":
    unittest.main()
