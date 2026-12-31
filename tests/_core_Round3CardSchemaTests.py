"""Round-3 T4 审计修复回归测试（2026-12-31）。

覆盖 T4 报告确认的发现与低风险额外项：

- T4-F2：结论卡片显著分支与 ``_result_verdict`` 同口径处理缺失界
  （``attrition_bounds`` 跨零/不稳健）与显著低功效；attrition 跨零的
  对比不得在卡片/``index.json`` 中判成 ``supported``；
- T4-F3：``ablation_gap_fill_plan`` 按共同种子数
  ``max(0, target_seeds - n_common_seeds)`` 计算缺口：各格种子充足但
  种子集不相交（共同种子 0/不足）时仍给出 ``seed_gaps`` 与
  ``low_replicate_cells`` 计划，并明确新种子必须在全部 2×2 单元格上
  以同一组种子重复运行；
- T4-F4：预注册 JSON Schema 与 Python 校验器对可表达约束
  （``time_to_quality`` 条件取值、``planned_contrasts`` 非空）同口径；
  Draft-07 无法表达的跨字段/规范化约束（steps、等价界、家族规模、
  重复对比、primary_metric 指标集合、切分占比、processing 字节数）
  由 Python 校验器继续强制，schema 描述明确声明，且一致性门能检出
  规则被删或描述声明丢失；
- T4-F5：跨指标一致性把零效应当作方向中性的 ``tie``，两个零效应指标
  不再报 direction inconsistent；decision-theoretic 评估也不把零效应
  当成 ``improves=True/False`` 的证据；
- 额外项：``baseline_adequacy`` 删除不可达的容量告警分支后，显式
  dense 容量场景不再出现错向告警，等参数容量不足的告警保持有效。
"""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tests._core_support import _load_experiment

experiment = _load_experiment()

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "preregistration.v1.json"
EXAMPLE_PATH = REPO_ROOT / "preregistration.example.json"


def _load_json(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _require_jsonschema():
    try:
        import jsonschema
    except ImportError as exc:  # pragma: no cover - 依赖缺失时跳过行为对照
        raise unittest.SkipTest("jsonschema 未安装，跳过 schema 行为校验") from exc
    return jsonschema


class Round3ConclusionCardAttritionTests(unittest.TestCase):
    """T4-F2：结论卡片显著分支补齐 attrition 与低功效判定。"""

    @staticmethod
    def _contrast(**overrides):
        contrast = {
            "baseline": "mode=smelt",
            "variant": "mode=A",
            "verdict": "improvement",
            "significant": True,
            "equivalent": False,
            "delta": -0.2,
            "power_at_effect": 0.95,
            "fragility": {"verdict": "stable"},
            "attrition_bounds": {"verdict": "complete_cases", "sign_robust": True},
            "randomization_significant": True,
            "significant_robust_possible": True,
            "equivalence_blocker": None,
            "cost_verdict": "neutral",
        }
        contrast.update(overrides)
        return contrast

    def test_attrition_crosses_zero_blocks_supported(self):
        attrition = {
            "verdict": "crosses_zero",
            "missing_runs": 3,
            "effect_min": -1.25,
            "effect_max": 0.0,
            "zero_within_bounds": True,
            "sign_robust": False,
        }
        contrast = self._contrast(fragility=None, attrition_bounds=attrition)
        code, text, caveats = experiment._card_verdict(contrast)
        result = experiment._result_verdict(contrast)
        self.assertEqual(code, "inconclusive_attrition")
        self.assertNotEqual(code, "supported")
        # 与 result_verdict 同口径，不能同一对比一判 supported 一判 inconclusive。
        self.assertEqual(result["verdict"], "inconclusive_attrition")
        self.assertEqual(result["verdict"], code)
        self.assertIn("补齐", text)
        joined = "\n".join(caveats)
        self.assertIn("attrition_bounds=crosses_zero", joined)
        self.assertIn("缺失/失败运行 3 个", joined)
        self.assertIn("sign_robust=False", joined)

    def test_sign_robust_false_alone_blocks_supported(self):
        contrast = self._contrast(
            attrition_bounds={"verdict": "complete_cases", "sign_robust": False}
        )
        code, _text, caveats = experiment._card_verdict(contrast)
        self.assertEqual(code, "inconclusive_attrition")
        self.assertEqual(experiment._result_verdict(contrast)["verdict"], code)
        self.assertTrue(any("sign_robust=False" in caveat for caveat in caveats))

    def test_complete_cases_robust_attrition_remains_supported(self):
        contrast = self._contrast()
        code, _text, _caveats = experiment._card_verdict(contrast)
        self.assertEqual(code, "supported")
        self.assertEqual(experiment._result_verdict(contrast)["verdict"], "significant")

    def test_significant_underpowered_matches_result_verdict(self):
        contrast = self._contrast(power_at_effect=0.4)
        code, _text, caveats = experiment._card_verdict(contrast)
        result = experiment._result_verdict(contrast)
        self.assertEqual(code, "significant_underpowered")
        self.assertEqual(result["verdict"], "significant_underpowered")
        joined = "\n".join(caveats)
        self.assertIn("40%", joined)
        self.assertIn("80%", joined)
        # 达到目标功效时仍是 supported / significant。
        at_target = self._contrast(power_at_effect=0.8)
        self.assertEqual(experiment._card_verdict(at_target)[0], "supported")
        self.assertEqual(experiment._result_verdict(at_target)["verdict"], "significant")

    def test_regression_takes_priority_over_underpowered(self):
        contrast = self._contrast(verdict="regression", power_at_effect=0.4)
        self.assertEqual(
            experiment._card_verdict(contrast)[0], "significant_opposite_direction"
        )
        self.assertEqual(
            experiment._result_verdict(contrast)["verdict"],
            "significant_opposite_direction",
        )

    def test_write_conclusion_cards_records_inconclusive_attrition(self):
        rows = []
        for seed, value in zip(range(1, 7), [3.0, 3.0, 3.0, 3.0, 3.0, 4.5], strict=True):
            rows.append(
                {
                    "run": f"smelt_{seed}",
                    "mode": "smelt",
                    "seed": seed,
                    "val_loss": value,
                    "protocol": {"comparison_family": "neural", "data_sha256": "sha-f2"},
                    "protocol_recorded_keys": ["comparison_family", "data_sha256"],
                }
            )
        for seed, value in zip(
            range(1, 7), [2.0, 2.0, 2.0, None, None, None], strict=True
        ):
            row = {
                "run": f"A_{seed}",
                "mode": "A",
                "seed": seed,
                "protocol": {"comparison_family": "neural", "data_sha256": "sha-f2"},
                "protocol_recorded_keys": ["comparison_family", "data_sha256"],
            }
            if value is not None:
                row["val_loss"] = value
            rows.append(row)
        aggregates = experiment.aggregate_runs(rows, ["mode"])
        contrasts = experiment.factor_contrasts(aggregates, ["mode"], "val_loss")
        self.assertEqual(len(contrasts), 1)
        contrast = contrasts[0]
        self.assertEqual(contrast.get("test"), "welch_t")
        self.assertTrue(contrast.get("significant"))
        self.assertEqual(contrast["attrition_bounds"]["verdict"], "crosses_zero")
        analysis = {
            "metric": "val_loss",
            "equivalence_margin": 0.01,
            "n_runs": len(rows),
            "aggregates": aggregates,
            "contrasts": [contrast],
            "reference_contrasts": [],
            "hypothesis_registry": {"cells": []},
            "bayesian_analysis": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            report = experiment.write_conclusion_cards(Path(tmp), analysis)
            index = _load_json(Path(report["index_path"]))
            card = _load_json(Path(tmp) / index["cards"][0]["json"])
            markdown = (Path(tmp) / index["cards"][0]["markdown"]).read_text(
                encoding="utf-8"
            )
        self.assertNotIn("supported", index["verdict_counts"])
        self.assertEqual(index["verdict_counts"].get("inconclusive_attrition"), 1)
        self.assertEqual(card["verdict_code"], "inconclusive_attrition")
        self.assertEqual(card["attrition"]["verdict"], "crosses_zero")
        self.assertIs(card["attrition"]["sign_robust"], False)
        self.assertIn("inconclusive_attrition", markdown)
        json.dumps(card, ensure_ascii=False, allow_nan=False)


class Round3AblationGapFillCommonSeedTests(unittest.TestCase):
    """T4-F3：补跑计划按共同种子数而非逐格计数计算缺口。"""

    @staticmethod
    def _disjoint_rows():
        rows = []

        def add(seed, mode, balance, value):
            rows.append(
                {
                    "run": f"{mode}_b{balance}_s{seed}",
                    "mode": mode,
                    "balance_coef": balance,
                    "seed": seed,
                    "val_loss": value,
                    "numerical_status": "ok",
                    "protocol": {"comparison_family": "neural", "data_sha256": "sha-f3"},
                    "protocol_recorded_keys": ["comparison_family", "data_sha256"],
                }
            )

        for index, seed in enumerate([1, 2, 3, 4, 5, 6]):
            add(seed, "local_base", 0.0, 3.00 + 0.01 * index)
            add(seed, "local_base", 0.02, 2.98 + 0.01 * index)
        for index, seed in enumerate([7, 8, 9, 10, 11, 12]):
            add(seed, "A", 0.0, 2.90 + 0.01 * index)
            add(seed, "A", 0.02, 2.88 + 0.01 * index)
        return rows

    def test_disjoint_seed_sets_are_fillable_with_common_seed_gaps(self):
        coverage = experiment.ablation_coverage(
            self._disjoint_rows(), ["mode", "balance_coef"], ["A"]
        )
        entry = coverage["seed_alignment"][0]
        self.assertEqual(entry["n_common_seeds"], 0)
        plan = experiment.ablation_gap_fill_plan(
            coverage, ablation_modes=["A"], target_seeds=6, min_seeds=3
        )
        self.assertTrue(plan["fillable"], "共同种子为 0 时补跑计划必须可补跑")
        self.assertGreaterEqual(plan["n_seed_gaps"], 4)
        self.assertEqual({gap["seed_gap"] for gap in plan["seed_gaps"]}, {6})
        self.assertEqual({gap["current_seeds"] for gap in plan["seed_gaps"]}, {0})
        self.assertEqual(
            {gap["per_cell_seeds"] for gap in plan["seed_gaps"] if "per_cell_seeds" in gap},
            {6},
        )
        low = [item for item in plan["plan"] if item["kind"] == "low_replicate_cells"]
        self.assertEqual(len(low), 1)
        self.assertEqual(
            set(low[0]["cells"]),
            {"A/off", "A/on", "local_base/off", "local_base/on"},
        )
        self.assertIn("2×2", low[0]["action"])
        self.assertTrue(all("2×2" in gap["action"] for gap in plan["seed_gaps"]))
        json.dumps(plan, ensure_ascii=False, allow_nan=False)

    def test_per_cell_sufficient_but_common_shortfall_uses_common_gap(self):
        message = "A 的 2×2 消融共同随机种子只有 2 个种子（< 3）"
        coverage = {
            "missing_cells": [],
            "low_replicate_cells": [message],
            "mechanism_missing_cells": [],
            "present_cells": [
                {"cell": "local_base/b=off", "n_runs": 7},
                {"cell": "local_base/b=on", "n_runs": 7},
                {"cell": "A/b=off", "n_runs": 7},
                {"cell": "A/b=on", "n_runs": 7},
            ],
            "seed_alignment": [
                {
                    "delayed_mode": "A",
                    "n_common_seeds": 2,
                    "aligned": False,
                    "quality": "insufficient_seeds",
                    "per_cell_seed_counts": {
                        ("A", "off"): 7,
                        ("A", "on"): 7,
                        ("local_base", "off"): 7,
                        ("local_base", "on"): 7,
                    },
                }
            ],
            "expected_delayed_modes": ["A"],
        }
        plan = experiment.ablation_gap_fill_plan(
            coverage, ablation_modes=["A"], target_seeds=6, min_seeds=3
        )
        # 逐格 7 个种子已超过 target=6，但共同种子只有 2 个：按共同缺口补 4 个。
        self.assertEqual(plan["n_seed_gaps"], 4)
        self.assertTrue(plan["fillable"])
        for gap in plan["seed_gaps"]:
            self.assertEqual(gap["seed_gap"], 4)
            self.assertEqual(gap["current_seeds"], 2)
            self.assertEqual(gap["per_cell_seeds"], 7)
            self.assertEqual(gap["gap_reason"], "seed_sets_not_aligned")
        low = [item for item in plan["plan"] if item["kind"] == "low_replicate_cells"]
        self.assertEqual(len(low), 1)
        self.assertIn(message, plan["advisories"])

    def test_low_replicate_messages_without_seed_alignment_stay_fillable(self):
        message = "全因子各格共同种子只有 0 个种子（< 3）"
        coverage = {
            "missing_cells": [],
            "low_replicate_cells": [message],
            "mechanism_missing_cells": [],
            "present_cells": [
                {"cell": "local_base/b=off", "n_runs": 6},
                {"cell": "local_base/b=on", "n_runs": 6},
                {"cell": "A/b=off", "n_runs": 6},
                {"cell": "A/b=on", "n_runs": 6},
            ],
            "seed_alignment": [],
            "expected_delayed_modes": ["A"],
        }
        plan = experiment.ablation_gap_fill_plan(coverage, ablation_modes=["A"])
        self.assertTrue(plan["fillable"])
        self.assertEqual(plan["n_seed_gaps"], 0)
        low = [item for item in plan["plan"] if item["kind"] == "low_replicate_cells"]
        self.assertEqual(len(low), 1)
        self.assertIn(message, low[0]["messages"])
        self.assertIn("2×2", low[0]["action"])

    def test_json_roundtripped_cell_keys_are_normalized_to_labels(self):
        coverage = {
            "missing_cells": [],
            "low_replicate_cells": [],
            "mechanism_missing_cells": [],
            "present_cells": [],
            "seed_alignment": [
                {
                    "delayed_mode": "A",
                    "n_common_seeds": 0,
                    "aligned": False,
                    "per_cell_seed_counts": {
                        "('A', 'off')": 6,
                        "('A', 'on')": 6,
                        "('local_base', 'off')": 6,
                        "('local_base', 'on')": 6,
                    },
                }
            ],
            "expected_delayed_modes": ["A"],
        }
        plan = experiment.ablation_gap_fill_plan(
            coverage, ablation_modes=["A"], target_seeds=6, min_seeds=3
        )
        low = [item for item in plan["plan"] if item["kind"] == "low_replicate_cells"]
        self.assertEqual(len(low), 1)
        self.assertEqual(
            set(low[0]["cells"]),
            {"A/off", "A/on", "local_base/off", "local_base/on"},
        )


class Round3PreregistrationSchemaConsistencyTests(unittest.TestCase):
    """T4-F4：schema 可表达约束同口径，不可表达约束声明由 Python 强制。"""

    def setUp(self):
        self.schema = _load_json(SCHEMA_PATH)
        self.example = _load_json(EXAMPLE_PATH)

    @staticmethod
    def _t2q_sample(value):
        payload = copy.deepcopy(_load_json(EXAMPLE_PATH))
        # power 是可选块；去掉它可跳过昂贵的先验功效重算，而 time_to_quality
        # 条件约束的 schema/Python 判定路径不变。
        payload.pop("power", None)
        payload["time_to_quality"] = {"basis": "unigram_relative", "value": value}
        return payload

    @staticmethod
    def _empty_planned_contrasts():
        payload = copy.deepcopy(_load_json(EXAMPLE_PATH))
        payload["power"]["planned_contrasts"] = []
        return payload

    def test_schema_and_python_reject_expressible_t4_cases(self):
        jsonschema = _require_jsonschema()
        validator = jsonschema.Draft7Validator(self.schema)
        cases = (
            ("time_to_quality unigram value=1.5", self._t2q_sample(1.5)),
            ("time_to_quality unigram value=0", self._t2q_sample(0.0)),
            ("power.planned_contrasts=[]", self._empty_planned_contrasts()),
        )
        for label, payload in cases:
            with self.subTest(case=label):
                self.assertTrue(
                    list(validator.iter_errors(payload)), f"schema 应拒绝 {label}"
                )
                self.assertIsNotNone(
                    experiment.preregistration_schema_error(payload),
                    f"Python 应拒绝 {label}",
                )
        valid = self._t2q_sample(0.2)
        self.assertEqual(list(validator.iter_errors(valid)), [])
        self.assertIsNone(experiment.preregistration_schema_error(valid))

    def test_consistency_samples_cover_t4_cases_and_field_sets_clean(self):
        _require_jsonschema()
        from exp.analysis.preregistration_schema_consistency import (
            _sample_payloads,
            preregistration_schema_field_sets,
        )

        labels = {
            label for label, _payload, _accepted in _sample_payloads(self.example)
        }
        self.assertIn("power.planned_contrasts 为空", labels)
        self.assertTrue(
            any("unigram_relative" in label and "1.5" in label for label in labels)
        )
        self.assertEqual(preregistration_schema_field_sets(self.schema), [])

    def test_python_only_cross_field_constraints_are_rejected_and_documented(self):
        jsonschema = _require_jsonschema()
        from exp.analysis.preregistration_schema_consistency import (
            _python_only_constraint_samples,
            _schema_description_text,
        )

        validator = jsonschema.Draft7Validator(self.schema)
        samples = _python_only_constraint_samples(self.example)
        labels = "\n".join(str(sample["label"]) for sample in samples)
        for needle in (
            "steps",
            "equivalence_margin",
            "planned_comparisons",
            "declared_comparisons",
            "primary_metric",
            "comparisons",
            "val_fraction",
            "effective_train_bytes",
        ):
            self.assertIn(needle, labels)
        for sample in samples:
            with self.subTest(case=sample["label"]):
                payload = copy.deepcopy(sample["payload"])
                error = experiment.preregistration_schema_error(payload)
                self.assertIsNotNone(error)
                for marker in sample["python_error_markers"]:
                    self.assertIn(marker, str(error))
                # Draft-07 无法表达这些约束时 schema 会接受；此时描述必须
                # 明确声明由 Python 校验器执行，避免把通过 schema 误读为满足约束。
                if not list(validator.iter_errors(payload)):
                    description = _schema_description_text(
                        self.schema, sample["schema_description_path"]
                    )
                    for marker in sample["documentation_markers"]:
                        self.assertIn(marker, description)

    def test_field_set_check_flags_removed_expressible_schema_rules(self):
        from exp.analysis.preregistration_schema_consistency import (
            preregistration_schema_field_sets,
        )

        broken = copy.deepcopy(self.schema)
        broken["properties"]["power"]["properties"]["planned_contrasts"].pop(
            "minItems", None
        )
        broken["properties"]["time_to_quality"].pop("allOf", None)
        messages = preregistration_schema_field_sets(broken)
        joined = "\n".join(messages)
        self.assertIn("planned_contrasts 缺少 minItems", joined)
        self.assertIn("time_to_quality 缺少 basis=unigram_relative", joined)

    def test_consistency_gate_script_passes_and_detects_drift(self):
        _require_jsonschema()
        import scripts.check_preregistration_consistency as consistency_script

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = consistency_script.main([str(SCHEMA_PATH), str(EXAMPLE_PATH)])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertIn("一致", stdout.getvalue())

        broken = copy.deepcopy(self.schema)
        broken["properties"]["power"]["properties"]["planned_contrasts"].pop(
            "minItems", None
        )
        broken["properties"]["time_to_quality"].pop("allOf", None)
        # 同时删掉 steps 的 Python 强制声明：Doc 漂移与行为/结构漂移都
        # 必须被门禁检出。
        broken["properties"]["steps"]["description"] = "训练总步数。"
        with tempfile.TemporaryDirectory() as tmp:
            schema_path = Path(tmp) / "broken_schema.json"
            schema_path.write_text(
                json.dumps(broken, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = consistency_script.main([str(schema_path), str(EXAMPLE_PATH)])
        self.assertEqual(code, 1)
        text = stderr.getvalue()
        self.assertIn("planned_contrasts", text)
        self.assertIn("time_to_quality", text)
        self.assertIn("steps 小于 common_step", text)
        self.assertIn("未声明 Python 强制", text)

    def test_validate_preregistration_script_rejects_expressible_cases(self):
        _require_jsonschema()
        import scripts.validate_preregistration as validator_script

        with tempfile.TemporaryDirectory() as tmp:
            for name, payload in (
                ("t2q_unigram_1.5", self._t2q_sample(1.5)),
                ("empty_planned_contrasts", self._empty_planned_contrasts()),
            ):
                with self.subTest(case=name):
                    path = Path(tmp) / f"{name}.json"
                    path.write_text(
                        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                    )
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        code = validator_script.main([str(path)])
                    self.assertEqual(
                        code, 1, f"{name}: {stdout.getvalue()} {stderr.getvalue()}"
                    )


class Round3CrossMetricZeroEffectTests(unittest.TestCase):
    """T4-F5：零效应是方向中性 tie，不参与方向冲突判定。"""

    @staticmethod
    def _per_metric(effects, *, significant=False):
        per_metric = {}
        for metric, effect in effects.items():
            per_metric[metric] = {
                "verdicts": {
                    "components": [
                        {
                            "component": "delayed_merge_A",
                            "status": "inconclusive",
                            "primary": {
                                "evidence": [
                                    {
                                        "mean_effect": effect,
                                        "p_value_holm": 0.01 if significant else 0.9,
                                        "significant": significant,
                                        "claim": (
                                            "significant" if significant else "not_significant"
                                        ),
                                    }
                                ]
                            },
                        }
                    ]
                }
            }
        return per_metric

    def test_zero_effect_is_tie_and_not_direction_conflict(self):
        metrics = ["val_loss", "val_token_accuracy"]
        per_metric = self._per_metric(dict.fromkeys(metrics, 0.0))
        agreement = experiment.analyze_metric_agreement(
            per_metric, metrics, ["delayed_merge_A"]
        )
        component = agreement["components"]["delayed_merge_A"]
        self.assertEqual(
            component["metric_directions"],
            {"val_loss": "tie", "val_token_accuracy": "tie"},
        )
        self.assertTrue(component["direction_consistent"])
        self.assertEqual(component["majority_direction"], "tie")
        self.assertEqual(component["neutral_metrics"], sorted(metrics))
        self.assertNotEqual(agreement["overall"]["verdict"], "inconsistent")
        self.assertTrue(agreement["overall"]["direction_consistent"])
        json.dumps(agreement, ensure_ascii=False, allow_nan=False)

    def test_zero_effect_does_not_conflict_with_real_improvement(self):
        metrics = ["val_loss", "val_token_accuracy"]
        # val_loss 负效应（lower-is-better）是改善；accuracy 零效应是中性。
        per_metric = self._per_metric({"val_loss": -0.5, "val_token_accuracy": 0.0})
        agreement = experiment.analyze_metric_agreement(
            per_metric, metrics, ["delayed_merge_A"]
        )
        component = agreement["components"]["delayed_merge_A"]
        self.assertEqual(component["metric_directions"]["val_loss"], "improvement")
        self.assertEqual(component["metric_directions"]["val_token_accuracy"], "tie")
        self.assertTrue(component["direction_consistent"])
        self.assertEqual(component["majority_direction"], "improvement")
        self.assertEqual(component["neutral_metrics"], ["val_token_accuracy"])

    def test_opposite_real_effects_remain_direction_conflict(self):
        metrics = ["val_loss", "val_token_accuracy"]
        # val_loss -0.5 是改善；accuracy -0.5（higher-is-better）是变差。
        per_metric = self._per_metric({"val_loss": -0.5, "val_token_accuracy": -0.5})
        agreement = experiment.analyze_metric_agreement(
            per_metric, metrics, ["delayed_merge_A"]
        )
        component = agreement["components"]["delayed_merge_A"]
        self.assertFalse(component["direction_consistent"])
        self.assertEqual(agreement["overall"]["verdict"], "inconsistent")

    def test_decision_theoretic_treats_zero_effect_as_neutral(self):
        metrics = ["val_loss", "val_token_accuracy"]
        # 即使统计显著，零效应方向仍是中性：不能当成 improves=True/False 的证据。
        per_metric = self._per_metric(
            {"val_loss": 0.0, "val_token_accuracy": 0.0}, significant=True
        )
        evaluation = experiment.decision_theoretic_evaluation(
            per_metric, metrics, ["delayed_merge_A"]
        )
        entry = evaluation["components"]["delayed_merge_A"]
        self.assertEqual(len(entry["evidence"]), 2)
        for evidence in entry["evidence"]:
            self.assertIsNone(evidence["improves"])
        self.assertLess(entry["posterior_effective"], 0.5)
        self.assertNotEqual(entry["optimal_decision"], "declare_effective")

    def test_decision_theoretic_direction_semantics_preserved(self):
        metrics = ["val_loss", "val_token_accuracy"]
        per_metric = self._per_metric(
            {"val_loss": -0.5, "val_token_accuracy": -0.5}, significant=True
        )
        evaluation = experiment.decision_theoretic_evaluation(
            per_metric, metrics, ["delayed_merge_A"]
        )
        by_metric = {
            evidence["metric"]: evidence
            for evidence in evaluation["components"]["delayed_merge_A"]["evidence"]
        }
        # lower-is-better val_loss 的负效应是改善；higher-is-better accuracy 的负效应是变差。
        self.assertIs(by_metric["val_loss"]["improves"], True)
        self.assertIs(by_metric["val_token_accuracy"]["improves"], False)


class Round3BaselineAdequacyDeadBranchTests(unittest.TestCase):
    """额外项：baseline_adequacy 容量告警分支可达性修复。"""

    @staticmethod
    def _rows(dense_fnn_hidden):
        rows = []
        for seed in (41, 42, 43, 44):
            rows.append(
                {
                    "run": f"dense_{seed}",
                    "mode": "dense",
                    "seed": seed,
                    "val_loss": 2.5 + 0.01 * seed,
                    "n_params": 500_000,
                    "flops_per_forward": 1_000_000,
                    "n_experts": 8,
                    "expert_hidden": 64,
                    "top_k": 2,
                    "dense_fnn_hidden": dense_fnn_hidden,
                    "curve_status": "converged",
                    "protocol": {"comparison_family": "neural", "data_sha256": "sha-f6"},
                    "reference_baselines": {"unigram_loss": 4.0},
                }
            )
        for seed in (41, 42, 43, 44):
            rows.append(
                {
                    "run": f"smelt_{seed}",
                    "mode": "smelt",
                    "seed": seed,
                    "val_loss": 2.0 + 0.01 * seed,
                    "n_params": 2_000_000,
                    "flops_per_forward": 1_000_000,
                    "curve_status": "converged",
                    "protocol": {"comparison_family": "neural", "data_sha256": "sha-f6"},
                    "reference_baselines": {"unigram_loss": 4.0},
                }
            )
        return rows

    def test_explicit_dense_capacity_has_no_unreachable_warning(self):
        report = experiment.baseline_adequacy(self._rows(2048), "dense", "val_loss")
        capacity = report["baseline_capacity"]
        self.assertEqual(capacity["effective_dense_fnn_hidden"], 2048)
        self.assertEqual(capacity["parameter_matched_dense_fnn_hidden"], 512)
        self.assertTrue(capacity["parameter_matched"])
        self.assertFalse(
            any(
                "挑战模型的涨点极可能由参数容量差异驱动" in advisory
                for advisory in report["advisories"]
            ),
            "不可达分支的错向告警不应出现",
        )
        json.dumps(report, ensure_ascii=False, allow_nan=False)

    def test_under_parameterized_dense_baseline_still_warns(self):
        report = experiment.baseline_adequacy(self._rows(256), "dense", "val_loss")
        capacity = report["baseline_capacity"]
        self.assertEqual(capacity["effective_dense_fnn_hidden"], 256)
        self.assertEqual(capacity["parameter_matched_dense_fnn_hidden"], 512)
        self.assertFalse(capacity["parameter_matched"])
        self.assertTrue(
            any("不是等参数容量" in advisory for advisory in report["advisories"])
        )


if __name__ == "__main__":
    unittest.main()
