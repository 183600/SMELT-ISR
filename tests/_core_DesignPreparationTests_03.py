"""元分析前置声明（preregistration.meta_analysis）的回归测试。

覆盖 docs/design_preparation.md §8.7「跨研究元分析前置」：

- 预注册 schema 接受/拒绝 meta_analysis 块的各分支；
- preregistration_record 把声明与 meta_analyze_eligible 落进
  config.json 的预注册记录；
- design_plan.json 回显该块并被 plan_id 覆盖；
- --compare --meta-analysis 的逐运行可汇总性核对
  （meta_eligibility_report）；
- JSON Schema、示例文件与 Python 校验的交叉一致。

Run with: python -m unittest discover -s tests -v
"""

from _core_support import *
from _core_support import _load_experiment
from _core_DesignPreparationTests_base import _DesignPreparationTestsBase

REPO_ROOT = Path(__file__).resolve().parents[1]


def _meta_block(**overrides):
    block = {
        "effect_size": "hedges_g",
        "random_effects_model": "der_simonian_laird",
        "alpha": 0.05,
        "note": "跨研究汇总口径",
    }
    block.update(overrides)
    return block


def _eligible_row(run, *, declared=True, effect_size="hedges_g",
                  model="der_simonian_laird"):
    record = {"study_id": "smelt-isr-design-test"}
    if declared is True:
        record["meta_analysis"] = _meta_block(
            effect_size=effect_size, random_effects_model=model
        )
        record["meta_analyze_eligible"] = True
    elif declared is False:
        record["meta_analyze_eligible"] = False
    return {"run": run, "preregistration_record": record}


class DesignPreparationTestsPart4(_DesignPreparationTestsBase):
    """元分析前置声明（跨研究汇总口径训练前冻结）。"""

    # --------------------------------------------------
    # 预注册 schema：接受与拒绝
    # --------------------------------------------------
    def test_schema_accepts_meta_analysis_block(self):
        payload = self._payload()
        payload["meta_analysis"] = _meta_block()
        self.assertIsNone(experiment.preregistration_schema_error(payload))

    def test_schema_accepts_missing_meta_analysis_block(self):
        # 旧协议（未声明该块）不受影响。
        payload = self._payload()
        self.assertNotIn("meta_analysis", payload)
        self.assertIsNone(experiment.preregistration_schema_error(payload))

    def test_schema_rejects_unsupported_effect_size(self):
        payload = self._payload()
        payload["meta_analysis"] = _meta_block(effect_size="cohens_g")
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("meta_analysis.effect_size", error)

    def test_schema_rejects_unimplemented_random_effects_model(self):
        payload = self._payload()
        payload["meta_analysis"] = _meta_block(
            random_effects_model="reml"
        )
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("random_effects_model", error)
        self.assertIn("der_simonian_laird", error)

    def test_schema_rejects_unknown_meta_analysis_key(self):
        payload = self._payload()
        payload["meta_analysis"] = _meta_block(model="dl")
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("meta_analysis 含未知字段", error)

    def test_schema_rejects_non_object_meta_analysis(self):
        payload = self._payload()
        payload["meta_analysis"] = "hedges_g"
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("meta_analysis 必须是对象", error)

    def test_schema_rejects_meta_analysis_alpha_out_of_range(self):
        payload = self._payload()
        payload["meta_analysis"] = _meta_block(alpha=1.5)
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("meta_analysis.alpha", error)

    def test_schema_requires_effect_size_and_model(self):
        for missing in ("effect_size", "random_effects_model"):
            payload = self._payload()
            block = _meta_block()
            block.pop(missing)
            payload["meta_analysis"] = block
            error = experiment.preregistration_schema_error(payload)
            self.assertIsNotNone(error)
            self.assertIn(missing, error)

    # --------------------------------------------------
    # 预注册记录：声明与 meta_analyze_eligible 落盘
    # --------------------------------------------------
    def test_record_marks_run_meta_analyze_eligible(self):
        payload = self._payload()
        payload["meta_analysis"] = _meta_block()
        record = experiment.preregistration_record(
            payload,
            "prereg.json",
            "c" * 64,
            [],
            self._args(),
        )
        self.assertTrue(record["meta_analyze_eligible"])
        self.assertEqual(
            record["meta_analysis"]["effect_size"], "hedges_g"
        )
        self.assertEqual(
            record["meta_analysis"]["random_effects_model"],
            "der_simonian_laird",
        )
        # 记录必须可 JSON 序列化（config.json 落盘路径）。
        json.dumps(record, allow_nan=False)

    def test_record_without_block_is_not_eligible(self):
        payload = self._payload()
        record = experiment.preregistration_record(
            payload,
            "prereg.json",
            "c" * 64,
            [],
            self._args(),
        )
        self.assertIsNone(record["meta_analysis"])
        self.assertFalse(record["meta_analyze_eligible"])

    # --------------------------------------------------
    # 设计计划：回显并被 plan_id 覆盖
    # --------------------------------------------------
    def _write_plan(self, root, prereg_record):
        base = {
            "seeds": [1, 2, 3],
            "allow_underpowered": False,
            "steps": 10,
            "batch_size": 2,
            "seq_len": 8,
            "preregistration_record": prereg_record,
            "run_order": "randomized",
            "run_order_seed": 5,
        }
        plan = experiment.build_sweep_plan(
            seeds=[1, 2, 3],
            modes=["A", "B"],
            ablation=False,
            balance_coef=0.01,
            default_mode="B",
        )
        ordered = experiment.order_sweep_plan(plan, "randomized", 5)
        return experiment.write_design_plan(
            root,
            ordered,
            "randomized",
            5,
            argparse.Namespace(**base),
        )

    def test_design_plan_echoes_meta_analysis_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg_record = {
                "study_id": "smelt-isr-design-test",
                "meta_analysis": _meta_block(),
            }
            design = self._write_plan(root, prereg_record)
            self.assertEqual(
                design["meta_analysis"]["effect_size"], "hedges_g"
            )
            payload = json.loads(
                Path(design["path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                payload["meta_analysis"]["random_effects_model"],
                "der_simonian_laird",
            )

    def test_design_plan_meta_analysis_change_alters_plan_id(self):
        with tempfile.TemporaryDirectory() as first, \
                tempfile.TemporaryDirectory() as second:
            design_one = self._write_plan(
                Path(first),
                {"study_id": "s", "meta_analysis": _meta_block()},
            )
            design_two = self._write_plan(
                Path(second),
                {
                    "study_id": "s",
                    "meta_analysis": _meta_block(effect_size="cohens_dz"),
                },
            )
            self.assertNotEqual(
                design_one["plan_id"], design_two["plan_id"]
            )

    def test_design_plan_without_meta_analysis_has_no_echo(self):
        with tempfile.TemporaryDirectory() as tmp:
            design = self._write_plan(
                Path(tmp), {"study_id": "smelt-isr-design-test"}
            )
            self.assertIsNone(design["meta_analysis"])
            payload = json.loads(
                Path(design["path"]).read_text(encoding="utf-8")
            )
            self.assertNotIn("meta_analysis", payload)

    # --------------------------------------------------
    # --compare --meta-analysis 的可汇总性核对
    # --------------------------------------------------
    def test_meta_eligibility_report_splits_eligible_and_undeclared(self):
        rows = [
            _eligible_row("run_a"),
            _eligible_row("run_b", declared=False),
            {"run": "run_c", "preregistration_record": None},
        ]
        report = experiment.meta_eligibility_report(rows)
        self.assertEqual(report["schema"], "smelt-isr/meta-eligibility/v1")
        self.assertEqual(report["n_runs"], 3)
        self.assertEqual(report["n_eligible"], 1)
        self.assertEqual(report["eligible_runs"], ["run_a"])
        self.assertEqual(report["undeclared_runs"], ["run_b", "run_c"])
        self.assertFalse(report["consistent"])
        self.assertIn("2 个运行训练前未冻结元分析口径", report["note"])
        json.dumps(report, allow_nan=False)

    def test_meta_eligibility_report_flags_effect_size_mismatch(self):
        rows = [
            _eligible_row("run_a"),
            _eligible_row("run_b", effect_size="cohens_dz"),
        ]
        report = experiment.meta_eligibility_report(rows)
        self.assertEqual(
            report["declared_effect_sizes"], ["hedges_g", "cohens_dz"]
        )
        self.assertFalse(report["consistent"])
        self.assertIn("效应量标准不一致", report["note"])

    def test_meta_eligibility_report_flags_model_mismatch(self):
        rows = [_eligible_row("run_a", model="reml")]
        report = experiment.meta_eligibility_report(rows)
        self.assertEqual(
            report["model_mismatches"],
            [{"run": "run_a", "declared": "reml"}],
        )
        self.assertFalse(report["consistent"])

    def test_meta_eligibility_report_all_consistent(self):
        rows = [
            _eligible_row("run_a"),
            _eligible_row("run_b"),
        ]
        report = experiment.meta_eligibility_report(rows)
        self.assertTrue(report["consistent"])
        self.assertIn("全部运行在训练前冻结了汇总口径", report["note"])

    def test_format_meta_eligibility_summary_lists_undeclared(self):
        report = experiment.meta_eligibility_report(
            [
                _eligible_row("run_a"),
                *(
                    _eligible_row(f"run_{index:02d}", declared=False)
                    for index in range(1, 7)
                ),
            ]
        )
        text = experiment.format_meta_eligibility_summary(report)
        self.assertIn("1/7", text)
        self.assertIn("[meta-undeclared]", text)
        self.assertIn("等 6 个", text)

    # --------------------------------------------------
    # JSON Schema / 示例文件交叉一致
    # --------------------------------------------------
    def test_schema_json_declares_meta_analysis(self):
        schema = json.loads(
            (REPO_ROOT / "schemas" / "preregistration.v1.json").read_text(
                encoding="utf-8"
            )
        )
        properties = schema["properties"]
        self.assertIn("meta_analysis", properties)
        meta_schema = properties["meta_analysis"]
        self.assertEqual(
            meta_schema["required"], ["effect_size", "random_effects_model"]
        )
        self.assertFalse(meta_schema.get("additionalProperties", True))
        self.assertEqual(
            meta_schema["properties"]["effect_size"]["enum"],
            ["hedges_g", "cohens_dz"],
        )
        self.assertEqual(
            meta_schema["properties"]["random_effects_model"]["enum"],
            ["der_simonian_laird"],
        )
        # 可选字段不得进入 required 列表：旧预注册文件不受影响。
        self.assertNotIn("meta_analysis", schema["required"])
        # Python 校验与 JSON Schema 的取值域必须一致。
        self.assertEqual(
            set(meta_schema["properties"]["effect_size"]["enum"]),
            set(experiment._META_ANALYSIS_EFFECT_SIZES),
        )
        self.assertEqual(
            set(meta_schema["properties"]["random_effects_model"]["enum"]),
            set(experiment._META_ANALYSIS_MODELS),
        )

    def test_example_file_declares_meta_analysis(self):
        example = json.loads(
            (REPO_ROOT / "preregistration.example.json").read_text(
                encoding="utf-8"
            )
        )
        block = example["meta_analysis"]
        self.assertIn(
            block["effect_size"], experiment._META_ANALYSIS_EFFECT_SIZES
        )
        self.assertIn(
            block["random_effects_model"], experiment._META_ANALYSIS_MODELS
        )
        self.assertIsNone(experiment.preregistration_schema_error({
            **example,
            "power": {
                **example["power"],
                "underpowered_acknowledged": True,
                "justification": "示例文件",
            },
        }))
