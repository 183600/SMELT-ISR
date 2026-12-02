from _core_support import *
from _core_support import _load_experiment

# Reproducibility: Set random seeds
import random
import tempfile

SEED = 42
random.seed(SEED)
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass


def _args(**overrides):
    values = {
        "data_methodology_audit": False,
        "shift_null_permutations": None,
        "shift_null_seed": 20261129,
        "train_drift_blocks": None,
        "group_length_diagnostics": False,
        "near_dup_threshold_sensitivity": False,
        "near_dup_containment_audit": False,
        "near_dup_sensitivity_margin": 0.1,
        "time_order_evidence": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _printable(tag: str, size: int) -> bytes:
    """与 DataMethodologyTests 相同口径的确定性伪随机文本。"""
    raw = hashlib.sha256(tag.encode("utf-8")).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        raw = hashlib.sha256(raw + str(counter).encode("ascii")).digest()
        out.extend(32 + (value % 95) for value in raw)
        counter += 1
    return bytes(out[:size])


class DataMethodologyWiringTests(unittest.TestCase):
    """CLI 接线：flag → 生效设置 → audit kwargs → 预注册冻结。"""

    # ------------------------------------------------------------------
    # 生效设置：默认与主开关推导
    # ------------------------------------------------------------------
    def test_defaults_all_disabled(self):
        settings = experiment.data_methodology_effective_settings(
            _args()
        )
        self.assertFalse(settings["data_methodology_audit"])
        self.assertEqual(settings["shift_null_permutations"], 0)
        self.assertEqual(settings["shift_null_seed"], 20261129)
        self.assertEqual(settings["train_drift_blocks"], 0)
        self.assertFalse(settings["group_length_diagnostics"])
        self.assertFalse(settings["near_dup_threshold_sensitivity"])
        self.assertFalse(settings["near_dup_containment_audit"])
        self.assertAlmostEqual(
            settings["near_dup_sensitivity_margin"], 0.1
        )
        self.assertFalse(settings["time_order_manifest_used"])

    def test_master_switch_enables_cheap_sections_only(self):
        settings = experiment.data_methodology_effective_settings(
            _args(data_methodology_audit=True)
        )
        self.assertEqual(settings["train_drift_blocks"], 8)
        self.assertTrue(settings["group_length_diagnostics"])
        self.assertTrue(settings["near_dup_threshold_sensitivity"])
        self.assertTrue(settings["near_dup_containment_audit"])
        # 置换零标定较重，不随主开关自动开启。
        self.assertEqual(settings["shift_null_permutations"], 0)

    def test_explicit_values_override_master_switch(self):
        settings = experiment.data_methodology_effective_settings(
            _args(
                data_methodology_audit=True,
                train_drift_blocks=0,
            )
        )
        # int 型 flag 可显式关闭主开关推导的段。
        self.assertEqual(settings["train_drift_blocks"], 0)
        # 未显式关闭的段仍被主开关启用。
        self.assertTrue(settings["group_length_diagnostics"])
        self.assertTrue(settings["near_dup_threshold_sensitivity"])
        self.assertTrue(settings["near_dup_containment_audit"])

    def test_shift_null_requires_explicit_flag(self):
        settings = experiment.data_methodology_effective_settings(
            _args(shift_null_permutations=64, shift_null_seed=7)
        )
        self.assertEqual(settings["shift_null_permutations"], 64)
        self.assertEqual(settings["shift_null_seed"], 7)

    # ------------------------------------------------------------------
    # 生效设置：非法取值在入口早期失败
    # ------------------------------------------------------------------
    def test_rejects_out_of_range_permutations(self):
        with self.assertRaises(ValueError):
            experiment.data_methodology_effective_settings(
                _args(shift_null_permutations=513)
            )

    def test_rejects_non_integer_permutations(self):
        with self.assertRaises(ValueError):
            experiment.data_methodology_effective_settings(
                _args(shift_null_permutations=1.5)
            )

    def test_rejects_drift_blocks_below_minimum(self):
        with self.assertRaises(ValueError):
            experiment.data_methodology_effective_settings(
                _args(train_drift_blocks=1)
            )

    def test_rejects_margin_outside_unit_interval(self):
        for bad in (0.0, 1.0, -0.1):
            with self.assertRaises(ValueError):
                experiment.data_methodology_effective_settings(
                    _args(near_dup_sensitivity_margin=bad)
                )

    def test_rejects_non_integer_seed(self):
        with self.assertRaises(ValueError):
            experiment.data_methodology_effective_settings(
                _args(shift_null_seed="x")
            )

    # ------------------------------------------------------------------
    # audit kwargs：只包含已启用段
    # ------------------------------------------------------------------
    def test_kwargs_empty_when_disabled(self):
        self.assertEqual(
            experiment.data_methodology_audit_kwargs(_args()), {}
        )

    def test_kwargs_master_switch_sections(self):
        kwargs = experiment.data_methodology_audit_kwargs(
            _args(data_methodology_audit=True)
        )
        self.assertEqual(kwargs["train_drift_blocks"], 8)
        self.assertTrue(kwargs["group_length_diagnostics"])
        self.assertTrue(kwargs["near_dup_sensitivity"])
        self.assertTrue(kwargs["near_dup_containment"])
        self.assertAlmostEqual(
            kwargs["near_dup_sensitivity_margin"], 0.1
        )
        self.assertNotIn("shift_null_permutations", kwargs)

    def test_kwargs_shift_null_pair(self):
        kwargs = experiment.data_methodology_audit_kwargs(
            _args(shift_null_permutations=16, shift_null_seed=9)
        )
        self.assertEqual(kwargs["shift_null_permutations"], 16)
        self.assertEqual(kwargs["shift_null_seed"], 9)

    def test_kwargs_time_order_manifest_passthrough(self):
        evidence = {"records": 3, "monotonic_non_decreasing": True}
        kwargs = experiment.data_methodology_audit_kwargs(
            _args(time_order_evidence=evidence)
        )
        self.assertIs(kwargs["time_order_manifest"], evidence)

    # ------------------------------------------------------------------
    # 预注册冻结：未声明按默认解释，声明后不得事后改
    # ------------------------------------------------------------------
    def test_preregistration_none_with_defaults_ok(self):
        self.assertIsNone(
            experiment.preregistration_methodology_extensions_error(
                None, _args()
            )
        )

    def test_preregistration_declared_must_match_effective(self):
        declared = {
            "data_methodology_audit": True,
            "train_drift_blocks": 8,
            "group_length_diagnostics": True,
            "near_dup_threshold_sensitivity": True,
            "near_dup_containment_audit": True,
            "subpopulation_shift_audit": True,
        }
        self.assertIsNone(
            experiment.preregistration_methodology_extensions_error(
                declared, _args(data_methodology_audit=True)
            )
        )
        error = (
            experiment.preregistration_methodology_extensions_error(
                declared, _args()
            )
        )
        self.assertIsNotNone(error)
        self.assertIn("data_methodology_audit", error)

    def test_preregistration_undeclared_extension_rejected(self):
        error = (
            experiment.preregistration_methodology_extensions_error(
                None,
                _args(data_methodology_audit=True),
            )
        )
        self.assertIsNotNone(error)
        self.assertIn("data_methodology_audit", error)

    def test_preregistration_unknown_key_rejected(self):
        error = (
            experiment.preregistration_methodology_extensions_error(
                {"shift_null_buckets": 4}, _args()
            )
        )
        self.assertIsNotNone(error)
        self.assertIn("shift_null_buckets", error)

    def test_preregistration_seed_ignored_when_shift_null_off(self):
        error = (
            experiment.preregistration_methodology_extensions_error(
                {"shift_null_seed": 1}, _args()
            )
        )
        self.assertIsNone(error)
        # 置换次数一致时，种子不一致才被单独点名。
        error = (
            experiment.preregistration_methodology_extensions_error(
                {"shift_null_permutations": 8, "shift_null_seed": 1},
                _args(shift_null_permutations=8),
            )
        )
        self.assertIsNotNone(error)
        self.assertIn("shift_null_seed", error)

    def test_preregistration_margin_ignored_when_near_dup_off(self):
        error = (
            experiment.preregistration_methodology_extensions_error(
                {"near_dup_sensitivity_margin": 0.2}, _args()
            )
        )
        self.assertIsNone(error)
        # 近重复段启用状态一致时，margin 不一致才被单独点名。
        error = (
            experiment.preregistration_methodology_extensions_error(
                {
                    "near_dup_threshold_sensitivity": True,
                    "near_dup_sensitivity_margin": 0.2,
                },
                _args(near_dup_threshold_sensitivity=True),
            )
        )
        self.assertIsNotNone(error)
        self.assertIn("near_dup_sensitivity_margin", error)

    def test_preregistration_time_manifest_used_checked(self):
        error = (
            experiment.preregistration_methodology_extensions_error(
                {"time_order_manifest_used": True}, _args()
            )
        )
        self.assertIsNotNone(error)
        self.assertIn("time_order_manifest_used", error)
        error = (
            experiment.preregistration_methodology_extensions_error(
                {"time_order_manifest_used": True},
                _args(time_order_evidence={"records": 1}),
            )
        )
        self.assertIsNone(error)

    def test_preregistration_non_dict_rejected(self):
        error = (
            experiment.preregistration_methodology_extensions_error(
                "off", _args()
            )
        )
        self.assertIsNotNone(error)

    # ------------------------------------------------------------------
    # schema 结构校验与 JSON schema 交叉一致
    # ------------------------------------------------------------------
    def test_schema_error_rejects_unknown_methodology_key(self):
        payload = {
            "study_id": "s",
            "frozen_commit": "a" * 40,
            "primary_metric": "val_loss",
            "common_step": 100,
            "min_effect": 0.01,
            "direction": "decrease",
            "baseline_mode": "smelt",
            "comparisons": [["smelt", "A"]],
            "seeds": [42, 43, 44],
            "budget_match": "smelt",
            "data": {
                "sha256": "b" * 64,
                "split_policy": "contiguous",
                "val_fraction": 0.1,
                "test_fraction": 0.1,
                "methodology_extensions": {"nonsense": True},
            },
        }
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("methodology_extensions", error)

    def test_schema_error_accepts_valid_methodology_block(self):
        payload = {
            "study_id": "s",
            "frozen_commit": "a" * 40,
            "primary_metric": "val_loss",
            "common_step": 100,
            "min_effect": 0.01,
            "direction": "decrease",
            "baseline_mode": "smelt",
            "comparisons": [["smelt", "A"]],
            "seeds": [42, 43, 44],
            "budget_match": "smelt",
            "data": {
                "sha256": "b" * 64,
                "split_policy": "contiguous",
                "val_fraction": 0.1,
                "test_fraction": 0.1,
                "methodology_extensions": {
                    "data_methodology_audit": True,
                    "train_drift_blocks": 8,
                    "near_dup_sensitivity_margin": 0.1,
                },
            },
        }
        self.assertIsNone(
            experiment.preregistration_schema_error(payload)
        )

    def test_schema_error_rejects_wrong_types(self):
        for bad_value in ("8", True):
            payload = {
                "study_id": "s",
                "frozen_commit": "a" * 40,
                "primary_metric": "val_loss",
                "common_step": 100,
                "min_effect": 0.01,
                "direction": "decrease",
                "baseline_mode": "smelt",
                "comparisons": [["smelt", "A"]],
                "seeds": [42, 43, 44],
                "budget_match": "smelt",
                "data": {
                    "sha256": "b" * 64,
                    "split_policy": "contiguous",
                    "val_fraction": 0.1,
                    "test_fraction": 0.1,
                    "methodology_extensions": {
                        "train_drift_blocks": bad_value,
                    },
                },
            }
            error = experiment.preregistration_schema_error(payload)
            self.assertIsNotNone(error)

    def test_json_schema_matches_canonical_keys(self):
        schema_path = (
            Path(__file__).resolve().parents[1]
            / "schemas"
            / "preregistration.v1.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        subschema = schema["properties"]["data"]["properties"][
            "methodology_extensions"
        ]
        canonical = set(
            experiment._DATA_METHODOLOGY_SETTING_DEFAULTS
        ) | {"time_order_manifest_used"}
        self.assertEqual(
            set(subschema["properties"]), canonical
        )
        self.assertFalse(
            subschema.get("additionalProperties", True)
        )
        # 可选字段不得进入 required：旧预注册文件不受影响。
        self.assertNotIn(
            "methodology_extensions",
            schema["properties"]["data"]["required"],
        )

    # ------------------------------------------------------------------
    # 摘要打印：段缺省沉默，段存在时输出一行
    # ------------------------------------------------------------------
    def test_print_summaries_silent_when_absent(self):
        self.assertEqual(
            experiment.print_methodology_section_summaries({}), []
        )

    def test_print_summaries_cover_each_section(self):
        lines = experiment.print_methodology_section_summaries(
            {
                "shift_null_calibration": {
                    "pairs": {
                        "train_val": {
                            "unigram": {"exceeds_null_p99": True}
                        }
                    },
                    "permutations": 64,
                },
                "train_drift": {
                    "available": True,
                    "n_blocks": 8,
                    "max_pairwise_js": 0.2,
                    "max_pair": "0~7",
                    "first_vs_last_js": 0.1,
                },
                "group_length_diagnostics": {
                    "available": True,
                    "splits": {
                        "train": {"max_over_median": 2.0}
                    },
                },
                "near_dup_threshold_sensitivity": {
                    "threshold": 0.8,
                    "flagged_by_jaccard": {"all": 1},
                    "near_miss_band": {
                        "pairs": 2,
                        "train_groups_affected": 2,
                    },
                },
                "near_dup_containment": {
                    "containment_only_pairs": 3,
                    "threshold": 0.8,
                },
                "time_manifest_crosscheck": {
                    "ok": False,
                    "violations": ["x"],
                },
            }
        )
        self.assertEqual(len(lines), 6)
        joined = "\n".join(lines)
        for key in (
            "shift_null_calibration",
            "train_drift",
            "group_length_diagnostics",
            "near_dup_threshold_sensitivity",
            "near_dup_containment",
            "time_manifest_crosscheck",
        ):
            self.assertIn(key, joined)

    # ------------------------------------------------------------------
    # 端到端：主开关下 audit_data_splits 产出对应段
    # ------------------------------------------------------------------
    def test_audit_data_splits_produces_sections_via_kwargs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "corpus.txt"
            separator = b"\n\n"
            docs = [
                _printable(f"doc-{index}", 600)
                for index in range(12)
            ]
            with path.open("wb") as handle:
                handle.write(separator.join(docs))
            dataset = experiment.ByteDataset(
                str(path),
                seq_len=32,
                val_fraction=0.25,
                test_fraction=0.0,
                group_separator=separator,
            )
            args = _args(data_methodology_audit=True)
            report = experiment.audit_data_splits(
                dataset,
                include_test=False,
                **experiment.data_methodology_audit_kwargs(args),
            )
            for key in (
                "train_drift",
                "group_length_diagnostics",
                "near_dup_threshold_sensitivity",
                "near_dup_containment",
            ):
                self.assertIn(key, report)
            self.assertNotIn("shift_null_calibration", report)
            self.assertNotIn("time_manifest_crosscheck", report)
            drift = report["train_drift"]
            self.assertTrue(drift["available"])
            self.assertEqual(drift["n_blocks"], 8)


if __name__ == "__main__":
    unittest.main()
