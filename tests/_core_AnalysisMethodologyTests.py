"""对比实验与消融方法学增强的回归测试（伪重复检测、功效规划、消融缺口矩阵）。

覆盖：

- ``pseudoreplication_detection``：按数据切分指纹识别伪重复簇，计算
  有效独立重复数与通胀因子；
- ``power_planning``：配对/Welch 设计所需种子数、当前种子数下的 MDE、
  预注册功效承诺审计；
- ``ablation_gap_report``：(mode × balance) 缺口矩阵、结构漂移矩阵、
  机制对照缺口、可操作补跑清单、被阻断的组件主张。

Run with: python -m unittest discover -s tests -v
"""

from tests._core_support import *

import unittest
from unittest import mock

from exp.analysis.pseudoreplication_detection import (
    detect_pseudoreplication,
    collapse_by_split,
    inflation_factor_from_report,
)
from exp.analysis.power_planning import (
    paired_seeds_required,
    welch_seeds_required,
    mde_at_seeds,
    power_plan_for_contrast,
    preregistration_power_audit,
    effective_seeds_from_pr,
)
from exp.analysis.ablation_gap_report import (
    build_gap_matrix,
    structural_drift_matrix,
    mechanism_gap,
    required_runs,
    blocked_claims,
    ablation_gap_report,
    format_gap_matrix_text,
)
from exp.part_031_ablation_coverage import ablation_coverage


def _make_row(
    run,
    mode,
    seed,
    val_loss,
    split_fp=None,
    balance=0.0,
    numerical_status="ok",
    structural=None,
):
    """构造一条 compare_runs 风格的行。"""
    row = {
        "run": run,
        "mode": mode,
        "seed": seed,
        "val_loss": val_loss,
        "balance_coef": balance,
        "numerical_status": numerical_status,
        "protocol": {
            "comparison_family": "neural",
            "data_sha256": "sha-abc",
        },
        "protocol_recorded_keys": [],
        "config": {},
    }
    if split_fp is not None:
        row["config"].update(split_fp)
    if structural is not None:
        row["config"].update(structural)
    return row


_SPLIT_A = {
    "split_sha256": "split-a",
    "effective_train_sha256": "train-a",
    "data_sha256": "data-abc",
    "val_fraction": 0.1,
    "test_fraction": 0.1,
    "split_policy": "contiguous",
    "group_separator": [0],
}
_SPLIT_B = {
    "split_sha256": "split-b",
    "effective_train_sha256": "train-b",
    "data_sha256": "data-def",
    "val_fraction": 0.1,
    "test_fraction": 0.1,
    "split_policy": "contiguous",
    "group_separator": [0],
}


class PseudoreplicationDetectionTests(unittest.TestCase):
    def test_detects_pseudoreplicated_cluster(self):
        rows = [
            _make_row("r1", "local_base", 41, 3.0, _SPLIT_A),
            _make_row("r2", "local_base", 42, 3.1, _SPLIT_A),
            _make_row("r3", "A", 41, 2.8, _SPLIT_B),
            _make_row("r4", "A", 42, 2.9, _SPLIT_B),
        ]
        report = detect_pseudoreplication(rows)
        self.assertEqual(report["n_rows"], 4)
        self.assertEqual(report["n_distinct_splits"], 2)
        self.assertEqual(report["effective_independent_repeats"], 2)
        self.assertEqual(report["inflation_factor"], 2.0)
        self.assertEqual(len(report["pseudoreplicated_clusters"]), 2)
        self.assertTrue(
            any(c["is_pseudoreplicated"] and c["n_runs"] == 2 for c in report["clusters"])
        )

    def test_no_pseudoreplication_when_distinct_splits(self):
        rows = [
            _make_row("r1", "local_base", 41, 3.0, _SPLIT_A),
            _make_row("r2", "A", 42, 2.8, _SPLIT_B),
        ]
        report = detect_pseudoreplication(rows)
        self.assertEqual(report["inflation_factor"], 1.0)
        self.assertEqual(len(report["pseudoreplicated_clusters"]), 0)
        self.assertEqual(report["advisories"], [])

    def test_unverifiable_without_fingerprint(self):
        rows = [
            _make_row("r1", "local_base", 41, 3.0),
            _make_row("r2", "A", 42, 2.8, _SPLIT_A),
        ]
        report = detect_pseudoreplication(rows)
        self.assertEqual(report["n_unverifiable"], 1)
        self.assertEqual(report["effective_independent_repeats"], 1)
        self.assertTrue(any("缺少数据切分指纹" in a for a in report["advisories"]))

    def test_collapse_by_split_uses_split_not_seed(self):
        rows = [
            _make_row("r1", "local_base", 41, 3.0, _SPLIT_A),
            _make_row("r2", "local_base", 42, 3.2, _SPLIT_A),
            _make_row("r3", "A", 41, 2.8, _SPLIT_B),
        ]
        result = collapse_by_split(rows, metric="val_loss")
        self.assertEqual(result["n_distinct_splits"], 2)
        self.assertEqual(result["total_seed_runs"], 3)
        self.assertIsNotNone(result["overall_mean_across_splits"])

    def test_inflation_factor_from_report(self):
        report = {"inflation_factor": 3.0}
        self.assertEqual(inflation_factor_from_report(report), 3.0)
        self.assertIsNone(inflation_factor_from_report({}))


class PowerPlanningTests(unittest.TestCase):
    def test_paired_seeds_required(self):
        n = paired_seeds_required(effect=0.3, seed_sd=0.1)
        self.assertIsInstance(n, int)
        self.assertGreaterEqual(n, 2)

    def test_paired_seeds_required_zero_effect(self):
        self.assertIsNone(paired_seeds_required(effect=0.0, seed_sd=0.1))

    def test_welch_seeds_required(self):
        n = welch_seeds_required(effect=0.3, seed_sd=0.1)
        self.assertIsInstance(n, int)
        self.assertGreaterEqual(n, 2)

    def test_mde_at_seeds(self):
        mde = mde_at_seeds(seed_sd=0.1, n_seeds=6)
        self.assertIsInstance(mde, float)
        self.assertGreater(mde, 0.0)

    def test_power_plan_for_contrast_meets_target(self):
        b = [3.0, 3.1, 3.05, 3.02]
        v = [2.7, 2.75, 2.68, 2.72]
        plan = power_plan_for_contrast(b, v, observed_effect=0.3)
        self.assertEqual(plan["n_common_seeds"], 4)
        self.assertIsNotNone(plan["seed_sd"])
        self.assertIsNotNone(plan["mde_at_current_seeds"])

    def test_power_plan_flags_insufficient_seeds(self):
        b = [3.0, 3.1]
        v = [2.7, 2.8]
        plan = power_plan_for_contrast(b, v, observed_effect=0.3)
        self.assertTrue(plan["seeds_gap"] > 0)
        self.assertFalse(plan["meets_power_target"])
        self.assertTrue(any("功效不足" in a for a in plan["advisories"]))

    def test_preregistration_power_audit_kept(self):
        audit = preregistration_power_audit(
            declared_power=0.8,
            declared_min_effect=0.3,
            declared_seeds=8,
            actual_seeds=10,
            seed_sd=0.1,
        )
        self.assertTrue(audit["promise_kept"])

    def test_preregistration_power_audit_not_kept(self):
        audit = preregistration_power_audit(
            declared_power=0.8,
            declared_min_effect=0.3,
            declared_seeds=10,
            actual_seeds=2,
            seed_sd=0.1,
        )
        self.assertFalse(audit["promise_kept"])
        self.assertIsNotNone(audit["seeds_gap"])
        self.assertGreater(audit["seeds_gap"], 0)

    def test_effective_seeds_from_pr(self):
        pr = {"effective_independent_repeats": 5}
        self.assertEqual(effective_seeds_from_pr(pr), 5)
        self.assertIsNone(effective_seeds_from_pr({}))


class AblationGapReportTests(unittest.TestCase):
    def _ablation_rows(self):
        rows = []
        for mode, bal_offset in (
            ("local_base", 0.0),
            ("A", -0.2),
            ("B", -0.1),
        ):
            for bal in (0.0, 0.01):
                for seed in (41, 42, 43):
                    rows.append(
                        _make_row(
                            f"{mode}_{bal}_{seed}",
                            mode,
                            seed,
                            3.0 + bal_offset + bal * 5,
                            _SPLIT_A,
                            balance=bal,
                        )
                    )
        return rows

    def test_build_gap_matrix_full_coverage(self):
        rows = self._ablation_rows()
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        gap = build_gap_matrix(coverage)
        self.assertEqual(gap["n_missing"], 0)
        self.assertEqual(gap["coverage_ratio"], 1.0)

    def test_build_gap_matrix_missing_cells(self):
        rows = self._ablation_rows()
        # 移除 B/on 的所有运行，制造缺失单元格。
        rows = [r for r in rows if not (r["mode"] == "B" and r["balance_coef"] == 0.01)]
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        gap = build_gap_matrix(coverage)
        self.assertGreater(gap["n_missing"], 0)
        self.assertLess(gap["coverage_ratio"], 1.0)
        self.assertTrue(any(c[0] == "B" and c[1] == "on" for c in gap["missing_cells"]))

    def test_failed_only_cell_is_marked_failed_not_missing(self):
        rows = self._ablation_rows()
        for row in rows:
            if row["mode"] == "B" and row["balance_coef"] == 0.01:
                row["numerical_status"] = "failed"
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        gap = build_gap_matrix(coverage)
        self.assertEqual(gap["matrix"]["B"]["on"]["status"], "failed")
        self.assertEqual(gap["n_failed"], 1)
        self.assertNotIn(("B", "on"), gap["missing_cells"])
        required = required_runs(gap, coverage)
        entry = next(r for r in required if r["mode"] == "B" and r["balance"] == "on")
        self.assertEqual(entry["status"], "failed")
        self.assertIn("数值失败", entry["reason"])

    def test_structural_drift_matrix(self):
        rows = self._ablation_rows()
        # 在 local_base/off 单元格内制造 k1 漂移（放在 row 顶层，
        # 与 _row_factor_value 的读取口径一致）。
        rows[0]["k1"] = 2
        rows[1]["k1"] = 4
        drift = structural_drift_matrix({}, rows)
        self.assertIn("k1", drift["drift"])
        inconsistent = drift["inconsistent_cells"]
        self.assertTrue(
            any(ic["cell"] == ("local_base", "off") and ic["key"] == "k1" for ic in inconsistent)
        )

    def test_mechanism_gap_no_control(self):
        rows = self._ablation_rows()
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        mech = mechanism_gap(coverage)
        self.assertIn("A", mech["schemes"])
        self.assertIn("B", mech["schemes"])

    def test_required_runs_for_missing_cell(self):
        rows = self._ablation_rows()
        rows = [r for r in rows if not (r["mode"] == "B" and r["balance_coef"] == 0.01)]
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        gap = build_gap_matrix(coverage)
        required = required_runs(gap, coverage)
        self.assertTrue(
            any(
                r["mode"] == "B" and r["balance"] == "on" and r["status"] == "missing"
                for r in required
            )
        )

    def test_blocked_claims(self):
        rows = self._ablation_rows()
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        gap = build_gap_matrix(coverage)
        mech = mechanism_gap(coverage)
        blocked = blocked_claims(coverage, gap, mech)
        self.assertIn("A", blocked["claims"])
        self.assertIn("B", blocked["claims"])

    def test_ablation_gap_report_end_to_end(self):
        rows = self._ablation_rows()
        report = ablation_gap_report(
            rows=rows,
            ablation_modes=["A", "B"],
        )
        self.assertIn("gap_matrix", report)
        self.assertIn("structural_drift", report)
        self.assertIn("mechanism_gap", report)
        self.assertIn("required_runs", report)
        self.assertIn("blocked_claims", report)
        self.assertIn("summary", report)
        self.assertIsInstance(report["summary"]["coverage_ratio"], float)

    def test_format_gap_matrix_text(self):
        rows = self._ablation_rows()
        coverage = ablation_coverage(
            rows=rows,
            factors=["mode", "balance_coef"],
            ablation_modes=["A", "B"],
        )
        gap = build_gap_matrix(coverage)
        text = format_gap_matrix_text(gap)
        self.assertIn("local_base", text)
        self.assertIn("off", text)
        self.assertIn("on", text)
        self.assertIn("覆盖率", text)


if __name__ == "__main__":
    unittest.main()
