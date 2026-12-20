"""逐运行影响归因与稳健位置敏感性（run_influence）的回归测试。

覆盖本轮补齐的方法学缺口（headline 效应由谁驱动、换稳健位置
估计后方向/量级是否成立）：

- **统计行为**（``run_influence_profile``）：同质数据无影响运行；
  单个主导运行被指认（DFBETA ≥ 2·SE、影响标签正确）；均值与
  Hodges–Lehmann 方向相反被判定 ``direction_flip``；方向一致但
  稳健估计量级不足均值一半被判定 ``attenuated``；全零差值是
  ``degenerate``；非有限值被剔除；n<3 不可评估；
- **稳健位置估计**（``hodges_lehmann_estimate`` / ``trimmed_mean``
  / ``rank_biserial_correlation``）：已知小样本的解析值；截尾均值
  对极端值的抵抗；秩双列相关全正/全负/全零边界；
- **对比层**（``run_contrast_influence_entry``）：verdict 严重度、
  混杂对比注记、标签错位时按索引标注；
- **报告层**（``run_run_influence_analysis``）：条目数、判定计数、
  逐类 advisory、空输入 reason、确定性（同输入逐位一致）与终端
  摘要渲染；
- **事后脚本**：``scripts/run_influence.py`` 的 JSON 入口、落盘、
  确定性与退出码。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    format_run_influence_summary,
    hodges_lehmann_estimate,
    rank_biserial_correlation,
    run_contrast_influence_entry,
    run_influence_profile,
    run_run_influence_analysis,
    trimmed_mean,
    validate_run_influence_options,
)
from exp.analysis.run_influence import RUN_INFLUENCE_SCHEMA, _average_ranks

experiment = _load_experiment()

_ROOT = Path(__file__).resolve().parents[1]

# 同质小方差数据：任何单个运行都不应跨过 2·SE 截断点。
_HOMOGENEOUS = (0.10, 0.12, 0.09, 0.11, 0.13)

# 单个主导运行：0.40 相对 ~0.10-0.14 的同向小差值贡献了约三成
# 效应、且删除后 DFBETA 跨过 2·SE_(−i) 截断点。
_DOMINATED = (0.10, 0.11, 0.12, 0.13, 0.14, 0.40)

# 均值为正但 Hodges–Lehmann 为负：三个 -0.5 的 Walsh 平均
# 占据中位位置，10 的极端值抬高均值——方向依赖估计量选择。
_FLIP = (-0.5, -0.5, -0.5, 10.0)

# 方向一致但稳健估计不足均值一半：尾部 4.0 抬高均值，
# Walsh 中位仍在 0.1x 量级。
_ATTENUATED = (-0.5, 0.1, 0.12, 0.14, 4.0)


def _contrast(
    variant: str,
    deltas: tuple[float, ...],
    baseline: str = "mode=smelt",
    **extra,
) -> dict:
    """构造一个配对对比记录：deltas 为逐种子 variant−baseline 差值。"""
    contrast: dict = {
        "baseline": baseline,
        "variant": variant,
        "delta": sum(deltas) / len(deltas) if deltas else None,
        "paired_differences": list(deltas),
        "paired_seeds": [41 + index for index in range(len(deltas))],
    }
    contrast.update(extra)
    return contrast


class RunInfluenceProfileTests(unittest.TestCase):
    """单个对比的影响画像统计行为。"""

    def test_homogeneous_data_has_no_influential_run(self):
        profile = run_influence_profile(_HOMOGENEOUS)
        self.assertTrue(profile["available"])
        self.assertEqual(profile["schema"], RUN_INFLUENCE_SCHEMA)
        self.assertEqual(profile["influential_labels"], [])
        self.assertEqual(profile["robust_agreement"], "agree")
        self.assertAlmostEqual(float(profile["mean_diff"]), 0.11, places=12)

    def test_single_dominant_run_is_identified_by_label(self):
        profile = run_influence_profile(_DOMINATED, labels=list(range(41, 47)))
        self.assertTrue(profile["available"])
        self.assertEqual(profile["influential_labels"], ["46"])
        dominant = profile["runs"][5]
        self.assertTrue(dominant["influential"])
        self.assertIn("dfbeta_ge_cutoff_se_minus_i", dominant["influence_criteria"])
        self.assertGreater(float(dominant["dfbeta"]), 0.0)
        share = float(profile["max_influence_share"])
        self.assertGreater(share, 0.25)
        # 删除主导运行后剩余均值应落回其余小差值的均值。
        self.assertLess(float(dominant["loo_mean"]), 0.13)
        self.assertGreater(float(dominant["loo_mean"]), 0.11)

    def test_full_sample_se_would_mask_the_dominant_run(self):
        # 掩蔽对照：主导运行把全样本 SE 抬高到与自身 DFBETA 同量级，
        # 经典全样本 2·SE 截断会漏报；LOO 口径的 SE_(−i) 不受其影响。
        profile = run_influence_profile(_DOMINATED)
        dominant = profile["runs"][5]
        full_se = float(profile["se_diff"])
        loo_se = float(dominant["loo_se"])
        self.assertGreater(full_se, 5.0 * loo_se)
        self.assertLess(float(dominant["dfbeta"]), 2.0 * full_se)

    def test_direction_flip_between_mean_and_hodges_lehmann(self):
        profile = run_influence_profile(_FLIP)
        self.assertTrue(profile["available"])
        self.assertGreater(float(profile["mean_diff"]), 0.0)
        self.assertLess(float(profile["hodges_lehmann"]), 0.0)
        self.assertEqual(profile["robust_agreement"], "direction_flip")

    def test_attenuated_robust_location(self):
        profile = run_influence_profile(_ATTENUATED)
        self.assertTrue(profile["available"])
        self.assertEqual(profile["robust_agreement"], "attenuated")
        self.assertLess(
            abs(float(profile["hodges_lehmann"])),
            0.5 * abs(float(profile["mean_diff"])),
        )

    def test_all_zero_differences_are_degenerate(self):
        profile = run_influence_profile((0.0, 0.0, 0.0, 0.0))
        self.assertTrue(profile["available"])
        self.assertEqual(profile["mean_diff"], 0.0)
        self.assertEqual(profile["robust_agreement"], "degenerate")
        self.assertIsNone(profile["rank_biserial"])
        self.assertEqual(profile["n_zero"], 4)

    def test_nonfinite_values_are_dropped(self):
        profile = run_influence_profile((0.1, float("nan"), 0.12, 0.09, float("inf")))
        self.assertTrue(profile["available"])
        self.assertEqual(profile["n"], 3)

    def test_insufficient_paired_differences_is_not_available(self):
        profile = run_influence_profile((0.1, 0.2))
        self.assertFalse(profile["available"])
        self.assertEqual(profile["reason"], "insufficient_paired_differences")
        empty = run_influence_profile(())
        self.assertFalse(empty["available"])
        self.assertEqual(empty["reason"], "no_paired_differences")

    def test_labels_fall_back_to_indices_on_mismatch(self):
        profile = run_influence_profile(_HOMOGENEOUS, labels=["s1"])
        self.assertEqual([run["label"] for run in profile["runs"]][1:], ["1", "2", "3", "4"])

    def test_options_are_validated(self):
        self.assertIsNone(validate_run_influence_options())
        self.assertIsNotNone(validate_run_influence_options(trim_fraction=0.5))
        self.assertIsNotNone(validate_run_influence_options(trim_fraction=-0.1))
        self.assertIsNotNone(validate_run_influence_options(dfbeta_cutoff=0.0))
        self.assertIsNotNone(validate_run_influence_options(dfbeta_cutoff=float("nan")))


class RobustLocationEstimatorTests(unittest.TestCase):
    """稳健位置估计器的解析值与边界。"""

    def test_hodges_lehmann_known_value(self):
        # [1,2,3] 的 Walsh 平均：1, 1.5, 2, 2, 2.5, 3 → 中位数 2。
        self.assertAlmostEqual(hodges_lehmann_estimate([1.0, 2.0, 3.0]), 2.0, places=12)
        self.assertIsNone(hodges_lehmann_estimate(()))

    def test_trimmed_mean_resists_extreme_value(self):
        # 截尾比例 0.2、n=5 时每侧截 1 个：[2,3,4] → 3.0，
        # 而均值被 100 拉到 22。
        values = [1.0, 2.0, 3.0, 4.0, 100.0]
        self.assertAlmostEqual(trimmed_mean(values, 0.2), 3.0, places=12)
        self.assertAlmostEqual(trimmed_mean(values, 0.0), 22.0, places=12)
        self.assertIsNone(trimmed_mean((), 0.2))

    def test_rank_biserial_boundaries(self):
        self.assertAlmostEqual(rank_biserial_correlation((1.0, 2.0, 3.0)), 1.0, places=12)
        self.assertAlmostEqual(rank_biserial_correlation((-1.0, -2.0, -3.0)), -1.0, places=12)
        self.assertIsNone(rank_biserial_correlation((0.0, 0.0)))
        # 对称正负等秩对：r 应接近 0（有界 [-1, 1]）。
        symmetric = rank_biserial_correlation((-2.0, -1.0, 1.0, 2.0))
        self.assertAlmostEqual(symmetric, 0.0, places=12)
        self.assertLessEqual(abs(float(symmetric)), 1.0)

    def test_average_ranks_handle_ties(self):
        self.assertEqual(_average_ranks([10.0, 20.0, 20.0, 30.0]), [1.0, 2.5, 2.5, 4.0])

    def test_profile_is_bit_identical_across_calls(self):
        first = run_influence_profile(_DOMINATED)
        second = run_influence_profile(_DOMINATED)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertTrue(all(math.isfinite(float(r["dfbeta"])) for r in first["runs"]))


class RunInfluenceContrastTests(unittest.TestCase):
    """对比层条目与 verdict 严重度。"""

    def test_clean_contrast_is_robust(self):
        entry = run_contrast_influence_entry(_contrast("B", _HOMOGENEOUS))
        self.assertTrue(entry["available"])
        self.assertEqual(entry["verdict"], "robust")
        self.assertEqual(entry["flags"], [])

    def test_dominated_contrast_is_influence_sensitive(self):
        entry = run_contrast_influence_entry(_contrast("B", _DOMINATED))
        self.assertEqual(entry["verdict"], "influence_sensitive")
        self.assertIn("influence_sensitive", entry["flags"])
        self.assertEqual(entry["profile"]["influential_labels"], ["46"])

    def test_flip_contrast_is_direction_sensitive(self):
        entry = run_contrast_influence_entry(_contrast("B", _FLIP))
        self.assertEqual(entry["verdict"], "direction_sensitive")
        self.assertIn("direction_sensitive", entry["flags"])

    def test_attenuated_contrast_verdict(self):
        entry = run_contrast_influence_entry(_contrast("B", _ATTENUATED))
        self.assertEqual(entry["verdict"], "magnitude_attenuated")

    def test_zero_effect_verdict(self):
        entry = run_contrast_influence_entry(_contrast("B", (0.0, 0.0, 0.0)))
        self.assertEqual(entry["verdict"], "zero_effect")

    def test_missing_paired_differences_is_recorded(self):
        entry = run_contrast_influence_entry({"baseline": "b", "variant": "v"})
        self.assertFalse(entry["available"])
        self.assertEqual(entry["verdict"], "not_evaluable")
        self.assertEqual(entry["reason"], "no_paired_differences")

    def test_confounded_contrast_carries_note(self):
        entry = run_contrast_influence_entry(_contrast("B", _HOMOGENEOUS, confounded=True))
        self.assertIn("混杂", str(entry.get("note")))


class RunInfluenceReportTests(unittest.TestCase):
    """报告层聚合、advisory 与渲染。"""

    def test_report_counts_and_advisories(self):
        contrasts = [
            _contrast("B", _HOMOGENEOUS),
            _contrast("D", _DOMINATED),
            _contrast("F", _FLIP),
        ]
        report = run_run_influence_analysis(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertEqual(report["n_contrasts"], 3)
        self.assertEqual(report["n_analyzed"], 3)
        counts = report["verdict_counts"]
        self.assertEqual(counts.get("robust"), 1)
        self.assertEqual(counts.get("influence_sensitive"), 1)
        self.assertEqual(counts.get("direction_sensitive"), 1)
        self.assertEqual(report["n_influential_runs"], 2)
        advisories = " ".join(report["advisories"])
        self.assertIn("方向相反", advisories)
        self.assertIn("2·SE", advisories)
        self.assertNotIn("不足均值一半", advisories)

    def test_empty_input_is_unavailable_with_reason(self):
        report = run_run_influence_analysis([])
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "no_contrasts_with_paired_differences")

    def test_bad_option_returns_unavailable_report(self):
        report = run_run_influence_analysis([_contrast("B", _HOMOGENEOUS)], trim_fraction=0.9)
        self.assertFalse(report["available"])
        self.assertIn("trim_fraction", str(report.get("reason")))

    def test_determinism_across_calls(self):
        contrasts = [_contrast("B", _DOMINATED), _contrast("F", _FLIP)]
        first = run_run_influence_analysis(contrasts)
        second = run_run_influence_analysis(contrasts)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_format_summary_renders_lines(self):
        report = run_run_influence_analysis(
            [_contrast("B", _DOMINATED), _contrast("E", (0.1, 0.2))]
        )
        lines = format_run_influence_summary(report)
        self.assertTrue(lines[0].startswith("[run-influence]"))
        self.assertIn("判定分布", lines[1])
        joined = "\n".join(lines)
        self.assertIn("smelt→B", joined)
        self.assertIn("影响运行: 46", joined)
        self.assertIn("headline 判定仍以预注册口径为准", joined)


class RunInfluencePosthocScriptTests(unittest.TestCase):
    """事后脚本（scripts/run_influence.py）的 JSON 入口。"""

    @staticmethod
    def _write_analysis(path: Path, contrasts: list[dict]) -> None:
        analysis = {
            "schema": "smelt-isr/comparison-analysis/v1",
            "metric": "val_loss",
            "n_runs": 6,
            "contrasts": [],
            "reference_contrasts": contrasts,
        }
        path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _contrasts() -> list[dict]:
        return [
            _contrast("B", _HOMOGENEOUS),
            _contrast("D", _DOMINATED),
        ]

    @staticmethod
    def _invoke(source: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(_ROOT / "scripts" / "run_influence.py"),
                "--from-json",
                str(source),
                "--out",
                str(out),
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )

    def _run_script(self, *extra: str):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            out = Path(tmp) / "run_influence.json"
            proc = self._invoke(source, out, *extra)
            payload = None
            if out.is_file():
                payload = json.loads(out.read_text(encoding="utf-8"))
            return proc, payload

    def test_script_writes_report_and_prints_summary(self):
        proc, payload = self._run_script()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["schema"], "smelt-isr/run-influence-posthoc/v1")
        report = payload["run_influence"]
        self.assertTrue(report["available"])
        self.assertEqual(report["metric"], "val_loss")
        self.assertEqual(report["n_analyzed"], 2)
        self.assertIn("[run-influence]", proc.stdout)
        self.assertIn("headline", proc.stdout)

    def test_script_is_deterministic_across_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            first = Path(tmp) / "first.json"
            second = Path(tmp) / "second.json"
            for out in (first, second):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(_ROOT / "scripts" / "run_influence.py"),
                        "--from-json",
                        str(source),
                        "--out",
                        str(out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=300,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(first.read_text(encoding="utf-8"), second.read_text(encoding="utf-8"))

    def test_script_without_paired_differences_still_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, [{"baseline": "b", "variant": "v"}])
            out = Path(tmp) / "run_influence.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "run_influence.py"),
                    "--from-json",
                    str(source),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(payload["run_influence"]["available"])

    def test_script_missing_input_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._invoke(Path("/nonexistent/input.json"), Path(tmp) / "out.json")
            self.assertEqual(proc.returncode, 2)
            self.assertIn("找不到输入文件", proc.stderr)

    def test_script_rejects_bad_options(self):
        proc, _ = self._run_script("--trim-fraction", "0.6")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
