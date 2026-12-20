"""BCa（偏差校正加速）bootstrap 区间的回归测试。

覆盖本轮补齐的方法学缺口（percentile 区间对偏态分布与 B 无关的
系统偏差，原 ``seed_stability`` 口径声明记载「BCa 未实现」）：

- **统计行为**（``bca_bootstrap_interval``）：对称数据下 BCa 与
  percentile 区间一致（z0/a≈0）；右偏数据下 z0 > 0（bootstrap
  中位数低于均值）且区间端点有限；常数数据按
  ``zero_resample_variance`` 显式回退；n<2 不可用；置信水平收窄
  时区间嵌套；自定义统计量（中位数）可用；
- **确定性**：同输入同种子逐位一致；种子派生（blake2b）稳定；
- **对比层**（``run_bca_contrast_sensitivity``）：正常对比的 0
  覆盖对照分类、缺配对差值的对比被显式登记、level≠0.95 时不做
  对照、空输入与坏选项的处理、terminal 摘要渲染；
- **判定逻辑**（``_zero_crossing_verdict``）：四类 0 覆盖组合的
  纯函数验证；
- **事后脚本**：``scripts/bca_sensitivity.py`` 的 JSON 入口、
  落盘、确定性（同输入两次运行逐位一致）与退出码。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    bca_bootstrap_interval,
    format_bca_bootstrap_summary,
    format_bca_sensitivity_summary,
    run_bca_contrast_sensitivity,
    validate_bca_bootstrap_options,
)
from exp.analysis.bca_bootstrap import BCA_BOOTSTRAP_SCHEMA, _zero_crossing_verdict

experiment = _load_experiment()

_ROOT = Path(__file__).resolve().parents[1]

# 固定种子的确定性测试数据（与 bootstrap 重抽种子无关）。
_RNG = random.Random(42)
_SYMMETRIC = tuple(_RNG.gauss(0.0, 0.05) - 0.5 for _ in range(9))
_RNG_SKEW = random.Random(123)
_RIGHT_SKEWED = tuple(-math.log(1.0 - _RNG_SKEW.random()) for _ in range(12))


def _contrast(
    variant: str,
    deltas: tuple[float, ...],
    baseline: str = "mode=smelt",
    *,
    ci95: tuple[float, float] | None = None,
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
    if ci95 is not None:
        contrast["ci95_low"] = ci95[0]
        contrast["ci95_high"] = ci95[1]
    contrast.update(extra)
    return contrast


class BcaBootstrapIntervalTests(unittest.TestCase):
    """单份 BCa 区间的统计行为。"""

    def test_symmetric_data_matches_percentile(self):
        # 对称、无偏数据：z0 与加速都接近 0，BCa 与 percentile 区间
        # 应几乎重合（端点差异只在重分噪声量级）。
        report = bca_bootstrap_interval(_SYMMETRIC, n_resamples=10_000, seed=7)
        self.assertTrue(report["available"])
        self.assertEqual(report["schema"], BCA_BOOTSTRAP_SCHEMA)
        self.assertIsNone(report["fallback"])
        self.assertIsNotNone(report["z0"])
        self.assertLess(abs(float(report["z0"])), 0.5)
        self.assertLess(abs(float(report["acceleration"])), 0.5)
        interval = report["interval"]
        percentile = report["percentile_interval"]
        self.assertLess(
            abs(interval["low"] - percentile["low"]),
            0.25 * (percentile["high"] - percentile["low"]),
        )
        self.assertLess(
            abs(interval["high"] - percentile["high"]),
            0.25 * (percentile["high"] - percentile["low"]),
        )
        self.assertIn("adjusted_alpha", report)
        self.assertLess(report["adjusted_alpha"]["low"], report["adjusted_alpha"]["high"])

    def test_right_skewed_data_has_positive_bias_correction(self):
        # 右偏数据的均值：bootstrap 分布中位数低于点估计，
        # 偏差校正 z0 应为正（这是 percentile 区间系统性偏差的来源）。
        report = bca_bootstrap_interval(_RIGHT_SKEWED, n_resamples=10_000, seed=7)
        self.assertTrue(report["available"])
        self.assertIsNone(report["fallback"])
        self.assertGreater(float(report["z0"]), 0.0)
        self.assertGreater(float(report["bias_share"]), 0.5)
        interval = report["interval"]
        self.assertTrue(math.isfinite(interval["low"]))
        self.assertTrue(math.isfinite(interval["high"]))
        self.assertLessEqual(interval["low"], interval["high"])

    def test_constant_data_falls_back_with_reason(self):
        report = bca_bootstrap_interval([0.3] * 6, seed=7)
        self.assertTrue(report["available"])
        self.assertEqual(report["fallback"], "zero_resample_variance")
        interval = report["interval"]
        self.assertEqual(interval["low"], 0.3)
        self.assertEqual(interval["high"], 0.3)
        self.assertTrue(report["notes"])

    def test_single_sample_is_not_available(self):
        report = bca_bootstrap_interval([0.3])
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "single_sample")
        empty = bca_bootstrap_interval([])
        self.assertFalse(empty["available"])
        self.assertEqual(empty["reason"], "no_finite_samples")

    def test_nonfinite_values_are_dropped(self):
        report = bca_bootstrap_interval(
            [0.5, 0.52, 0.48, None, "bad", float("nan"), float("inf"), 0.51],
            n_resamples=1_000,
            seed=3,
        )
        self.assertTrue(report["available"])
        self.assertEqual(report["n"], 4)

    def test_higher_level_interval_contains_lower_level_interval(self):
        wide = bca_bootstrap_interval(_SYMMETRIC, n_resamples=10_000, seed=7)
        narrow = bca_bootstrap_interval(_SYMMETRIC, n_resamples=10_000, seed=7, level=0.90)
        self.assertTrue(wide["interval"]["low"] <= narrow["interval"]["low"])
        self.assertTrue(narrow["interval"]["high"] <= wide["interval"]["high"])

    def test_custom_statistic_median(self):
        data = (1.0, 2.0, 3.0, 4.0, 100.0)
        report = bca_bootstrap_interval(
            data,
            statistic=lambda values: sorted(values)[len(values) // 2],
            n_resamples=1_000,
            seed=11,
        )
        self.assertTrue(report["available"])
        self.assertEqual(report["estimate"], 3.0)

    def test_same_seed_is_bit_identical(self):
        first = bca_bootstrap_interval(_SYMMETRIC, n_resamples=2_000, seed=9)
        second = bca_bootstrap_interval(_SYMMETRIC, n_resamples=2_000, seed=9)
        self.assertEqual(first, second)
        other = bca_bootstrap_interval(_SYMMETRIC, n_resamples=2_000, seed=10)
        self.assertNotEqual(first["percentile_interval"], other["percentile_interval"])

    def test_bad_options_report_reason(self):
        report = bca_bootstrap_interval(_SYMMETRIC, n_resamples=10)
        self.assertFalse(report["available"])
        self.assertIn("--bca-resamples", str(report["reason"]))
        level_report = bca_bootstrap_interval(_SYMMETRIC, level=1.0)
        self.assertFalse(level_report["available"])

    def test_format_summary_renders_lines(self):
        report = bca_bootstrap_interval(_SYMMETRIC, n_resamples=1_000, seed=7)
        lines = format_bca_bootstrap_summary(report)
        self.assertTrue(lines[0].startswith("[bca] estimate="))
        self.assertIn("z0=", lines[1])
        unavailable = format_bca_bootstrap_summary({"available": False, "reason": "x"})
        self.assertIn("不可用", unavailable[0])


class BcaZeroCrossingVerdictTests(unittest.TestCase):
    """0 覆盖对照判定的纯函数验证。"""

    def test_four_crossing_combinations(self):
        cases = [
            ({"low": -0.5, "high": -0.1}, {"low": -0.3, "high": -0.05}, "both_exclude_zero"),
            ({"low": -0.2, "high": 0.1}, {"low": -0.05, "high": 0.05}, "both_include_zero"),
            (
                {"low": -0.5, "high": -0.1},
                {"low": -0.3, "high": 0.2},
                "pipeline_exclude_bca_include",
            ),
            (
                {"low": -0.2, "high": 0.1},
                {"low": -0.4, "high": -0.05},
                "pipeline_include_bca_exclude",
            ),
        ]
        for pipeline, bca, expected in cases:
            self.assertEqual(_zero_crossing_verdict(pipeline, bca), expected)

    def test_missing_endpoints_return_none(self):
        self.assertIsNone(_zero_crossing_verdict({}, {"low": -0.1, "high": 0.1}))
        self.assertIsNone(
            _zero_crossing_verdict({"low": float("nan"), "high": 0.5}, {"low": 0.0, "high": 0.2})
        )


class BcaContrastSensitivityTests(unittest.TestCase):
    """对比层的 BCa 敏感性行为。"""

    def test_strong_contrast_is_classified_both_exclude(self):
        contrasts = [
            _contrast(
                "B",
                _SYMMETRIC,
                ci95=(float(min(_SYMMETRIC)) - 0.01, float(max(_SYMMETRIC))),
            ),
        ]
        report = run_bca_contrast_sensitivity(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertEqual(report["schema"], "smelt-isr/bca-contrast-sensitivity/v1")
        self.assertEqual(report["n_contrasts"], 1)
        self.assertEqual(report["n_analyzed"], 1)
        entry = report["entries"][0]
        self.assertEqual(entry["zero_crossing"], "both_exclude_zero")
        self.assertIn("both_exclude_zero", report["verdict_counts"])
        self.assertIsNotNone(entry["width_shift_relative"])

    def test_noise_contrast_is_classified_both_include(self):
        contrasts = [
            _contrast(
                "N",
                (0.02, -0.02, 0.03, -0.03, 0.01, -0.01),
                ci95=(-0.1, 0.1),
            ),
        ]
        report = run_bca_contrast_sensitivity(contrasts)
        entry = report["entries"][0]
        self.assertEqual(entry["zero_crossing"], "both_include_zero")

    def test_missing_paired_differences_is_recorded(self):
        contrasts = [
            _contrast("A", (-0.5, -0.52)),
            {"baseline": "mode=smelt", "variant": "X", "delta": None},
        ]
        report = run_bca_contrast_sensitivity(contrasts)
        self.assertTrue(report["available"])
        self.assertEqual(report["n_analyzed"], 1)
        skipped = report["entries"][1]
        self.assertFalse(skipped["available"])
        self.assertEqual(skipped["reason"], "no_paired_differences")

    def test_non_95_level_skips_zero_crossing_comparison(self):
        contrasts = [_contrast("B", _SYMMETRIC, ci95=(-0.6, -0.4))]
        report = run_bca_contrast_sensitivity(contrasts, level=0.90)
        entry = report["entries"][0]
        self.assertIsNone(entry["zero_crossing"])
        self.assertIn("95%", str(entry["comparison_note"]))
        self.assertEqual(report["verdict_counts"], {})

    def test_bad_option_returns_unavailable_report(self):
        report = run_bca_contrast_sensitivity([_contrast("A", (-0.5,) * 4)], n_resamples=1)
        self.assertFalse(report["available"])
        self.assertIn("--bca-resamples", str(report["reason"]))

    def test_empty_input_is_unavailable_with_reason(self):
        report = run_bca_contrast_sensitivity([])
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "no_contrasts_with_paired_differences")

    def test_determinism_across_calls(self):
        contrasts = [_contrast("B", _SYMMETRIC, ci95=(-0.6, -0.4))]
        first = run_bca_contrast_sensitivity(contrasts, seed=5)
        second = run_bca_contrast_sensitivity(contrasts, seed=5)
        self.assertEqual(first, second)

    def test_format_summary_renders_entries(self):
        contrasts = [
            _contrast("B", _SYMMETRIC, ci95=(-0.6, -0.4)),
            {"baseline": "mode=smelt", "variant": "X"},
        ]
        report = run_bca_contrast_sensitivity(contrasts)
        lines = format_bca_sensitivity_summary(report)
        self.assertIn("metric=", lines[0])
        self.assertTrue(any("mode=smelt→B" in line for line in lines))
        self.assertTrue(any("advisory" in line for line in lines) or not report["advisories"])
        unavailable = format_bca_sensitivity_summary({"available": False})
        self.assertIn("不可用", unavailable[0])


class BcaPosthocScriptTests(unittest.TestCase):
    """事后脚本（scripts/bca_sensitivity.py）的 JSON 入口。"""

    @staticmethod
    def _write_analysis(path: Path, contrasts: list[dict]) -> None:
        analysis = {
            "schema": "smelt-isr/comparison-analysis/v1",
            "metric": "val_loss",
            "n_runs": 9,
            "contrasts": [],
            "reference_contrasts": contrasts,
        }
        path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _contrasts() -> list[dict]:
        return [
            _contrast(
                "B",
                _SYMMETRIC,
                ci95=(
                    float(min(_SYMMETRIC)) - 0.01,
                    float(max(_SYMMETRIC)),
                ),
            ),
            _contrast(
                "N",
                (0.02, -0.02, 0.03, -0.03, 0.01, -0.01),
                ci95=(-0.1, 0.1),
            ),
        ]

    def test_script_writes_report_and_prints_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            out = Path(tmp) / "bca.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "bca_sensitivity.py"),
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
            self.assertTrue(out.is_file())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "smelt-isr/bca-sensitivity-posthoc/v1")
            report = payload["bca_sensitivity"]
            self.assertTrue(report["available"])
            self.assertEqual(report["metric"], "val_loss")
            self.assertEqual(report["n_analyzed"], 2)
            self.assertIn("[bca-sensitivity]", proc.stdout)
            self.assertIn("0 覆盖对照", proc.stdout)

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
                        str(_ROOT / "scripts" / "bca_sensitivity.py"),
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
            self.assertEqual(
                first.read_text(encoding="utf-8"),
                second.read_text(encoding="utf-8"),
            )

    def test_script_without_paired_differences_still_succeeds(self):
        # 没有可分析对比时仍写出带原因的报告并退出 0（可归档的方法学信息）。
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, [_contrast("A", ())])
            out = Path(tmp) / "bca.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "bca_sensitivity.py"),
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
            self.assertFalse(payload["bca_sensitivity"]["available"])
            self.assertIn(
                "no_contrasts_with_paired_differences",
                str(payload["bca_sensitivity"]["reason"]),
            )

    def test_script_missing_input_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "not_there.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "bca_sensitivity.py"),
                    "--from-json",
                    str(missing),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 2)

    def test_script_rejects_bad_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "bca_sensitivity.py"),
                    "--from-json",
                    str(source),
                    "--n-resamples",
                    "10",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("--bca-resamples", proc.stderr)


if __name__ == "__main__":
    unittest.main()
