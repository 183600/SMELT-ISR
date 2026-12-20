"""跨臂择优选择膨胀审计的回归测试。

覆盖本轮新增的结果分析方法学能力：

- **统计行为**（``run_selection_inflation_analysis``）：真实强臂
  在 K 臂择优下仍可判为超出纯择优噪声；纯噪声臂被识别为
  explained_by_selection；两强臂接近时赢家不稳定被点名；单变体
  不适用；共同种子交集收缩与剔除披露；higher-is-better 方向；
  蒙特卡洛路径确定性；
- **正确性交叉验证**：精确枚举零分布与暴力枚举逐位一致；
- **选项校验**与终端摘要渲染；
- **分析计划覆盖**：``selection_inflation`` 维度的 missing /
  applied / not_evaluable 三态（minor 级，不改变结论强度分级）；
- **事后脚本**：``scripts/analyze_selection.py`` 与
  ``scripts/meta_sensitivity.py`` 的 JSON 入口、落盘与退出码；
- **绘图脚本**：matplotlib 可用时能产出图片（缺失时跳过）。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._core_support import _load_experiment

from exp.analysis import (
    analysis_plan_coverage,
    format_selection_inflation_summary,
    run_selection_inflation_analysis,
    validate_selection_inflation_options,
)

experiment = _load_experiment()

_ROOT = Path(__file__).resolve().parents[1]

_SEEDS = (41, 42, 43, 44, 45, 46)
_NOISE = (-0.10, 0.10, -0.06, 0.06, -0.03, 0.03)


def _contrast(
    variant: str,
    deltas: tuple[float, ...],
    baseline: str = "mode=smelt",
    *,
    seeds: tuple[int, ...] = _SEEDS,
    confounded: bool = False,
    **extra,
) -> dict:
    """构造一个配对对比记录：deltas 为逐种子 variant−baseline 差值。"""
    contrast = {
        "baseline": baseline,
        "variant": variant,
        "delta": sum(deltas) / len(deltas),
        "se": 0.01,
        "df": float(len(deltas) - 1),
        "p_value": 0.001,
        "p_value_holm": 0.002,
        "paired_differences": list(deltas),
        "paired_seeds": list(seeds),
        "significant": True,
        "equivalent": False,
        "confounded": confounded,
    }
    contrast.update(extra)
    return contrast


class SelectionInflationStatisticsTests(unittest.TestCase):
    """核心统计行为。"""

    def test_strong_arm_survives_selection_correction(self):
        # A 有真实的强效应，两个噪声臂陪跑：择优校正后仍应稳健，
        # 且赢家是 A、膨胀因子 > 1（报告幅度高于纯择优期望）。
        contrasts = [
            _contrast("A", (-0.50, -0.52, -0.48, -0.51, -0.49, -0.53)),
            _contrast("C1", _NOISE),
            _contrast("C2", (-0.03, 0.03, -0.08, 0.08, -0.05, 0.05)),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        group = report["groups"][0]
        self.assertEqual(group["n_variants"], 3)
        self.assertEqual(group["flip_mode"], "exact")
        self.assertEqual(group["observed_best_arm"], "A")
        self.assertLess(group["p_select"], 0.05)
        self.assertEqual(group["verdict"], "selection_robust")
        inflation = group["selection_inflation_factor"]
        self.assertIsNotNone(inflation)
        self.assertGreater(float(inflation), 1.0)
        self.assertGreaterEqual(group["winner_stability"]["stability"], 0.6)

    def test_pure_noise_is_explained_by_selection(self):
        # 两个均值≈0 的对称噪声臂：择优零分布下观测最优很常见。
        contrasts = [
            _contrast("N1", _NOISE),
            _contrast("N2", (-0.03, 0.03, -0.08, 0.08, -0.05, 0.05)),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        group = report["groups"][0]
        self.assertEqual(group["verdict"], "explained_by_selection")
        self.assertGreater(group["p_select"], 0.05)
        self.assertTrue(
            any("择优" in advisory for advisory in report["advisories"]),
            report["advisories"],
        )

    def test_close_winners_are_flagged_unstable(self):
        # 两个强臂均值相同（-0.5）、种子内摆动幅度不同：均值并列时
        # 赢家由重采样偶然性决定，bootstrap 下频繁更换，应判
        # winner_unstable 而不是把单点冠军当成结论。
        contrasts = [
            _contrast("W1", (-0.5, -0.5, -0.5, -0.5, -0.45, -0.55)),
            _contrast("W2", (-0.5, -0.5, -0.5, -0.5, -0.40, -0.60)),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        group = report["groups"][0]
        self.assertEqual(group["verdict"], "winner_unstable")
        self.assertLess(group["winner_stability"]["stability"], 0.6)
        self.assertGreaterEqual(group["winner_stability"]["n_ties"], 0)

    def test_single_variant_is_not_applicable(self):
        report = run_selection_inflation_analysis([_contrast("A", (-0.5,) * 6)], metric="val_loss")
        self.assertFalse(report["available"])
        self.assertEqual(report["groups"][0]["verdict"], "single_variant")
        self.assertIn("reason", report)

    def test_missing_common_seeds_is_not_evaluable(self):
        contrasts = [
            _contrast("X", (-0.5,) * 6, seeds=(41, 42, 43, 44, 45, 46)),
            _contrast("Y", (-0.4,) * 6, seeds=(51, 52, 53, 54, 55, 56)),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        self.assertFalse(report["available"])
        group = report["groups"][0]
        self.assertEqual(group["verdict"], "not_evaluable")
        self.assertIn("共同种子交集不足", group["verdict_reason"])

    def test_partial_seed_overlap_restricts_to_intersection(self):
        # 一个臂多了/少了种子：审计收缩到共同种子交集并披露剔除数。
        contrasts = [
            _contrast("X", (-0.5,) * 5, seeds=(41, 42, 43, 44, 45)),
            _contrast("Y", (-0.4,) * 6),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        group = report["groups"][0]
        self.assertEqual(group["common_seeds"], ["41", "42", "43", "44", "45"])
        self.assertEqual(group["n_seeds_dropped"]["Y"], 1)
        self.assertTrue(any("共同种子" in advisory for advisory in report["advisories"]))

    def test_confounded_and_misaligned_contrasts_are_skipped(self):
        contrasts = [
            _contrast("A", (-0.5,) * 6, confounded=True),
            _contrast("B", (-0.4,) * 6),
            _contrast("C", (-0.3, -0.3), seeds=(41, 42, 43)),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        reasons = "；".join(str(item.get("reason")) for item in report["skipped"])
        self.assertIn("混杂", reasons)
        self.assertIn("aligned", reasons)

    def test_duplicate_contrasts_merge_by_seed(self):
        # 同一臂对在 reference 与 single_factor 家族重复：合并不重复计数。
        contrasts = [
            _contrast("A", (-0.5,) * 6),
            _contrast("A", (-0.5,) * 6),
            _contrast("B", (-0.4,) * 6),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        self.assertTrue(report["available"])
        self.assertTrue(
            any("合并" in item.get("reason", "") for item in report["skipped"]),
            report["skipped"],
        )

    def test_higher_is_better_direction_flips_benefit(self):
        # accuracy 类指标：效应越大越好，最优臂应是差值最大者。
        contrasts = [
            _contrast("Good", (0.5,) * 6),
            _contrast("Bad", _NOISE),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_token_accuracy")
        group = report["groups"][0]
        self.assertTrue(report["higher_is_better"])
        self.assertEqual(group["observed_best_arm"], "Good")
        self.assertGreater(float(group["observed_best_effect"]), 0.0)

    def test_monte_carlo_path_is_deterministic(self):
        # 20 个共同种子走 MC 路径：同种子两次调用逐位一致。
        seeds = tuple(range(101, 121))
        strong = (-0.5,) * 20
        noisy = (-0.02, 0.05, -0.04, 0.01, 0.03, -0.05) * 3 + (0.02, -0.01)
        contrasts = [
            _contrast("M1", strong, seeds=seeds),
            _contrast("M2", noisy, seeds=seeds),
        ]
        first = run_selection_inflation_analysis(contrasts, metric="val_loss", n_permutations=500)
        second = run_selection_inflation_analysis(contrasts, metric="val_loss", n_permutations=500)
        self.assertEqual(first, second)
        group = first["groups"][0]
        self.assertEqual(group["flip_mode"], "monte_carlo")
        self.assertEqual(group["n_draws"], 500)
        self.assertLess(group["p_select"], 0.05)

    def test_exact_null_max_matches_bruteforce(self):
        # 精确枚举的零分布与暴力 2^n 枚举逐位一致（DP 恒等式验证）。
        from exp.analysis.selection_inflation import _exact_null_max

        arms = [
            ("a", [0.21, -0.13, 0.07, 0.31, -0.05]),
            ("b", [-0.4, 0.12, 0.03, -0.22, 0.18]),
            ("c", [0.02, -0.09, 0.27, -0.15, 0.06]),
        ]
        n = 5
        expected = []
        for bits in range(1 << n):
            effects = []
            for _, deltas in arms:
                total = sum(-d if (bits >> i) & 1 else d for i, d in enumerate(deltas))
                effects.append(-1.0 * total / n)
            expected.append(max(effects))
        actual = _exact_null_max(arms, benefit_sign=-1.0, n_seeds=n)
        self.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected, strict=True):
            self.assertAlmostEqual(left, right, places=12)


class SelectionInflationOptionTests(unittest.TestCase):
    """选项校验。"""

    def test_valid_options_return_none(self):
        self.assertIsNone(validate_selection_inflation_options(100, 100, 0.05))

    def test_invalid_options_return_messages(self):
        self.assertIsNotNone(validate_selection_inflation_options(0, 100, 0.05))
        self.assertIsNotNone(validate_selection_inflation_options(100, 0, 0.05))
        self.assertIsNotNone(validate_selection_inflation_options(100, 100, 1.5))
        self.assertIsNotNone(
            validate_selection_inflation_options(100, 100, 0.05, max_exact_seeds=1)
        )


class SelectionInflationSummaryTests(unittest.TestCase):
    """终端摘要渲染。"""

    def test_summary_contains_key_lines(self):
        contrasts = [
            _contrast("A", (-0.5,) * 6),
            _contrast("C", _NOISE),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        lines = format_selection_inflation_summary(report)
        text = "\n".join(lines)
        self.assertIn("[selection]", text)
        self.assertIn("p_select=", text)
        self.assertIn("膨胀因子=", text)
        self.assertIn("赢家稳定性=", text)
        self.assertIn("说明", text)

    def test_summary_renders_unavailable_report(self):
        report = run_selection_inflation_analysis([], metric="val_loss")
        self.assertFalse(report["available"])
        lines = format_selection_inflation_summary(report)
        self.assertTrue(any("不可用" in line for line in lines))


class SelectionInflationCoverageDimensionTests(unittest.TestCase):
    """分析计划覆盖的 selection_inflation 维度。"""

    @staticmethod
    def _analysis(contrasts: list[dict], extra: dict | None = None) -> dict:
        analysis = {
            "metric": "val_loss",
            "n_runs": 12,
            "contrasts": [],
            "reference_contrasts": contrasts,
        }
        analysis.update(extra or {})
        return analysis

    def _dimension(self, analysis: dict) -> dict:
        coverage = analysis_plan_coverage(analysis)
        return next(item for item in coverage["dimensions"] if item["key"] == "selection_inflation")

    def test_multi_variant_without_audit_is_missing_minor(self):
        contrasts = [
            _contrast("A", (-0.5,) * 6),
            _contrast("B", (-0.4,) * 6),
        ]
        dimension = self._dimension(self._analysis(contrasts))
        self.assertEqual(dimension["status"], "missing")
        self.assertEqual(dimension["severity"], "minor")
        self.assertIn("scripts/analyze_selection.py", str(dimension.get("remedy")))

    def test_injected_report_marks_dimension_applied(self):
        contrasts = [
            _contrast("A", (-0.5,) * 6),
            _contrast("B", (-0.4,) * 6),
        ]
        report = run_selection_inflation_analysis(contrasts, metric="val_loss")
        dimension = self._dimension(self._analysis(contrasts, {"selection_inflation": report}))
        self.assertEqual(dimension["status"], "applied")

    def test_single_variant_structure_is_not_applicable(self):
        dimension = self._dimension(self._analysis([_contrast("A", (-0.5,) * 6)]))
        self.assertEqual(dimension["status"], "not_evaluable")

    def test_minor_gap_does_not_degrade_conclusion_strength(self):
        # 择优审计缺失只是 minor 缺口：不应把 confirmatory 拉低到
        # supportive（与既有 minor 维度同一分级口径）。
        analysis = self._analysis(
            [
                _contrast("A", (-0.5,) * 6),
                _contrast("B", (-0.4,) * 6),
            ]
        )
        coverage = analysis_plan_coverage(
            analysis,
            enabled_extensions=dict.fromkeys(
                (
                    "meta_analysis",
                    "sequential_testing",
                    "negative_controls",
                    "multiverse_analysis",
                    "blinding",
                    "bayesian",
                    "pcurve",
                    "effect_size_calibration",
                    "curve_phenotypes",
                    "type_sm_error",
                    "seed_stability",
                    "bootstrap_diagnostics",
                    "time_to_quality",
                ),
                True,
            ),
        )
        self.assertEqual(coverage["conclusion_strength"], "supportive")


class SelectionPosthocScriptTests(unittest.TestCase):
    """事后脚本（analyze_selection / meta_sensitivity）的 JSON 入口。"""

    @staticmethod
    def _write_analysis(path: Path, contrasts: list[dict]) -> None:
        analysis = {
            "schema": "smelt-isr/comparison-analysis/v1",
            "metric": "val_loss",
            "n_runs": 12,
            "contrasts": [],
            "reference_contrasts": contrasts,
        }
        path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _contrasts() -> list[dict]:
        return [
            _contrast("A", (-0.5, -0.52, -0.48, -0.51, -0.49, -0.53)),
            _contrast("B", (-0.05, 0.05, -0.04, 0.04, -0.02, 0.02)),
        ]

    def test_analyze_selection_script_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            out = Path(tmp) / "selection.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "analyze_selection.py"),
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
            self.assertEqual(payload["schema"], "smelt-isr/selection-inflation-posthoc/v1")
            report = payload["report"]
            self.assertTrue(report["available"])
            self.assertEqual(report["metric"], "val_loss")
            group = report["groups"][0]
            self.assertEqual(group["n_variants"], 2)
            self.assertIn("[selection]", proc.stdout)

    def test_analyze_selection_augmented_analysis_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            augmented = Path(tmp) / "augmented.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "analyze_selection.py"),
                    "--from-json",
                    str(source),
                    "--augmented-analysis",
                    str(augmented),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(augmented.read_text(encoding="utf-8"))
            self.assertIn("selection_inflation", data)
            self.assertEqual(data["metric"], "val_loss")

    def test_analyze_selection_unavailable_still_succeeds(self):
        # 没有可评估结构时仍写出带原因的报告并退出 0（可归档的方法学信息）。
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, [_contrast("A", (-0.5,) * 6)])
            out = Path(tmp) / "selection.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "analyze_selection.py"),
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
            self.assertFalse(payload["report"]["available"])

    def test_meta_sensitivity_script_writes_reml_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, self._contrasts())
            out = Path(tmp) / "meta.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "meta_sensitivity.py"),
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
            self.assertEqual(payload["schema"], "smelt-isr/meta-sensitivity-posthoc/v1")
            meta = payload["meta_analysis"]
            self.assertTrue(meta["available"])
            result = meta["result"]
            # docs 承诺的 reml_sensitivity 块必须真实存在且可用。
            reml = result["reml_sensitivity"]
            self.assertTrue(reml["available"])
            self.assertIsNotNone(reml["tau_squared"])
            self.assertIn("REML", proc.stdout)

    def test_meta_sensitivity_script_fails_cleanly_without_contrasts(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "comparison_analysis.json"
            self._write_analysis(source, [])
            out = Path(tmp) / "meta.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "meta_sensitivity.py"),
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
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(payload["meta_analysis"]["available"])
            self.assertIn("不可用", proc.stdout)


class SelectionPlotScriptTests(unittest.TestCase):
    """绘图脚本（matplotlib 可用时）。"""

    @classmethod
    def setUpClass(cls):
        cls.has_matplotlib = importlib.util.find_spec("matplotlib") is not None

    @staticmethod
    def _contrasts() -> list[dict]:
        return [
            _contrast("A", (-0.5, -0.52, -0.48, -0.51, -0.49, -0.53)),
            _contrast("B", (-0.05, 0.05, -0.04, 0.04, -0.02, 0.02)),
        ]

    def test_plot_script_produces_figures(self):
        if not self.has_matplotlib:
            self.skipTest("matplotlib 未安装（可选依赖）")
        with tempfile.TemporaryDirectory() as tmp:
            contrasts_csv = Path(tmp) / "contrasts.csv"
            contrasts_csv.write_text(
                "family,baseline,variant,delta,ci95_low,ci95_high,significant\n"
                "baseline,mode=smelt,mode=A,-0.5,-0.7,-0.3,True\n"
                "baseline,mode=smelt,mode=B,-0.05,-0.2,0.1,False\n",
                encoding="utf-8",
            )
            selection_json = Path(tmp) / "selection.json"
            report = run_selection_inflation_analysis(self._contrasts(), metric="val_loss")
            selection_json.write_text(
                json.dumps(
                    {"schema": "smelt-isr/selection-inflation-posthoc/v1", "report": report}
                ),
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "figures"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "plot_compare.py"),
                    "--contrasts",
                    str(contrasts_csv),
                    "--selection",
                    str(selection_json),
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            figures = sorted(out_dir.glob("*.png"))
            self.assertTrue(figures)
            self.assertTrue(any(name.name.startswith("forest_") for name in figures))
            self.assertTrue(any(name.name.startswith("selection_inflation_") for name in figures))

    def test_plot_script_requires_an_input(self):
        proc = subprocess.run(
            [sys.executable, str(_ROOT / "scripts" / "plot_compare.py")],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 2)

    def test_plot_script_reports_missing_matplotlib(self):
        if self.has_matplotlib:
            self.skipTest("matplotlib 已安装，无需测试缺失分支")
        with tempfile.TemporaryDirectory() as tmp:
            contrasts_csv = Path(tmp) / "contrasts.csv"
            contrasts_csv.write_text(
                "family,baseline,variant,delta,ci95_low,ci95_high,significant\n"
                "baseline,mode=smelt,mode=A,-0.5,-0.7,-0.3,True\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "scripts" / "plot_compare.py"),
                    "--contrasts",
                    str(contrasts_csv),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("matplotlib", proc.stderr)


if __name__ == "__main__":
    unittest.main()
