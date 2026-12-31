"""Round-4 T1 统计/脚本缺陷回归测试。

覆盖本轮 T1 确认并修复的 4 组问题：

1. ``exp/analysis/sobol_sensitivity.py``：分解前中心化 + 中心化变化尺度，
   Sobol S1/S2 对输出常数平移不变（此前常见 loss 基线会把 S1 清零、S2 抬到 1）；
2. ``scripts/{run_influence,bca_sensitivity,analyze_selection,meta_sensitivity}.py``：
   统一按 ``family_membership_key`` 去重（无序臂对 + cells 回退 + 因子 + metric），
   contrasts 优先；反向重复不再计两次，混杂条目保留且标签不用 None→None，
   meta_sensitivity 的重复数按实际跳过数；
3. ``exp/part_025_statistics._hierarchical_multiplicity_report``：去重键包含
   cells/design 身份，多条混杂对比不合并、label 回退 cells；
4. ``exp/part_077_multi_metric_decision.joint_metric_decision``：alpha 参数
   真正参与主/次显著性判定（有 ``p_value_holm`` 时按 ``p_holm <= alpha``）。

Run with: python -m pytest tests/_core_Round4StatsTests.py -q -p no:cacheprovider
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from exp.analysis.sobol_sensitivity import sobol_indices
from tests._core_support import _load_experiment

experiment = _load_experiment()

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SEEDS = (41, 42, 43, 44, 45)


# ---------------------------------------------------------------------------
# 1. Sobol 平移不变性
# ---------------------------------------------------------------------------


def _xyz_interaction(params: dict[str, float]) -> float:
    return params["x"] + 2.0 * params["y"] + 0.5 * params["x"] * params["y"]


class Round4SobolTranslationTests(unittest.TestCase):
    """T1-F1：Sobol 指数必须对 f -> f+C 平移不变。"""

    @staticmethod
    def _indices(model, *, n: int = 2048, seed: int = 7, second_order: bool = True):
        return sobol_indices(
            model,
            {"x": (0.0, 1.0), "y": (0.0, 1.0)},
            n_base_samples=n,
            seed=seed,
            calc_second_order=second_order,
        )

    def test_additive_constant_does_not_zero_or_bias_s1(self):
        # 真值 S1_x=S1_y=0.5；旧实现按 C 泄入未中心化分子，C=1e5 时 S1 归零、
        # C=5e5 时甚至被相对阈值误判为 degenerate。
        baseline = self._indices(lambda p: p["x"] + p["y"])
        self.assertFalse(baseline["diagnostics"]["degenerate"])
        self.assertAlmostEqual(baseline["S1"]["x"], 0.5, delta=0.06)
        self.assertAlmostEqual(baseline["S1"]["y"], 0.5, delta=0.06)
        variance = baseline["diagnostics"]["output_variance"]
        for offset in (1e4, 1e5, 5e5):
            report = self._indices(lambda p, c=offset: c + p["x"] + p["y"])
            self.assertFalse(
                report["diagnostics"]["degenerate"],
                msg=f"offset={offset:g} 不应因常数偏移判退化",
            )
            self.assertAlmostEqual(report["S1"]["x"], 0.5, delta=0.06, msg=f"offset={offset:g}")
            self.assertAlmostEqual(report["S1"]["y"], 0.5, delta=0.06, msg=f"offset={offset:g}")
            # 常数平移不改变方差；仍按原始单位报告。
            self.assertAlmostEqual(
                report["diagnostics"]["output_variance"],
                variance,
                delta=variance * 1e-6,
            )
            self.assertAlmostEqual(
                report["diagnostics"]["output_mean"],
                offset + baseline["diagnostics"]["output_mean"],
                delta=1e-6,
            )

    def test_realistic_loss_baseline_preserves_s1_and_s2(self):
        # 真实 loss 量级：基线 C≈3、超参效应幅度 A≈0.03（或 0.003）。
        # 旧实现：C=3,A=0.03 时 S1_x=0、S2=.37；A=0.003 时 S2=1.0。
        reference_a = self._indices(lambda p: 0.03 * _xyz_interaction(p))
        reference_small = self._indices(lambda p: 0.003 * _xyz_interaction(p))
        for scale in (0.03, 0.003):
            reference = reference_a if scale == 0.03 else reference_small
            for offset in (3.0, 5.0, 100.0):
                report = self._indices(lambda p, c=offset, a=scale: c + a * _xyz_interaction(p))
                self.assertFalse(report["diagnostics"]["degenerate"])
                for name in ("x", "y"):
                    self.assertAlmostEqual(
                        report["S1"][name],
                        reference["S1"][name],
                        places=6,
                        msg=f"offset={offset} scale={scale} S1[{name}] 平移后改变",
                    )
                    self.assertAlmostEqual(
                        report["ST"][name],
                        reference["ST"][name],
                        places=6,
                        msg=f"offset={offset} scale={scale} ST[{name}] 平移后改变",
                    )
                self.assertAlmostEqual(
                    report["S2"]["x × y"],
                    reference["S2"]["x × y"],
                    places=6,
                    msg=f"offset={offset} scale={scale} S2 平移后改变",
                )
                # 真实效应不应被清零 / 伪造成强交互。
                self.assertGreater(report["S1"]["x"], 0.15)
                self.assertLess(report["S2"]["x × y"], 0.05)

    def test_all_zero_and_constant_outputs_remain_degenerate(self):
        for model, expected_mean in ((lambda p: 0.0, 0.0), (lambda p: 3.14, 3.14)):
            report = sobol_indices(
                model,
                {"x": (0.0, 1.0)},
                n_base_samples=512,
                seed=1,
            )
            diagnostics = report["diagnostics"]
            self.assertTrue(diagnostics["degenerate"])
            self.assertEqual(diagnostics["output_variance"], 0.0)
            self.assertAlmostEqual(diagnostics["output_mean"], expected_mean, places=12)
            self.assertEqual(report["S1"], {"x": 0.0})
            self.assertEqual(report["ST"], {"x": 0.0})


# ---------------------------------------------------------------------------
# 2. post-hoc 脚本去重与标签
# ---------------------------------------------------------------------------


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"_round4_{Path(name).stem}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_SCRIPTS = {
    "meta_sensitivity": _load_script("meta_sensitivity.py"),
    "run_influence": _load_script("run_influence.py"),
    "analyze_selection": _load_script("analyze_selection.py"),
    "bca_sensitivity": _load_script("bca_sensitivity.py"),
}


def _contrast(
    baseline: str,
    variant: str,
    deltas: list[float],
    *,
    factor: str = "mode",
    cells: list[str] | None = None,
    confounded: bool = False,
) -> dict:
    mean = sum(deltas) / len(deltas) if deltas else None
    contrast = {
        "baseline": baseline,
        "variant": variant,
        "factor": factor,
        "cells": cells if cells is not None else [baseline, variant],
        "confounded": confounded,
        "delta": mean,
        "se": 0.02,
        "df": 4.0,
        "p_value": 0.01,
        "p_value_holm": 0.02,
        "significant": True,
        "equivalent": False,
        "paired_differences": list(deltas),
        "paired_seeds": list(_SEEDS[: len(deltas)]),
        "mean_baseline": 3.0,
        "mean_variant": 3.0 + mean if mean is not None else None,
    }
    if deltas:
        contrast["ci95_low"] = mean - 0.05
        contrast["ci95_high"] = mean + 0.05
    return contrast


def _reversed_duplicate_report() -> dict:
    """3 模式 + 基线 A：单因子 smelt→A 与基线直接 A→smelt 反向重复。"""
    contrasts = [
        _contrast("mode=smelt", "mode=A", [-0.17, -0.04, -0.10, -0.04, -0.15]),
        _contrast("mode=smelt", "mode=B", [0.05, -0.08, 0.02, -0.06, 0.04]),
        _contrast("mode=A", "mode=B", [0.22, -0.04, 0.12, -0.02, 0.19]),
    ]
    reference = [
        _contrast("mode=A", "mode=smelt", [0.17, 0.04, 0.10, 0.04, 0.15]),
        _contrast("mode=A", "mode=B", [0.22, -0.04, 0.12, -0.02, 0.19]),
    ]
    return {
        "schema": "smelt-isr/comparison-analysis/v1",
        "metric": "val_loss",
        "n_runs": 15,
        "contrasts": contrasts,
        "reference_contrasts": reference,
    }


def _factorial_confounded_report() -> dict:
    """2×2 mode×top_k：4 条单因子 + 2 条混杂（混杂条无 baseline/variant）。"""
    contrasts = [
        _contrast(
            "mode=smelt, top_k=2",
            "mode=A, top_k=2",
            [-0.20, -0.17, -0.22, -0.16, -0.19],
            factor="mode",
        ),
        _contrast(
            "mode=smelt, top_k=4",
            "mode=A, top_k=4",
            [-0.20, -0.17, -0.22, -0.16, -0.19],
            factor="mode",
        ),
        _contrast(
            "mode=smelt, top_k=2",
            "mode=smelt, top_k=4",
            [-0.046, -0.044, -0.048, -0.048, -0.044],
            factor="top_k",
        ),
        _contrast(
            "mode=A, top_k=2",
            "mode=A, top_k=4",
            [-0.050, -0.049, -0.051, -0.051, -0.049],
            factor="top_k",
        ),
    ]
    confounded = [
        {
            "cells": ["mode=smelt, top_k=2", "mode=A, top_k=4"],
            "differing_factors": ["mode", "top_k"],
            "confounded": True,
        },
        {
            "cells": ["mode=smelt, top_k=4", "mode=A, top_k=2"],
            "differing_factors": ["mode", "top_k"],
            "confounded": True,
        },
    ]
    reference = [
        _contrast(
            "mode=smelt, top_k=2",
            "mode=A, top_k=2",
            [-0.20, -0.17, -0.22, -0.16, -0.19],
            factor="mode",
        ),
        _contrast(
            "mode=smelt, top_k=4",
            "mode=A, top_k=4",
            [-0.20, -0.17, -0.22, -0.16, -0.19],
            factor="mode",
        ),
    ]
    return {
        "schema": "smelt-isr/comparison-analysis/v1",
        "metric": "val_loss",
        "n_runs": 20,
        "contrasts": contrasts + confounded,
        "reference_contrasts": reference,
    }


def _run_script_main(module, argv: list[str]) -> tuple[int, str]:
    output = io.StringIO()
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
        code = module.main()
    return code, output.getvalue()


class Round4PosthocDedupTests(unittest.TestCase):
    """T1-F2：四个 post-hoc 脚本统一去重口径。"""

    @classmethod
    def setUpClass(cls):
        cls.reversed_report = _reversed_duplicate_report()
        cls.factorial_report = _factorial_confounded_report()

    def test_collectors_agree_on_reversed_duplicates(self):
        for name, module in _SCRIPTS.items():
            collected = module._collect_contrasts(self.reversed_report)
            self.assertEqual(len(collected), 3, msg=f"{name} 反向重复未去重")
            pairs = [frozenset((c.get("baseline"), c.get("variant"))) for c in collected]
            self.assertEqual(len(pairs), len(set(pairs)), msg=f"{name} 同一臂对出现两次")
            # 保留单因子方向（contrasts 优先）。
            smelt_a = [
                c
                for c in collected
                if frozenset((c.get("baseline"), c.get("variant")))
                == frozenset(("mode=smelt", "mode=A"))
            ]
            self.assertEqual(len(smelt_a), 1, msg=name)
            self.assertEqual(smelt_a[0]["baseline"], "mode=smelt", msg=name)

    def test_collectors_keep_both_confounded_contrasts_and_real_duplicate_count(self):
        for name, module in _SCRIPTS.items():
            collected, duplicates = module._dedupe_contrasts(self.factorial_report)
            self.assertEqual(len(collected), 6, msg=f"{name} 混杂条目被合并/丢失")
            self.assertEqual(len(duplicates), 2, msg=f"{name} 重复数不等于实际跳过数")
            confounded = [c for c in collected if c.get("confounded")]
            self.assertEqual(len(confounded), 2, msg=name)
            for entry in confounded:
                cells = entry["cells"]
                # 标签回退 cells，不再是 None→None。
                self.assertEqual(entry["baseline"], cells[0], msg=name)
                self.assertEqual(entry["variant"], cells[1], msg=name)

    def test_meta_sensitivity_reports_actual_duplicate_skips(self):
        module = _SCRIPTS["meta_sensitivity"]
        for report, expected_unique in (
            (self.reversed_report, 3),
            (self.factorial_report, 6),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "comparison_analysis.json"
                out = Path(tmp) / "meta.json"
                src.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                code, text = _run_script_main(
                    module,
                    [
                        "meta_sensitivity.py",
                        "--from-json",
                        str(src),
                        "--out",
                        str(out),
                    ],
                )
                self.assertEqual(code, 0, text)
                payload = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(payload["n_contrasts_collected"], expected_unique)
                self.assertEqual(payload["n_duplicate_contrasts_skipped"], 2)
                self.assertEqual(len(payload["duplicates_skipped"]), 2)
                meta = payload["meta_analysis"]
                self.assertTrue(meta["available"], meta.get("reason"))
                self.assertEqual(meta["result"]["k"], 4 if expected_unique == 6 else 3)

    def test_analyze_selection_reversed_duplicates_do_not_create_contradictory_groups(self):
        module = _SCRIPTS["analyze_selection"]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "comparison_analysis.json"
            out = Path(tmp) / "selection.json"
            src.write_text(json.dumps(self.reversed_report, ensure_ascii=False), encoding="utf-8")
            code, text = _run_script_main(
                module,
                [
                    "analyze_selection.py",
                    "--from-json",
                    str(src),
                    "--out",
                    str(out),
                    "--n-bootstrap",
                    "200",
                    "--n-permutations",
                    "200",
                ],
            )
            self.assertEqual(code, 0, text)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_contrasts_collected"], 3)
            self.assertEqual(payload["n_duplicate_contrasts_skipped"], 2)
            report = payload["report"]
            self.assertTrue(report["available"])
            # 唯一集合：smelt→A, smelt→B, A→B。基线 A 只剩 B 一个变体，
            # 不再出现由反向重复制造的「mode=A 有 2 个变体」择优组。
            groups = {group["baseline"]: group for group in report["groups"]}
            self.assertEqual(set(groups), {"mode=smelt", "mode=A"})
            self.assertEqual(groups["mode=smelt"]["n_variants"], 2)
            self.assertEqual(groups["mode=A"]["n_variants"], 1)
            self.assertEqual(groups["mode=A"]["verdict"], "single_variant")
            self.assertNotIn("explained_by_selection", report.get("verdict_counts", {}))

    def test_confounded_labels_and_skips_are_cells_in_script_outputs(self):
        expected_cells = [
            ["mode=smelt, top_k=2", "mode=A, top_k=4"],
            ["mode=smelt, top_k=4", "mode=A, top_k=2"],
        ]
        cases = (
            (
                "bca_sensitivity",
                [
                    "--n-resamples",
                    "200",
                ],
                "bca_sensitivity",
                "entries",
            ),
            ("run_influence", [], "run_influence", "entries"),
        )
        for script_name, extra, payload_key, entries_key in cases:
            module = _SCRIPTS[script_name]
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "comparison_analysis.json"
                out = Path(tmp) / "out.json"
                src.write_text(
                    json.dumps(self.factorial_report, ensure_ascii=False),
                    encoding="utf-8",
                )
                code, text = _run_script_main(
                    module,
                    [
                        f"{script_name}.py",
                        "--from-json",
                        str(src),
                        "--out",
                        str(out),
                        *extra,
                    ],
                )
                self.assertEqual(code, 0, text)
                payload = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(payload["n_contrasts_collected"], 6)
                entries = payload[payload_key][entries_key]
                self.assertEqual(len(entries), 6)
                for entry in entries:
                    self.assertIsNotNone(entry.get("baseline"), msg=script_name)
                    self.assertIsNotNone(entry.get("variant"), msg=script_name)
                    self.assertNotIn("None→None", f"{entry.get('baseline')}→{entry.get('variant')}")
                labels_all = {(entry["baseline"], entry["variant"]) for entry in entries}
                for cells in expected_cells:
                    self.assertIn(tuple(cells), labels_all, msg=script_name)
                if script_name == "run_influence":
                    # run_influence 在早退分支仍保留 confounded 标记。
                    confounded_arms = {
                        (entry["baseline"], entry["variant"])
                        for entry in entries
                        if entry.get("confounded")
                    }
                    self.assertEqual(
                        confounded_arms,
                        {tuple(cells) for cells in expected_cells},
                        msg=script_name,
                    )
                else:
                    # bca 对无配对差值的条目早退，至少应保留 cells 回退标签。
                    unavailable_arms = {
                        (entry["baseline"], entry["variant"])
                        for entry in entries
                        if not entry.get("available")
                    }
                    self.assertEqual(
                        unavailable_arms,
                        {tuple(cells) for cells in expected_cells},
                        msg=script_name,
                    )

        # analyze_selection：混杂条目进入 skipped，label 必须是 cells。
        module = _SCRIPTS["analyze_selection"]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "comparison_analysis.json"
            out = Path(tmp) / "selection.json"
            src.write_text(
                json.dumps(self.factorial_report, ensure_ascii=False),
                encoding="utf-8",
            )
            code, text = _run_script_main(
                module,
                [
                    "analyze_selection.py",
                    "--from-json",
                    str(src),
                    "--out",
                    str(out),
                    "--n-bootstrap",
                    "200",
                    "--n-permutations",
                    "200",
                ],
            )
            self.assertEqual(code, 0, text)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_contrasts_collected"], 6)
            skipped_labels = {entry["label"] for entry in payload["report"]["skipped"]}
            self.assertEqual(
                skipped_labels,
                {f"{cells[0]}→{cells[1]}" for cells in expected_cells},
            )


# ---------------------------------------------------------------------------
# 3. 层级多重比较：混杂对比不合并、label 回退 cells
# ---------------------------------------------------------------------------


class Round4HierarchicalMultiplicityTests(unittest.TestCase):
    """T1-F3：多条混杂对比不能被合并成一条 None→None。"""

    @staticmethod
    def _confounded(cells: list[str]) -> dict:
        return {
            "cells": cells,
            "differing_factors": ["mode", "top_k"],
            "confounded": True,
        }

    def test_multiple_confounded_contrasts_are_all_reported_with_cell_labels(self):
        c1 = self._confounded(["mode=smelt, top_k=2", "mode=A, top_k=4"])
        c2 = self._confounded(["mode=smelt, top_k=4", "mode=A, top_k=2"])
        report = experiment._hierarchical_multiplicity_report([c1, c2], [], metric="val_loss")
        excluded = report["excluded"]
        self.assertEqual(len(excluded), 2)
        labels = {entry["label"] for entry in excluded}
        self.assertEqual(
            labels,
            {
                "mode=smelt, top_k=2→mode=A, top_k=4",
                "mode=smelt, top_k=4→mode=A, top_k=2",
            },
        )
        self.assertNotIn("None→None", labels)

    def test_reversed_duplicate_is_deduped_once_and_confounded_kept(self):
        smelt_a = {
            "baseline": "mode=smelt",
            "variant": "mode=A",
            "factor": "mode",
            "cells": ["mode=smelt", "mode=A"],
            "p_value": 0.01,
        }
        a_smelt = {
            "baseline": "mode=A",
            "variant": "mode=smelt",
            "factor": "mode",
            "cells": ["mode=A", "mode=smelt"],
            "p_value": 0.01,
        }
        confounded = self._confounded(["mode=smelt, top_k=2", "mode=A, top_k=4"])
        report = experiment._hierarchical_multiplicity_report(
            [smelt_a, confounded], [a_smelt], metric="val_loss"
        )
        self.assertEqual(len(report["assignments"]), 1)
        self.assertEqual(len(report["excluded"]), 1)
        self.assertEqual(report["excluded"][0]["label"], "mode=smelt, top_k=2→mode=A, top_k=4")


# ---------------------------------------------------------------------------
# 4. joint_metric_decision：alpha 参与主/次显著性判定
# ---------------------------------------------------------------------------


class Round4JointMetricAlphaTests(unittest.TestCase):
    """T1：joint_metric_decision 的 alpha 参数此前只被回显。"""

    @staticmethod
    def _primary(**extra) -> dict:
        data = {
            "metric": "val_loss",
            "delta": -0.10,
            "p_value_holm": 0.03,
            "significant": True,
            "equivalent": False,
        }
        data.update(extra)
        return data

    def test_primary_significance_uses_p_holm_and_alpha(self):
        primary = self._primary()
        supported = experiment.joint_metric_decision(primary, alpha=0.05)
        self.assertEqual(supported["verdict"], "supported")
        strict = experiment.joint_metric_decision(primary, alpha=0.01)
        self.assertEqual(strict["verdict"], "rejected_primary_not_significant")
        self.assertIn("primary_not_significant", strict["rejected_reasons"])

    def test_primary_p_holm_overrides_stale_significant_flag(self):
        # p_holm=0.005 但旧标记 significant=False：按 alpha 重算应显著。
        primary = self._primary(p_value_holm=0.005, significant=False)
        report = experiment.joint_metric_decision(primary, alpha=0.05)
        self.assertEqual(report["verdict"], "supported")

    def test_secondary_regression_significance_uses_alpha(self):
        primary = self._primary(p_value_holm=0.01, significant=True)
        secondary = {
            "metric": "val_loss_at_common_step",
            "delta": 0.20,
            "p_value_holm": 0.03,
            "significant": True,
        }
        loose = experiment.joint_metric_decision(primary, [secondary], alpha=0.05)
        self.assertEqual(loose["verdict"], "rejected_secondary_regression")
        strict = experiment.joint_metric_decision(primary, [secondary], alpha=0.02)
        self.assertEqual(strict["verdict"], "supported")

    def test_missing_p_holm_falls_back_to_significant_flag(self):
        primary = {
            "metric": "val_loss",
            "delta": -0.10,
            "significant": True,
            "equivalent": False,
        }
        report = experiment.joint_metric_decision(primary, alpha=0.01)
        self.assertEqual(report["verdict"], "supported")
        not_sig = dict(primary, significant=False)
        report = experiment.joint_metric_decision(not_sig, alpha=0.01)
        self.assertEqual(report["verdict"], "rejected_primary_not_significant")


if __name__ == "__main__":
    unittest.main()
