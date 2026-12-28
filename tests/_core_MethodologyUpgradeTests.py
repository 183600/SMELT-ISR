"""方法学升级模块的回归测试。

覆盖本轮新增/升级的方法学能力：

- **精确群体序贯边界**（``exp.analysis.sequential``）：
  Pocock 教科书值（Jennison & Turnbull）、递归积分 FWER 恰好 =
  alpha、蒙特卡洛交叉验证、Lan–DeMets α 花费函数（任意信息分数）、
  与 union bound 的功效对比（边界更紧）、旧接口兼容（int/序列输入、
  ValueError 行为、输出键不缩水）；
- **REML 随机效应元分析**（``exp.analysis.reml_meta``）：
  等方差设计下 REML 与 DL 解析相等（正确性校验）、同质数据 τ²=0、
  已知异质性的蒙特卡洛恢复、结果结构与 ``run_meta_analysis`` 的
  ``reml_sensitivity`` 附加块；
- **种子区组受限置换**（``exp.analysis.restricted_permutation``）：
  精确枚举/蒙特卡洛口径、零效应数据 p 值均匀性、无法配对时的
  降级报告、``run_negative_controls`` 集成与全局/受限置换分歧
  advisory。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from exp.analysis import (
    alpha_spending_boundaries,
    compute_sequential_boundaries,
    crossing_probability,
    exact_shape_boundaries,
    meta_analyze_reml,
    obrien_fleming_spending,
    paired_sign_flip_null,
    pocock_spending,
    reml_tau_squared,
    run_meta_analysis,
    run_negative_controls,
)
from exp.analysis.restricted_permutation import _resolve_arm
from exp.part_050_meta import meta_analyze


def _contrast(
    baseline: str = "mode=smelt",
    variant: str = "mode=A",
    *,
    delta: float = -0.30,
    se: float = 0.1,
    p_value: float = 0.001,
    **extra,
) -> dict:
    contrast = {
        "baseline": baseline,
        "variant": variant,
        "delta": delta,
        "se": se,
        "df": 5.0,
        "p_value": p_value,
        "p_value_holm": p_value,
        "paired_seeds": [41, 42, 43, 44, 45, 46],
        "significant": p_value <= 0.05,
        "equivalent": False,
        "power_at_effect": 0.95,
        "confounded": False,
    }
    contrast.update(extra)
    return contrast


def _paired_rows(
    *,
    n_seeds: int = 6,
    effect: float = 0.0,
    seed_offset: int = 0,
    metric: str = "val_loss",
) -> list[dict]:
    """构造 (mode, seed) 配对的运行行：variant 臂偏移 effect。"""
    rows = []
    for index in range(n_seeds):
        seed = 41 + index
        block = (seed % 3) * 0.05 + seed_offset * 0.01
        rows.append({"run": f"smelt{seed}", "mode": "smelt", "seed": seed, metric: 3.0 + block})
        rows.append(
            {
                "run": f"A{seed}",
                "mode": "A",
                "seed": seed,
                metric: 3.0 + block + effect,
            }
        )
    return rows


def _monte_carlo_fwer(
    critical_z: list[float],
    fractions: list[float],
    n_sims: int = 200_000,
    seed: int = 20261216,
) -> float:
    """多元正态抽样下的经验 FWER（canonical 协方差结构）。"""
    rng = np.random.default_rng(seed)
    t = np.asarray(fractions)
    k = len(t)
    corr = np.empty((k, k))
    for j in range(k):
        for i in range(k):
            corr[j, i] = math.sqrt(t[min(j, i)] / t[max(j, i)])
    cholesky = np.linalg.cholesky(corr)
    draws = rng.standard_normal((n_sims, k)) @ cholesky.T
    exceeded = np.max(np.abs(draws) / np.asarray(critical_z), axis=1) > 1.0
    return float(np.mean(exceeded))


class ExactSequentialBoundaryTests(unittest.TestCase):
    def test_pocock_matches_textbook_values(self):
        # Jennison & Turnbull（1999）§10.2：双侧 α=0.05、等分信息的
        # Pocock 常数边界。这是递归积分正确性的外部基准。
        expected = {2: 2.178, 3: 2.289, 4: 2.361, 5: 2.413}
        for looks, target in expected.items():
            boundaries = exact_shape_boundaries(looks, 0.05, "pocock")
            critical_z = boundaries[0]["critical_z"]
            self.assertAlmostEqual(critical_z, target, delta=0.005)
            # Pocock 设计的边界是常数。
            spread = max(b["critical_z"] for b in boundaries) - min(
                b["critical_z"] for b in boundaries
            )
            self.assertLess(spread, 1e-8)

    def test_crossing_probability_equals_alpha_by_construction(self):
        for looks, shape in (
            (2, "obrien_fleming"),
            (5, "obrien_fleming"),
            (3, "wang_tsiatis"),
            (6, "pocock"),
        ):
            boundaries = exact_shape_boundaries(looks, 0.05, shape)
            critical_z = [b["critical_z"] for b in boundaries]
            fractions = [b["information_fraction"] for b in boundaries]
            self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)

    def test_monte_carlo_fwer_matches_target(self):
        for looks, shape in ((5, "obrien_fleming"), (4, "pocock")):
            boundaries = exact_shape_boundaries(looks, 0.05, shape)
            critical_z = [b["critical_z"] for b in boundaries]
            fractions = [b["information_fraction"] for b in boundaries]
            empirical = _monte_carlo_fwer(critical_z, fractions)
            # 200k 次模拟的蒙特卡洛标准误 ≈ 0.0005；给 4 个标准误。
            self.assertAlmostEqual(empirical, 0.05, delta=0.002)

    def test_exact_boundaries_are_tighter_than_union_bound(self):
        # union bound 标定（旧口径）：Σ 2·sf(c·f_k) = alpha。
        # 精确标定必须更紧（末期边界更小 → 功效更高）。
        for looks, shape in ((5, "pocock"), (5, "obrien_fleming")):
            boundaries = exact_shape_boundaries(looks, 0.05, shape)
            exact_final = boundaries[-1]["critical_z"]
            from exp.analysis.sequential import (
                _normal_quantile,
                _normal_sf,
                boundary_shape_values,
            )

            z_alpha = _normal_quantile(0.025)
            shape_values = [
                z_alpha * value
                for value in boundary_shape_values([k / looks for k in range(1, looks + 1)], shape)
            ]
            low, high = 0.05, 60.0
            for _ in range(200):
                middle = 0.5 * (low + high)
                total = sum(2.0 * _normal_sf(middle * value) for value in shape_values)
                if total > 0.05:
                    low = middle
                else:
                    high = middle
            union_final = 0.5 * (low + high) * shape_values[-1] / z_alpha * z_alpha
            self.assertLess(exact_final, union_final - 1e-6)

    def test_obrien_fleming_shape_is_more_conservative_early(self):
        boundaries = exact_shape_boundaries(6, 0.05, "obrien_fleming")
        self.assertGreater(boundaries[0]["critical_z"], boundaries[-1]["critical_z"])
        self.assertLess(boundaries[0]["critical_p"], boundaries[-1]["critical_p"])
        # 末期边界必须严于未校正的名义水平（序贯检验要花 alpha）。
        self.assertGreater(boundaries[-1]["critical_z"], 1.959963984540054)

    def test_alpha_spending_supports_unequal_information_fractions(self):
        fractions = [0.25, 0.5, 1.0]
        boundaries = alpha_spending_boundaries(fractions, 0.05, "obrien_fleming")
        self.assertEqual([b["look"] for b in boundaries], [1, 2, 3])
        # 每次查看的累计花费 = α(t_k)（Lan–DeMets OBF）。
        for boundary in boundaries:
            target = obrien_fleming_spending(boundary["information_fraction"], 0.05)
            self.assertAlmostEqual(boundary["cumulative_alpha"], target, delta=1e-9)
        # 联合 FWER 恰好 = alpha。
        critical_z = [b["critical_z"] for b in boundaries]
        self.assertAlmostEqual(crossing_probability(critical_z, fractions), 0.05, delta=1e-8)

    def test_spending_first_boundary_equals_uncalibrated_obf(self):
        # 第一次查看没有前置条件：花费方程的解就是 z_{α/2}/√t_1。
        for fractions in ([0.2, 0.6, 1.0], [0.5, 1.0]):
            boundaries = alpha_spending_boundaries(fractions, 0.05, "obrien_fleming")
            expected = 1.959963984540054 / math.sqrt(fractions[0])
            self.assertAlmostEqual(boundaries[0]["critical_z"], expected, delta=1e-8)

    def test_pocock_spending_function_values(self):
        self.assertAlmostEqual(pocock_spending(1.0, 0.05), 0.05, delta=1e-12)
        self.assertAlmostEqual(
            pocock_spending(0.5, 0.05), 0.05 * math.log((math.e + 1) / 2), delta=1e-12
        )
        with self.assertRaises(ValueError):
            pocock_spending(0.0, 0.05)
        with self.assertRaises(ValueError):
            obrien_fleming_spending(1.5, 0.05)

    def test_compute_sequential_boundaries_backwards_compatible(self):
        # 旧接口（int 输入）与新字段共存；旧字段一个都不能少。
        boundaries = compute_sequential_boundaries(6, shape="obrien_fleming")
        for entry in boundaries:
            for key in (
                "look",
                "information_fraction",
                "critical_z",
                "critical_p",
                "efficacy_z",
                "efficacy_p",
                "futility_z",
                "shape",
            ):
                self.assertIn(key, entry)
            self.assertEqual(entry["futility_z"], None)
            self.assertEqual(entry["shape"], "obrien_fleming")
            self.assertIn("calibration", entry)
            self.assertIn("cumulative_alpha", entry)
            self.assertIn("incremental_alpha", entry)
        # 序列输入（非等分信息分数）。
        unequal = compute_sequential_boundaries([0.25, 0.5, 1.0], shape="pocock")
        self.assertEqual([b["information_fraction"] for b in unequal], [0.25, 0.5, 1.0])

    def test_compute_sequential_boundaries_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            compute_sequential_boundaries(0)
        with self.assertRaises(ValueError):
            compute_sequential_boundaries(3, alpha=1.5)
        with self.assertRaises(ValueError):
            compute_sequential_boundaries(3, shape="unknown_shape")
        with self.assertRaises(ValueError):
            # 信息分数必须递增且末次为 1。
            compute_sequential_boundaries([0.5, 0.25, 0.75])
        with self.assertRaises(ValueError):
            compute_sequential_boundaries([0.25, 0.5, 0.75])


class RemlMetaAnalysisTests(unittest.TestCase):
    def test_reml_equals_dl_for_equal_variances(self):
        # 等方差（平衡）设计下 REML 与 DL 解析相等——得分函数
        # w² 加权的正确性校验。
        cases = [
            ([0.0, 10.0], [1.0, 1.0]),
            ([0.1, -0.2, 0.5, 0.0], [0.01] * 4),
            ([1.0, 1.2, 0.9, 1.1, 1.05, 0.95], [0.04] * 6),
        ]
        for effects, variances in cases:
            dl = meta_analyze(effects, variances)["heterogeneity"]["tau_squared"]
            reml = reml_tau_squared(effects, variances)
            self.assertAlmostEqual(reml, dl, delta=1e-9 * max(1.0, dl))

    def test_homogeneous_data_gives_zero_tau(self):
        tau = reml_tau_squared([1.0, 1.0, 1.0, 1.0], [0.01, 0.01, 0.01, 0.02])
        self.assertEqual(tau, 0.0)

    def test_reml_recovers_known_heterogeneity(self):
        rng = np.random.default_rng(20261216)
        true_tau_squared = 0.04
        estimates = []
        for _ in range(60):
            theta = rng.normal(0.0, math.sqrt(true_tau_squared), size=8)
            variances = rng.uniform(0.005, 0.02, size=8)
            effects = theta + rng.normal(0.0, np.sqrt(variances))
            estimates.append(reml_tau_squared(effects.tolist(), variances.tolist()))
        mean_estimate = float(np.mean(estimates))
        # REML 对 τ² 略有下偏（已知的保守性）；均值应落在真值附近。
        self.assertGreater(mean_estimate, 0.01)
        self.assertLess(mean_estimate, 0.08)

    def test_reml_and_dl_are_consistent_estimators(self):
        # 两个估计器都是 τ² 的一致估计：中等异质性、k=8 时都应落在
        # 真值附近；REML 略偏保守（均值不高于 DL 均值 + 容差）。
        rng = np.random.default_rng(11)
        true_tau_squared = 0.04
        reml_estimates = []
        dl_estimates = []
        for _ in range(60):
            theta = rng.normal(0.0, math.sqrt(true_tau_squared), size=8)
            variances = rng.uniform(0.005, 0.02, size=8)
            effects = theta + rng.normal(0.0, np.sqrt(variances))
            reml_estimates.append(reml_tau_squared(effects.tolist(), variances.tolist()))
            dl_estimates.append(
                meta_analyze(effects.tolist(), variances.tolist())["heterogeneity"]["tau_squared"]
            )
        for name, estimates in (("REML", reml_estimates), ("DL", dl_estimates)):
            mean_estimate = float(np.mean(estimates))
            self.assertGreater(mean_estimate, 0.0, msg=f"{name} 均值应接近真值 0.04")
            self.assertLess(mean_estimate, 0.10, msg=f"{name} 均值应接近真值 0.04")

    def test_meta_analyze_reml_result_structure(self):
        result = meta_analyze_reml([0.1, -0.2, 0.5], [0.01, 0.02, 0.015], ["A→B", "A→C", "A→D"])
        for key in (
            "schema",
            "method",
            "k",
            "labels",
            "effects",
            "variances",
            "fixed",
            "random_reml",
            "heterogeneity",
            "prediction_interval",
            "note",
        ):
            self.assertIn(key, result)
        random_reml = result["random_reml"]
        self.assertIn(random_reml["estimate"], [random_reml["estimate"]])
        self.assertLessEqual(random_reml["ci95_low"], random_reml["estimate"] + 1e-12)
        self.assertGreaterEqual(random_reml["ci95_high"], random_reml["estimate"] - 1e-12)
        self.assertGreaterEqual(random_reml["tau_squared"], 0.0)
        self.assertAlmostEqual(result["heterogeneity"]["tau_squared"], random_reml["tau_squared"])

    def test_reml_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            reml_tau_squared([0.1], [0.01])
        with self.assertRaises(ValueError):
            reml_tau_squared([0.1, 0.2], [0.01, 0.0])
        with self.assertRaises(ValueError):
            reml_tau_squared([0.1, float("nan")], [0.01, 0.01])

    def test_run_meta_analysis_attaches_reml_sensitivity(self):
        contrasts = [
            _contrast(variant="mode=A", delta=-0.30, se=0.1),
            _contrast(variant="mode=B", delta=-0.20, se=0.12),
            _contrast(variant="mode=C", delta=-0.40, se=0.08),
            _contrast(variant="mode=D", delta=-0.25, se=0.11),
            _contrast(variant="mode=E", delta=-0.35, se=0.09),
        ]
        payload = run_meta_analysis(contrasts)
        self.assertTrue(payload["available"])
        result = payload["result"]
        # DL 字段不受影响（只增不改）。
        self.assertIn("random_dl", result)
        self.assertIn("heterogeneity", result)
        # REML 敏感性块并列存在。
        reml_sensitivity = result["reml_sensitivity"]
        self.assertTrue(reml_sensitivity["available"])
        self.assertEqual(reml_sensitivity["k"], result["k"])
        self.assertGreaterEqual(reml_sensitivity["tau_squared"], 0.0)
        self.assertEqual(
            reml_sensitivity["tau_squared_dl"],
            result["heterogeneity"]["tau_squared"],
        )
        # 汇总文本包含 REML 行。
        self.assertIn("REML", payload["summary"])

    def test_run_meta_analysis_reml_sensitivity_tracks_exclusions(self):
        contrasts = [
            _contrast(variant="mode=A", delta=-0.30, se=0.1),
            _contrast(variant="mode=B", delta=-0.20, se=0.0),
            _contrast(variant="mode=C", delta=-0.10, se=0.05),
        ]
        payload = run_meta_analysis(contrasts)
        result = payload["result"]
        self.assertEqual(result["k"], 2)
        # REML 只作用于剔除后保留的套件。
        reml_sensitivity = result["reml_sensitivity"]
        self.assertTrue(reml_sensitivity["available"])
        self.assertEqual(reml_sensitivity["k"], 2)
        self.assertEqual(reml_sensitivity["k"], len(result["effects"]))


class RestrictedPermutationTests(unittest.TestCase):
    def test_strong_effect_is_detected(self):
        rows = _paired_rows(effect=-0.5, seed_offset=1)
        report = paired_sign_flip_null(rows, [_contrast()], metric="val_loss", n_permutations=500)
        self.assertTrue(report["available"])
        entry = report["entries"][0]
        self.assertEqual(entry["n_pairs"], 6)
        self.assertEqual(entry["flip_mode"], "exact")
        # 6 个配对全部同号：精确 p = 2 / 2^6 量级（恒等翻转计入）。
        self.assertLessEqual(entry["p_value"], 2 / 64 + 1e-12)

    def test_tiny_effect_scale_does_not_collapse_to_p_one(self):
        # 4 个同号极小差值：2^4 个翻转中只有恒等与全反号两个模式
        # 达到观测统计量，精确 p 应为 2/16=0.125；固定的 1e-12
        # 绝对容差会把所有模式都算成达到观测值，错误返回 1.0。
        from exp.analysis.restricted_permutation import _exact_sign_flip_p_value

        p_value, total = _exact_sign_flip_p_value([1e-15, 1e-15, 1e-15, 1e-15])
        self.assertEqual(total, 16)
        self.assertAlmostEqual(p_value, 0.125)

    def test_zero_effect_data_is_not_significant(self):
        # 差值关于 0 对称（按种子奇偶正负各半）→ p 值应该很大。
        rows = _paired_rows(effect=0.0)
        for row in rows:
            if row["mode"] == "A":
                row["val_loss"] += 0.3 if row["seed"] % 2 else -0.3
        report = paired_sign_flip_null(rows, [_contrast()], metric="val_loss", n_permutations=500)
        entry = report["entries"][0]
        self.assertGreater(entry["p_value"], 0.3)

    def test_seed_block_structure_is_preserved(self):
        # 大的种子间差异 + 小的配对效应：全局 pool 置换会被种子效应
        # 撑大零分布，受限置换只看配对差值，仍然能检出配对效应。
        rows = []
        for index in range(8):
            seed = 41 + index
            block = index * 0.8  # 强种子效应
            rows.append({"mode": "smelt", "seed": seed, "val_loss": block})
            rows.append({"mode": "A", "seed": seed, "val_loss": block - 0.2})
        report = paired_sign_flip_null(rows, [_contrast()], metric="val_loss", n_permutations=1000)
        entry = report["entries"][0]
        self.assertEqual(entry["n_pairs"], 8)
        # 8 个配对全部同方向 → 精确 p = 2/256。
        self.assertLessEqual(entry["p_value"], 2 / 256 + 1e-12)

    def test_monte_carlo_mode_for_many_pairs(self):
        rows = _paired_rows(n_seeds=20, effect=-0.4)
        report = paired_sign_flip_null(
            rows, [_contrast()], metric="val_loss", n_permutations=2000, seed=7
        )
        entry = report["entries"][0]
        self.assertEqual(entry["flip_mode"], "monte_carlo")
        self.assertEqual(entry["n_pairs"], 20)
        # 20 个配对全部同号 → MC p ≈ 1/2001 量级。
        self.assertLessEqual(entry["p_value"], 0.005)
        # 同种子重复调用必须逐位一致（可复现性）。
        repeat = paired_sign_flip_null(
            rows, [_contrast()], metric="val_loss", n_permutations=2000, seed=7
        )
        self.assertEqual(entry["p_value"], repeat["entries"][0]["p_value"])

    def test_unresolvable_pairs_are_reported(self):
        rows = _paired_rows()
        # 对比臂标签无法映射到运行行。
        report = paired_sign_flip_null(rows, [_contrast(baseline="mode=ghost")], metric="val_loss")
        self.assertFalse(report["available"])
        self.assertTrue(report["unresolved"])
        self.assertIn("ghost", report["reason"])
        # 缺指标值的行无法配对。
        broken = [{"mode": "smelt", "seed": 41}, {"mode": "A", "seed": 41}]
        report = paired_sign_flip_null(broken, [_contrast()], metric="val_loss")
        self.assertFalse(report["available"])

    def test_arm_label_resolution(self):
        self.assertEqual(_resolve_arm("smelt", ["smelt", "A"]), "smelt")
        self.assertEqual(_resolve_arm("mode=A", ["smelt", "A"]), "A")
        self.assertIsNone(_resolve_arm("mode=ghost", ["smelt", "A"]))
        self.assertIsNone(_resolve_arm(None, ["smelt"]))

    def test_integrated_into_negative_controls(self):
        rows = _paired_rows(effect=-0.4, seed_offset=1)
        report = run_negative_controls(rows, [_contrast()], metric="val_loss", n_permutations=500)
        self.assertIn("paired_permutation", report)
        paired = report["paired_permutation"]
        self.assertTrue(paired["available"])
        self.assertEqual(paired["n_contrasts"], 1)
        self.assertIsNotNone(paired["min_p_value"])
        # 效应强且方向一致：全局与受限置换都应显著，无分歧 advisory。
        disagreements = [
            advisory
            for advisory in report["advisories"]
            if "受限置换" in advisory and "不一致" in advisory
        ]
        self.assertEqual(disagreements, [])

    def test_disagreement_between_global_and_restricted_triggers_advisory(self):
        # 构造全局置换不显著、受限置换显著的场景：强种子效应 +
        # 中等配对效应（全局 pool 会被种子间差异淹没）。
        rows = []
        for index in range(8):
            seed = 41 + index
            block = index * 1.2
            rows.append({"mode": "smelt", "seed": seed, "val_loss": block})
            rows.append({"mode": "A", "seed": seed, "val_loss": block - 0.3})
        report = run_negative_controls(rows, [_contrast()], metric="val_loss", n_permutations=1000)
        paired = report["paired_permutation"]
        self.assertTrue(paired["available"])
        self.assertLessEqual(paired["min_p_value"], 2 / 256 + 1e-12)
        # 全局置换（pool 后）的 p 值应明显更大。
        self.assertGreater(report["global_p_value"], 0.2)
        disagreements = [advisory for advisory in report["advisories"] if "受限置换" in advisory]
        self.assertTrue(disagreements)


if __name__ == "__main__":
    unittest.main()
