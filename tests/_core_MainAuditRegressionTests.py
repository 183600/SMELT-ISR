"""2026-12-24 main 分支审查修复的回归测试。

覆盖本轮代码审查定位并修复的缺陷，防止同类问题回归：

- 脆弱性汇总的 advisory 把等价性阻碍**状态**渲染成可读短语，不再把
  ``equivalence_blocker`` 枚举当作种子数打印；
- 层级贝叶斯元分析的逐单元估计与采样器使用同一筛选口径（effect/se
  成对保留），被采样器丢弃的观测不进入 ``n_seeds`` / ``raw_mean``，
  非有限效应也不会让 JSON 写出崩溃；
- 家族校正的 Holm 逐步阈值按家族自己声明的 alpha 计算；
- 序贯终分析的 claim 不会把「显著但 TOST 等价」的效应写回
  ``supports_component``；
- 受限置换只覆盖部分对比时，未覆盖的对比进入 advisory；
- 设计模拟的顶层 warnings 在模拟与解析口径一致时也打印；
- 消融缺口报告按 ``ablation_coverage`` 真实写入的字段推导对照臂
  状态、种子不足与缺失对照档。
"""

from __future__ import annotations

import unittest

from _core_support import *


class FragilitySummaryBlockerTextTests(unittest.TestCase):
    """``_fragility_summary`` 的 advisory 文本。"""

    @staticmethod
    def _summary(equivalence_margin):
        rows = []
        for index, difference in enumerate((1.0, 1.0, 1.0, 1.0, 3.0)):
            seed = index + 1
            rows.append(
                {"run": f"base{seed}", "mode": "local_base", "seed": seed, "val_loss": 10.0}
            )
            rows.append(
                {"run": f"A{seed}", "mode": "A", "seed": seed, "val_loss": 10.0 + difference}
            )
        aggregates = experiment.aggregate_runs(rows, ["mode"])
        contrast = experiment.factor_contrasts(
            aggregates,
            ["mode"],
            "val_loss",
            equivalence_margin=equivalence_margin,
        )[0]
        summary = experiment._fragility_summary([contrast])
        advisory = next(text for text in summary["advisories"] if "local_base" in text)
        return summary["entries"][0].get("equivalence_blocker"), advisory

    def test_more_seeds_status_is_rendered_as_a_seed_count(self):
        blocker, advisory = self._summary(0.5)
        self.assertEqual(blocker, "need_1_more_seeds")
        self.assertIn("主张等价还需约 1 个种子", advisory)
        # 状态枚举本身不能被当作数值接在「等需种子≈」后面。
        self.assertNotIn("等需种子≈", advisory)

    def test_effect_exceeding_margin_is_explained_in_words(self):
        blocker, advisory = self._summary(0.05)
        self.assertEqual(blocker, "effect_exceeds_margin")
        self.assertIn("效应已超出等价界", advisory)
        self.assertNotIn("effect_exceeds_margin", advisory)


class HierarchicalMetaUnitEstimatesTests(unittest.TestCase):
    """层级贝叶斯元分析的逐单元估计必须与采样器使用同一批观测。"""

    @staticmethod
    def _run(units):
        from exp.analysis.hierarchical_meta import run_hierarchical_meta_analysis

        return run_hierarchical_meta_analysis(units, n_chains=2, n_draws=100, n_tune=100)

    def test_unit_estimates_exclude_observations_the_sampler_drops(self):
        units = [
            {
                "unit": "a",
                "observations": [
                    {"seed": 1, "effect": 1.0, "se": 1.0},
                    {"seed": 2, "effect": 1.0, "se": 1.0},
                    # se <= 0：采样器丢弃这条观测，单元估计也必须丢弃。
                    {"seed": 3, "effect": 50.0, "se": 0.0},
                ],
            },
            {"unit": "b", "observations": [{"seed": 1, "effect": 2.0, "se": 1.0}]},
        ]
        result = self._run(units)
        self.assertEqual(result.n_observations, 3)
        estimates = {entry["unit"]: entry for entry in result.unit_estimates}
        self.assertEqual(estimates["a"]["n_seeds"], 2)
        self.assertAlmostEqual(estimates["a"]["raw_mean"], 1.0)
        # raw_se 是单元均值的标准误 se/sqrt(n)：按保留下来的 2 条观测算。
        self.assertAlmostEqual(estimates["a"]["raw_se"], 1.0 / math.sqrt(2.0))

    def test_non_finite_effect_is_dropped_and_json_stays_writable(self):
        units = [
            {
                "unit": "a",
                "observations": [
                    {"seed": 1, "effect": 1.0, "se": 1.0},
                    {"seed": 2, "effect": float("nan"), "se": 1.0},
                    {"seed": 3, "effect": 1.5, "se": 1.0},
                ],
            },
            {"unit": "b", "observations": [{"seed": 1, "effect": 2.0, "se": 1.0}]},
        ]
        result = self._run(units)
        self.assertEqual(result.n_observations, 3)
        self.assertEqual(result.unit_estimates[0]["n_seeds"], 2)
        self.assertAlmostEqual(result.unit_estimates[0]["raw_mean"], 1.25)
        # write_hierarchical_meta_json 使用 allow_nan=False：结果里
        # 任何残留的 NaN 都会让落盘崩溃。
        json.dumps(result.to_dict(), allow_nan=False)


class FamilyCorrectionDeclaredAlphaTests(unittest.TestCase):
    """家族校正的 Holm 逐步阈值必须使用家族声明的 alpha。"""

    def test_holm_threshold_follows_family_alpha(self):
        from exp.part_076_comparison_family import (
            apply_family_correction,
            declare_comparison_family,
            reset_family_registry,
        )

        differences = [-0.1, -0.12, -0.11, -0.13, -0.12, -0.11, -0.1, -0.14, -0.12, -0.95]
        contrast = {
            "cells": ["x_base", "x_var"],
            "baseline": "x_base",
            "variant": "x_var",
            "metric": "val_loss",
            "p_value": 0.001,
            "significant": True,
            "verdict": "improvement",
            "delta": -0.2,
            "paired_differences": differences,
            "paired_seeds": list(range(len(differences))),
        }
        reset_family_registry()
        try:
            family = declare_comparison_family("declared-alpha", [dict(contrast)], alpha=0.01)
            corrected = apply_family_correction(family)["corrected"][0]
            # 单成员家族：阈值就是 alpha/m = 0.01，而不是全局默认的 0.05。
            self.assertAlmostEqual(corrected["holm_alpha_threshold"], 0.01)
            self.assertAlmostEqual(corrected["alpha_bonferroni"], 0.01)
        finally:
            reset_family_registry()


class SequentialAnalysisClaimTests(unittest.TestCase):
    """``analyze_final_sequential`` 重判 claim 时保留「显著但等价」的降级。"""

    def test_significant_but_equivalent_effect_is_not_reported_as_support(self):
        deltas = [-0.0045, -0.0055, -0.0048, -0.0052, -0.005, -0.0052]
        rows = []
        for seed in range(6):
            rows.append(_design_run_row("local_base", seed, 0.0, 2.0))
            rows.append(_design_run_row("local_base", seed, 0.01, 1.99))
            rows.append(_design_run_row("A", seed, 0.0, 2.0 + deltas[seed]))
            rows.append(_design_run_row("A", seed, 0.01, 1.99 + deltas[seed]))
        final = experiment.analyze_final_sequential(
            rows,
            metric="val_loss",
            equivalence_margin=0.01,
            alpha=0.05,
            boundary_type="obrien_fleming",
            n_looks=1,
        )
        effect = next(
            item
            for item in final["factorial"]["effects"]
            if item["effect_name"] == "delayed_merge_main"
        )
        self.assertTrue(effect["sequential_significant"])
        self.assertTrue(effect["equivalent"])
        self.assertEqual(effect["claim"], "not_practically_significant")


class NegativeControlsUnresolvedContrastTests(unittest.TestCase):
    """受限置换未覆盖的对比必须出现在 advisory 里。"""

    def test_partially_uncovered_contrasts_are_reported(self):
        from exp.analysis.extensions import run_negative_controls

        rows = [_design_run_row("A", seed, 0.0, 1.0 + 0.1 * seed) for seed in range(3)]
        rows += [_design_run_row("B", seed, 0.0, 0.8 + 0.1 * seed) for seed in range(3)]
        contrasts = [
            {
                "baseline": "mode=A, balance_coef=0",
                "variant": "mode=B, balance_coef=0",
                "p_value": 0.01,
                "randomization_p_value": 0.02,
            },
            {
                # mode=D 没有任何运行：这个对比无法配对。
                "baseline": "mode=A, balance_coef=0",
                "variant": "mode=D, balance_coef=0",
                "p_value": 0.2,
                "randomization_p_value": 0.3,
            },
        ]
        report = run_negative_controls(rows, contrasts, metric="val_loss")
        paired = report["paired_permutation"]
        # 部分对比可配对：整体仍可用，但未覆盖的对比不能只留在 JSON 里。
        self.assertTrue(paired["available"])
        self.assertTrue(paired["unresolved"])
        self.assertTrue(any("未覆盖" in advisory for advisory in report["advisories"]))


class DesignSimulationSummaryWarningTests(unittest.TestCase):
    """设计模拟的顶层 warnings 不依赖「模拟是否与解析口径一致」。"""

    def test_top_level_warnings_print_when_simulation_is_consistent(self):
        from exp.part_072_design_simulation import print_design_simulation_summary

        simulation = {
            "available": True,
            "n_simulations": 200000,
            "rng_seed": 0,
            "family_size": 1,
            "expected_attrition_rate": 0.1,
            "contrast_simulation": {},
            "simulation_consistent": True,
            "warnings": ["n_simulations=250000 超出 [100, 200000]，已按 200000 执行"],
        }
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            print_design_simulation_summary(simulation)
        self.assertIn("超出", buffer.getvalue())


class AblationGapReportStatusTests(unittest.TestCase):
    """消融缺口报告按 ``ablation_coverage`` 真实写入的字段推导状态。"""

    @staticmethod
    def _complete_rows():
        rows = []
        for mode in ("local_base", "A", "B", "local_base_k2", "B_early"):
            for balance in (0.0, 0.01):
                for seed in (1, 2, 3, 4):
                    rows.append(_design_run_row(mode, seed, balance, 1.0))
        return rows

    def test_complete_design_is_not_blocked(self):
        from exp.analysis.ablation_gap_report import ablation_gap_report

        report = ablation_gap_report(self._complete_rows())
        for mode in ("A", "B"):
            scheme = report["mechanism_gap"]["schemes"][mode]
            self.assertEqual(scheme["status"], "supported", mode)
            self.assertFalse(scheme["blocked"], mode)
            self.assertTrue(report["blocked_claims"]["claims"][mode]["can_claim_component"], mode)
        self.assertEqual(report["summary"]["n_blocked_claims"], 0)

    def test_low_replicate_cell_is_flagged_with_common_seed_count(self):
        from exp.analysis.ablation_gap_report import ablation_gap_report

        rows = [
            row
            for row in self._complete_rows()
            if not (row["mode"] == "A" and row["balance_coef"] == 0.01 and row["seed"] in (3, 4))
        ]
        report = ablation_gap_report(rows)
        self.assertEqual(report["gap_matrix"]["matrix"]["A"]["on"]["status"], "insufficient_seed")
        entry = next(
            item
            for item in report["required_runs"]
            if item["mode"] == "A" and item["balance"] == "on"
        )
        self.assertEqual(entry["current_seeds"], 2)
        self.assertIn("共同种子只有 2 个", entry["reason"])

    def test_missing_control_level_is_reported(self):
        from exp.analysis.ablation_gap_report import ablation_gap_report

        rows = [
            row
            for row in self._complete_rows()
            if not (row["mode"] == "B_early" and row["balance_coef"] == 0.01)
        ]
        report = ablation_gap_report(rows)
        scheme = report["mechanism_gap"]["schemes"]["B"]
        self.assertEqual(scheme["status"], "missing_levels")
        self.assertEqual([cell["cell"] for cell in scheme["missing_cells"]], ["B_early/b=on"])
        self.assertTrue(scheme["blocked"])


class EffectSizeQualityLabelTests(unittest.TestCase):
    """``effect_size_quality`` 按 Cohen's d / Hedges' g 阈值分级，必须用标准化效应量。"""

    def test_quality_label_uses_standardized_effect(self):
        # 原始差值 0.05 看似「极小」，但标准化后 dz=5 是很大的效应。
        record = {"mean_effect": 0.05, "metric": "val_loss", "hedges_gz": 5.0}
        experiment._attach_effect_size_calibration_to_contrast(record)
        self.assertEqual(record["effect_size_quality"], "大 (large)")

    def test_quality_label_is_absent_without_standardized_effect(self):
        bare = {"mean_effect": 0.05, "metric": "val_loss"}
        experiment._attach_effect_size_calibration_to_contrast(bare)
        self.assertIsNone(bare["effect_size_quality"])


class DataProvenancePreregistrationTests(unittest.TestCase):
    """来源元数据从预注册文件顶层 ``metadata`` 读取。"""

    def test_metadata_is_read_from_preregistration_file_path(self):
        from exp.analysis.data_provenance import build_data_provenance

        dataset = types.SimpleNamespace(
            data_sha256="abc",
            split_sha256={},
            split_fractions={},
            num_bytes=10,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prereg.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "source_url": "https://example.org/corpus",
                            "source_license": "CC-BY-4.0",
                        }
                    }
                ),
                encoding="utf-8",
            )
            record = build_data_provenance(
                types.SimpleNamespace(preregistration=str(path)),
                dataset,
            )
        self.assertEqual(record["metadata"]["source_url"], "https://example.org/corpus")
        self.assertEqual(record["metadata"]["source_license"], "CC-BY-4.0")
        # 未声明的字段保持 undeclared，不做任何推测。
        self.assertEqual(record["metadata"]["collection_method"], "undeclared")

    def test_processing_record_carries_preregistration_metadata(self):
        # 训练入口把 args 传给 build_data_processing_record，来源元数据
        # 才能从 --preregistration 文件读到；协议指纹不受它影响。
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_bytes(_pseudo_text("provenance", 5000))
            prereg = Path(tmp) / "prereg.json"
            prereg.write_text(
                json.dumps({"metadata": {"source_url": "https://example.org/corpus"}}),
                encoding="utf-8",
            )
            dataset = experiment.ByteDataset(str(corpus), seq_len=16)
            declared = experiment.build_data_processing_record(
                dataset, types.SimpleNamespace(preregistration=str(prereg))
            )
            bare = experiment.build_data_processing_record(dataset)
        self.assertEqual(
            declared["data_provenance"]["metadata"]["source_url"], "https://example.org/corpus"
        )
        self.assertEqual(bare["data_provenance"]["metadata"]["source_url"], "undeclared")
        self.assertEqual(declared["protocol_sha256"], bare["protocol_sha256"])


def _pseudo_text(tag, length):
    """确定性的可打印伪文本（33..126，不含换行与 NUL）。"""
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    out = bytearray()
    counter = 0
    while len(out) < length:
        digest = hashlib.sha256(digest + str(counter).encode("utf-8")).digest()
        out.extend(33 + (value % 94) for value in digest)
        counter += 1
    return bytes(out[:length])


class NearDuplicateContainmentRecallTests(unittest.TestCase):
    """短片段嵌在长文档里时，包含度审计不能依赖 bottom-k 草图候选。"""

    def test_edited_excerpt_inside_long_document_is_detected(self):
        long_doc = _pseudo_text("long-document", 60_000)
        excerpt = bytearray(long_doc[30_000:31_500])
        for index in range(0, len(excerpt), 60):
            # 每 60 字节改 1 字节：约 87% 的 8 字节 shingle 保持不变。
            excerpt[index] = 35 + (excerpt[index] + 7) % 90
        raw = bytearray(long_doc + b"\n" + bytes(excerpt) + b"\n")
        train_end = len(long_doc) + 1
        scores = experiment.collect_near_duplicate_pair_scores(
            raw,
            b"\n",
            train_end,
            {"val": (train_end, len(raw))},
            [],
            threshold=0.8,
            score_floor=0.5,
        )
        self.assertEqual(scores["candidate_generation"], "exact_containment")
        audit = experiment.build_near_dup_containment_audit(scores, threshold=0.8)
        self.assertEqual(audit["containment_only_pairs"], 1)
        self.assertEqual(audit["counts_by_eval_split"], {"val": 1})


def _budget_wall_clock():
    return {
        "available": True,
        "estimated_total_training_hours": 12.0,
        "covered_runs": 36,
        "planned_runs": 36,
        "uncovered_modes": [],
    }


def _budget_power(margin):
    return {
        "expected_seed_sd_relative": 0.02,
        "target_power": 0.8,
        "alpha": 0.05,
        "planned_comparisons": 3,
        "planned_contrasts": ["pairwise"],
        "expected_attrition_rate": 0.0,
        "plan_equivalence": True,
        "equivalence_margin_relative": margin,
    }


class BudgetDesignEquivalenceReachabilityTests(unittest.TestCase):
    """预算协商必须把「等价性主张不可达」判为不可行。"""

    def test_unreachable_equivalence_claim_is_infeasible(self):
        # 等价界 0.001 在 128 个种子内都达不到目标功效。
        full = experiment.preregistration_power_plan(
            dict(_budget_power(0.001)), 0.02, 12, 3, contrast_types=["pairwise"]
        )
        self.assertTrue(full["equivalence"]["claim_planned"])
        self.assertIsNone(full["equivalence"]["required_seeds_with_attrition"])
        block = experiment.plan_budget_design(
            full,
            {"compute_budget": {"max_total_training_hours": 1000.0}},
            _budget_wall_clock(),
            12,
        )
        self.assertTrue(block["equivalence_requirement_unreachable"])
        self.assertFalse(block["feasible_within_budget"])
        # 声明的设计含不可达的等价性主张：不存在有限的「完成本设计所需预算」。
        self.assertIsNone(block["required_budget_hours_for_declared_design"])

    def test_reachable_equivalence_claim_is_feasible(self):
        full = experiment.preregistration_power_plan(
            dict(_budget_power(0.05)), 0.02, 12, 3, contrast_types=["pairwise"]
        )
        self.assertIsNotNone(full["equivalence"]["required_seeds_with_attrition"])
        block = experiment.plan_budget_design(
            full,
            {"compute_budget": {"max_total_training_hours": 1000.0}},
            _budget_wall_clock(),
            12,
        )
        self.assertFalse(block["equivalence_requirement_unreachable"])
        self.assertTrue(block["feasible_within_budget"])
        self.assertIsNotNone(block["required_budget_hours_for_declared_design"])


class CheckpointMemoryEstimateTests(unittest.TestCase):
    """``--grad-checkpoint`` 的激活估计不能漏掉块外的 embedding 与 logits。"""

    def test_checkpoint_estimate_keeps_embedding_and_logits(self):
        cfg = experiment.Config(
            seq_len=16,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            n_experts=4,
            expert_hidden=16,
            top_k=2,
            k1=2,
            k2=2,
            mode="smelt",
        )
        batch = 4
        plain = experiment.analytic_training_memory_bytes(cfg, batch, grad_checkpoint=False)
        checkpointed = experiment.analytic_training_memory_bytes(cfg, batch, grad_checkpoint=True)
        tokens = batch * int(cfg.seq_len)
        # CPU 上激活按 4 字节/元素；logits 与交叉熵恒按 fp32 计。
        outside_blocks = 2 * tokens * int(cfg.d_model) * 4 + 2 * tokens * int(cfg.vocab_size) * 4
        self.assertGreaterEqual(checkpointed["activation_bytes"], outside_blocks)
        # 重算仍然省掉绝大多数块内激活。
        self.assertLess(checkpointed["activation_bytes"], plain["activation_bytes"])


class CurveTableRatioColumnsTests(unittest.TestCase):
    """``[curve]`` 表的比值列（gradSpike、lr/peak）不按百分数放大。"""

    def test_ratio_columns_print_their_own_scale(self):
        protocol = {"lr": 1e-3, "batch_size": 4, "d_model": 32, "n_layers": 2}
        rows = [
            {
                "run": "B_seed1",
                "mode": "B",
                "seed": 1,
                "val_loss": 1.0,
                "path": "/nonexistent/B_seed1",
                "numerical_status": "ok",
                "protocol": dict(protocol),
                "curve_available": True,
                "curve_status": "overfitting",
                "curve_best_val_step": 4,
                "curve_val_regression_from_best": 0.02,
                "curve_generalization_gap_ratio_last": 0.10,
                "curve_recent_val_drop": 0.05,
                "curve_grad_norm_spike_ratio": 5.0,
                "curve_last_lr_over_peak": 0.10,
            },
            {
                "run": "smelt_seed1",
                "mode": "smelt",
                "seed": 1,
                "val_loss": 1.1,
                "path": "/nonexistent/smelt_seed1",
                "numerical_status": "ok",
                "protocol": dict(protocol),
            },
        ]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            experiment.print_comparison_analysis(
                rows,
                factors=["mode", "seed"],
                baseline_mode="smelt",
                metric="val_loss",
            )
        line = next(text for text in buffer.getvalue().splitlines() if text.startswith("B_seed1"))
        columns = line.split()
        # regr% / gap% / recentVal% 是百分数；gradSpike 与 lr/peak 是比值。
        self.assertEqual(columns[-5:], ["2.00", "10.00", "5.00", "5.00", "0.10"])


class DesignSummaryPowerLineTests(unittest.TestCase):
    """设计摘要里的 achieved_power 归属于计划可用种子数。"""

    def test_achieved_power_is_attributed_to_planned_usable_seeds(self):
        design = {
            "planned_runs": 1,
            "order_scheme": "williams",
            "order_seed": 0,
            "plan_id": "abc",
            "path": "/tmp/design_plan.json",
            "power": {
                "adequate": False,
                "required_seeds": 34,
                "required_seeds_with_attrition": 38,
                "planned_usable_seeds": 27,
                "achieved_power_at_min_effect": 0.71,
                "min_effect_relative": 0.01,
                "binding_contrast_label": "两两对比",
            },
        }
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            experiment.print_design_summary(design)
        self.assertIn("在计划可用的 27 个种子下", buffer.getvalue())
        self.assertIn("achieved_power = 0.71", buffer.getvalue())
        self.assertNotIn("在 34 个种子下", buffer.getvalue())


class PowerAuditFewSeedsTests(unittest.TestCase):
    """实际种子数不足 2 个时功效承诺必然未兑现，不能返回「未知」。"""

    def test_fewer_than_two_actual_seeds_cannot_keep_the_promise(self):
        from exp.analysis.power_planning import preregistration_power_audit

        for actual_seeds in (0, 1):
            audit = preregistration_power_audit(
                0.8, 0.02, 12, actual_seeds=actual_seeds, seed_sd=0.01
            )
            self.assertIsNotNone(audit["required_seeds"])
            self.assertFalse(audit["promise_kept"])
            self.assertIn("功效承诺未兑现", audit["reason"])


class ResumeMissingRngStateWarningTests(unittest.TestCase):
    """缺少随机数状态的检查点续跑时必须提示逐位复现无法保证。"""

    def test_resume_without_rng_states_prints_warning(self):
        import subprocess
        import sys as _sys

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            common = [
                _sys.executable,
                str(root / "experiment.py"),
                "--data",
                str(root / "corpus.txt"),
                "--batch-size",
                "4",
                "--seq-len",
                "16",
                "--d-model",
                "32",
                "--n-layers",
                "4",
                "--n-experts",
                "4",
                "--top-k",
                "2",
                "--eval-interval",
                "2",
                "--eval-batches",
                "1",
                "--seed",
                "42",
                "--lr",
                "0.001",
                "--warmup-steps",
                "1",
                "--mode",
                "B",
                "--allow-data-leakage",
                "--torch-threads",
                "1",
                "--skip-hypothesis-check",
            ]
            first = subprocess.run(
                [*common, "--steps", "2", "--out", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, first.stderr[-2000:])
            checkpoint_path = out_dir / "last.pt"
            self.assertTrue(checkpoint_path.is_file())
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            for key in (
                "train_generator_state",
                "torch_rng_state",
                "python_rng_state",
                "numpy_rng_state",
            ):
                checkpoint.pop(key, None)
            stripped = out_dir / "stripped.pt"
            torch.save(checkpoint, stripped)
            resumed = subprocess.run(
                [
                    *common,
                    "--steps",
                    "3",
                    "--resume",
                    str(stripped),
                    "--out",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(resumed.returncode, 0, resumed.stderr[-2000:])
        self.assertIn("[repro] [warn] 检查点缺少随机数状态", resumed.stdout)


def _design_run_row(mode, seed, balance_coef, val_loss):
    """消融/序贯分析用的一行运行记录（与 compare_runs 的行形状一致）。"""
    return {
        "run": f"{mode}_b{balance_coef}_s{seed}",
        "mode": mode,
        "seed": seed,
        "balance_coef": balance_coef,
        "val_loss": val_loss,
        "path": f"/nonexistent/{mode}_b{balance_coef}_s{seed}",
        "k1": 2,
        "k2": 1,
        "n_experts": 4,
        "top_k": 2,
        "residual_scale": 1.0,
        "numerical_status": "ok",
        "protocol": {
            "lr": 1e-3,
            "batch_size": 32,
            "d_model": 64,
            "n_layers": 2,
            "k1": 2,
            "k2": 1,
            "loop_depth": 2,
            "balance_coef": balance_coef,
        },
    }


if __name__ == "__main__":
    unittest.main()
