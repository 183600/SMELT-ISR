"""2026-12 代码审查定位缺陷的回归测试（对比/分析链路批次）。

覆盖本轮代码审查确认并修复的缺陷，防止同类问题回归：

- 对比行构建：过期失败标记不再把已完成运行强制判成失败、
  确定性统计基线的数值完整性口径；
- 消融判定：等计算量指标下不再被 FLOPs 对齐条目阻塞；
- 盲分析：预注册对照基线与协议里的模式名不再泄露真实标签；
- 报告输出：ngram 基线调参口径不一致不再打印无条件 OK、
  混杂单因子对比不再显示「None→None」；
- 设计就绪/数据质量评分/预算设计中从未被使用的计算结果；
- 日志消息：被抑制的异常重新说明「在做什么、被跳过、捕获到什么」。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import datetime
import io
import json
import os
import tempfile
import unittest
import contextlib
from pathlib import Path

from tests._core_support import *

from tests._core_support import _load_experiment
from exp.analysis.blinding import apply_blind_analysis

experiment = _load_experiment()

# 固定的参考时刻（epoch 秒）：标记与 final 记录的时间戳都由它派生。
_T0 = 1_700_000_000.0


def _utc_iso(offset_seconds: float) -> str:
    moment = datetime.datetime.fromtimestamp(_T0 + offset_seconds, datetime.timezone.utc)
    return moment.isoformat()


def _write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _sweep_failure_marker(**overrides) -> dict:
    """套件父进程写进子运行目录的失败标记（_write_sweep_failure 的字段）。"""
    marker = {
        "schema": "smelt-isr/sweep-failure/v1",
        "status": "failed",
        "label": "A_seed7",
        "mode": "A",
        "seed": 7,
        "balance_coef": 0.01,
        "returncode": 137,
        "failure_stage": "child_process",
        "failure_reason": "child_exit_nonzero",
        "config_written": True,
        "finished_utc": _utc_iso(0.0),
    }
    marker.update(overrides)
    return marker


def _final_record(mode: str = "A", **overrides) -> dict:
    """训练进程正常结束时写出的 final 记录（数值完整性字段齐全）。"""
    record = {
        "step": "final",
        "val_loss": 2.0,
        "val_token_accuracy": 0.5,
        "early_stopped": False,
        "trained_steps": 100,
        "optimizer_steps": 100,
        "selected_step": 100,
        "selected_model": "best_val",
        "nonfinite_events": 0,
        "numerical_stop": False,
        "numerical_polluted": False,
        "prior_numerical_stop": False,
        "numerical_integrity_ok": True,
        "seed": 7,
        "run_completed_utc": _utc_iso(600.0),
    }
    record.update(overrides)
    return record


def _write_run(
    root: Path,
    name: str,
    *,
    config: dict | None = None,
    records=(),
    marker: dict | None = None,
    mtimes: dict | None = None,
) -> Path:
    """写出一个最小运行目录；``mtimes`` 把指定文件改到固定修改时间。"""
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if records:
        _write_jsonl(run_dir / "metrics.jsonl", records)
    if marker is not None:
        (run_dir / "sweep_failure.json").write_text(json.dumps(marker), encoding="utf-8")
    for filename, offset in (mtimes or {}).items():
        os.utime(run_dir / filename, (_T0 + offset, _T0 + offset))
    return run_dir


# [baseline] 小节对 ngram 统计基线调参口径的两种结论文字（前缀）。
_NGRAM_TUNED_OK = "OK：统计基线在 val 上做过 阶数 × 平滑系数 网格调优"
_NGRAM_TUNED_WARN = "[warn] 统计基线在 val 上做过 阶数 × 平滑系数 网格调优"


def _neural_config(mode: str = "A", seed: int = 7) -> dict:
    # blind_analysis_plan 从 args.mode 读模式名，compare_runs 从
    # config.mode 读；两者都写上才是真实的 config.json 形态。
    return {"config": {"mode": mode}, "args": {"seed": seed, "mode": mode}}


class ReviewFixCompareTests(unittest.TestCase):
    """2026-12 代码审查确认缺陷的回归测试（对比/分析链路）。"""

    def _row(self, **kwargs) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(Path(tmp), "A_seed7", **kwargs)
            return experiment.compare_runs([str(run_dir)])[0]

    def test_final_record_after_marker_restores_completed_run(self):
        # 标记写于崩溃时刻；final 记录晚 10 分钟完成：运行已完成，
        # 数值状态只由 final 记录决定，不再被标记强制成 failed。
        row = self._row(
            config=_neural_config(), marker=_sweep_failure_marker(), records=[_final_record()]
        )
        self.assertEqual(row["execution_status"], "completed")
        self.assertTrue(row["stale_sweep_failure"])
        self.assertNotIn("execution_returncode", row)
        self.assertNotIn("execution_failure_reason", row)
        self.assertEqual(row["numerical_status"], "ok")
        self.assertIs(row["numerical_integrity_ok"], True)
        self.assertEqual(row["val_loss"], 2.0)
        # 标记原文保留供审计，身份字段仍来自 config.json。
        self.assertEqual(row["sweep_failure"]["returncode"], 137)
        self.assertEqual(row["mode"], "A")
        self.assertEqual(row["seed"], 7)

    def test_final_record_before_marker_stays_failed(self):
        # 写完 final 之后进程才崩溃：标记晚于完成记录，必须保持权威。
        row = self._row(
            config=_neural_config(),
            marker=_sweep_failure_marker(finished_utc=_utc_iso(900.0)),
            records=[_final_record(run_completed_utc=_utc_iso(600.0))],
        )
        self.assertEqual(row["execution_status"], "failed")
        self.assertEqual(row["execution_returncode"], 137)
        self.assertEqual(row["execution_failure_reason"], "child_exit_nonzero")
        self.assertNotIn("stale_sweep_failure", row)
        self.assertEqual(row["numerical_status"], "failed")
        self.assertIs(row["numerical_integrity_ok"], False)

    def test_marker_without_final_record_stays_failed(self):
        # 与 DesignPreparationTestsPart2 的既有断言同一场景：只有
        # 标记、没有 final 记录时绝不能被当成完成。
        row = self._row(marker=_sweep_failure_marker())
        self.assertEqual(row["execution_status"], "failed")
        self.assertEqual(row["numerical_status"], "failed")

    def test_numerical_failure_after_marker_is_not_laundered(self):
        # 续跑成功完成但记录了数值失败：标记过期不等于运行可用，
        # 数值失败仍由 final 记录判定并排除出聚合。
        row = self._row(
            config=_neural_config(),
            marker=_sweep_failure_marker(),
            records=[
                _final_record(
                    numerical_stop=True,
                    nonfinite_events=3,
                    numerical_integrity_ok=False,
                )
            ],
        )
        self.assertEqual(row["execution_status"], "completed")
        self.assertTrue(row["stale_sweep_failure"])
        self.assertEqual(row["numerical_status"], "failed")
        self.assertIs(row["numerical_integrity_ok"], False)

    def test_missing_timestamps_fall_back_to_file_modification_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = _sweep_failure_marker()
            del marker["finished_utc"]
            final = _final_record()
            del final["run_completed_utc"]
            late = _write_run(
                root,
                "late",
                config=_neural_config(),
                records=[final],
                marker=marker,
                mtimes={"sweep_failure.json": 0.0, "metrics.jsonl": 3000.0},
            )
            early = _write_run(
                root,
                "early",
                config=_neural_config(),
                records=[final],
                marker=marker,
                mtimes={"sweep_failure.json": 3000.0, "metrics.jsonl": 0.0},
            )
            rows = {row["run"]: row for row in experiment.compare_runs([str(late), str(early)])}
        self.assertEqual(rows["late"]["execution_status"], "completed")
        self.assertTrue(rows["late"]["stale_sweep_failure"])
        self.assertEqual(rows["early"]["execution_status"], "failed")
        self.assertEqual(rows["early"]["numerical_status"], "failed")

    def test_copied_directory_does_not_invalidate_marker(self):
        # 目录被整体复制/解包时全部文件的修改时间在毫秒内被重置
        # 成同一时刻：这样的「更晚」不能推翻失败标记。
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(
                Path(tmp),
                "A_seed7",
                config=_neural_config(),
                records=[
                    {
                        key: value
                        for key, value in _final_record().items()
                        if key != "run_completed_utc"
                    }
                ],
                marker={
                    key: value
                    for key, value in _sweep_failure_marker().items()
                    if key != "finished_utc"
                },
                mtimes={"sweep_failure.json": 0.0, "metrics.jsonl": 0.002},
            )
            row = experiment.compare_runs([str(run_dir)])[0]
        self.assertEqual(row["execution_status"], "failed")
        self.assertEqual(row["numerical_status"], "failed")

    def test_statistical_baseline_final_record_also_supersedes_marker(self):
        # ngram 的 final 记录同样带 run_completed_utc（无优化器字段）。
        final = {
            "step": "final",
            "model": "ngram",
            "deterministic": True,
            "seed": 3,
            "val_loss": 2.5,
            "run_completed_utc": _utc_iso(1200.0),
        }
        config = {
            "config": {"mode": "ngram"},
            "args": {"seed": 3},
        }
        row = self._row(
            config=config,
            marker=_sweep_failure_marker(mode="ngram", seed=3),
            records=[final],
        )
        self.assertEqual(row["execution_status"], "completed")
        self.assertTrue(row["stale_sweep_failure"])
        self.assertNotEqual(row["numerical_status"], "failed")

    def test_failure_rate_report_names_runs_with_stale_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            completed = _write_run(
                root,
                "A_seed7",
                config=_neural_config(),
                marker=_sweep_failure_marker(),
                records=[_final_record()],
            )
            failed = _write_run(
                root,
                "A_seed8",
                config=_neural_config(seed=8),
                marker=_sweep_failure_marker(seed=8),
            )
            rows = experiment.compare_runs([str(completed), str(failed)])
        report = experiment.failure_rate_report(rows)
        self.assertEqual(report["stale_failure_markers"], ["A_seed7"])
        self.assertIn("A_seed7", report["stale_failure_advisory"])
        arm = report["arms"][0]
        self.assertEqual(arm["planned_runs"], 2)
        self.assertEqual(arm["failed_runs"], 1)
        self.assertEqual(arm["failed_run_names"], ["A_seed8"])
        self.assertEqual(arm["success_runs"], 1)

    def test_stale_marker_without_stale_runs_adds_no_advisory(self):
        report = experiment.failure_rate_report(
            [{"run": "a", "mode": "A", "numerical_status": "ok"}]
        )
        self.assertEqual(report["stale_failure_markers"], [])
        self.assertIsNone(report["stale_failure_advisory"])

    def test_compare_report_prints_stale_marker_advisory(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(
                Path(tmp),
                "A_seed7",
                config=_neural_config(),
                marker=_sweep_failure_marker(),
                records=[_final_record()],
            )
            rows = experiment.compare_runs([str(run_dir)])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis = experiment.print_comparison_analysis(rows, factors=["mode"])
        text = output.getvalue()
        self.assertIn("[stale-failure-marker]", text)
        self.assertIn("A_seed7", text)
        self.assertIn("sweep_failure.json", text)
        self.assertEqual(analysis["failure_rates"]["stale_failure_markers"], ["A_seed7"])
        # 已完成的运行不再被列进数值失败名单。
        self.assertEqual(analysis["numerical_failures"]["failed"], [])

    # ---- 等计算量指标下的 FLOPs 对齐阻塞 ----

    def _supported_factorial(self, metric: str) -> dict:
        def effect(name):
            # 均衡损失主效应的「改善」方向与 loss 相反：该效应度量
            # 的是开启均衡后的损失，变差才支持「均衡损失存在」。
            return {
                "effect_name": name,
                "delayed_mode": "A",
                "claim": "supports_component",
                "mean_effect": 0.2 if name.startswith("balance_loss") else -0.2,
                "p_value_holm": 0.01,
                "significant": True,
                "equivalent": False,
                "n_pairs": 6,
                "fragility": {"verdict": "stable"},
                "attrition_bounds": {"verdict": "complete_cases"},
            }

        return {
            "applicable": True,
            "metric": metric,
            "effects": [
                effect("delayed_merge_main"),
                effect("delayed_merge_at_balance_off"),
                effect("delayed_merge_at_balance_on"),
                effect("balance_loss_main"),
                effect("balance_loss_at_local_base"),
                effect("balance_loss_at_delayed_merge"),
            ],
            "incomplete_designs": [],
            "confounded_designs": [],
            "controlled_variables_ok": True,
        }

    def _parity_coverage(self, **extra) -> dict:
        coverage = {
            "expected_delayed_modes": ["A"],
            "project_delayed_modes": ["A"],
            "common_step_sensitivity": {"applicable": False},
        }
        coverage.update(extra)
        return coverage

    def _unmatched_parity(self, field: str) -> dict:
        return {
            "delayed_mode": "A",
            "field": field,
            "baseline_value": 1.0e9,
            "variant_value": 2.0e9,
            "ratio": 2.0,
            "matched": False,
        }

    def test_unmatched_flops_blocks_component_verdict_on_val_loss(self):
        # 普通 val_loss 上 FLOPs 倍率未对齐：差异混入计算量，必须阻塞。
        verdicts = experiment.ablation_component_verdicts(
            self._supported_factorial("val_loss"),
            self._parity_coverage(compute_parity=[self._unmatched_parity("flops_per_forward")]),
        )
        self.assertIn("A 与 local_base 的 flops_per_forward 不匹配（2.00×）", verdicts["blockers"])
        self.assertFalse(verdicts["all_components_supported"])

    def test_unmatched_flops_does_not_block_compute_matched_metric(self):
        # val_loss_at_matched_flops 已在共同计算量处取值：同一个
        # 未匹配的 FLOPs 记录不能继续阻塞组件级联合判定。
        verdicts = experiment.ablation_component_verdicts(
            self._supported_factorial("val_loss_at_matched_flops"),
            self._parity_coverage(compute_parity=[self._unmatched_parity("flops_per_forward")]),
        )
        self.assertEqual(verdicts["blockers"], [])
        self.assertEqual(
            verdicts["statuses"],
            {"delayed_merge_A": "supported", "balance_loss": "supported"},
        )
        # 没有 mechanism 时不会全绿（机制对照是独立阻塞）；这里
        # 只核对 FLOPs 条目不再是阻塞，且带机制对照时可以全绿。
        mechanism = {
            "applicable": True,
            "family_size": 2,
            "schemes": {
                "A": {
                    "delayed_mode": "A",
                    "control_mode": "local_base_k2",
                    "status": "supported",
                    "reason": "A 相对机制对照 local_base_k2 的单因素对比显著改善",
                    "contrasts": [],
                    "n_contrasts": 2,
                }
            },
            "advisories": [],
        }
        full = experiment.ablation_component_verdicts(
            self._supported_factorial("val_loss_at_matched_flops"),
            self._parity_coverage(compute_parity=[self._unmatched_parity("flops_per_forward")]),
            mechanism=mechanism,
        )
        self.assertEqual(full["blockers"], [])
        self.assertTrue(full["all_components_supported"])

    def test_capacity_parity_still_blocks_compute_matched_metric(self):
        # 等计算量不等于等容量：参数量倍率未对齐时仍然阻塞。
        verdicts = experiment.ablation_component_verdicts(
            self._supported_factorial("val_loss_at_matched_flops"),
            self._parity_coverage(
                compute_parity=[self._unmatched_parity("flops_per_forward")],
                capacity_parity=[self._unmatched_parity("n_params")],
            ),
        )
        self.assertEqual(
            verdicts["blockers"],
            ["A 与 local_base 的参数量不匹配（2.00×）"],
        )
        self.assertFalse(verdicts["all_components_supported"])

    def test_compute_parity_fallback_on_params_still_blocks_compute_matched_metric(self):
        # 缺 FLOPs 记录时 compute_parity 按 n_params 回退：这是
        # 容量对齐问题，等计算量指标消除不了。
        verdicts = experiment.ablation_component_verdicts(
            self._supported_factorial("val_loss_at_matched_flops"),
            self._parity_coverage(compute_parity=[self._unmatched_parity("n_params")]),
        )
        self.assertEqual(verdicts["blockers"], ["A 与 local_base 的 n_params 不匹配（2.00×）"])

    def test_compare_report_verdicts_follow_metric_for_flops_parity(self):
        # 端到端：同一批 FLOPs 不同的运行，[ablation-verdict] 只在
        # 非等计算量指标上列出 FLOPs 不匹配的阻塞。
        rows = []
        for mode, loss, flops in (("local_base", 3.0, 1.0e9), ("A", 2.5, 2.0e9)):
            for balance in (0.0, 0.01):
                for seed in (41, 42, 43, 44):
                    rows.append(
                        {
                            "run": f"{mode}_{balance}_{seed}",
                            "mode": mode,
                            "balance_coef": balance,
                            "seed": seed,
                            "val_loss": loss + 0.001 * seed,
                            "val_loss_at_matched_flops": loss + 0.002 * seed,
                            "flops_per_forward": flops,
                            "n_params": 1.0e6,
                            "numerical_status": "ok",
                        }
                    )
        blockers = {}
        ablation_lines = {}
        for metric in ("val_loss", "val_loss_at_matched_flops"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analysis = experiment.print_comparison_analysis(
                    rows, factors=["mode", "balance_coef"], metric=metric
                )
            self.assertTrue(analysis["ablation_component_verdicts"]["applicable"])
            ablation = output.getvalue().split("[ablation]")[1].split("[ablation-verdict]")[0]
            ablation_lines[metric] = ablation
            # [ablation] 小节与阻塞判定同一口径：等计算量指标下
            # 不再把未匹配的 FLOPs 记录印成「请用 … 复核」的混杂。
            if metric == "val_loss":
                self.assertIn("[confounded] 计算量不匹配: A 的 flops_per_forward", ablation)
                self.assertNotIn("已由等计算量指标对齐", ablation)
            else:
                self.assertNotIn("[confounded] 计算量不匹配", ablation)
                self.assertIn(
                    "[note] 计算量不匹配（已由等计算量指标对齐）: A 的 flops_per_forward",
                    ablation,
                )
            blockers[metric] = [
                blocker
                for blocker in analysis["ablation_component_verdicts"]["blockers"]
                if "flops_per_forward" in blocker
            ]
            self.assertEqual(
                "[blocked] A 与 local_base 的 flops_per_forward 不匹配" in output.getvalue(),
                metric == "val_loss",
            )
        self.assertEqual(len(blockers["val_loss"]), 1)
        self.assertEqual(blockers["val_loss_at_matched_flops"], [])

    # ---- 盲分析下的预注册对照基线 / 协议模式名 ----

    def _blinded_rows(self, specs, factors=("mode",)):
        """按 specs=[(name, mode, baseline)] 写运行目录并走与 --compare 相同的盲化路径。

        返回 ``(rows, blinded, analysis, output)``：原始行、盲化后的行、
        ``print_comparison_analysis`` 的结构化结果与捕获的打印输出。
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for name, mode, baseline in specs:
                seed = int(name.rsplit("_s", 1)[1])
                run_dir = _write_run(
                    root,
                    name,
                    config={
                        **_neural_config(mode, seed),
                        "comparison_protocol": {
                            "mode": mode,
                            "mechanism_control_mode": "local_base_k2",
                        },
                        "hypothesis_preregistration": {
                            "primary_metric": "val_loss",
                            "direction": "lower",
                            "baseline": baseline,
                        },
                    },
                    records=[
                        _final_record(
                            val_loss=3.0 if mode == "A" else 3.5,
                            seed=seed,
                        )
                    ],
                )
                paths.append(str(run_dir))
            mapping_path = root / "mapping.json"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.blind_analysis_plan(paths, mapping_path)
            rows = experiment.compare_runs(paths)
            blinded = apply_blind_analysis(rows, mapping_path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analysis = experiment.print_comparison_analysis(
                    blinded, factors=list(factors), metric="val_loss"
                )
        return rows, blinded, analysis, output.getvalue()

    def test_preregistered_baseline_is_blinded_to_its_mode_label(self):
        specs = [
            ("A_s1", "A", "local_base"),
            ("A_s2", "A", "local_base"),
            ("L_s1", "local_base", "local_base"),
            ("L_s2", "local_base", "local_base"),
        ]
        rows, blinded, analysis, text = self._blinded_rows(specs)
        blind_by_mode = {row["mode"]: row["mode"] for row in blinded}
        baseline_label = {row["hypothesis_baseline"] for row in blinded}
        self.assertEqual(len(baseline_label), 1)
        baseline_label = baseline_label.pop()
        self.assertNotEqual(baseline_label, "local_base")
        self.assertTrue(baseline_label.startswith("mode_"))
        # 就是 local_base 各行得到的盲模式标签。
        local_runs = {row["run"] for row in blinded if row["val_loss"] == 3.5}
        self.assertEqual(
            {row["mode"] for row in blinded if row["run"] in local_runs},
            {baseline_label},
        )
        self.assertNotEqual(baseline_label, next(iter(blind_by_mode)))
        for row, original in zip(blinded, rows, strict=True):
            self.assertEqual(row["protocol"]["mode"], row["mode"])
            self.assertNotEqual(row["protocol"]["mechanism_control_mode"], "local_base_k2")
            # 原始行及其嵌套协议没有被改动。
            self.assertEqual(original["hypothesis_baseline"], "local_base")
            self.assertEqual(original["protocol"]["mode"], original["mode"])
        # 报告里只剩盲标签，且相对预注册基线的直接对比可以建立。
        for line in text.splitlines():
            if "预注册" in line or "基线" in line:
                self.assertNotIn("local_base", line)
        self.assertEqual(analysis["baseline_preregistration"]["declared_modes"], [baseline_label])
        self.assertTrue(analysis["baseline_preregistration"]["ok"])
        self.assertTrue(analysis["reference_contrasts"])
        for contrast in analysis["reference_contrasts"]:
            # 对比两端都是实验单元标签（盲模式名的 factor=value 形式）。
            self.assertEqual(contrast["baseline"], f"mode={baseline_label}")
            self.assertTrue(str(contrast["variant"]).startswith("mode=mode_"))

    def test_baseline_preregistered_as_variant_mode_is_blinded(self):
        # 训练前用 --hypothesis-baseline A 预注册对照：分析期自动
        # 采用的基线是 A 的盲标签，而不是明文 A。
        specs = [
            ("A_s1", "A", "A"),
            ("A_s2", "A", "A"),
            ("L_s1", "local_base", "A"),
            ("L_s2", "local_base", "A"),
        ]
        _rows, blinded, analysis, text = self._blinded_rows(specs)
        variant_label = blinded[0]["mode"]
        self.assertEqual({row["hypothesis_baseline"] for row in blinded}, {variant_label})
        self.assertEqual(analysis["baseline_preregistration"]["baseline_mode"], variant_label)
        self.assertNotIn("预注册对照基线: A\n", text)
        for line in text.splitlines():
            if "预注册" in line or "基线" in line:
                self.assertNotRegex(line, r"(?<![A-Za-z0-9_])A(?![A-Za-z0-9_|])")

    def test_narrowed_factors_do_not_leak_protocol_mode(self):
        specs = [
            ("A_s1", "A", "local_base"),
            ("A_s2", "A", "local_base"),
            ("L_s1", "local_base", "local_base"),
            ("L_s2", "local_base", "local_base"),
        ]
        _rows, blinded, _analysis, text = self._blinded_rows(specs, factors=("seed",))
        # mode 退化为受控变量：违规行逐个运行打印协议里的模式值，
        # 必须全部是盲标签，否则 run_00x=A 直接完成解盲。
        self.assertIn("[violation] mode: ", text)
        violation_lines = [
            line for line in text.splitlines() if line.startswith("  [violation] mode:")
        ]
        self.assertEqual(len(violation_lines), 1)
        self.assertNotIn("local_base", violation_lines[0])
        self.assertEqual(violation_lines[0].count("mode_"), len(blinded))

    def test_baseline_outside_mapping_gets_pseudonymous_label(self):
        # 预注册的基线不在本次对比集合里（它的运行没加入 --compare）：
        # 不能保留明文，也不能让两个不同的未映射基线折叠成同一个
        # 标签而掩盖「各运行预注册的对照基线不一致」。
        specs = [
            ("A_s1", "A", "local_base_k2"),
            ("L_s1", "local_base", "B_early"),
        ]
        rows, blinded, _analysis, text = self._blinded_rows(specs)
        labels = sorted({row["hypothesis_baseline"] for row in blinded})
        self.assertEqual(len(labels), 2)
        for label in labels:
            self.assertTrue(label.startswith("mode_"), label)
        self.assertNotIn("local_base_k2", text)
        self.assertNotIn("B_early", text)
        report = experiment.resolve_preregistered_baseline(blinded, None)
        unblinded = experiment.resolve_preregistered_baseline(rows, None)
        self.assertEqual(report["consistent"], unblinded["consistent"])
        self.assertIs(report["ok"], False)
        self.assertEqual(report["declared_modes"], labels)

    def test_unmapped_baseline_without_salt_uses_neutral_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_run(
                root,
                "A_s1",
                config={
                    **_neural_config("A", 1),
                    "hypothesis_preregistration": {"baseline": "local_base_k2"},
                },
                records=[_final_record(seed=1)],
            )
            mapping_path = root / "mapping.json"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.blind_analysis_plan([str(run_dir)], mapping_path)
            payload = json.loads(mapping_path.read_text(encoding="utf-8"))
            del payload["salt"]
            payload["file_sha256"] = experiment._blinding_mapping_digest(payload)
            mapping_path.write_text(json.dumps(payload), encoding="utf-8")
            row = experiment.compare_runs([str(run_dir)])[0]
            blinded = apply_blind_analysis([row], mapping_path)
        self.assertEqual(blinded[0]["hypothesis_baseline"], "mode_unmapped")
        self.assertEqual(row["hypothesis_baseline"], "local_base_k2")

    # ---- [baseline] 小节对 ngram 统计基线的调参口径 ----

    def _ngram_row(self, tuning_metric: str = "val_loss") -> dict:
        return {
            "run": "ngram_seed1",
            "mode": "ngram",
            "seed": 1,
            "deterministic": True,
            "val_loss": 2.5,
            "val_token_accuracy": 0.4,
            "ngram_tuning_metric": tuning_metric,
            "numerical_status": "ok",
        }

    def _baseline_section(self, rows, metric: str) -> tuple:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis = experiment.print_comparison_analysis(
                rows, baseline_mode="ngram", metric=metric
            )
        text = output.getvalue()
        return analysis, text.split("[baseline]")[1].split("[tuning-seeds]")[0]

    def test_ngram_baseline_ok_when_tuned_on_comparison_metric(self):
        analysis, section = self._baseline_section([self._ngram_row()], "val_loss")
        self.assertTrue(analysis["baseline_adequacy"]["tuned"])
        self.assertIn(_NGRAM_TUNED_OK, section)
        self.assertNotIn("[warn] 统计基线", section)

    def test_ngram_baseline_tuning_metric_mismatch_is_not_reported_as_ok(self):
        # (order, alpha) 在 val_loss 上选优，判定指标却是
        # val_token_accuracy：不能打印「简单基线已充分调参」。
        analysis, section = self._baseline_section([self._ngram_row()], "val_token_accuracy")
        self.assertFalse(analysis["baseline_adequacy"]["tuned"])
        self.assertEqual(len(analysis["baseline_adequacy"]["ngram_tuning_metric_mismatch"]), 1)
        self.assertNotIn(_NGRAM_TUNED_OK, section)
        self.assertIn(_NGRAM_TUNED_WARN, section)
        self.assertIn("--ngram-tuning-metric val_token_accuracy --statistical-baseline", section)

    def test_ngram_baseline_verdict_through_compare_runs(self):
        # 经 compare_runs 的真实行：config.json 的 ngram_tuning_metric
        # 进入对比行，[baseline] 的结论随判定指标改变。
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(
                Path(tmp),
                "ngram_seed1",
                config={
                    "config": {"mode": "ngram", "ngram_tuning_metric": "val_loss"},
                    "args": {"seed": 1, "mode": "ngram"},
                    "deterministic": True,
                },
                records=[
                    {
                        "step": "final",
                        "model": "ngram",
                        "deterministic": True,
                        "seed": 1,
                        "val_loss": 2.5,
                        "val_token_accuracy": 0.4,
                        "run_completed_utc": _utc_iso(0.0),
                    }
                ],
            )
            rows = experiment.compare_runs([str(run_dir)])
        self.assertEqual(rows[0]["ngram_tuning_metric"], "val_loss")
        _analysis, matched = self._baseline_section(rows, "val_loss")
        _analysis, mismatched = self._baseline_section(rows, "val_token_accuracy")
        self.assertIn(_NGRAM_TUNED_OK, matched)
        self.assertNotIn(_NGRAM_TUNED_OK, mismatched)
        self.assertIn(_NGRAM_TUNED_WARN, mismatched)

    def test_ngram_baseline_without_usable_rows_prints_no_tuning_ok(self):
        # 统计基线运行全部数值失败：没有可用结果就不能说「已充分
        # 调参」，结论由 [straw-man] 给出。
        row = {**self._ngram_row(), "numerical_status": "failed"}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis = experiment.print_comparison_analysis(
                [row], baseline_mode="ngram", metric="val_loss"
            )
        section = output.getvalue().split("[baseline]")[1].split("[tuning-seeds]")[0]
        self.assertFalse(analysis["baseline_adequacy"]["ok"])
        self.assertNotIn(_NGRAM_TUNED_OK, section)
        self.assertIn("[straw-man]", section)

    # ---- 确定性统计基线的数值完整性口径 ----

    def _integrity_run(self, root: Path, name: str, *, deterministic: bool = False, **final):
        """写出一个带 final 记录的运行；``final`` 里不放完整性字段即为旧记录。"""
        config = {"config": {"mode": "ngram" if deterministic else "A"}, "args": {"seed": 1}}
        if deterministic:
            config["deterministic"] = True
        return _write_run(root, name, config=config, records=[{"step": "final", **final}])

    def _integrity_rows(self) -> list:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ngram = self._integrity_run(
                root, "ngram_seed1", deterministic=True, val_loss=2.5, model="ngram"
            )
            neural = self._integrity_run(
                root,
                "A_seed1",
                val_loss=3.0,
                numerical_integrity_ok=True,
                nonfinite_events=0,
                numerical_stop=False,
                numerical_polluted=False,
                prior_numerical_stop=False,
            )
            # 旧版本训练运行：final 记录没有完整性字段。
            old = self._integrity_run(root, "old_seed1", val_loss=3.1)
            return experiment.compare_runs([str(path) for path in (ngram, neural, old)])

    def test_deterministic_baseline_integrity_is_ok_but_marked_not_applicable(self):
        ngram, neural, old = self._integrity_rows()
        self.assertEqual(ngram["numerical_status"], "ok")
        self.assertIs(ngram["numerical_integrity_ok"], True)
        # 显式标记：没有做过训练期数值检查，不能读成「也检查过」。
        self.assertIs(ngram["numerical_integrity_applicable"], False)
        # 有训练循环的运行口径不变：有记录为 ok，旧运行缺记录为 unknown。
        self.assertEqual(neural["numerical_status"], "ok")
        self.assertIs(neural["numerical_integrity_applicable"], True)
        self.assertEqual(old["numerical_status"], "unknown")
        self.assertIsNone(old["numerical_integrity_ok"])
        self.assertIs(old["numerical_integrity_applicable"], True)

    def test_other_deterministic_runs_without_training_loop_follow_the_same_rule(self):
        # config.json 的 deterministic=true 是通用声明（未来其它确定性
        # 基线也用它），不依赖模式名是不是 ngram。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_run(
                root,
                "uniform_seed1",
                config={
                    "config": {"mode": "uniform"},
                    "args": {"seed": 1, "mode": "uniform"},
                    "deterministic": True,
                },
                records=[{"step": "final", "val_loss": 4.0}],
            )
            row = experiment.compare_runs([str(run_dir)])[0]
        self.assertEqual(row["numerical_status"], "ok")
        self.assertIs(row["numerical_integrity_applicable"], False)

    def test_deterministic_baseline_without_final_record_stays_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(
                Path(tmp),
                "ngram_seed1",
                config={
                    "config": {"mode": "ngram"},
                    "args": {"seed": 1, "mode": "ngram"},
                    "deterministic": True,
                },
            )
            row = experiment.compare_runs([str(run_dir)])[0]
        self.assertEqual(row["numerical_status"], "unknown")
        self.assertIsNone(row["numerical_integrity_ok"])
        self.assertIs(row["numerical_integrity_applicable"], True)

    def test_failure_rate_counts_deterministic_baseline_as_success(self):
        rows = self._integrity_rows()
        arms = {arm["mode"]: arm for arm in experiment.failure_rate_report(rows)["arms"]}
        self.assertEqual(arms["ngram"]["unknown_runs"], 0)
        self.assertEqual(arms["ngram"]["failed_runs"], 0)
        self.assertEqual(arms["ngram"]["success_runs"], 1)
        self.assertEqual(arms["A"]["unknown_runs"], 1)
        self.assertEqual(arms["A"]["success_runs"], 1)

    def test_numerical_failure_report_does_not_call_baseline_an_old_run(self):
        report = experiment.numerical_failure_report(self._integrity_rows())
        self.assertEqual(report["unknown"], ["old_seed1"])
        self.assertEqual(report["not_applicable"], ["ngram_seed1"])
        self.assertEqual(report["failed"], [])

    def test_compare_report_numerical_section_explains_deterministic_baseline(self):
        rows = self._integrity_rows()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis = experiment.print_comparison_analysis(rows, factors=["mode"])
        numerical = output.getvalue().split("[numerical]")[1].split("[failure]")[0]
        self.assertNotIn("ngram_seed1", numerical.split("不适用")[0])
        self.assertIn(
            "确定性统计基线（无优化器与训练循环），训练期数值完整性检查不适用",
            numerical,
        )
        self.assertIn("ngram_seed1", numerical)
        self.assertEqual(analysis["numerical_failures"]["not_applicable"], ["ngram_seed1"])
        failure = output.getvalue().split("[failure]")[1].split("[hypothesis]")[0]
        self.assertIn("ngram: planned=1 failed=0 unknown=0 success=1", failure)

    # ---- 混杂单因子对比的标签渲染 ----

    def _confounded_analysis(self) -> tuple:
        """三个实验单元：C 与 A/B 同时差 mode 与 balance_coef（混杂配对）。"""
        rows = []
        for name, mode, lr, balance, loss in (
            ("m1", "A", 1e-3, 0.0, 3.0),
            ("m2", "B", 1e-3, 0.0, 3.1),
            ("m3", "C", 2e-3, 0.01, 3.2),
        ):
            for seed in (41, 42, 43):
                rows.append(
                    {
                        "run": f"{name}_s{seed}",
                        "mode": mode,
                        "seed": seed,
                        "val_loss": loss + 0.01 * seed,
                        "balance_coef": balance,
                        "protocol": {
                            "lr": lr,
                            "comparison_family": "neural",
                            "data_sha256": "sha-abc",
                        },
                    }
                )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis = experiment.print_comparison_analysis(
                rows, factors=["mode", "balance_coef"], metric="val_loss"
            )
        return analysis, output.getvalue()

    def test_markdown_renders_cell_labels_for_confounded_contrasts(self):
        analysis, console = self._confounded_analysis()
        confounded = [c for c in analysis["contrasts"] if c.get("confounded")]
        self.assertEqual(len(confounded), 2)
        # 生产方只带 cells：缺陷不在对比条目上补字段，而在展示层。
        self.assertTrue(all(c.get("baseline") is None for c in confounded))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison_analysis.json"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.write_comparison_report_file(path, analysis)
            markdown = path.with_suffix(".md").read_text(encoding="utf-8")
            registry_rows = [
                json.loads(line)
                for line in (path.parent / "null_results_registry.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
        table_rows = [
            line
            for line in markdown.splitlines()
            if line.startswith("| 单因子 ") and "confounded" in line
        ]
        self.assertEqual(len(table_rows), 2)
        for line in table_rows:
            self.assertNotIn("None", line)
            self.assertIn("mode=", line)
        self.assertIn(
            "| 单因子 mode=A, balance_coef=0→mode=C, balance_coef=0.01 | - | - | 混杂 |", markdown
        )
        self.assertIn(
            "| 单因子 mode=B, balance_coef=0→mode=C, balance_coef=0.01 | - | - | 混杂 |", markdown
        )
        # 零结果登记：摘要表与 jsonl 都写出两个实验单元的标签。
        for row in experiment._comparison_null_result_rows(analysis):
            self.assertNotIn("None", row["label"])
        self.assertIn("## 零结果显性登记", markdown)
        self.assertNotIn("None→None", markdown.split("## 零结果显性登记")[1])
        self.assertEqual(len(registry_rows), 3)
        labelled = {(row["baseline"], row["variant"]) for row in registry_rows}
        self.assertIn(("mode=A, balance_coef=0", "mode=C, balance_coef=0.01"), labelled)
        self.assertIn(("mode=B, balance_coef=0", "mode=C, balance_coef=0.01"), labelled)
        self.assertNotIn((None, None), labelled)
        # 控制台的 [null-result] 小节同样不再出现 None→None。
        console_null = console.split("[null-result]")[1].split("[cost-efficiency]")[0]
        self.assertNotIn("None→None", console_null)
        self.assertIn("mode=A, balance_coef=0→mode=C, balance_coef=0.01", console_null)

    def test_contrast_arm_labels_prefer_recorded_arms(self):
        tested = {"baseline": "smelt", "variant": "A", "cells": ["x", "y"]}
        self.assertEqual(
            experiment._contrast_arm_labels(tested),
            ("smelt", "A"),
        )
        self.assertEqual(
            experiment._contrast_arm_labels({"cells": ("m1", "m2")}),
            ("m1", "m2"),
        )
        # 既没有臂标签也没有 cells：保持原值，不伪造标签。
        self.assertEqual(experiment._contrast_arm_labels({"baseline": None}), (None, None))

    def test_verdict_entries_and_registry_name_confounded_pairs(self):
        # 裁决/效率条目、控制台 [verdict] 与零结果登记：混杂配对
        # 的两臂是实验单元标签（此前显示成 None→None），登记表的
        # reason 是 confounded——没有做过单因子检验，不是零结果。
        analysis, console = self._confounded_analysis()
        confounded = [c for c in analysis["contrasts"] if c.get("confounded")]
        expected = {tuple(c["cells"]) for c in confounded}
        # 裁决/效率条目由 build_result_analysis_extensions 合成（控制台
        # [verdict] / [cost-efficiency] 与 Markdown 的同一来源）。
        extensions = experiment.build_result_analysis_extensions(
            [],
            analysis["aggregates"],
            analysis["contrasts"],
            analysis["reference_contrasts"],
            "val_loss",
            ["mode", "balance_coef"],
        )
        verdict_rows = [
            entry
            for entry in extensions["result_verdicts"]["entries"]
            if entry.get("verdict") == "confounded"
        ]
        self.assertEqual(
            {(entry["baseline"], entry["variant"]) for entry in verdict_rows}, expected
        )
        for entry in verdict_rows:
            self.assertEqual(entry["verdict"], "confounded")
            self.assertEqual(entry["action"], "fix_protocol")
            self.assertIn("→", entry["label"])
            self.assertNotIn("None", entry["label"])
        cost_rows = [
            entry
            for entry in extensions["cost_efficiency"]
            if (entry.get("baseline"), entry.get("variant")) in expected
        ]
        self.assertEqual(len(cost_rows), len(expected))
        self.assertTrue(all("None" not in entry["label"] for entry in cost_rows))
        for section in ("[verdict]", "[cost-efficiency]", "[null-result]"):
            self.assertNotIn("None→None", console.split(section)[1], section)
        self.assertIn("[confounded] mode=A, balance_coef=0→mode=C, balance_coef=0.01", console)
        summary_rows = experiment._comparison_null_result_rows(analysis)
        summary_reasons = {row["label"]: row["reason"] for row in summary_rows}
        with tempfile.TemporaryDirectory() as tmp:
            experiment._write_null_results_registry(Path(tmp), analysis)
            registry_rows = [
                json.loads(line)
                for line in (Path(tmp) / "null_results_registry.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
        registry_reasons = {
            (row["baseline"], row["variant"]): row["reason"] for row in registry_rows
        }
        for cells in sorted(expected):
            label = f"{cells[0]}→{cells[1]}"
            self.assertEqual(summary_reasons[label], "confounded")
            self.assertEqual(registry_reasons[tuple(cells)], "confounded")
        # 检验过的对比不受影响：原因仍是 not_significant 一类。
        confounded_labels = {f"{cells[0]}→{cells[1]}" for cells in expected}
        tested = [row for row in summary_rows if row["label"] not in confounded_labels]
        self.assertTrue(tested)
        self.assertTrue(all(row["reason"] != "confounded" for row in tested))
        self.assertEqual(len(registry_rows), len(summary_rows))

    # ---- pareto_frontier_analysis 的重复定义 ----

    def test_pareto_frontier_analysis_is_defined_only_once(self):
        # part_020 曾有一份签名不同的死副本，靠 exec 顺序被 part_053
        # 覆盖才没有生效；同名定义只能存在一处，否则覆盖顺序一旦
        # 变化就会静默换掉 --compare 用的实现。
        import inspect

        import exp as exp_package

        part_dir = Path(exp_package.__file__).resolve().parent / "exp"
        definitions = [
            path.name
            for path in sorted(part_dir.glob("part_*.py"))
            if "def pareto_frontier_analysis(" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(definitions, ["part_053_pareto.py"])
        effective = exp_package.pareto_frontier_analysis
        self.assertEqual(Path(effective.__code__.co_filename).name, "part_053_pareto.py")
        self.assertIn("perf_metric", inspect.signature(effective).parameters)
        self.assertIn("cost_metric", inspect.signature(effective).parameters)
        self.assertIn("pareto_frontier_analysis", exp_package.__all__)

    # ---- 被抑制异常的日志消息 ----

    # 机械拆分遗留的占位日志：每个被吞掉的异常都必须说明「在做什么、
    # 什么被跳过/降级、捕获到了什么」。
    _LOG_MESSAGE_FILES = (
        "exp/part_019_diagnostics.py",
        "exp/part_036_checks.py",
        "exp/part_037_environment_probe.py",
        "exp/part_041_run_records.py",
        "exp/part_053_pareto.py",
        "exp/part_057_scaling_laws.py",
        "selfcheck/checks_002.py",
    )

    def _repo_root(self) -> Path:
        import exp as exp_package

        return Path(exp_package.__file__).resolve().parent

    def test_no_placeholder_suppressed_exception_messages(self):
        root = self._repo_root()
        for relative in self._LOG_MESSAGE_FILES:
            with self.subTest(file=relative):
                text = (root / relative).read_text(encoding="utf-8")
                self.assertNotIn("Suppressed exception", text)

    def test_proc_read_failures_log_what_degrades_with_the_error(self):
        import builtins

        import exp as exp_package

        real_open = builtins.open

        def fake_open(file, *args, **kwargs):
            if isinstance(file, str) and file.startswith("/proc/"):
                raise OSError("proc unreadable")
            return real_open(file, *args, **kwargs)

        with (
            mock.patch("builtins.open", side_effect=fake_open),
            self.assertLogs(level="WARNING") as logs,
        ):
            exp_package._process_peak_rss_mb()
            exp_package._cpu_model_name()
            exp_package._cpu_flags_digest()
        text = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 3)
        self.assertNotIn("Suppressed exception", text)
        self.assertIn("VmHWM", text)
        self.assertIn("CPU 型号", text)
        self.assertIn("CPU 指令集", text)
        self.assertEqual(text.count("proc unreadable"), 3)

    def test_report_side_output_failures_log_which_part_is_skipped(self):
        import exp as exp_package

        analysis = {"metric": "val_loss", "contrasts": []}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison_analysis.json"
            output = io.StringIO()
            with (
                mock.patch.object(
                    exp_package,
                    "write_comparison_report_markdown",
                    side_effect=OSError("disk full"),
                ),
                mock.patch.object(
                    exp_package,
                    "_write_null_results_registry",
                    side_effect=OSError("registry unwritable"),
                ),
                self.assertLogs(level="WARNING") as logs,
                contextlib.redirect_stdout(output),
            ):
                written = exp_package.write_comparison_report_file(path, analysis)
            self.assertTrue(written.is_file())
        text = "\n".join(logs.output)
        self.assertNotIn("Suppressed exception", text)
        self.assertIn("Markdown 摘要写入失败", text)
        self.assertIn("JSON 报告", text)
        self.assertIn("disk full", text)
        self.assertIn("零结果登记表", text)
        self.assertIn("registry unwritable", text)

    # ---- 从未使用的局部变量：能接线则接线，否则删除 ----

    def test_block_mask_build_failure_is_not_swallowed(self):
        # create_block_mask 失败时异常原样抛出（旧的 except 只是重抛）；
        # 退化到物化掩码只针对 flex_attention 不可导入的情形。
        import exp as exp_package

        mask = exp_package.SegmentAttentionMask(torch.zeros(1, 8, dtype=torch.int64))
        self.assertEqual(mask.path, "dense")
        try:
            from torch.nn.attention import flex_attention as flex_module
        except ImportError as error:
            self.skipTest(f"flex_attention 在本环境不可用: {error}")
        with (
            mock.patch.object(
                flex_module,
                "create_block_mask",
                side_effect=RuntimeError("flex unavailable"),
            ),
            self.assertRaisesRegex(RuntimeError, "flex unavailable"),
        ):
            mask._build_flex()
        self.assertEqual(mask.path, "dense")
        # 可用时在 CPU 上同样能构造 BlockMask。
        built = mask._build_flex()
        self.assertTrue(built)
        self.assertEqual(mask.path, "flex")
        self.assertIsNotNone(mask.block_mask)

    def test_sensitivity_report_records_base_values_of_perturbed_hyperparameters(self):
        import subprocess

        import exp as exp_package

        with tempfile.TemporaryDirectory() as tmp:
            base_config = {
                "out": tmp,
                "data": "corpus.txt",
                "mode": "A",
                "lr": 0.001,
                "batch_size": 4,
            }
            with mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 1)
            ):
                report = exp_package.run_sensitivity_analysis(
                    None,
                    base_config,
                    hyperparameters=["lr", "warmup_steps"],
                    perturbation_factors=[1.0],
                    n_seeds=1,
                )
        # 只保留本次扰动的超参数：base_config 里的数据/模式/输出目录
        # 不是超参数；缺失的超参数不伪造键。
        self.assertEqual(report["base_config"], {"lr": 0.001})
        self.assertEqual(report["hyperparameters"]["lr"]["sensitivity_class"], "insufficient_data")
        self.assertIn("warmup_steps not in base config", report["advisories"][0])

    def test_optional_accelerator_seeding_skips_failing_backend(self):
        # docstring 约定：可选后端不可用时跳过、不影响 CPU/CUDA 路径，
        # 返回值只列真正播种成功的后端。此前的 except 把异常原样重抛。
        import exp as exp_package

        class FailingBackend:
            def is_available(self):
                return True

            def manual_seed_all(self, seed):
                raise RuntimeError("xpu init failed")

            def manual_seed(self, seed):
                raise RuntimeError("mps init failed")

        class AvailableMps:
            @staticmethod
            def is_available():
                return True

        with (
            mock.patch.object(torch, "xpu", FailingBackend(), create=True),
            mock.patch.object(torch, "mps", FailingBackend(), create=True),
            mock.patch.object(torch.backends, "mps", AvailableMps, create=True),
            self.assertLogs(level="WARNING") as logs,
        ):
            seeded = exp_package._seed_optional_accelerators(7)
        text = "\n".join(logs.output)
        self.assertEqual(seeded, [])
        self.assertIn("XPU 后端随机源播种失败", text)
        self.assertIn("xpu init failed", text)
        self.assertIn("MPS 后端随机源播种失败", text)

        class WorkingBackend:
            def __init__(self):
                self.seeds = []

            def is_available(self):
                return True

            def manual_seed(self, seed):
                self.seeds.append(seed)

        working_mps = WorkingBackend()
        with (
            mock.patch.object(torch, "xpu", None, create=True),
            mock.patch.object(torch, "mps", working_mps, create=True),
            mock.patch.object(torch.backends, "mps", AvailableMps, create=True),
        ):
            self.assertEqual(exp_package._seed_optional_accelerators(7), ["mps"])
        self.assertEqual(working_mps.seeds, [7])

    def test_readiness_data_gate_fails_on_invalid_split_fractions(self):
        # 训练入口会拒绝的切分比例，就绪度预检不能给 pass。
        import argparse

        import exp as exp_package

        def namespace(**overrides):
            values = {"data": None, "val_fraction": 0.1, "test_fraction": 0.1}
            values.update(overrides)
            return argparse.Namespace(**values)

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_bytes(b"abcdef" * 500)
            cases = (
                ("val=0", {"val_fraction": 0.0}),
                ("val=1", {"val_fraction": 1.0}),
                ("test<0", {"test_fraction": -0.1}),
                ("test=1", {"test_fraction": 1.0}),
                ("sum>=1", {"val_fraction": 0.7, "test_fraction": 0.4}),
                ("nan", {"val_fraction": float("nan")}),
            )
            with mock.patch.object(
                exp_package, "data_protocol_cli_setup", return_value=(None, None)
            ):
                for label, overrides in cases:
                    with self.subTest(case=label):
                        args = namespace(data=str(corpus), **overrides)
                        gate = exp_package._readiness_data_gate(args, {})
                        self.assertEqual(gate["status"], "fail")
                        self.assertIn("--val-fraction", gate["summary"])
                valid = exp_package._readiness_data_gate(
                    namespace(data=str(corpus), val_fraction=0.7, test_fraction=0.2),
                    {},
                )
                zero_test = exp_package._readiness_data_gate(
                    namespace(data=str(corpus), val_fraction=0.1, test_fraction=0.0),
                    {},
                )
            self.assertEqual(valid["status"], "pass")
            self.assertEqual(zero_test["status"], "pass")

    def test_scorecard_counts_label_noise_violations_as_hard_gate(self):
        # hard_gate_violations 的文档口径是「泄露/标签噪声等硬门违规
        # 计数」：严格审计的 violations（含标签噪声）必须计入，
        # 泄露消息同时出现在两个列表时只计一次。
        import exp as exp_package

        def scorecard(**lists):
            report = {"violations": [], "leakage_violations": [], "evaluation_violations": []}
            report.update(lists)
            return exp_package.build_data_quality_scorecard(report)

        self.assertEqual(scorecard()["hard_gate_violations"], 0)
        label_noise = ["val: 检测到 3 个越界 token"]
        self.assertEqual(scorecard(violations=label_noise)["hard_gate_violations"], 1)
        leakage = ["train_val: 检测到 5 个重复窗口内容（跨 split 泄露风险）"]
        both = scorecard(violations=leakage, leakage_violations=leakage)
        self.assertEqual(both["hard_gate_violations"], 1)
        # 审计报告只填了 leakage_violations 时同样计入。
        self.assertEqual(scorecard(leakage_violations=leakage)["hard_gate_violations"], 1)
        # 泄露不重复计入泄露维度以外的标签噪声分：只影响计数。
        full = scorecard(
            violations=[*leakage, *label_noise],
            leakage_violations=leakage,
            evaluation_violations=["val: 2 个完全重复的评估群组"],
        )
        self.assertEqual(full["hard_gate_violations"], 3)
        self.assertFalse(full["overall_passed"])

    def test_gap_fill_plan_carries_low_replicate_cells(self):
        import exp as exp_package

        message = "A 与机制对照 local_base_k2 在 b=off 档的共同随机种子只有 1 个（< 3）"
        coverage = {
            "missing_cells": [],
            "low_replicate_cells": [message],
            "mechanism_missing_cells": [],
            "present_cells": [
                {"cell": "local_base/b=off", "n_runs": 2},
                {"cell": "A/b=off", "n_runs": 2},
                {"cell": "A/b=on", "n_runs": 2},
                {"cell": "local_base/b=on", "n_runs": 2},
            ],
            "seed_alignment": [
                {
                    "delayed_mode": "A",
                    "n_common_seeds": 2,
                    "aligned": True,
                    "common_seeds": [1, 2],
                    "per_cell_seed_counts": {
                        ("A", "off"): 2,
                        ("A", "on"): 2,
                        ("local_base", "off"): 2,
                        ("local_base", "on"): 2,
                    },
                }
            ],
            "expected_delayed_modes": ["A"],
        }
        plan = exp_package.ablation_gap_fill_plan(coverage, target_seeds=6, min_seeds=3)
        low = [item for item in plan["plan"] if item["kind"] == "low_replicate_cells"]
        self.assertEqual(len(low), 1)
        self.assertEqual(
            low[0]["cells"],
            ["A/off", "A/on", "local_base/off", "local_base/on"],
        )
        self.assertEqual(plan["n_seed_gaps"], 4)
        self.assertTrue(plan["fillable"])
        # 覆盖报告里没有逐格计数的「种子不足」提示不再丢失。
        self.assertIn(message, plan["advisories"])
        # 没有任何低复制信息时不产生该条目。
        coverage["low_replicate_cells"] = []
        coverage["seed_alignment"] = []
        empty = exp_package.ablation_gap_fill_plan(coverage)
        self.assertEqual(empty["plan"], [])
        self.assertEqual(empty["advisories"], [])
