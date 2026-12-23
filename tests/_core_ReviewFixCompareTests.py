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


def _neural_config(mode: str = "A", seed: int = 7) -> dict:
    return {"config": {"mode": mode}, "args": {"seed": seed}}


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
        for metric in ("val_loss", "val_loss_at_matched_flops"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analysis = experiment.print_comparison_analysis(
                    rows, factors=["mode", "balance_coef"], metric=metric
                )
            self.assertTrue(analysis["ablation_component_verdicts"]["applicable"])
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
