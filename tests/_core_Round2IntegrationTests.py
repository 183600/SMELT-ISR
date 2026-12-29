"""Round 2 集成回归测试：元分析接线、数据血缘透传、多重宇宙、伪重复、轨迹与序贯边界。

覆盖本轮修复的 6 项集成缺陷：

- ``--meta-analysis`` / ``scripts/meta_sensitivity.py`` 的 Egger 真正由
  ``meta_analyze_contrasts`` 计算并进入报告/终端；``exp.format_meta_summary``
  与 ``exp.analysis.extensions.format_meta_summary`` 统一，且不再打印 ``None`` 行；
- ``probe_data_pipeline`` 透传 ``args``，使 ``config.json`` 的
  ``data_protocol_check.data_processing`` 与顶层 ``data_processing`` /
  ``data_audit.data_processing`` 的 provenance 一致；
- 多重宇宙指标轴用无量纲效应量构造 IQR 围栏，不再用原始 Δ 跨量纲比较；
- 伪重复 ``collapse_by_split`` 按 (mode, 切分) 折叠，缺关键指纹字段按保守口径
  记为不可验证；
- 轨迹逐种子报告不再输出结构性不可达的「首显著步/删失」，只保留描述统计；
- ``normalize_information_fractions([])`` 抛 ``ValueError`` 而非 ``IndexError``。
"""

from tests._core_support import *
from tests._core_support import _load_experiment

import contextlib
import hashlib
import io
import json
import random
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

from exp.analysis.pseudoreplication_detection import (
    collapse_by_split,
    detect_pseudoreplication,
)
from exp.analysis.sequential import normalize_information_fractions
from exp.analysis.trajectory_analysis import (
    _append_seed_diagnostics,
    _build_seed_reports,
)

experiment = _load_experiment()
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _meta_contrasts():
    """4 个有效研究 + 1 个混杂 + 1 个缺效应；Egger 只能使用 4 个有效研究。"""
    return [
        {"baseline": "A", "variant": "B1", "delta": -0.30, "se": 0.10},
        {"baseline": "A", "variant": "B2", "delta": -0.15, "se": 0.08},
        {"baseline": "A", "variant": "B3", "delta": -0.45, "se": 0.12},
        {"baseline": "A", "variant": "B4", "delta": -0.05, "se": 0.05},
        {"baseline": "A", "variant": "Bc", "delta": -0.20, "se": 0.10, "confounded": True},
        {"baseline": "A", "variant": "Bm", "se": 0.10},
    ]


def _compare_meta_rows():
    """3 个模式 × 5 个种子，种子斜率不同 → 对比有非零 SE，可做 Egger。"""
    rows = []
    for mode, offset, slope in (
        ("local_base", 0.0, 0.0),
        ("A", -0.30, 0.02),
        ("B", -0.15, -0.03),
    ):
        for seed in (41, 42, 43, 44, 45):
            rows.append(
                {
                    "run": f"{mode}{seed}",
                    "mode": mode,
                    "seed": seed,
                    "val_loss": 3.0 + offset + slope * (seed - 41) + 0.01 * seed,
                    "protocol": {
                        "comparison_family": "neural",
                        "data_sha256": "sha-abc",
                    },
                    "protocol_recorded_keys": [],
                }
            )
    return rows


def _write_compare_run(root: Path, mode: str, seed: int, base: float, slope: float) -> Path:
    """构造最小运行目录（final val_loss 随种子带斜率，保证配对 SE > 0）。"""
    run_dir = root / f"{mode}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "config": {"mode": mode, "seq_len": 16},
        "args": {"mode": mode, "seed": seed, "lr": 1e-3, "steps": 100},
        "comparison_protocol": {"comparison_family": "neural", "mode": mode},
        "n_params": 1000,
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    records = [
        {
            "step": float(step),
            "val_loss": 3.0 + base + slope * (seed - 1) + 0.004 * seed * seed + 0.01 * step / 10.0,
        }
        for step in (10, 20, 30, 40, 50)
    ]
    final_val = 2.5 + base + slope * (seed - 1) + 0.004 * seed * seed
    records.append(
        {
            "step": "final",
            "val_loss": final_val,
            "seed": seed,
            "selected_model": "best_val",
            "numerical_integrity_ok": True,
        }
    )
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    return run_dir


_SHARED_SPLIT_FP = {
    "split_sha256": "split-a",
    "effective_train_sha256": "train-a",
    "data_sha256": "data-abc",
    "val_fraction": 0.1,
    "test_fraction": 0.1,
    "split_policy": "contiguous",
    "group_separator": [0],
}


class MetaAnalysisWiringTests(unittest.TestCase):
    """I1：Egger 必须真正进入 CLI/报告/脚本，且 format_meta_summary 不再分叉。"""

    def test_meta_analyze_contrasts_attaches_egger_using_included_studies(self):
        result = experiment.meta_analyze_contrasts(_meta_contrasts())
        self.assertTrue(result["available"])
        self.assertEqual(result["k"], 4)
        self.assertEqual(len(result["excluded"]), 2)
        egger = result["egger"]
        self.assertTrue(egger["available"])
        self.assertEqual(egger["k"], 4)
        self.assertTrue(all(study["effect"] is not None for study in egger["studies"]))

    def test_format_meta_summary_unified_and_no_none_line(self):
        from exp.analysis import extensions

        self.assertIs(experiment.format_meta_summary, extensions.format_meta_summary)
        result = experiment.meta_analyze_contrasts(_meta_contrasts())
        rendered = experiment.format_meta_summary(result)
        self.assertIn("Egger 漏斗图不对称检验", rendered)
        self.assertIn("截距=", rendered)
        self.assertNotIn("None", [line.strip() for line in rendered.splitlines()])

    def test_run_meta_analysis_keeps_egger_and_reml(self):
        from exp.analysis.extensions import run_meta_analysis

        payload = run_meta_analysis(_meta_contrasts())
        self.assertTrue(payload["available"])
        result = payload["result"]
        self.assertIn("egger", result)
        self.assertEqual(result["egger"]["k"], 4)
        self.assertTrue(result["reml_sensitivity"]["available"])
        rendered = experiment.format_meta_summary(result)
        self.assertIn("Egger 漏斗图不对称检验", rendered)
        self.assertIn("REML 敏感性", rendered)
        self.assertNotIn("None", [line.strip() for line in rendered.splitlines()])

    def test_compare_analysis_path_reports_egger_and_clean_stdout(self):
        """与 mainflow --compare --meta-analysis 相同的分析入口必须输出 Egger。"""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            report = experiment.print_comparison_analysis(
                _compare_meta_rows(),
                factors=["mode"],
                metric="val_loss",
                meta_analysis=True,
            )
        meta = report.get("meta_analysis")
        self.assertTrue(meta.get("available"), meta.get("reason"))
        self.assertIn("egger", meta)
        self.assertGreaterEqual(meta["egger"]["k"], 3)
        rendered = output.getvalue()
        self.assertIn("Egger 漏斗图不对称检验", rendered)
        self.assertNotIn("None", [line.strip() for line in rendered.splitlines()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison_analysis.json"
            experiment.write_comparison_report_file(path, report)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["meta_analysis"]["egger"]["k"], meta["egger"]["k"])

    def test_cli_compare_meta_analysis_end_to_end(self):
        """真实 experiment.main() 的 --compare --meta-analysis 路径也带 Egger。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = [
                str(_write_compare_run(root, mode, seed, base, slope))
                for mode, base, slope in (
                    ("local_base", 0.0, 0.0),
                    ("A", -0.20, 0.05),
                    ("B", -0.40, -0.08),
                )
                for seed in (1, 2, 3, 4)
            ]
            report_path = root / "report.json"
            argv = [
                "experiment.py",
                "--compare",
                *dirs,
                "--compare-factors",
                "mode",
                "--compare-baseline",
                "local_base",
                "--compare-report",
                str(report_path),
                "--meta-analysis",
                "--skip-hypothesis-check",
            ]
            old_argv = sys.argv
            stdout = io.StringIO()
            stderr = io.StringIO()
            exit_code = 0
            try:
                sys.argv = argv
                with (
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    try:
                        experiment.main()
                    except SystemExit as exc:
                        exit_code = int(exc.code) if isinstance(exc.code, int) else 1
            finally:
                sys.argv = old_argv
            self.assertEqual(exit_code, 0, stderr.getvalue())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            meta = report["meta_analysis"]
            self.assertTrue(meta.get("available"), meta.get("reason"))
            self.assertIn("egger", meta)
            self.assertGreaterEqual(meta["egger"]["k"], 3)
            rendered = stdout.getvalue()
            self.assertIn("Egger 漏斗图不对称检验", rendered)
            self.assertNotIn("None", [line.strip() for line in rendered.splitlines()])

    def test_meta_sensitivity_script_reports_egger(self):
        """scripts/meta_sensitivity.py 的输出 JSON 与终端摘要都包含 Egger。"""
        source_payload = {
            "metric": "val_loss",
            "reference_contrasts": [
                {"baseline": "A", "variant": "B1", "delta": -0.30, "se": 0.10},
                {"baseline": "A", "variant": "B2", "delta": -0.15, "se": 0.08},
                {"baseline": "A", "variant": "B3", "delta": -0.45, "se": 0.12},
                {"baseline": "A", "variant": "B4", "delta": -0.05, "se": 0.05},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "comparison_analysis.json"
            source.write_text(json.dumps(source_payload), encoding="utf-8")
            out_path = root / "meta_sensitivity.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_REPO_ROOT / "scripts" / "meta_sensitivity.py"),
                    "--from-json",
                    str(source),
                    "--out",
                    str(out_path),
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            result = payload["meta_analysis"]["result"]
            self.assertIn("egger", result)
            self.assertEqual(result["egger"]["k"], 4)
            self.assertIn("Egger 漏斗图不对称检验", proc.stdout)
            self.assertNotIn("None", [line.strip() for line in proc.stdout.splitlines()])


class DataProvenanceWiringTests(unittest.TestCase):
    """D5：config.json 三份 data_processing 的 provenance 必须一致。"""

    @staticmethod
    def _corpus_text(tag: str, n: int = 150) -> bytes:
        rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4], "big"))
        return (tag + " ").encode() + bytes(
            rng.choice(b"abcdefghijklmnopqrstuvwxyz ") for _ in range(n)
        )

    def _build_fixture(self, tmp: str):
        import torch

        corpus = Path(tmp) / "corpus.bin"
        corpus.write_bytes(b"\n".join(self._corpus_text(f"doc{i}") for i in range(12)) + b"\n")
        dataset = experiment.ByteDataset(
            str(corpus),
            seq_len=16,
            val_fraction=0.2,
            test_fraction=0.0,
            group_separator=b"\n",
        )
        prereg = Path(tmp) / "prereg.json"
        prereg.write_text(
            json.dumps(
                {
                    "metadata": {
                        "source_url": "https://example.org/corpus",
                        "source_license": "CC-BY-4.0",
                        "collection_method": "crawl",
                    }
                }
            ),
            encoding="utf-8",
        )
        args = types.SimpleNamespace(preregistration=str(prereg), data_provenance=None)
        return dataset, args, torch.device("cpu")

    def test_three_config_data_processing_copies_agree_on_provenance(self):
        from exp.part_007_data_pipeline import probe_data_pipeline
        from exp.part_010_data_gates import audit_data_splits

        with tempfile.TemporaryDirectory() as tmp:
            dataset, args, device = self._build_fixture(tmp)
            # 三份记录分别写入 config.json 的 data_processing、
            # data_audit.data_processing 与 data_protocol_check.data_processing。
            top = experiment.build_data_processing_record(dataset, args)
            audit = audit_data_splits(dataset, args=args)
            probe = probe_data_pipeline(dataset, device, args=args)
            expected = "https://example.org/corpus"
            self.assertEqual(top["data_provenance"]["metadata"]["source_url"], expected)
            self.assertEqual(
                audit["data_processing"]["data_provenance"]["metadata"]["source_url"],
                expected,
            )
            self.assertEqual(
                probe["data_processing"]["data_provenance"]["metadata"]["source_url"],
                expected,
            )
            self.assertEqual(probe["data_processing"], top)
            self.assertEqual(audit["data_processing"], top)
            self.assertEqual(
                probe["data_processing"]["data_provenance"]["warnings"],
                [],
            )

    def test_probe_without_args_keeps_legacy_undeclared_behavior(self):
        from exp.part_007_data_pipeline import probe_data_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            dataset, _args, device = self._build_fixture(tmp)
            probe = probe_data_pipeline(dataset, device)
            # 未传 args 时读不到 --preregistration，仍标记 undeclared（向后兼容）。
            self.assertEqual(
                probe["data_processing"]["data_provenance"]["metadata"]["source_url"],
                "undeclared",
            )


class PseudoreplicationSplitTests(unittest.TestCase):
    """R2：collapse_by_split 按 (mode, 指纹) 折叠；缺关键字段保守为不可验证。"""

    @staticmethod
    def _row(run: str, mode: str, seed: int, val_loss: float, config=None, protocol=None):
        row = {
            "run": run,
            "mode": mode,
            "seed": seed,
            "val_loss": val_loss,
            "config": dict(config or {}),
        }
        if protocol is not None:
            row["protocol"] = dict(protocol)
        return row

    def test_shared_split_arms_are_folded_separately_by_mode(self):
        rows = [
            self._row("A1", "A", 1, 3.0, _SHARED_SPLIT_FP),
            self._row("A2", "A", 2, 3.2, _SHARED_SPLIT_FP),
            self._row("B1", "B", 1, 2.0, _SHARED_SPLIT_FP),
            self._row("B2", "B", 2, 2.2, _SHARED_SPLIT_FP),
        ]
        result = collapse_by_split(rows, metric="val_loss")
        # 只有 1 个数据切分，但 A/B 两臂必须各自成一个折叠单元。
        self.assertEqual(result["n_distinct_splits"], 1)
        self.assertEqual(result["n_clusters"], 2)
        self.assertEqual(result["n_modes"], 2)
        self.assertEqual(result["total_seed_runs"], 4)
        by_mode = {entry["mode"]: entry for entry in result["split_means"]}
        self.assertEqual(set(by_mode), {"A", "B"})
        self.assertAlmostEqual(by_mode["A"]["cluster_mean"], 3.1)
        self.assertAlmostEqual(by_mode["B"]["cluster_mean"], 2.1)
        self.assertAlmostEqual(result["overall_mean_across_splits"], 2.6)

    def test_partial_fingerprint_is_unverifiable(self):
        rows = [
            self._row("r1", "A", 1, 3.0, {"data_sha256": "data-abc"}),
            self._row("r2", "A", 2, 3.1, {"split_sha256": "split-a"}),
        ]
        report = detect_pseudoreplication(rows)
        self.assertEqual(report["n_unverifiable"], 2)
        self.assertEqual(report["n_distinct_splits"], 0)
        self.assertEqual(collapse_by_split(rows, metric="val_loss")["n_clusters"], 0)

    def test_protocol_fallback_supplies_complete_fingerprint(self):
        protocol = dict(_SHARED_SPLIT_FP)
        protocol["comparison_family"] = "neural"
        rows = [
            self._row("r1", "A", 1, 3.0, None, protocol),
            self._row("r2", "A", 2, 3.2, None, protocol),
        ]
        report = detect_pseudoreplication(rows)
        self.assertEqual(report["n_unverifiable"], 0)
        self.assertEqual(report["n_distinct_splits"], 1)
        self.assertEqual(report["inflation_factor"], 2.0)


class TrajectorySeedDiagnosticsTests(unittest.TestCase):
    """R3：逐种子不再输出结构性不可达的首显著/删失结论。"""

    def test_seed_reports_are_descriptive_only(self):
        trajectories = [
            {"seed": 1, "n_valid": 3, "effect_per_step": [5.0, 6.0, 7.0]},
            {"seed": 2, "n_valid": 3, "effect_per_step": [-0.5, 0.5, None]},
        ]
        reports = _build_seed_reports(trajectories, 0.05)
        self.assertEqual(len(reports), 2)
        for cell in reports:
            self.assertFalse(cell["per_seed_test_applicable"])
            self.assertIsNone(cell["first_significant_step"])
            self.assertIsNone(cell["censored_at"])
            self.assertEqual(cell["significance_timeline"], [])
            self.assertEqual(cell["n_significant_after"], 0)
            self.assertEqual(cell["reason"], "per_seed_sign_test_not_applicable")
        self.assertAlmostEqual(reports[0]["mean_effect"], 6.0)
        self.assertEqual(reports[0]["n_positive_steps"], 3)
        self.assertEqual(reports[1]["n_negative_steps"], 1)

    def test_seed_diagnostics_do_not_print_censored_or_unreachable(self):
        reports = _build_seed_reports(
            [{"seed": 7, "n_valid": 3, "effect_per_step": [5.0, 6.0, 7.0]}],
            0.05,
        )
        lines: list[str] = []
        _append_seed_diagnostics(lines, reports)
        rendered = "\n".join(lines)
        self.assertNotIn("删失于步", rendered)
        self.assertNotIn("target_not_reached_within_curve", rendered)
        self.assertNotIn("首显著步", rendered)
        self.assertIn("仅描述统计", rendered)
        self.assertIn("种子 7", rendered)


class SequentialNormalizeTests(unittest.TestCase):
    """I8：空信息分数序列应抛 ValueError。"""

    def test_empty_sequence_raises_value_error(self):
        for empty in ([], ()):
            with self.assertRaises(ValueError):
                normalize_information_fractions(empty)

    def test_nonempty_sequence_still_normalizes(self):
        self.assertEqual(normalize_information_fractions([0.5, 1.0]), [0.5, 1.0])
        self.assertEqual(normalize_information_fractions(2), [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
