"""盲分析（blinded analysis）工作流的回归测试。

覆盖本轮新增的结果分析方法学能力：

- 盲分析映射的生成（blind_analysis_plan）：盲编号唯一、模式名
  哈希化、映射文件带完整性摘要；
- 映射加载与篡改检测（load_blind_mapping）：冻结后改动分配
  关系会被拒绝；
- 对比行匿名化（apply_blind_labels）：run/mode 替换为盲标签、
  确定性基线判定在盲分析下保持、原行不被改动、部分盲被拒绝；
- 解盲留痕（unblind_analysis）：追加记录、摘要仍可通过校验、
  重复解盲逐条留痕；
- 盲状态报告（blinding_status_report）：全盲/部分盲/未盲三种
  状态与解读边界提示。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from _core_support import _load_experiment

experiment = _load_experiment()


def _write_run(root: Path, name: str, mode: str | None) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    args = {"mode": mode} if mode is not None else {}
    (run_dir / "config.json").write_text(
        json.dumps({"args": args}), encoding="utf-8"
    )
    return run_dir


def _sample_rows(run_dir: Path, mode: str) -> list[dict]:
    return [
        {
            "run": str(run_dir),
            "mode": mode,
            "seed": 42,
            "val_loss": 2.0,
        }
    ]


class BlindAnalysisPlanTests(unittest.TestCase):
    def test_plan_assigns_unique_blind_ids_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            run_b = _write_run(root, "b", "B")
            mapping_path = root / "blinding" / "mapping.json"
            payload = experiment.blind_analysis_plan(
                [str(run_b), str(run_a)], mapping_path
            )
            self.assertEqual(
                payload["schema"],
                "smelt-isr/blinding-mapping/v1",
            )
            ids = [
                entry["blind_run_id"]
                for entry in payload["assignments"]
            ]
            self.assertEqual(ids, ["run_001", "run_002"])
            modes = {
                entry["blind_mode"]
                for entry in payload["assignments"]
            }
            self.assertEqual(len(modes), 2)
            self.assertTrue(
                all(mode.startswith("mode_") for mode in modes)
            )
            # 盲模式不得泄露真实模式名。
            for entry in payload["assignments"]:
                self.assertNotIn(
                    entry["mode"] or "",
                    entry["blind_mode"],
                )
            self.assertTrue(mapping_path.is_file())
            on_disk = json.loads(
                mapping_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                on_disk["file_sha256"], payload["file_sha256"]
            )
            # run_002 的模式标签与 run_001 不同（不同盐值输入下
            # 哈希不同），且与模式明文不同。
            self.assertNotEqual(
                payload["assignments"][0]["blind_mode"],
                payload["assignments"][1]["blind_mode"],
            )

    def test_plan_rejects_duplicate_and_empty_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            with self.assertRaises(ValueError):
                experiment.blind_analysis_plan(
                    [str(run_a), str(run_a)], root / "m.json"
                )
            with self.assertRaises(ValueError):
                experiment.blind_analysis_plan([], root / "m.json")

    def test_plan_handles_unreadable_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "broken"
            run_dir.mkdir()
            (run_dir / "config.json").write_text(
                "{not json", encoding="utf-8"
            )
            payload = experiment.blind_analysis_plan(
                [str(run_dir)], root / "m.json"
            )
            self.assertIsNone(payload["assignments"][0]["mode"])


class BlindMappingLoadTests(unittest.TestCase):
    def test_tampered_assignment_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            tampered = json.loads(
                mapping_path.read_text(encoding="utf-8")
            )
            tampered["assignments"][0]["run"] = "/evil/path"
            mapping_path.write_text(
                json.dumps(tampered), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                experiment.load_blind_mapping(mapping_path)

    def test_wrong_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "m.json"
            path.write_text(
                json.dumps({"schema": "other/v9", "assignments": []}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                experiment.load_blind_mapping(path)

    def test_salt_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            tampered = json.loads(
                mapping_path.read_text(encoding="utf-8")
            )
            tampered["salt"] = "f" * 32
            mapping_path.write_text(
                json.dumps(tampered), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                experiment.load_blind_mapping(mapping_path)


class ApplyBlindLabelsTests(unittest.TestCase):
    def test_rows_are_anonymized_and_originals_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            rows = _sample_rows(run_a, "A")
            blinded = experiment.apply_blind_labels(rows, mapping_path)
            self.assertIsNot(blinded[0], rows[0])
            self.assertNotEqual(blinded[0]["run"], str(run_a))
            self.assertNotEqual(blinded[0]["mode"], "A")
            self.assertTrue(blinded[0]["blinding"]["enabled"])
            self.assertEqual(rows[0]["mode"], "A")
            self.assertNotIn("blinding", rows[0])

    def test_deterministic_detection_survives_blinding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_ngram = _write_run(root, "n", "ngram")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan(
                [str(run_ngram)], mapping_path
            )
            rows = _sample_rows(run_ngram, "ngram")
            blinded = experiment.apply_blind_labels(rows, mapping_path)
            # ngram 模式名被哈希后，确定性判定必须被固化到盲行，
            # 否则伪重复折叠/确定性冲突检测在盲分析下失效。
            self.assertTrue(blinded[0]["deterministic"])

    def test_partial_blinding_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            with self.assertRaises(ValueError):
                experiment.apply_blind_labels(
                    [
                        {"run": str(run_a), "mode": "A"},
                        {"run": "/unmapped/run", "mode": "B"},
                    ],
                    mapping_path,
                )

    def test_two_runs_same_mode_get_same_blind_mode(self):
        # 同一模式（同方案的两个种子）必须得到同一盲模式标签，
        # 否则分组因子被拆散。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a1 = _write_run(root, "a1", "A")
            run_a2 = _write_run(root, "a2", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan(
                [str(run_a1), str(run_a2)], mapping_path
            )
            blinded = experiment.apply_blind_labels(
                [
                    {"run": str(run_a1), "mode": "A"},
                    {"run": str(run_a2), "mode": "A"},
                ],
                mapping_path,
            )
            self.assertEqual(
                blinded[0]["mode"], blinded[1]["mode"]
            )


class UnblindAnalysisTests(unittest.TestCase):
    def test_unblind_appends_record_and_keeps_digest_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            payload = experiment.blind_analysis_plan(
                [str(run_a)], mapping_path
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                record = experiment.unblind_analysis(
                    mapping_path,
                    analyst="alice",
                    conclusion="RQ1 定稿",
                )
            self.assertEqual(record["analyst"], "alice")
            self.assertIn("unblinded_utc", record)
            reloaded = experiment.load_blind_mapping(mapping_path)
            self.assertEqual(
                reloaded["file_sha256"], payload["file_sha256"]
            )
            self.assertEqual(len(reloaded["unblindings"]), 1)

    def test_repeated_unblinding_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.unblind_analysis(mapping_path, analyst="a")
                experiment.unblind_analysis(mapping_path, analyst="b")
            reloaded = experiment.load_blind_mapping(mapping_path)
            self.assertEqual(len(reloaded["unblindings"]), 2)
            self.assertEqual(
                [entry["analyst"] for entry in reloaded["unblindings"]],
                ["a", "b"],
            )

    def test_unblind_refuses_tampered_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            tampered = json.loads(
                mapping_path.read_text(encoding="utf-8")
            )
            tampered["assignments"][0]["blind_run_id"] = "run_099"
            mapping_path.write_text(
                json.dumps(tampered), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                experiment.unblind_analysis(mapping_path)


class BlindingStatusReportTests(unittest.TestCase):
    def test_blinded_rows_reported_as_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            blinded = experiment.apply_blind_labels(
                _sample_rows(run_a, "A"), mapping_path
            )
            report = experiment.blinding_status_report(blinded)
            self.assertTrue(report["applied"])
            self.assertFalse(report["mixed"])
            self.assertIsInstance(report["mapping_sha256"], str)

    def test_mixed_blinding_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _write_run(root, "a", "A")
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan([str(run_a)], mapping_path)
            blinded = experiment.apply_blind_labels(
                _sample_rows(run_a, "A"), mapping_path
            )
            report = experiment.blinding_status_report(
                [{"run": "plain", "mode": "B"}, *blinded]
            )
            self.assertTrue(report["mixed"])
            self.assertTrue(
                any("[warn]" in text for text in report["advisories"])
            )

    def test_unblinded_rows_get_advisory(self):
        report = experiment.blinding_status_report(
            [{"run": "plain", "mode": "B"}]
        )
        self.assertFalse(report["applied"])
        self.assertFalse(report["mixed"])
        self.assertTrue(report["advisories"])

    def test_status_survives_full_analysis_flow(self):
        # 匿名行直接进入 --compare 分析流程：[blinding] 小节
        # 必须报告「已启用盲分析」，且盲标签不会打断受控变量
        # 检查与聚合。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {}
            for name, mode in (("a", "A"), ("b", "B")):
                runs[mode] = _write_run(root, name, mode)
            mapping_path = root / "m.json"
            experiment.blind_analysis_plan(
                [str(path) for path in runs.values()], mapping_path
            )
            rows = []
            for mode, run_dir in runs.items():
                for seed in (41, 42, 43):
                    rows.append(
                        {
                            "run": str(run_dir),
                            "mode": mode,
                            "seed": seed,
                            "val_loss": 3.0
                            if mode == "A"
                            else 3.5,
                            "protocol": {
                                "comparison_family": "neural",
                                "data_sha256": "sha-abc",
                            },
                            "protocol_recorded_keys": [],
                        }
                    )
            blinded = experiment.apply_blind_labels(rows, mapping_path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report = experiment.print_comparison_analysis(
                    blinded, factors=["mode"], metric="val_loss"
                )
            text = output.getvalue()
            self.assertIn("[blinding]", text)
            self.assertIn("[controlled]", text)
            status = report["blinding_status"]
            self.assertTrue(status["applied"])
            # 聚合仍然工作：两个盲实验单元各 3 个运行。
            self.assertEqual(len(report["aggregates"]), 2)
            for aggregate in report["aggregates"]:
                self.assertEqual(aggregate["n_runs"], 3)
            # 盲标签不等于真实标签：报告不得出现原始路径。
            for run_dir in runs.values():
                self.assertNotIn(str(run_dir), text)


if __name__ == "__main__":
    unittest.main()
