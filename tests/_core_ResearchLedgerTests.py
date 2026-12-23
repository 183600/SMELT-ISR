from tests._core_support import *
from tests._core_support import _load_experiment, _tiny_config

# Reproducibility: Set random seeds
import argparse
import hashlib
import json
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass


def _prereg_payload() -> dict:
    """能通过 preregistration_schema_error 的最小预注册（种子集合用）。"""
    return {
        "study_id": "smelt-isr-rq1-delayed-merge-2026",
        "frozen_commit": "a" * 64,
        "primary_metric": "val_loss_at_common_step",
        "common_step": 2000,
        "min_effect": 0.01,
        "direction": "decrease",
        "baseline_mode": "smelt",
        "comparisons": [["smelt", "B"], ["smelt", "A"]],
        "seeds": [42, 43, 44],
        "budget_match": "smelt",
        "data": {
            "sha256": "b" * 64,
            "split_policy": "contiguous",
            "val_fraction": 0.05,
            "test_fraction": 0.05,
        },
        "equivalence_margin": 0.01,
        "steps": 2000,
    }


class ResearchLedgerBase(unittest.TestCase):
    """研究过程账本测试的公共夹具。"""

    def _write_prereg(self, root: Path, **overrides) -> Path:
        payload = _prereg_payload()
        payload.update(overrides)
        path = root / "preregistration.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def _make_run(self, root: Path, mode: str, seed: int) -> Path:
        run_dir = root / f"{mode}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps({"config": {"mode": mode}, "args": {"seed": seed}}),
            encoding="utf-8",
        )
        return run_dir


class DesignHistoryLedgerTests(ResearchLedgerBase):
    """设计沿革账本：哈希链、引用指纹、篡改与断链拒绝。"""

    def test_append_and_verify_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            plan = root / "design_plan.json"
            plan.write_text("{}", encoding="utf-8")
            ledger = root / "design_history.jsonl"
            first = experiment.design_history_append(
                ledger, "plan_frozen", note="初始设计", refs=[prereg, plan]
            )
            self.assertEqual(first["index"], 0)
            self.assertEqual(first["event"], "plan_frozen")
            self.assertEqual(first["prev_record_sha256"], "")
            second = experiment.design_history_append(
                ledger, "design_revised", note="试点 sd 高于预期，重算功效", refs=[prereg]
            )
            self.assertEqual(second["index"], 1)
            self.assertEqual(second["prev_record_sha256"], first["record_sha256"])
            report = experiment.design_history_verify(ledger)
            self.assertTrue(report["ok"])
            self.assertEqual(report["records"], 2)
            self.assertEqual(report["events"], ["plan_frozen", "design_revised"])
            self.assertEqual(report["head_sha256"], second["record_sha256"])

    def test_tampered_record_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "design_history.jsonl"
            experiment.design_history_append(ledger, "plan_frozen", note="a")
            experiment.design_history_append(ledger, "preregistration_frozen", note="b")
            lines = ledger.read_text(encoding="utf-8").splitlines()
            record = json.loads(lines[0])
            record["note"] = "被改写的说明"
            lines[0] = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
            report = experiment.design_history_verify(ledger)
            self.assertFalse(report["ok"])
            self.assertTrue(any("record_sha256" in issue for issue in report["issues"]))

    def test_corrupted_index_reported_without_crashing(self):
        # index 不是整数（null / 字符串 / 布尔）时核对必须给出结构化
        # 问题，而不是抛出 TypeError/ValueError。
        for bad_index in (None, "abc", True):
            with self.subTest(index=bad_index), tempfile.TemporaryDirectory() as tmp:
                ledger = Path(tmp) / "design_history.jsonl"
                experiment.design_history_append(ledger, "plan_frozen", note="a")
                record = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
                record["index"] = bad_index
                # 重算记录哈希：被检出的必须是 index 本身，而非哈希链断裂。
                record["record_sha256"] = experiment._research_ledger_record_sha256(record)
                ledger.write_text(
                    json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    + "\n",
                    encoding="utf-8",
                )
                report = experiment.design_history_verify(ledger)
                self.assertFalse(report["ok"])
                self.assertTrue(
                    any("index 与行号不符" in issue for issue in report["issues"]),
                    report["issues"],
                )

    def test_deleted_record_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "design_history.jsonl"
            experiment.design_history_append(ledger, "plan_frozen", note="a")
            experiment.design_history_append(ledger, "pilot_evidence", note="b")
            experiment.design_history_append(ledger, "preregistration_frozen", note="c")
            lines = ledger.read_text(encoding="utf-8").splitlines()
            del lines[1]
            ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
            report = experiment.design_history_verify(ledger)
            self.assertFalse(report["ok"])
            self.assertTrue(any("prev_record_sha256" in issue for issue in report["issues"]))

    def test_ref_overwrite_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            ledger = root / "design_history.jsonl"
            experiment.design_history_append(ledger, "preregistration_frozen", refs=[prereg])
            report = experiment.design_history_verify(ledger)
            self.assertTrue(report["ok"])
            # 冻结后原地改写预注册：引用指纹核对必须失败。
            payload = json.loads(prereg.read_text(encoding="utf-8"))
            payload["seeds"] = [42, 43, 44, 45, 46]
            prereg.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            report = experiment.design_history_verify(ledger)
            self.assertFalse(report["ok"])
            self.assertTrue(any("不一致" in issue for issue in report["ref_issues"]))

    def test_append_refuses_broken_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "design_history.jsonl"
            experiment.design_history_append(ledger, "plan_frozen", note="a")
            lines = ledger.read_text(encoding="utf-8").splitlines()
            record = json.loads(lines[0])
            record["note"] = "被改写"
            lines[0] = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                experiment.design_history_append(ledger, "note", note="在断链账本上追加")

    def test_unknown_event_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            experiment.design_history_append(Path(tmp) / "l.jsonl", "made_up_event")

    def test_design_revised_requires_note(self):
        args = argparse.Namespace(
            design_history_append="l.jsonl",
            design_history_event="design_revised",
            design_history_note=None,
            design_history_ref=None,
            check_design_history=None,
            record_peek=None,
            peek_note=None,
            peek_ledger=None,
            check_seed_set=None,
            allow_seed_addition=False,
            preregistration=None,
            compare=None,
        )
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("--design-history-note", error)


class PeekLedgerTests(ResearchLedgerBase):
    """查看账本：K 的机器来源、完整性核对与入口规则。"""

    def test_append_and_looks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "peeks.jsonl"
            experiment.peek_ledger_append(ledger, note="seed43 后看了一次")
            experiment.peek_ledger_append(ledger, note="seed44 后又看了一次")
            self.assertEqual(experiment.peek_ledger_looks(ledger), 2)
            report = experiment.peek_ledger_verify(ledger)
            self.assertTrue(report["ok"])

    def test_missing_or_empty_ledger_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                experiment.peek_ledger_looks(Path(tmp) / "absent.jsonl")
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                experiment.peek_ledger_looks(empty)

    def test_tampered_ledger_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "peeks.jsonl"
            experiment.peek_ledger_append(ledger, note="a")
            experiment.peek_ledger_append(ledger, note="b")
            lines = ledger.read_text(encoding="utf-8").splitlines()
            # 删掉一条记录：K 被低报必须暴露，而不是静默通过。
            del lines[0]
            ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                experiment.peek_ledger_looks(ledger)

    def test_peek_ledger_requires_sequential_testing(self):
        args = argparse.Namespace(
            design_history_append=None,
            design_history_event=None,
            design_history_note=None,
            design_history_ref=None,
            check_design_history=None,
            record_peek=None,
            peek_note=None,
            peek_ledger="peeks.jsonl",
            sequential_testing=False,
            sequential_looks=None,
            check_seed_set=None,
            allow_seed_addition=False,
            preregistration=None,
            compare=None,
        )
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("sequential-testing", error)

    def test_peek_ledger_conflicts_with_self_reported_looks(self):
        args = argparse.Namespace(
            design_history_append=None,
            design_history_event=None,
            design_history_note=None,
            design_history_ref=None,
            check_design_history=None,
            record_peek=None,
            peek_note=None,
            peek_ledger="peeks.jsonl",
            sequential_testing=True,
            sequential_looks=3,
            check_seed_set=None,
            allow_seed_addition=False,
            preregistration=None,
            compare=None,
        )
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("互斥", error)

    def test_peek_note_requires_record_peek(self):
        args = argparse.Namespace(
            design_history_append=None,
            design_history_event=None,
            design_history_note=None,
            design_history_ref=None,
            check_design_history=None,
            record_peek=None,
            peek_note="看了对比",
            peek_ledger=None,
            check_seed_set=None,
            allow_seed_addition=False,
            preregistration=None,
            compare=None,
        )
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("record-peek", error)


class SeedSetGuardTests(ResearchLedgerBase):
    """种子集合守卫：预注册外单元拦截、缺失/伪重复/脱落披露。"""

    def test_full_match_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            runs = [
                self._make_run(root, mode, seed)
                for mode in ("smelt", "B", "A")
                for seed in (42, 43, 44)
            ]
            report = experiment.seed_set_check(runs, prereg)
            self.assertFalse(report["blocked"])
            self.assertEqual(report["extra"], [])
            self.assertEqual(report["missing"], [])
            self.assertEqual(report["duplicates"], [])

    def test_extra_seed_blocked_and_overridable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            runs = [
                self._make_run(root, mode, seed) for mode in ("smelt", "B") for seed in (42, 43)
            ]
            # 预注册之外补跑的种子 99：必须拦截，除非显式豁免。
            runs.append(self._make_run(root, "B", 99))
            report = experiment.seed_set_check(runs, prereg)
            self.assertTrue(report["blocked"])
            self.assertEqual(
                report["extra"], [{"mode": "B", "seed": 99, "run_dirs": [str(root / "B_seed99")]}]
            )
            # 豁免开关必须绑定 --check-seed-set，不能单独出现。
            stray = argparse.Namespace(allow_seed_addition=True, check_seed_set=None)
            error = experiment.research_ledger_mode_error(stray)
            self.assertIsNotNone(error)
            self.assertIn("--check-seed-set", error)

    def test_missing_cells_reported_as_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            runs = [self._make_run(root, "smelt", 42)]
            report = experiment.seed_set_check(runs, prereg)
            self.assertFalse(report["blocked"])
            missing = {(item["mode"], item["seed"]) for item in report["missing"]}
            self.assertIn(("smelt", 43), missing)
            self.assertIn(("A", 44), missing)

    def test_duplicate_cells_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            first = self._make_run(root, "smelt", 42)
            second = self._make_run(root, "smelt", 42)
            report = experiment.seed_set_check([first, second], prereg)
            self.assertEqual(len(report["duplicates"]), 1)
            self.assertEqual(report["duplicates"][0]["mode"], "smelt")
            self.assertEqual(report["duplicates"][0]["seed"], 42)
            self.assertEqual(len(report["duplicates"][0]["run_dirs"]), 2)

    def test_unreadable_dirs_treated_as_attrition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._write_prereg(root)
            broken = root / "broken_run"
            broken.mkdir()
            (broken / "config.json").write_text("not json", encoding="utf-8")
            report = experiment.seed_set_check([broken], prereg)
            self.assertEqual(report["unreadable"], [str(broken)])
            self.assertFalse(report["blocked"])

    def test_requires_preregistration(self):
        args = argparse.Namespace(
            design_history_append=None,
            design_history_event=None,
            design_history_note=None,
            design_history_ref=None,
            check_design_history=None,
            record_peek=None,
            peek_note=None,
            peek_ledger=None,
            check_seed_set=["runs/x"],
            allow_seed_addition=False,
            preregistration=None,
            compare=None,
        )
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("--preregistration", error)

    def test_entries_are_mutually_exclusive(self):
        args = argparse.Namespace(
            design_history_append="a.jsonl",
            design_history_event="note",
            design_history_note=None,
            design_history_ref=None,
            check_design_history="a.jsonl",
            record_peek=None,
            peek_note=None,
            peek_ledger=None,
            check_seed_set=None,
            allow_seed_addition=False,
            preregistration=None,
            compare=None,
        )
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("一次只能使用一个", error)

    def test_conflicts_with_other_entrypoints(self):
        base = {
            "design_history_append": None,
            "design_history_event": None,
            "design_history_note": None,
            "design_history_ref": None,
            "check_design_history": None,
            "record_peek": None,
            "peek_note": None,
            "peek_ledger": None,
            "check_seed_set": ["runs/y"],
            "allow_seed_addition": False,
            "preregistration": None,
        }
        args = argparse.Namespace(**base, compare=["runs/x"])
        error = experiment.research_ledger_mode_error(args)
        self.assertIsNotNone(error)
        self.assertIn("--compare", error)
