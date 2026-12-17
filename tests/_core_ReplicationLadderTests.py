"""复制阶梯（G6）升级判据核对工具的回归测试。

覆盖 ``scripts/replication_ladder.py``：

- ``replication`` 模式：合法复制（新 study_id、新种子集合、
  meta_analysis 声明）通过；复用 study_id / 种子集合完全相同 /
  同主指标方向翻转 / 引用上一阶段却不声明 meta_analysis 的违规
  检测；部分种子重叠的警告与 ``--strict`` 升级；
  ``--allow-direction-flip`` 的豁免记录；``ladder_id`` 确定性。
- ``confirmatory`` 模式：功效输入低于试点观测（sd / 脱落率）的
  违规；校准后通过；试点协议不可比时降级警告；缺 power /
  stopping_rules / exclusion_criteria 的前置警告。
- ``pilot`` 模式与输入校验：试点不产生效应主张的常驻警告；
  非 JSON / 模式矛盾退出码 2；缺 frozen_commit 与全零占位的
  违规。

脚本为纯标准库只读工具：不训练、不修改输入文件；退出码口径
0 = 通过 / 1 = 核对失败 / 2 = 输入错误。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

_ROOT = Path(__file__).resolve().parents[1]

_REPLICATION_LADDER = _ROOT / "scripts" / "replication_ladder.py"


def _run(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_REPLICATION_LADDER), *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _base_prereg(**overrides) -> dict:
    payload: dict = {
        "study_id": "smelt-isr-confirm-001",
        "frozen_commit": "309a97dbbe0c827748114d96336f5e4d21a9d8ec",
        "primary_metric": "val_loss_at_common_step",
        "common_step": 2000,
        "min_effect": 0.01,
        "direction": "decrease",
        "baseline_mode": "smelt",
        "budget_match": "smelt",
        "comparisons": [["smelt", "B"]],
        "seeds": [42, 43, 44, 45, 46, 47],
        "data": {
            "sha256": "a" * 64,
            "split_policy": "contiguous",
            "val_fraction": 0.05,
            "test_fraction": 0.05,
        },
    }
    payload.update(overrides)
    return payload


def _meta_block() -> dict:
    return {
        "effect_size": "hedges_g",
        "random_effects_model": "der_simonian_laird",
        "alpha": 0.05,
    }


class ReplicationLadderReplicationTests(unittest.TestCase):
    """复制阶段的 L1-L4 判据。"""

    def test_legit_replication_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            nxt = Path(tmp) / "next.json"
            _write_json(
                nxt,
                _base_prereg(
                    study_id="smelt-isr-confirm-002",
                    seeds=[52, 53, 54, 55, 56, 57],
                    meta_analysis=_meta_block(),
                    notes="与 smelt-isr-confirm-001 同规模的独立复制；跨研究汇总走 meta_analysis 声明的口径",
                ),
            )
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior", str(prior), "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(report["mode"], "replication")
            statuses = {check["rule"]: check["status"] for check in report["checks"]}
            for rule in (
                "input_validity",
                "study_id_must_differ",
                "seed_set_overlap",
                "direction_flip",
                "meta_pooling_declaration",
            ):
                self.assertEqual(statuses[rule], "pass", rule)
            self.assertEqual(report["problems"], [])

    def test_reused_study_id_and_identical_seeds_are_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg())
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior", str(prior), "--out", str(out))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(report["ok"])
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("study_id_reused", reasons)
            self.assertIn("seeds_identical", reasons)

    def test_partial_seed_overlap_is_warning_and_strict_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg(study_id="smelt-isr-confirm-002", seeds=[42, 43, 54, 55]))
            proc = _run("check", "--next", str(nxt), "--prior", str(prior))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("seeds_partial_overlap", proc.stderr)
            strict = _run("check", "--next", str(nxt), "--prior", str(prior), "--strict")
            self.assertEqual(strict.returncode, 1)

    def test_direction_flip_blocked_then_overridable(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            nxt = Path(tmp) / "next.json"
            _write_json(
                nxt,
                _base_prereg(
                    study_id="smelt-isr-confirm-002",
                    seeds=[52, 53, 54, 55, 56, 57],
                    direction="increase",
                ),
            )
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior", str(prior), "--out", str(out))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("direction_flip_same_metric", reasons)
            # 显式豁免后方向翻转不再算违规，并记录进 overrides。
            out2 = Path(tmp) / "ladder_flip.json"
            proc = _run(
                "check",
                "--next",
                str(nxt),
                "--prior",
                str(prior),
                "--allow-direction-flip",
                "--out",
                str(out2),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out2.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["overrides"]), 1)
            self.assertEqual(
                report["overrides"][0]["reason"],
                "allow_direction_flip",
            )

    def test_pooling_reference_requires_meta_declaration(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            referencing = _base_prereg(
                study_id="smelt-isr-confirm-002",
                seeds=[52, 53, 54, 55, 56, 57],
                notes="延续 smelt-isr-confirm-001 的队列，把两轮种子拼进同一个均值",
            )
            without = Path(tmp) / "without_meta.json"
            _write_json(without, referencing)
            proc = _run("check", "--next", str(without), "--prior", str(prior))
            self.assertEqual(proc.returncode, 1)
            self.assertIn("pooling_referenced_without_meta_declaration", proc.stderr)
            with_meta = Path(tmp) / "with_meta.json"
            _write_json(with_meta, {**referencing, "meta_analysis": _meta_block()})
            proc = _run("check", "--next", str(with_meta), "--prior", str(prior))
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_ladder_id_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            nxt = Path(tmp) / "next.json"
            _write_json(
                nxt,
                _base_prereg(study_id="smelt-isr-confirm-002", seeds=[52, 53, 54, 55, 56, 57]),
            )
            ids = []
            for index in (0, 1):
                out = Path(tmp) / f"ladder_{index}.json"
                proc = _run("check", "--next", str(nxt), "--prior", str(prior), "--out", str(out))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                ids.append(json.loads(out.read_text(encoding="utf-8"))["ladder_id"])
            self.assertEqual(ids[0], ids[1])


class ReplicationLadderConfirmatoryTests(unittest.TestCase):
    """确证阶段的 L5-L6 判据（试点校准承接）。"""

    def test_sd_and_attrition_below_pilot_observed_are_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            _write_json(
                plan,
                {
                    "planned_runs": 12,
                    "pilot_evidence": {
                        "observed_paired_sd_relative": 0.008,
                        "observed_attrition_rate": 0.2,
                        "comparability": {"usable_for_calibration": True},
                    },
                },
            )
            nxt = Path(tmp) / "next.json"
            _write_json(
                nxt,
                _base_prereg(
                    power={"expected_seed_sd_relative": 0.005, "expected_attrition_rate": 0.1}
                ),
            )
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior-plan", str(plan), "--out", str(out))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("sd_declared_below_pilot", reasons)
            self.assertIn("attrition_declared_below_pilot", reasons)

    def test_calibrated_inputs_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            _write_json(
                plan,
                {
                    "planned_runs": 12,
                    "pilot_evidence": {
                        "observed_paired_sd_relative": 0.008,
                        "observed_attrition_rate": 0.1,
                        "comparability": {"usable_for_calibration": True},
                    },
                },
            )
            nxt = Path(tmp) / "next.json"
            _write_json(
                nxt,
                _base_prereg(
                    power={"expected_seed_sd_relative": 0.008, "expected_attrition_rate": 0.1},
                    stopping_rules={"max_total_runs": 54},
                    exclusion_criteria={"exclusion_rules": ["不因结果方向排除任何运行"]},
                ),
            )
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior-plan", str(plan), "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(report["problems"], [])

    def test_incomparable_pilot_degrades_to_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            _write_json(
                plan,
                {
                    "planned_runs": 12,
                    "pilot_evidence": {
                        "observed_paired_sd_relative": 0.008,
                        "comparability": {"usable_for_calibration": False},
                    },
                },
            )
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg(power={"expected_seed_sd_relative": 0.001}))
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior-plan", str(plan), "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            reasons = [warning["reason"] for warning in report["warnings"]]
            self.assertIn("pilot_protocol_incomparable", reasons)

    def test_missing_prerequisites_warn_and_strict_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg())
            proc = _run("check", "--next", str(nxt), "--mode", "pilot")
            self.assertEqual(proc.returncode, 0)
            # confirmatory 需要 --prior-plan：缺省为输入错误。
            proc = _run("check", "--next", str(nxt), "--mode", "confirmatory")
            self.assertEqual(proc.returncode, 2)
            plan = Path(tmp) / "plan.json"
            _write_json(plan, {"planned_runs": 12})
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--prior-plan", str(plan), "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [warning["reason"] for warning in report["warnings"]]
            self.assertIn("power_missing", reasons)
            self.assertIn("stopping_rules_missing", reasons)
            self.assertIn("exclusion_criteria_missing", reasons)
            self.assertIn("pilot_evidence_missing", reasons)
            proc = _run("check", "--next", str(nxt), "--prior-plan", str(plan), "--strict")
            self.assertEqual(proc.returncode, 1)


class ReplicationLadderPilotAndInputTests(unittest.TestCase):
    """试点阶段范围声明与输入校验退出码。"""

    def test_pilot_mode_warns_no_effect_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg())
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--mode", "pilot", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "pilot")
            self.assertEqual(report["mode_source"], "explicit")
            self.assertIn(
                "pilot_phase_scope", [warning["reason"] for warning in report["warnings"]]
            )
            # pilot 不接受上一阶段输入。
            prior = Path(tmp) / "prior.json"
            _write_json(prior, _base_prereg())
            proc = _run("check", "--next", str(nxt), "--mode", "pilot", "--prior", str(prior))
            self.assertEqual(proc.returncode, 2)

    def test_auto_mode_infers_from_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg(study_id="smelt-isr-confirm-002"))
            out = Path(tmp) / "ladder.json"
            proc = _run("check", "--next", str(nxt), "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["mode"], "pilot")

    def test_broken_json_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken.json"
            broken.write_text("{bad", encoding="utf-8")
            proc = _run("check", "--next", str(broken))
            self.assertEqual(proc.returncode, 2)
            nxt = Path(tmp) / "next.json"
            _write_json(nxt, _base_prereg(frozen_commit="0000000000000000"))
            proc = _run("check", "--next", str(nxt))
            self.assertEqual(proc.returncode, 1)
            self.assertIn("placeholder_frozen_commit", proc.stderr)
            _write_json(nxt, _base_prereg(study_id=""))
            proc = _run("check", "--next", str(nxt))
            self.assertEqual(proc.returncode, 1)
            self.assertIn("missing_study_id", proc.stderr)


if __name__ == "__main__":
    unittest.main()
