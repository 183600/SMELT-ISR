"""A3 审计修复回归：统计基线必须遵守 SMELT_ISR_TEST_LEDGER 环境变量。

``run_statistical_baseline`` 的测试集封存协议曾只读取显式
``--test-ledger``，忽略环境变量回退：共享账本既不读也不写，
不同输出目录的统计基线候选可以重复解封同一测试集。这里用真实
CLI 回归三条语义：

- 环境变量共享账本写入访问记录，并拒绝其它目录（未显式
  ``--allow-repeat-test-access``）再次解封同一测试集；
- ``test_evaluation_sealed`` 的封条预检收到的是解析后的共享账本，
  而不是 ``None``；
- 显式 ``--test-ledger`` 优先于环境变量；
- 两者都缺失时仍退化为输出目录本地账本，并保留原告警措辞。
"""

from tests._core_support import *

import contextlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _iid_docs(seed: int, count: int, size: int) -> bytes:
    """生成同分布的干净 ASCII 群组语料（可过 test 标签完整性门）。"""
    rng = random.Random(seed)
    docs = [bytes(rng.choice(b"abcd") for _ in range(size)) for _ in range(count)]
    return b"\n".join(docs) + b"\n"


class FixA3StatisticalBaselineLedgerTests(unittest.TestCase):
    """统计基线测试集访问账本的环境变量与显式开关语义。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.corpus = self.root / "groups.bin"
        self.corpus.write_bytes(_iid_docs(13, 30, 120))

    def _argv(self, out_dir: Path, *extra: str) -> list[str]:
        return [
            "experiment.py",
            "--data",
            str(self.corpus),
            "--out",
            str(out_dir),
            "--statistical-baseline",
            "--evaluate-test",
            "--seq-len",
            "16",
            "--batch-size",
            "4",
            "--eval-batches",
            "4",
            "--val-fraction",
            "0.2",
            "--test-fraction",
            "0.1",
            "--group-separator",
            "\\n",
            "--ngram-max-order",
            "2",
            "--ngram-alpha-grid",
            "0.5",
            "1",
            # 显式声明因子：避免与套件专用的 --compare-factors 校验
            # 耦合（单候选统计基线不参与套件因子分析）。
            "--compare-factors",
            "seed",
            *extra,
        ]

    def _run(
        self,
        out_dir: Path,
        *extra: str,
    ) -> tuple[str, SystemExit | None]:
        """在进程内跑一次真实统计基线 CLI，返回 (stdout, SystemExit|None)。"""
        old_argv = sys.argv
        sys.argv = self._argv(out_dir, *extra)
        buffer = io.StringIO()
        error = None
        try:
            with contextlib.redirect_stdout(buffer):
                experiment.main()
        except SystemExit as exc:
            error = exc
        finally:
            sys.argv = old_argv
        return buffer.getvalue(), error

    @staticmethod
    def _ledger_entries(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_environment_ledger_records_access_and_blocks_second_candidate(self):
        shared_ledger = self.root / "shared_ledger.jsonl"
        run1 = self.root / "run1"
        run2 = self.root / "run2"
        seal_calls: list[tuple[Path, object]] = []
        real_sealed = experiment.test_evaluation_sealed

        def recording_sealed(out_dir, ledger_path=None):
            seal_calls.append((Path(out_dir), ledger_path))
            return real_sealed(out_dir, ledger_path)

        with (
            mock.patch.dict(
                os.environ,
                {"SMELT_ISR_TEST_LEDGER": str(shared_ledger)},
                clear=False,
            ),
            mock.patch.object(
                experiment,
                "test_evaluation_sealed",
                side_effect=recording_sealed,
            ),
        ):
            stdout1, error1 = self._run(run1)
            self.assertIsNone(error1)
            # 封条预检（mainflow 入口与 part_015 测试分支）都必须收到
            # 解析后的共享账本，而不是 None。
            self.assertGreaterEqual(len(seal_calls), 2)
            self.assertTrue(
                all(ledger == str(shared_ledger) for _, ledger in seal_calls),
                seal_calls,
            )

            self.assertIn(
                f"测试集访问账本取自环境变量 SMELT_ISR_TEST_LEDGER: {shared_ledger}",
                stdout1,
            )
            self.assertIn(f"访问账本已记录: {shared_ledger}（历史访问 1 次）", stdout1)
            entries = self._ledger_entries(shared_ledger)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["out_dir"], str(run1))
            self.assertEqual(entries[0]["model"], "ngram")
            # 共享账本生效时不再写本地账本，避免同一访问记两处。
            self.assertFalse((run1 / "test_access_ledger.jsonl").exists())

            stdout2, error2 = self._run(run2)
            self.assertIsInstance(error2, SystemExit)
            self.assertIn("拒绝解封", str(error2))
            self.assertIn(
                "访问账本显示同一测试集已被其它候选解封",
                str(error2),
            )
            self.assertIn(str(run1), str(error2))
            self.assertIn(
                f"测试集访问账本取自环境变量 SMELT_ISR_TEST_LEDGER: {shared_ledger}",
                stdout2,
            )
            # 被拒绝的候选不得消耗测试集名额：不写共享账本、不写本地账本、
            # 不落封条，也不产生 test/test_started 记录。
            self.assertEqual(len(self._ledger_entries(shared_ledger)), 1)
            self.assertFalse((run2 / "test_access_ledger.jsonl").exists())
            self.assertFalse((run2 / ".test_evaluated.json").exists())
            metrics_text = (run2 / "metrics.jsonl").read_text(encoding="utf-8")
            self.assertNotIn('"step": "test"', metrics_text)
            self.assertNotIn('"step": "test_started"', metrics_text)

    def test_explicit_test_ledger_flag_takes_precedence_over_environment(self):
        explicit_ledger = self.root / "explicit_ledger.jsonl"
        env_ledger = self.root / "env_ledger.jsonl"
        out_dir = self.root / "run_explicit"
        with mock.patch.dict(
            os.environ,
            {"SMELT_ISR_TEST_LEDGER": str(env_ledger)},
            clear=False,
        ):
            stdout, error = self._run(
                out_dir,
                "--test-ledger",
                str(explicit_ledger),
            )
        self.assertIsNone(error)
        self.assertIn(f"访问账本已记录: {explicit_ledger}（历史访问 1 次）", stdout)
        self.assertNotIn("取自环境变量 SMELT_ISR_TEST_LEDGER", stdout)
        self.assertEqual(len(self._ledger_entries(explicit_ledger)), 1)
        self.assertFalse(env_ledger.exists())
        self.assertFalse((out_dir / "test_access_ledger.jsonl").exists())

    def test_local_ledger_fallback_preserves_warning_when_env_missing(self):
        out_dir = self.root / "run_local"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(experiment.TEST_LEDGER_ENV_VAR, None)
            stdout, error = self._run(out_dir)
        self.assertIsNone(error)
        local_ledger = out_dir / "test_access_ledger.jsonl"
        self.assertIn(
            "未指定 --test-ledger（也未设置 SMELT_ISR_TEST_LEDGER）：访问账本只写在本次输出目录",
            stdout,
        )
        self.assertIn(f"访问账本已记录: {local_ledger}（历史访问 1 次）", stdout)
        self.assertEqual(len(self._ledger_entries(local_ledger)), 1)
        self.assertTrue((out_dir / ".test_evaluated.json").exists())


if __name__ == "__main__":
    unittest.main()
