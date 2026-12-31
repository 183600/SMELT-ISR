"""Round 4 跨模块集成回归：统计基线 config 的数据卡契约。

T5/T6 在第三、四轮均确认：``--statistical-baseline --data-card`` 会写出
``data_card.json`` 并打印「数据卡已写入」，但 ``config.json`` 没有文档
声明的 ``data_card`` 字段；神经训练路径（``write_run_config``）则始终
写入该键（未启用时为 ``null``）。这里走真实统计基线 CLI 核对两条契约：

- ``--data-card``：``config.json["data_card"]`` 为对象且与
  ``data_card.json`` 内容一致，同时训练期 ``data_processing`` 的代表性
  统计仍只含 train/val（测试集保持尘封）；
- 未启用：``config.json`` 仍含 ``data_card=None``，且不生成
  ``data_card.json``。
"""

from tests._core_support import *
from tests._core_support import _load_experiment

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path


experiment = _load_experiment()


def _corpus_bytes() -> bytes:
    rng = random.Random(20261231)
    docs = [
        bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz ") for _ in range(240)) for _ in range(36)
    ]
    return b"\n".join(docs) + b"\n"


class Round4StatisticalBaselineDataCardTests(unittest.TestCase):
    """统计基线 config.json 必须与神经路径同构地归档 data_card。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.corpus = self.root / "corpus.bin"
        self.corpus.write_bytes(_corpus_bytes())

    def _run_baseline(self, out_name: str, *extra: str) -> dict:
        out_dir = self.root / out_name
        old_argv = sys.argv
        try:
            sys.argv = [
                "experiment.py",
                "--data",
                str(self.corpus),
                "--out",
                str(out_dir),
                "--statistical-baseline",
                "--seq-len",
                "16",
                "--batch-size",
                "4",
                "--eval-batches",
                "2",
                "--val-fraction",
                "0.2",
                "--test-fraction",
                "0.1",
                "--ngram-max-order",
                "1",
                "--ngram-alpha-grid",
                "0.5",
                "1.0",
                "--skip-efficiency",
                "--allow-data-leakage",
                *extra,
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main()
        finally:
            sys.argv = old_argv
        return json.loads((out_dir / "config.json").read_text(encoding="utf-8"))

    def test_data_card_recorded_and_matches_standalone_file(self):
        config = self._run_baseline("with_card", "--data-card")
        self.assertIn("data_card", config)
        card = config["data_card"]
        self.assertIsInstance(card, dict)
        self.assertEqual(card.get("schema"), "smelt-isr/data-card/v1")
        standalone = json.loads(
            (self.root / "with_card" / "data_card.json").read_text(encoding="utf-8")
        )
        self.assertEqual(card, standalone)
        # 训练期 config 的代表性段仍只含 train/val，不因数据卡启用而解封 test。
        rep = config["data_processing"]["split_representativeness"]["results"]
        self.assertIn("val", rep)
        self.assertNotIn("test", rep)

    def test_data_card_key_is_null_and_no_file_without_flag(self):
        config = self._run_baseline("without_card")
        self.assertIn("data_card", config)
        self.assertIsNone(config["data_card"])
        self.assertFalse((self.root / "without_card" / "data_card.json").exists())


if __name__ == "__main__":
    unittest.main()
