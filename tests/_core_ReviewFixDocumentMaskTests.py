"""2026-12 代码审查修复批次的回归测试：文档级 segment attention mask。

提交 0b75e9d 删掉了 ``main()`` 里 ``Config(document_separator=...)``
的接线：``--document-masks`` 只传了 ``document_masks=True``，前向拿不到
分隔符，掩码静默退化成普通因果掩码，而 config.json 仍记录
``document_masks=true``。这里锁定接线与构造期校验。
"""

from __future__ import annotations


import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _core_support import *

_REVIEW_COMMON = {
    "seq_len": 16,
    "d_model": 32,
    "n_heads": 4,
    "n_experts": 4,
    "expert_hidden": 32,
    "n_layers": 4,
    "k1": 2,
    "k2": 2,
    "top_k": 2,
}

_REVIEW_CLI_MODEL = (
    "--mode",
    "base",
    "--d-model",
    "32",
    "--n-heads",
    "4",
    "--n-layers",
    "4",
    "--n-experts",
    "4",
    "--expert-hidden",
    "32",
    "--seq-len",
    "32",
    "--batch-size",
    "4",
    "--steps",
    "20",
)


def _review_corpus(path: Path, n_documents: int = 120) -> None:
    """互不重复的短文档，用空行分隔。"""
    rng = random.Random(1234)
    words = [f"w{index}" for index in range(4000)]
    documents = [
        " ".join(rng.choice(words) for _ in range(rng.randint(40, 90)))
        for _ in range(n_documents)
    ]
    path.write_text("\n\n".join(documents) + "\n\n", encoding="utf-8")


class ReviewFixDocumentMaskTests(unittest.TestCase):
    maxDiff = None

    def test_document_masks_require_separator(self):
        # 开了文档掩码却没有分隔符：前向拿不到分隔符，segment 全为 0，
        # mask 静默退化成普通因果掩码，且配置记录与实际语义不一致。
        with self.assertRaises(ValueError):
            experiment.Config(mode="B", document_masks=True, **_REVIEW_COMMON)
        cfg = experiment.Config(
            mode="B",
            document_masks=True,
            document_separator=[10, 10],
            **_REVIEW_COMMON,
        )
        cfg.validate()
        self.assertEqual(cfg.document_separator, [10, 10])
        # 没开掩码时分隔符可缺省；显式空列表同样视为「没有分隔符」。
        experiment.Config(mode="B", **_REVIEW_COMMON).validate()
        with self.assertRaises(ValueError):
            experiment.Config(
                mode="B",
                document_masks=True,
                document_separator=[],
                **_REVIEW_COMMON,
            )

    def test_cli_wires_document_separator_into_config(self):
        """CLI 构造的 Config 必须带上 --group-separator 的分隔符。"""
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.txt"
            out_dir = Path(directory) / "out"
            _review_corpus(corpus)
            result = subprocess.run(
                [
                    sys.executable,
                    "experiment.py",
                    "--data",
                    str(corpus),
                    "--out",
                    str(out_dir),
                    "--sanity-only",
                    "--sanity-loss-threshold",
                    "1.0",
                    "--document-masks",
                    "--group-separator",
                    "\\n\\n",
                    *_REVIEW_CLI_MODEL,
                ],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            payload = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["config"]["document_masks"])
            self.assertEqual(payload["config"]["document_separator"], [10, 10])
            self.assertTrue(payload["comparison_protocol"]["document_masks"])
            self.assertEqual(
                payload["comparison_protocol"]["document_separator"],
                [10, 10],
            )
            self.assertTrue(
                payload["paper_fidelity"]["protocol_checks"]["protocol_document_masks"]
            )

    def test_cli_rejects_document_masks_without_separator(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.txt"
            out_dir = Path(directory) / "out"
            _review_corpus(corpus)
            result = subprocess.run(
                [
                    sys.executable,
                    "experiment.py",
                    "--data",
                    str(corpus),
                    "--out",
                    str(out_dir),
                    "--sanity-only",
                    "--document-masks",
                    *_REVIEW_CLI_MODEL,
                ],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--document-masks 需要 --group-separator", result.stderr)
