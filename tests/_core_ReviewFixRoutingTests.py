"""2026-12 代码审查修复批次的回归测试：模式 A 的 RQ3/RQ4 路由诊断。

A（k1≥2）的第二轮对每个分支单独调用 route，输入是 3 维；旧探针的
``_pair_overlap`` 只认 4 维的第二轮输入，分支重合、token 级重合、分支自
复用与分支余弦对 A 恒为 None，RQ4 的第二轮统计只覆盖分支 0。
"""

from __future__ import annotations


import random
import tempfile
import unittest
from pathlib import Path

import torch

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


def _review_routing_dataset(directory: str):
    rng = random.Random(7)
    raw = bytes(rng.randrange(32, 127) for _ in range(20000))
    path = Path(directory) / "routing_corpus.bin"
    path.write_bytes(raw)
    return experiment.ByteDataset(
        str(path),
        16,
        val_fraction=0.2,
        test_fraction=0.0,
        device=torch.device("cpu"),
    )


class ReviewFixRoutingTests(unittest.TestCase):
    maxDiff = None

    def test_mode_a_overlap_branch_semantics(self):
        """分支 j 的第二轮只和它携带的第一轮专家 a[i, j] 比较。"""
        cfg = experiment.Config(mode="A", **_REVIEW_COMMON)
        probe = experiment.RoutingProbe(cfg, 2)
        first = {"indices": torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)}
        branch0 = {"indices": torch.tensor([[1, 0], [0, 0]], dtype=torch.int32)}
        branch1 = {"indices": torch.tensor([[3, 2], [3, 1]], dtype=torch.int32)}
        overlap = probe._mode_a_overlap(first, [branch0, branch1])
        branch = overlap["branch_level"]
        token = overlap["token_level"]
        self.assertIsNotNone(branch)
        self.assertIsNotNone(token)
        # 行 0 分支 0：{0} ⊂ {0,1} → 1/2；行 1 分支 0：{2} 对 {0} → 0；
        # 行 0 分支 1：{1} 对 {2,3} → 0；行 1 分支 1：{3} ⊂ {1,3} → 1/2。
        self.assertAlmostEqual(branch["second_round_jaccard_mean"], 0.25, places=6)
        self.assertEqual(branch["units"], 4)
        # 行 0：第一轮 {0,1} ∪ 分支并集 {0,1,2,3}，交集 2 → 2/4；
        # 行 1：第一轮 {2,3} ∪ 分支并集 {0,1,3}，交集 {3} → 1/4。
        self.assertAlmostEqual(token["second_round_jaccard_mean"], 0.375, places=6)
        # 自复用：行 0 分支 0 与行 1 分支 1 复用了各自携带的专家。
        self.assertAlmostEqual(overlap["branch_self_reuse_share"], 0.5, places=6)
        # 分支数不足时不伪造指标。
        empty = probe._mode_a_overlap(first, [branch0])
        self.assertIsNone(empty["branch_level"])
        self.assertIsNone(empty["token_level"])
        self.assertIsNone(empty["branch_self_reuse_share"])

    def test_mode_a_routing_report_has_rq3_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = _review_routing_dataset(directory)
            cfg = experiment.Config(mode="A", **_REVIEW_COMMON)
            model = experiment.LanguageModel(cfg).eval()
            report = experiment.analyze_routing(
                model,
                dataset,
                2,
                1,
                torch.device("cpu"),
                split="val",
            )
            self.assertTrue(report["rq3_expert_overlap"]["summary"])
            for block in range(cfg.middle_start, cfg.middle_end):
                block_report = report["per_block"][str(block)]
                for name in ("expert_overlap_branch_level", "expert_overlap_token_level"):
                    metrics = block_report[name]
                    self.assertIsNotNone(metrics, (block, name))
                    self.assertTrue(0.0 <= metrics["second_round_jaccard_mean"] <= 1.0)
                self.assertIsNotNone(block_report["branch_self_reuse_share"])
                self.assertIsNotNone(block_report["branch_cosine_mean"])
                # 第二轮的 RQ4 统计覆盖全部 k1 个分支。
                self.assertEqual(
                    block_report["round2"]["events"],
                    int(cfg.k1) * block_report["round1"]["events"],
                )
            # 对照：A 在 k1==1 时没有分支结构，口径与 local_base 相同。
            single = experiment.Config(mode="A", **{**_REVIEW_COMMON, "k1": 1})
            single_report = experiment.analyze_routing(
                experiment.LanguageModel(single).eval(),
                dataset,
                2,
                1,
                torch.device("cpu"),
                split="val",
            )
            for block in range(single.middle_start, single.middle_end):
                metrics = single_report["per_block"][str(block)][
                    "expert_overlap_branch_level"
                ]
                self.assertIsNotNone(metrics)
                self.assertTrue(0.0 <= metrics["second_round_jaccard_mean"] <= 1.0)
