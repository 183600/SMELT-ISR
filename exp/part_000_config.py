from __future__ import annotations

import argparse
import codecs

from collections import OrderedDict, deque

import contextlib

import datetime

import functools

import hashlib

import heapq

import itertools
import os
import json
import math

import platform

import random

import re

import shlex

import subprocess

import sys

import tempfile

import time

import weakref

from dataclasses import asdict, dataclass, fields, replace

from pathlib import Path, PurePosixPath

from typing import Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


try:
    import numpy as np
except ImportError:
    # NumPy 不是必需依赖；安装时一并固定其随机种子。
    np = None


# GPU 配置必须在任何 CUDA 上下文创建之前生效。
# 这些环境变量影响 GPU 内存碎片整理与浮点归约的确定性行为。
# 若在启动前未设置，跨运行复现可能因 cuBLAS 工作区配置差异而异。
# 置于模块导入级别而非 set_seed() 是因为 set_seed 事后设置的环境变量
# 只影响之后启动的子进程，而非当前进程的随机行为。
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)


# use_deterministic_algorithms 下 cuBLAS 需要显式的工作区配置
# （PyTorch 官方要求 :4096:8 或 :16:8），否则结果可能不可复现
# 并触发告警。该配置必须在 PyTorch/CUDA 上下文创建前生效，
# 因此置于模块导入级别而非 set_seed() 之中。
os.environ.setdefault(
    "CUBLAS_WORKSPACE_CONFIG",
    ":4096:8",
)


def _check_positive_int(name: str, value: object) -> None:
    """检查值为正整数。

    参数:
        name: 字段名称，用于错误信息。
        value: 要检查的值。

    异常:
        ValueError: 如果值为布尔值、非整数或 <= 0。
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")


def _check_finite_nonnegative(name: str, value: object) -> None:
    """检查值为有限非负数。

    参数:
        name: 字段名称，用于错误信息。
        value: 要检查的值。

    异常:
        ValueError: 如果值为布尔值、非有限值或负数。
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限非负数")
    try:
        finite = math.isfinite(value)
        negative = value < 0.0
    except (TypeError, ValueError, OverflowError):
        # OverflowError：超大 int（JSON 支持任意精度整数）转 float
        # 时溢出，与 TypeError/ValueError 一样属于「非法值」，
        # 统一折叠成干净的 ValueError。
        raise ValueError(f"{name} 必须是有限非负数") from None
    if not finite or negative:
        raise ValueError(f"{name} 必须是有限非负数")


# 进程启动时的 PYTHONHASHSEED（在 set_seed 里被 setdefault 之前
# 捕获）：当前解释器的哈希种子在启动时已经确定，set_seed 事后
# 设置的环境变量只影响之后启动的子进程。此处的捕获值随运行
# 元数据存档，值为 None 说明本进程的 hash 随机化未被固定，
# 严格逐位复现应在启动命令行显式设置该变量。
_PYTHONHASHSEED_AT_START = os.environ.get("PYTHONHASHSEED")


# set_seed 里的一次性提示标志：避免每个进程重复打印。
_PYTHONHASHSEED_WARNED = False

_MIN_LAYERS = 4

# smelt 循环深度 r 的上限（16）：剂量-响应消融可覆盖 r=1..16，用于
# 探测 r>8 的饱和/反转拐点（设计沿革见 docs/design_improvements.md
# G3「剂量-响应上限提升」）；每 token FLOPs 随 r 线性放大，高 r 档
# 必须用 --budget-match 核对等计算量口径。
_MAX_LOOP_DEPTH = 16


# 最近一次 set_seed 实际播种的随机源与种子。写入
# run_metadata，供实验追踪核对「参数里的 --seed 是否真的
# 作用到了每个后端」，而不只是相信调用点。
_LAST_SEED_MANIFEST: Optional[Dict[str, object]] = None


# ============================================================
# Configuration
# ============================================================


@dataclass
class Config:
    """SMELT-ISR 实验配置 dataclass.

    Contains all hyperparameters, mode flags, data pipeline settings
    and audit fields. Fields only increase (append-only, backward
    compatible). All field defaults and controlled-variable conventions
    are documented in pyproject.toml and docs/config_defaults.md.
    """

    vocab_size: int = 256
    seq_len: int = 128

    d_model: int = 128
    n_heads: int = 4
    # GQA / KV 头数：None 等价于 n_heads（标准 MHA）。
    # SMELT 论文使用 grouped-query attention 以匹配 KV cache;
    # n_kv_heads < n_heads 时每个 KV 头被
    # n_heads // n_kv_heads 个 Q 头共享。
    n_kv_heads: Optional[int] = None
    n_layers: int = 8

    n_experts: int = 8
    expert_hidden: int = 256

    # SMELT 每轮的 top-k
    top_k: int = 2

    # Delayed-merge model
    k1: int = 2
    k2: int = 2

    # smelt 模式 middle 区域的循环次数 r（论文 3.1 节 r=2）。
    # It is a dose-response ablation factor: r=1 makes smelt numerically
    # equivalent to the unlooped MoE baseline (verifiable bitwise in test).
    # r>2 tests whether "more loops continue to improve". Only smelt mode
    # can deviate from the default; other modes' loop structure is
    # determined by the mechanism itself (base/dense=1, A/B families=2),
    # and this field may not rewrite it. Under 1/r residual scaling,
    # loop-region residuals are scaled by ``residual_scale / r``.
    loop_depth: int = 2

    # smelt / local_base / A / B / dense / ngram.
    # dense: no MoE, no loop, pure dense Transformer baseline;
    # ngram: only a config marker for statistical baseline runs,
    # LanguageModel does not support this mode.
    mode: str = "B"

    # dense 模式的 FFN 隐藏宽度。None 时默认取 top_k * expert_hidden，
    # 即与 MoE 模式单次前向激活的专家参数量对齐（等计算口径）。
    # 显式设为 n_experts * expert_hidden 则给出等参数量对照。
    dense_fnn_hidden: Optional[int] = None

    balance_coef: float = 0.01
    residual_scale: float = 1.0

    # Residual scaling convention:
    #   paper -- Sublayer residual updates inside the looped span are
    #             extra-divided by the loop count r (SMELT paper §3.1;
    #             here r=2, i.e., 1/2). Sublayers outside the looped span
    #             still use only residual_scale.
    #   global -- Historical behavior: residual_scale applied globally to
    #             all sublayers, both inside and outside the looped span.
    #   The chosen convention is recorded in comparison_protocol so that
    #   legacy and global runs remain distinguishable.
    residual_scaling: str = "paper"

    # Paper §3.1: training sequences packed into 4096-token packed context,
    # and document-level segment attention mask restricts attention to
    # the same document (cross-document keys are masked).
    # document_separator is the document boundary byte string (usually the
    # same as --group-separator), stored as a byte list to ensure
    # config.json is JSON-serializable.
    document_masks: bool = False
    document_separator: Optional[List[int]] = None

    # Initialization scheme. name_hash (recommended) derives independent
    # random streams from parameter names and run seed, making shared
    # parameters bitwise identical across modes at the same seed, avoiding
    # initialization differences being mixed into A/B/local_base comparisons.
    # module_order is historical behavior: consumes global RGC in module
    # construction order; different modes have different module counts/order,
    # so shared layers get different initial weights at the same seed --
    # not recommended for method comparison.
    init_scheme: str = "name_hash"

    # Model modes supported by Config validation.
    MODEL_MODES = {
        "base",
        "smelt",
        "local_base",
        "local_base_k2",
        "A",
        "B",
        "B_early",
        "dense",
    }
    ALL_MODES = MODEL_MODES | {"ngram"}
    INIT_SCHEMES = {"module_order", "name_hash"}
    RESIDUAL_SCALINGS = {"paper", "global"}

    @property
    def effective_n_kv_heads(self) -> int:
        """Effective KV head count: None defaults to n_heads (MHA)."""
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    @property
    def loop_count(self) -> int:
        """Number of times each middle-layer sublayer is executed.

        Returns 1 for `base` and `dense` modes (single pass),
        the configured ``loop_depth`` for `smelt` (paper default 2),
        and 2 for the delayed-merge family (A, B, local_base*, B_early),
        whose two rounds are part of the merge mechanism itself.
        """
        if self.mode == "smelt":
            return int(self.loop_depth)
        if self.mode in {"base", "dense", "ngram"}:
            return 1
        return 2

    @property
    def loop_residual_scale(self) -> float:
        """Residual update coefficient for sublayers inside the looped span.

        - `paper` convention (default): each sublayer's residual update inside
          the looped span is divided by the loop count r (r=2 → 1/2 per
          SMELT paper §3.1; for `smelt` the loop count is ``loop_depth``).
          Sublayers outside the looped span use only ``residual_scale``.
        - `global` convention: ``residual_scale`` is applied uniformly to all
          sublayers, both inside and outside the looped span. This preserves
          the historical behavior and is distinguishable via
          ``comparison_protocol``. Note that under `global` the total loop
          contribution grows linearly with ``loop_depth``, while `paper`
          keeps it approximately constant -- the two conventions therefore
          answer different loop-depth ablation questions and must never be
          compared across.
        """
        if self.residual_scaling == "paper":
            return self.residual_scale / float(self.loop_count)
        return self.residual_scale

    @property
    def effective_dense_fnn_hidden(self) -> int:
        """FFN hidden width for dense baseline.

        If ``dense_fnn_hidden`` is explicitly set, return it.
        Otherwise, default to ``top_k * expert_hidden``, which equals the
        activated parameter count of a single MoE forward pass. This is the
        equal-compute regime default for the dense baseline.
        """
        if self.dense_fnn_hidden is not None:
            return self.dense_fnn_hidden
        return self.top_k * self.expert_hidden

    def __post_init__(self) -> None:
        """Runtime validation of loop_depth and key dependencies.

        loop_depth is a dose-response ablation factor: invalid values
        (non-integer, out-of-range, or deviating from default 2 in
        non-smelt modes) are rejected at construction time, preventing
        "nominal base, actual 3-loop" configurations from silently
        propagating to cost models & the forward pass. Full field validation
        is concentrated in :meth:`validate`, but critical mathematical
        constraints are checked here first.
        """
        self._validate_loop_depth()
        integer_fields = (
            "d_model", "n_heads", "vocab_size", "seq_len", "n_layers",
            "n_experts", "expert_hidden", "top_k", "k1", "k2",
        )
        for name in integer_fields:
            value = getattr(self, name)
            # bool subclasses int in Python, but is never a valid dimension,
            # count, or routing parameter.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.n_kv_heads is not None and (
            isinstance(self.n_kv_heads, bool)
            or not isinstance(self.n_kv_heads, int)
        ):
            raise ValueError("n_kv_heads must be an integer or None")

        # Check divisors before using modulo; otherwise n_heads=0 leaks a
        # ZeroDivisionError instead of the configuration-level ValueError.
        _check_positive_int("d_model", self.d_model)
        _check_positive_int("n_heads", self.n_heads)
        if self.n_kv_heads is not None:
            _check_positive_int("n_kv_heads", self.n_kv_heads)

        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.effective_n_kv_heads > self.n_heads:
            raise ValueError("n_kv_heads must be <= n_heads")
        if self.n_layers < 4:
            raise ValueError("n_layers must be >= 4")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= n_experts")
        if not 1 <= self.k1 <= self.n_experts:
            raise ValueError("k1 must satisfy 1 <= k1 <= n_experts")
        if not 1 <= self.k2 <= self.n_experts:
            raise ValueError("k2 must satisfy 1 <= k2 <= n_experts")
        if self.dense_fnn_hidden is not None and (
            isinstance(self.dense_fnn_hidden, bool)
            or not isinstance(self.dense_fnn_hidden, int)
            or self.dense_fnn_hidden <= 0
        ):
            raise ValueError("dense_fnn_hidden must be a positive integer or None")
        if self.residual_scaling not in self.RESIDUAL_SCALINGS:
            raise ValueError(
                "residual_scaling must be " + " / ".join(sorted(self.RESIDUAL_SCALINGS))
            )
        if not isinstance(self.document_masks, bool):
            raise ValueError("document_masks must be a boolean")
        # 启用文档级 mask 却没有分隔符时，前向无法从 token 流推导文档段，
        # segment_ids 全为 0，mask 会静默退化成普通因果掩码：配置记录与
        # 实际注意力语义不一致，且没有任何告警。构造期直接拒绝。
        if self.document_masks and not self.document_separator:
            raise ValueError(
                "document_masks=True 需要非空 document_separator（文档分隔符字节序列）："
                "没有分隔符时无法推导文档段，文档级 mask 会静默失效"
            )
        if self.document_separator is not None:
            if not isinstance(self.document_separator, list):
                raise ValueError("document_separator must be a list of integers or None")
            for i, v in enumerate(self.document_separator):
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValueError("document_separator must contain only integers")
                if v < 0 or v > 255:
                    raise ValueError("document_separator values must be in range [0, 255]")

    def _validate_loop_depth(self) -> None:
        """Validate loop_depth: positive integer, 1..MAX_LOOP_DEPTH, only smelt
        can deviate from default 2.

        Raises ValueError if loop_depth is a boolean, non-integer, non-positive,
        exceeds smelt mode limit, or if a non-smelt mode attempts to set it
        to anything other than the default 2.
        """
        _check_positive_int("loop_depth", self.loop_depth)
        # Loop depth only matters for smelt: other modes' loop structure
        # is determined by the mechanism (base/dense execute once, A/B
        # families execute two rounds). We do not accept rewriting this
        # field, preventing "nominal base, actual 3-loop" scope drift.
        if self.mode == "smelt":
            if self.loop_depth > _MAX_LOOP_DEPTH:
                raise ValueError(
                    f"loop_depth max is {_MAX_LOOP_DEPTH}, got {self.loop_depth}"
                )
        elif self.loop_depth != 2:
            raise ValueError(
                "loop_depth is only applicable to smelt mode (default 2);"
                f" mode={self.mode}'s loop structure is determined by"
                " the mechanism, cannot be rewritten via loop_depth"
            )

    @torch.no_grad()
    def validate(self) -> None:
        """Validate all Config fields.

        Validation order:
        1. mode is a valid string in ALL_MODES
        2. All positive-integer fields > 0
        3. d_model divisible by n_heads
        4. effective n_kv_heads <= n_heads
        5. n_layers >= 4
        6. top_k, k1, k2 in [1, n_experts]
        7. balance_coef and residual_scale are finite and non-negative
        8. residual_scaling is one of RESIDUAL_SCALINGS
        9. document_masks consistency with document_separator
        10. loop_depth applicability (smelt-only, 1..MAX_LOOP_DEPTH)
        11. Additional mode-specific checks
        """
        if not isinstance(self.mode, str) or self.mode not in self.ALL_MODES:
            raise ValueError(f"Unknown mode: {self.mode}")

        _check_positive_int("vocab_size", self.vocab_size)
        _check_positive_int("seq_len", self.seq_len)
        _check_positive_int("d_model", self.d_model)
        _check_positive_int("n_heads", self.n_heads)
        _check_positive_int("n_layers", self.n_layers)
        _check_positive_int("n_experts", self.n_experts)
        _check_positive_int("expert_hidden", self.expert_hidden)
        _check_positive_int("top_k", self.top_k)
        _check_positive_int("k1", self.k1)
        _check_positive_int("k2", self.k2)
        self._validate_loop_depth()
        _check_positive_int(
            "n_kv_heads",
            self.effective_n_kv_heads,
        )
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.effective_n_kv_heads > self.n_heads:
            raise ValueError("n_kv_heads must be <= n_heads")
        # GQA does not require n_heads divisible by n_kv_heads:
        # when divisible, repeat_interleave groups n_heads // n_kv_heads
        # consecutive Q heads to share one KV head (bitwise consistent
        # with historical behavior); when not divisible, uniform mapping
        # via floor(i * n_kv / n_heads) per Q head i (see
        # CausalSelfAttention.core). The paper does not disclose head
        # geometry, so we cannot enforce divisibility for budget matching
        # across arbitrary GQA ratios.
        # middle region defined by middle_start=n//4, middle_end=3n//4,
        # yielding ~50% loop span for paper depths L=10/12/20/30; we
        # no longer require L to be a multiple of 4 (paper L=10/20/30 are
        # not multiples of 4).
        if not 1 <= self.k1 <= self.n_experts:
            raise ValueError("k1 must satisfy 1 <= k1 <= n_experts")
        if not 1 <= self.k2 <= self.n_experts:
            raise ValueError("k2 must satisfy 1 <= k2 <= n_experts")
        _check_finite_nonnegative("balance_coef", self.balance_coef)
        _check_finite_nonnegative("residual_scale", self.residual_scale)
        if (
            not isinstance(self.residual_scaling, str)
            or self.residual_scaling not in self.RESIDUAL_SCALINGS
        ):
            raise ValueError(
                "residual_scaling must be " + " / ".join(sorted(self.RESIDUAL_SCALINGS))
            )
        if self.mode == "dense":
            hidden = self.effective_dense_fnn_hidden
            if hidden <= 0:
                raise ValueError(
                    f"dense mode's FFN hidden width must be a positive integer"
                    f" (resolved to {hidden})"
                )
        if not isinstance(self.init_scheme, str) or self.init_scheme not in self.INIT_SCHEMES:
            raise ValueError(
                "init_scheme must be " + " / ".join(sorted(self.INIT_SCHEMES))
            )

    @property
    def middle_start(self) -> int:
        return self.n_layers // 4

    @property
    def middle_end(self) -> int:
        return 3 * self.n_layers // 4


# ============================================================
# Cost model / budget matching
# ============================================================


def mode_cost_profile(cfg: Config) -> Dict[str, object]:
    """
    按完整计算图给出每 token 的执行次数与解析 FLOPs。

    只数路由宽度会漏掉第一阶段成本：A 的每 token 专家
    执行次数是 ``k1 + k1*k2``，而不是 ``k1*k2``；B 还要计入
    分支创建位置、第一轮其余层按分支执行的 Attention/MoE，
    以及分支化 Attention 的开销。该函数把四类成本分开：

    - ``attention_executions``：每 token 经过 Attention 子层的
      次数（B 的分支 Attention 按 k1 倍计）；
    - ``moe_passes``：每 token 经过 Router/MoE 子层的次数；
    - ``expert_assignments``：每 token 的专家执行次数（k 个
      专家算 k 次）；
    - ``router_calls``：每 token 的路由打分次数。

    ``analytic_flops_per_token`` 是统一口径的解析下界
    （矩阵乘 2·m·n·k，Attention 矩阵 4·T·D），用于跨模式
    预算匹配；实测 FLOPs 仍以 FlopCounter 为准。两者不会
    假装相等：报告同时给出 ``measurement`` 与实际测量的
    比例（见 ``measure_efficiency``）。
    """
    if cfg.mode not in cfg.ALL_MODES:
        raise ValueError(f"未知 mode: {cfg.mode}")
    layers = int(cfg.n_layers)
    middle = int(cfg.middle_end - cfg.middle_start)
    pre = int(cfg.middle_start)
    post = int(layers - cfg.middle_end)
    dim = int(cfg.d_model)
    head_dim = dim // int(cfg.n_heads)
    kv_dim = int(cfg.effective_n_kv_heads) * head_dim
    top_k = int(cfg.top_k)
    k1 = int(cfg.k1)
    k2 = int(cfg.k2)
    experts = int(cfg.n_experts)
    expert_hidden = int(cfg.expert_hidden)
    seq_len = int(cfg.seq_len)

    mode = cfg.mode
    branch_factor = 1
    # smelt 的循环深度 r：base 是 r=1 的退化情形（middle 只执行
    # 一次），r>1 时 middle 区域每个 Block 执行 r 次。
    loop_depth = int(cfg.loop_depth) if mode == "smelt" else 1
    if mode == "dense":
        attention_executions = layers
        moe_passes = 0
        expert_assignments = 0
        router_calls = 0
    elif mode == "base":
        attention_executions = layers
        moe_passes = layers
        expert_assignments = top_k * layers
        router_calls = layers
    elif mode == "smelt":
        attention_executions = pre + loop_depth * middle + post
        moe_passes = pre + loop_depth * middle + post
        expert_assignments = top_k * (pre + loop_depth * middle + post)
        router_calls = moe_passes
    elif mode == "B":
        branch_factor = k1
        branch_exec = 1 + (middle - 1) * k1 + middle * k1
        attention_executions = pre + branch_exec + post
        moe_passes = pre + branch_exec + post
        # 第一轮第一个 Block 由 k1 个专家创建 k1 个分支；之后
        # 第一轮剩余 m-1 个 Block 的每个分支都独立路由 k1 个
        # 专家（分支内 top-k 合并），第二轮 m 个 Block 的每个
        # 分支各路由 k2 个专家。
        expert_assignments = top_k * (pre + post) + k1 + (middle - 1) * k1 * k1 + middle * k1 * k2
        router_calls = moe_passes
    elif mode == "B_early":
        # 与 B 完全相同的分支数、Attention/MoE 执行次数；只有
        # 跨分支合并位置提前到第一轮结束。
        branch_factor = k1
        branch_exec = 1 + (middle - 1) * k1 + middle * k1
        attention_executions = pre + branch_exec + post
        moe_passes = pre + branch_exec + post
        expert_assignments = top_k * (pre + post) + k1 + (middle - 1) * k1 * k1 + middle * k1 * k2
        router_calls = moe_passes
    elif mode == "ngram":
        # ngram 统计基线：没有 MoE、没有优化器、没有训练循环。
        # 它是确定性的计数统计，不进行前向传递。
        attention_executions = 0
        moe_passes = 0
        expert_assignments = 0
        router_calls = 0
    else:
        # A / local_base / local_base_k2：Attention 由所有分支
        # 共享（每层一次），MoE 两阶段。
        attention_executions = layers
        if mode == "A":
            # A 的第二轮在 k1 个分支上各自路由，因此每个中间
            # Block 的 Router/MoE 执行 1 + k1 次（local_base*
            # 第二轮已合并为单分支，仍是 2 次）。
            moe_passes = pre + post + middle * (1 + k1)
            router_calls = moe_passes
        else:
            moe_passes = layers + middle
            router_calls = moe_passes
        if mode == "A":
            expert_assignments = top_k * (pre + post) + middle * (k1 + k1 * k2)
        elif mode == "local_base_k2":
            expert_assignments = top_k * (pre + post) + middle * (k1 + k2)
        else:
            expert_assignments = top_k * (pre + post) + middle * (k1 + min(experts, k1 * k2))

    # 每 token 经过一次 Attention 子层的解析 FLOPs。
    # Q/K/V/out 投影：Q 为 D×D，K/V 为 D×kv_dim，out 为 D×D；
    # 乘加计 2 次。Attention 矩阵（因果）按 4·T·D 计，与
    # _count_forward_flops 的估计口径一致。
    attention_flops = 2 * dim * dim + 2 * 2 * dim * kv_dim + 2 * dim * dim + 4 * seq_len * dim
    # 每个 MoE/Router pass 的路由打分。
    router_flops = 2 * dim * experts
    # 每个专家 assignment：gate_up 为 D×(2·H)，down 为 H×D。
    expert_flops = 2 * dim * (2 * expert_hidden) + 2 * expert_hidden * dim
    # dense 模式的稠密 SwiGLU FFN 与 Expert 结构相同，但每层
    # 都执行且没有路由开销；漏掉这一项会把 dense 基线低估为
    # 「只有 Attention」，预算匹配与解析/实测 FLOPs 对照都会失真。
    dense_ffn_flops = (
        layers
        * (
            2 * dim * (2 * cfg.effective_dense_fnn_hidden)
            + 2 * cfg.effective_dense_fnn_hidden * dim
        )
        if mode == "dense"
        else 0
    )
    analytic_flops = (
        attention_executions * attention_flops
        + router_calls * router_flops
        + expert_assignments * expert_flops
        + dense_ffn_flops
    )
    # KV cache 每 token 字节数（fp16 存储 K 和 V）：每个物理层
    # 为 K、V 各存一个 kv_dim 向量，fp16 每元素 2 字节。
    #
    # 分支只存在于 middle 区域（B/B_early 的第一轮第一个 Block
    # 在 Attention 之后才创建分支，其余 middle Block 第一轮与
    # 第二轮均按分支执行）；pre/post 始终只有一份 KV。
    # 物理 KV cache 层数 = pre + post（各1份）+ 1（第一个middle共享）
    # + (middle-1)*k1（第一轮剩余middle分支）+ middle*k1（第二轮全middle分支）
    # = pre + post + 1 + (2*middle - 1)*branch_factor
    #
    # per-visit 口径是「每个 token 实际执行多少次 Attention」，
    # 即 attention_executions：smelt 只有 middle 访问两次，
    # pre/post 各一次；B/B_early 的分支 Attention 也逐次计入。
    # 直接拿物理层数乘 loop_count 会把 pre/post 也算成两次访问，
    # 高估容量。
    kv_bytes_per_layer = 2 * 2 * kv_dim  # K+V × fp16 bytes
    if mode == "ngram":
        # ngram 统计基线不使用 KV cache
        kv_cache_layers = 0
        kv_bytes_physical = 0
        kv_bytes_per_visit = 0
    else:
        kv_cache_layers = (
            pre + post + 1 + (2 * middle - 1) * branch_factor
            if mode in ("B", "B_early")
            else layers
        )
        kv_bytes_physical = int(kv_cache_layers * kv_bytes_per_layer)
        kv_bytes_per_visit = int(attention_executions * kv_bytes_per_layer)
    return {
        "mode": mode,
        "n_layers": layers,
        "middle_layers": middle,
        "loop_count": int(cfg.loop_count),
        "branch_factor": int(branch_factor),
        "attention_executions_per_token": int(attention_executions),
        "moe_passes_per_token": int(moe_passes),
        "router_calls_per_token": int(router_calls),
        "expert_assignments_per_token": int(expert_assignments),
        "analytic_flops_per_token": int(analytic_flops),
        "analytic_flops_breakdown": {
            "attention": int(attention_executions * attention_flops),
            "router": int(router_calls * router_flops),
            "experts": int(expert_assignments * expert_flops),
            "dense_ffn": int(dense_ffn_flops),
        },
        "analytic_formula": {
            "expert_assignments": {
                "smelt": (f"top_k * (pre + {loop_depth}*middle + post)"),
                "A": "top_k*(pre+post) + middle*(k1 + k1*k2)",
                "local_base": ("top_k*(pre+post) + middle*(k1 + min(n_experts, k1*k2))"),
                "local_base_k2": ("top_k*(pre+post) + middle*(k1 + k2)"),
                "B": ("top_k*(pre+post) + k1 + (middle-1)*k1*k1 + middle*k1*k2"),
                "B_early": ("top_k*(pre+post) + k1 + (middle-1)*k1*k1 + middle*k1*k2 (与 B 相同)"),
                "base": "top_k * n_layers",
                "dense": "0（无 MoE）",
                "ngram": "0（统计基线，无前向计算）",
            }.get(mode, "n/a"),
            "attention_executions": {
                "smelt": (f"pre + {loop_depth}*middle + post"),
                "A": "n_layers (Attention 跨分支共享)",
                "B": ("pre + [1 + (middle-1)*k1 + middle*k1] + post"),
                "B_early": ("pre + [1 + (middle-1)*k1 + middle*k1] + post"),
                "base": "n_layers",
                "dense": "n_layers",
                "ngram": "0（统计基线，无 Attention）",
            }.get(
                mode,
                "n_layers (Attention 跨分支共享)",
            ),
            "dense_ffn": (
                "n_layers * (4*D*H_dense + 2*D*H_dense)，"
                "H_dense=dense_fnn_hidden 或 top_k*expert_hidden"
                if mode == "dense"
                else "0（无稠密 FFN）"
            ),
            "note": (
                "只匹配 k1*k2≈2*top_k 会漏掉第一阶段成本；请用 --budget-match 对完整计算图核对"
            ),
        },
        "kv_cache_bytes_per_token": kv_bytes_physical,
        "kv_cache_bytes_per_token_per_visit": (kv_bytes_per_visit),
        "kv_cache_physical_layers": int(kv_cache_layers),
        "kv_cache_note": (
            "按物理层各缓存一份 K/V 的 fp16 估计；B/B_early "
            "middle 区域：第1个Block共享Attention(1份)，其余第1轮按分支数乘k1，"
            "第2轮全部middle按分支数乘k1；pre/post保持一份。"
            "物理层数 = pre + post + 1 + (2*middle - 1)*k1。"
            "per_visit 口径为每个 token 实际执行的 Attention "
            "次数（含循环与分支），不是物理层数乘循环次数。"
            "增量解码尚未实现，这里只是容量估计/口径说明"
            + ("；ngram 为统计基线，无 KV cache / Attention / MoE" if mode == "ngram" else "")
        ),
    }


def _budget_flops_ratio(
    cfg: Config,
    baseline_mode: str,
    k1: Optional[int] = None,
    k2: Optional[int] = None,
    dense_fnn_hidden: Optional[int] = None,
) -> float:
    """Analytic FLOPs ratio of candidate config vs. baseline mode (same dimensions)."""
    candidate = replace(
        cfg,
        mode=cfg.mode,
        k1=cfg.k1 if k1 is None else int(k1),
        k2=cfg.k2 if k2 is None else int(k2),
        dense_fnn_hidden=(
            cfg.dense_fnn_hidden if dense_fnn_hidden is None else int(dense_fnn_hidden)
        ),
    )
    # 基线模式的 loop 结构由机制决定（非 smelt 必须是 2），在 replace
    # 时就设定 loop_depth，避免继承候选的非默认值导致构造失败。
    baseline_loop_depth = cfg.loop_depth if baseline_mode == "smelt" else 2
    baseline = replace(cfg, mode=baseline_mode, loop_depth=baseline_loop_depth)
    baseline_flops = int(mode_cost_profile(baseline)["analytic_flops_per_token"])
    candidate_flops = int(mode_cost_profile(candidate)["analytic_flops_per_token"])
    if baseline_flops <= 0:
        return float("inf")
    return candidate_flops / max(baseline_flops, 1e-8)


def budget_match_report(
    cfg: Config,
    baseline_mode: str,
    tolerance: float,
) -> Dict[str, object]:
    """
    Compare candidate mode vs. baseline mode per-token FLOPs using full compute graph.

    Returns ratio, tolerance, match status, and for A/local_base*/local_base_k2
    searches best k2; for B/B_early searches best (k1, k2) grid; for dense
    searches the FFN hidden width whose full-graph FLOPs match the baseline.
    Search is advisory only and does not modify config.
    """
    profile = mode_cost_profile(cfg)
    baseline_loop_depth = cfg.loop_depth if baseline_mode == "smelt" else 2
    baseline_profile = mode_cost_profile(
        replace(cfg, mode=baseline_mode, loop_depth=baseline_loop_depth)
    )
    ratio = (
        float(profile["analytic_flops_per_token"])
        / float(baseline_profile["analytic_flops_per_token"])
        if int(baseline_profile["analytic_flops_per_token"]) > 0
        else float("inf")
    )
    report: Dict[str, object] = {
        "baseline_mode": baseline_mode,
        "candidate_mode": cfg.mode,
        "candidate_flops_per_token": profile["analytic_flops_per_token"],
        "baseline_flops_per_token": baseline_profile["analytic_flops_per_token"],
        "flops_ratio": ratio,
        "tolerance": tolerance,
        "matched": abs(ratio - 1.0) <= tolerance,
        "matched_costs": {
            "candidate": profile,
            "baseline": baseline_profile,
        },
        "search": None,
    }

    if cfg.mode in {
        "A",
        "local_base",
        "local_base_k2",
    }:
        best = None
        for candidate_k2 in range(1, cfg.n_experts + 1):
            candidate_ratio = _budget_flops_ratio(
                cfg,
                baseline_mode,
                k2=candidate_k2,
            )
            score = abs(candidate_ratio - 1.0)
            if best is None or score < best[0]:
                best = (score, candidate_k2, candidate_ratio)
        if best is not None:
            report["search"] = {
                "kind": "k2",
                "recommended_k2": int(best[1]),
                "flops_ratio_at_recommendation": best[2],
                "grid": "1..n_experts",
            }
    elif cfg.mode in {"B", "B_early"}:
        best = None
        for candidate_k1 in range(1, cfg.n_experts + 1):
            for candidate_k2 in range(1, cfg.n_experts + 1):
                candidate_ratio = _budget_flops_ratio(
                    cfg,
                    baseline_mode,
                    k1=candidate_k1,
                    k2=candidate_k2,
                )
                score = abs(candidate_ratio - 1.0)
                if best is None or score < best[0]:
                    best = (
                        score,
                        candidate_k1,
                        candidate_k2,
                        candidate_ratio,
                    )
        if best is not None:
            report["search"] = {
                "kind": "k1_k2",
                "recommended_k1": int(best[1]),
                "recommended_k2": int(best[2]),
                "flops_ratio_at_recommendation": best[3],
                "grid": "1..n_experts x 1..n_experts",
            }
    elif cfg.mode == "dense":
        # dense 基线的等计算量对照：FFN 隐藏宽度是 dense 唯一
        # 的成本旋钮。默认 top_k * expert_hidden 只对齐「MoE 单次
        # 前向激活参数量」，与 smelt/base 的完整计算图（循环或
        # 全层 MoE）通常并不相等；这里在 1..n_experts*expert_hidden
        # 的整数网格上找解析 FLOPs 比值最接近 1 的宽度，搜索只是
        # 建议，不修改 config。
        best = None
        grid_upper = int(cfg.n_experts) * int(cfg.expert_hidden)
        for candidate_hidden in range(1, grid_upper + 1):
            candidate_ratio = _budget_flops_ratio(
                cfg,
                baseline_mode,
                dense_fnn_hidden=candidate_hidden,
            )
            score = abs(candidate_ratio - 1.0)
            if best is None or score < best[0]:
                best = (score, candidate_hidden, candidate_ratio)
        if best is not None:
            report["search"] = {
                "kind": "dense_fnn_hidden",
                "recommended_dense_fnn_hidden": int(best[1]),
                "flops_ratio_at_recommendation": best[2],
                "grid": f"1..{grid_upper}",
            }
    return report


# ============================================================
# 论文复现口径：arXiv:2609.01343v1
# ============================================================

PAPER_ID = "arXiv:2609.01343v1"

PAPER_URL = "https://arxiv.org/html/2609.01343v1"


# 论文 3.1 / 3.2 / 4.1 节明确给出的训练协议量。这里只收录论文明
# 文写出的数字；学习率、warmup、weight decay、betas、均衡损失系数、
# 初始化、head 几何、专家中间维与数据语料论文均未披露，单列在
# PAPER_UNDISCLOSED 中，不伪装成已复现。
PAPER_PROTOCOL: Dict[str, object] = {
    "optimizer": "AdamW",
    "lr_schedule": "wsd",
    "context_length": 4096,
    "packing": "document_packed_with_segment_attention_masks",
    "global_batch_sequences": 256,
    "tokens_per_step": 256 * 4096,
    "stable_steps": 196075,
    "stable_tokens": 196075 * 256 * 4096,
    "decay_tokens": 10_000_000_000,
    "decay_steps": math.ceil(10_000_000_000 / (256 * 4096)),
    "branch_steps": (10000, 20000, 50000, 100000, 150000, 196075),
    "validation_sources": 39,
}


PAPER_UNDISCLOSED = (
    "learning_rate",
    "warmup_steps",
    "weight_decay",
    "adam_betas",
    "balance_loss_coef",
    "init_scheme",
    "attention_head_dim",
    "n_kv_heads",
    "expert_intermediate_dim",
    "pretraining_corpus",
)


@dataclass(frozen=True)
class PaperCell:
    """论文附录 A 的一个网格单元（基线或 SMELT）。"""

    arch: str
    scale: str
    sparsity: int
    hidden: int
    layers: int
    total_experts: int
    active_experts: int
    active_params: float
    total_params: float
    measured_sparsity: float
    flops_ratio: Optional[float] = None
    kv_ratio: Optional[float] = None


# 附录 A：Baseline 表。字段含义见 table：
# (scale, sparsity label, H, L, total experts, active experts,
#  active params [B], total params [B], measured S)
_PAPER_BASE_ROWS = (
    ("100M", 0, 672, 10, 8, 8, 0.100, 0.10, 0.000),
    ("100M", 85, 672, 10, 64, 8, 0.100, 0.71, 0.860),
    ("100M", 95, 672, 10, 192, 8, 0.101, 2.12, 0.952),
    ("100M", 97, 672, 10, 336, 8, 0.102, 3.70, 0.972),
    ("200M", 0, 1280, 12, 8, 8, 0.207, 0.21, 0.000),
    ("200M", 85, 1280, 12, 64, 8, 0.207, 1.32, 0.843),
    ("200M", 95, 1280, 12, 192, 8, 0.209, 3.87, 0.946),
    ("200M", 97, 1280, 12, 336, 8, 0.212, 6.74, 0.969),
    ("600M", 0, 1792, 20, 8, 8, 0.663, 0.66, 0.000),
    ("600M", 85, 1792, 20, 64, 8, 0.665, 4.28, 0.845),
    ("600M", 95, 1792, 20, 192, 8, 0.670, 12.54, 0.947),
    ("600M", 97, 1792, 20, 336, 8, 0.675, 21.83, 0.969),
    ("1.6B", 0, 2304, 30, 8, 8, 1.629, 1.63, 0.000),
    ("1.6B", 85, 2304, 30, 64, 8, 1.632, 10.55, 0.845),
    ("1.6B", 95, 2304, 30, 192, 8, 1.641, 30.94, 0.947),
    ("1.6B", 97, 2304, 30, 336, 8, 1.651, 53.89, 0.969),
)


# 附录 A：SMELT 表，额外给出 F_SMELT/F_Base 与 KV_SMELT/KV_Base
# 两列（论文报告的匹配后残余比例）。
# (scale, sparsity label, H, L, total experts, active experts,
#  active params [B], total params [B], measured S,
#  F ratio, KV ratio)
_PAPER_SMELT_ROWS = (
    ("100M", 0, 576, 10, 16, 8, 0.071, 0.10, 0.000, 1.081, 1.018),
    ("100M", 85, 576, 10, 96, 8, 0.067, 0.71, 0.868, 1.024, 0.964),
    ("100M", 95, 576, 10, 288, 8, 0.069, 2.12, 0.955, 1.031, 0.964),
    ("100M", 97, 576, 10, 504, 8, 0.070, 3.70, 0.974, 1.039, 0.964),
    ("200M", 0, 1056, 12, 16, 8, 0.142, 0.21, 0.000, 1.039, 1.031),
    ("200M", 85, 1056, 12, 96, 8, 0.140, 1.32, 0.846, 1.021, 1.031),
    ("200M", 95, 1056, 12, 288, 8, 0.142, 3.89, 0.947, 1.029, 1.031),
    ("200M", 97, 1056, 12, 504, 8, 0.145, 6.78, 0.969, 1.037, 1.031),
    ("600M", 0, 1408, 20, 16, 8, 0.458, 0.67, 0.000, 1.046, 1.031),
    ("600M", 85, 1408, 20, 96, 8, 0.443, 4.31, 0.851, 1.007, 1.031),
    ("600M", 95, 1512, 20, 288, 8, 0.453, 12.44, 0.947, 1.024, 0.984),
    ("600M", 97, 1512, 20, 504, 8, 0.459, 21.70, 0.969, 1.031, 0.984),
    ("1.6B", 0, 1848, 30, 16, 8, 1.101, 1.64, 0.000, 1.022, 0.984),
    ("1.6B", 85, 1848, 30, 96, 8, 1.081, 10.45, 0.846, 1.000, 0.984),
    ("1.6B", 95, 1848, 30, 288, 8, 1.091, 30.90, 0.948, 1.004, 0.984),
    ("1.6B", 97, 1848, 30, 504, 8, 1.103, 53.90, 0.970, 1.008, 0.984),
)


PAPER_SCALES = ("100M", "200M", "600M", "1.6B")

PAPER_SPARSITIES = (0, 85, 95, 97)

PAPER_ARCHS = ("base", "smelt")


PAPER_CELLS: Dict[Tuple[str, str, int], PaperCell] = {}

for _row in _PAPER_BASE_ROWS:
    _cell = PaperCell("base", *_row)
    PAPER_CELLS[(_cell.arch, _cell.scale, _cell.sparsity)] = _cell

for _row in _PAPER_SMELT_ROWS:
    _cell = PaperCell("smelt", *_row)
    PAPER_CELLS[(_cell.arch, _cell.scale, _cell.sparsity)] = _cell

del _row, _cell


def _divisors(value: int) -> List[int]:
    """Return all positive divisors of ``value`` in ascending order."""
    if value <= 0:
        return []
    return [d for d in range(1, value + 1) if value % d == 0]


def _normalize_scale(scale: str) -> str:
    """Normalize scale string to canonical form (e.g., '200m' -> '200M')."""
    text = str(scale).strip()
    if text.lower().endswith(("b", "m")):
        text = text[:-1] + text[-1].upper()
    for candidate in PAPER_SCALES:
        if candidate.lower() == text.lower():
            return candidate
    raise ValueError(f"Unknown paper scale {scale!r}; valid options: " + ", ".join(PAPER_SCALES))


def _normalize_sparsity(sparsity: object) -> int:
    """Normalize sparsity value, accepting formats like '95', '95%', or 95."""
    text = str(sparsity).strip().rstrip("%")
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(f"Unknown sparsity {sparsity!r}; valid options: 0, 85, 95, 97") from error
    if value not in PAPER_SPARSITIES:
        raise ValueError(f"Unknown sparsity {sparsity!r}; valid options: 0, 85, 95, 97")
    return value


def parse_paper_cell_label(label: str) -> Tuple[str, int]:
    """Parse paper cell label like ``200M:95`` / ``200M@95`` / ``200M-95`` / ``200M/95``."""

    text = str(label).strip()
    if not text:
        raise ValueError("--paper-cell cannot be empty")
    parts = re.split(r"[:@/\s-]+", text, maxsplit=1)
    if len(parts) != 2:
        # Support compact format like "200M95".
        match = re.fullmatch(r"([0-9.]+[MmBb])([0-9]{1,2})%?", text)
        if not match:
            raise ValueError(
                f"--paper-cell format should be scale:sparsity (e.g., 200M:95), got {label!r}"
            )
        parts = [match.group(1), match.group(2)]
    return _normalize_scale(parts[0]), _normalize_sparsity(parts[1])


def paper_cell(
    scale: str,
    sparsity: object,
    arch: str = "smelt",
) -> PaperCell:
    arch_name = str(arch).strip().lower()
    if arch_name not in PAPER_ARCHS:
        raise ValueError(f"论文网格只有 {', '.join(PAPER_ARCHS)}，收到 {arch!r}")
    key = (
        arch_name,
        _normalize_scale(scale),
        _normalize_sparsity(sparsity),
    )
    if key not in PAPER_CELLS:
        raise ValueError(f"论文附录 A 中没有单元 {key}")
    return PAPER_CELLS[key]


def _analytic_param_counts(cfg: Config) -> Dict[str, int]:
    """按本实现的结构精确统计非 embedding 参数。

    MoE modes (base, smelt, A, B, B_early, local_base, local_base_k2):
      total  = L * (attn + 2*norm + router + E * expert) + final_norm
      active = L * (attn + 2*norm + router + top_k * expert) + final_norm

    Dense mode:
      total  = L * (attn + 2*norm + dense_ffn) + final_norm
      active = total (no sparsity)

    其中 attn = 2*D^2 + 2*D*kv_dim（q/out 各 D^2，k/v 各 D*kv_dim），
    expert = 3*D*H_exp（SwiGLU 的 gate_up 为 D×2H、down 为 H×D）。
    dense_ffn = 3*D*H_dense（结构同 expert，但每层都执行）。
    ``_analytic_param_count_roundtrip`` 在自测里与本实现的
    ``nn.Module`` 参数计数逐位核对。
    """

    dim = int(cfg.d_model)
    head_dim = dim // int(cfg.n_heads)
    kv_dim = int(cfg.effective_n_kv_heads) * head_dim
    layers = int(cfg.n_layers)
    experts = int(cfg.n_experts)
    top_k = int(cfg.top_k)
    hidden = int(cfg.expert_hidden)

    # Per-layer attention + norms (shared across all modes)
    per_layer_attn_norm = 2 * dim * dim + 2 * dim * kv_dim + 2 * dim

    if cfg.mode == "dense":
        dense_hidden = int(cfg.effective_dense_fnn_hidden)
        dense_ffn_params = 3 * dim * dense_hidden
        total = layers * (per_layer_attn_norm + dense_ffn_params) + dim
        active = total
        expert_params = 0
    else:
        per_layer_fixed = per_layer_attn_norm + experts * dim
        expert_params = 3 * dim * hidden
        total = layers * (per_layer_fixed + experts * expert_params) + dim
        active = layers * (per_layer_fixed + top_k * expert_params) + dim

    return {
        "total": int(total),
        "active": int(active),
        "kv_dim": int(kv_dim),
        "head_dim": int(head_dim),
        "expert_params": int(expert_params),
    }


def _paper_base_head_geometry(hidden: int) -> Tuple[int, int, int]:
    """Derive baseline head geometry (paper doesn't disclose; uses reproducible rule).

    Selects the divisible head_dim closest to 64; KV heads = Q heads // 2 (2:1 GQA).
    The paper only requires GQA to match KV cache, not specific head dimensions.
    This choice is recorded in ``derived`` and noted in audits.
    """

    best: Optional[Tuple[int, int, int]] = None
    for n_heads in _divisors(int(hidden)):
        if n_heads < 2:
            continue
        head_dim = max(1, int(hidden) // n_heads)  # guard: head_dim >= 1
        if not 32 <= head_dim <= 128:
            continue
        score = (abs(head_dim - 64), -head_dim, n_heads)
        if best is None or score < best[0]:
            best = (score, n_heads, head_dim)
    if best is None:
        raise ValueError(f"H={hidden}: no valid head geometry with 32≤head_dim≤128")
    n_heads = best[1]
    head_dim = best[2]
    n_kv_heads = max(1, n_heads // 2)
    return n_heads, n_kv_heads, n_kv_heads * head_dim


def _paper_smelt_head_geometry(
    hidden: int,
    target_kv_dim: int,
) -> Tuple[int, int, int]:
    """Derive SMELT head geometry targeting the paper's reported KV ratio.

    Searches over divisible head configurations and KV head counts, prioritizing
    minimal KV dimension error, then head_dim closest to 64. Does not require
    n_heads % n_kv_heads == 0 since the paper doesn't disclose head geometry,
    and budget matching needs arbitrary GQA ratios (see CausalSelfAttention.core
    for uniform mapping).
    """

    best: Optional[Tuple[Tuple[float, int, int], int, int, int]] = None
    for n_heads in _divisors(int(hidden)):
        if n_heads < 2:
            continue
        head_dim = max(1, int(hidden) // n_heads)  # guard: head_dim >= 1
        if not 32 <= head_dim <= 128:
            continue
        for n_kv_heads in range(1, n_heads + 1):
            kv_dim = n_kv_heads * head_dim
            error = abs(kv_dim / float(target_kv_dim) - 1.0)
            score = (round(error, 6), abs(head_dim - 64), n_heads)
            if best is None or score < best[0]:
                best = (score, n_heads, n_kv_heads, kv_dim)
    if best is None:
        raise ValueError(f"H={hidden}: no usable GQA head geometry found")
    return best[1], best[2], best[3]


def _paper_expert_hidden(
    hidden: int,
    layers: int,
    experts: int,
    total_params: float,
    kv_dim: int,
    active_experts: int = 8,
) -> int:
    """Solve for expert hidden dim from paper's total params (aligned to multiple of 8).

    The paper doesn't disclose expert intermediate dim; budget matching treats it
    as a free variable, solved by matching total non-embedding params. Result
    rounded to nearest multiple of 8.
    """

    dim = int(hidden)
    per_layer_fixed = 2 * dim * dim + 2 * dim * int(kv_dim) + 2 * dim + int(experts) * dim
    budget = float(total_params) * 1e9
    denominator = int(layers) * int(experts) * 3 * dim
    if denominator == 0:
        return 8
    raw = (budget - dim - int(layers) * per_layer_fixed) / denominator
    if not math.isfinite(raw) or raw <= 0:
        return 8
    return int(round(raw / 8.0)) * 8


def _paper_config_kwargs(
    cell: PaperCell,
    n_heads: int,
    n_kv_heads: int,
    expert_hidden: int,
) -> Dict[str, object]:
    """Build Config kwargs for a paper grid cell."""
    return {
        "seq_len": int(PAPER_PROTOCOL["context_length"]),
        "d_model": int(cell.hidden),
        "n_heads": int(n_heads),
        "n_kv_heads": int(n_kv_heads),
        "n_layers": int(cell.layers),
        "n_experts": int(cell.total_experts),
        "expert_hidden": int(expert_hidden),
        "top_k": int(cell.active_experts),
        "k1": int(cell.active_experts),
        "k2": int(cell.active_experts),
        "mode": cell.arch,
        # 论文 3.1 节固定 middle 循环两次（r=2）；显式写死，
        # 防止调用方传入非默认 loop_depth 后预设悄悄继承。
        "loop_depth": 2,
        "residual_scaling": "paper",
        # Paper's 1/r loop residual semantics assumes global residual_scale=1.0;
        # explicit changes would multiply again, so reject in preset conflict
        # checks rather than letting fidelity report architectural faithfulness.
        "residual_scale": 1.0,
    }


def paper_preset(
    scale: str,
    sparsity: object,
    arch: str = "smelt",
) -> Dict[str, object]:
    """Construct runnable config for a paper Appendix A grid cell (with derived values).

    Paper discloses H, L, total experts, top-8, loop layout, param/budget targets;
    head geometry and expert hidden are undisclosed. This function derives them by
    fixed rules, records in ``derived``, and provides measured values vs. paper
    targets for ``paper_fidelity_report`` audit. Returned ``config`` can be used
    directly as ``Config(**config)``.
    """

    cell = paper_cell(scale, sparsity, arch)
    base_cell = paper_cell(cell.scale, cell.sparsity, "base")
    base_n_heads, base_n_kv, base_kv_dim = _paper_base_head_geometry(base_cell.hidden)
    if cell.arch == "base":
        n_heads, n_kv_heads, kv_dim = (
            base_n_heads,
            base_n_kv,
            base_kv_dim,
        )
        kv_target = None
    else:
        if cell.kv_ratio is None:
            raise ValueError(f"{cell} missing KV ratio")
        kv_target = int(round(cell.kv_ratio * base_kv_dim))
        if kv_target <= 0:
            raise ValueError(f"KV target must be positive, got {kv_target}")
        n_heads, n_kv_heads, kv_dim = _paper_smelt_head_geometry(
            cell.hidden,
            kv_target,
        )
    expert_hidden = _paper_expert_hidden(
        cell.hidden,
        cell.layers,
        cell.total_experts,
        cell.total_params,
        kv_dim,
        active_experts=cell.active_experts,
    )
    config = _paper_config_kwargs(
        cell,
        n_heads,
        n_kv_heads,
        expert_hidden,
    )
    cfg = Config(**config)
    counts = _analytic_param_counts(cfg)
    flops = int(mode_cost_profile(cfg)["analytic_flops_per_token"])
    return {
        "paper": PAPER_ID,
        "arch": cell.arch,
        "scale": cell.scale,
        "sparsity": cell.sparsity,
        "cell": cell,
        "config": config,
        "derived": {
            "n_heads": int(n_heads),
            "n_kv_heads": int(n_kv_heads),
            "head_dim": int(round(int(cell.hidden) / int(n_heads))),
            "kv_dim": int(kv_dim),
            "base_kv_dim": int(base_kv_dim),
            "kv_target": kv_target,
            "expert_hidden": int(expert_hidden),
            "top_k": int(cell.active_experts),
            "context_length": int(cfg.seq_len),
            "loop_span_layers": (
                cfg.middle_start,
                cfg.middle_end,
            ),
        },
        "measured": {
            "total_params": int(counts["total"]),
            "active_params": int(counts["active"]),
            "flops_per_token": flops,
        },
        "targets": {
            "total_params": float(cell.total_params),
            "active_params": float(cell.active_params),
            "flops_ratio": cell.flops_ratio,
            "kv_ratio": cell.kv_ratio,
            "compute_equivalent_sparsity": cell.measured_sparsity,
        },
    }


def paper_cell_for_config(cfg: Config) -> Optional[PaperCell]:
    """Map a run config back to a paper Appendix A grid cell (returns None if no match).

    Returns None when the config doesn't correspond to any paper grid cell,
    allowing paper_fidelity_report to record the deviation rather than raising.
    """

    if cfg.mode not in PAPER_ARCHS:
        return None
    for cell in PAPER_CELLS.values():
        if cell.arch != cfg.mode:
            continue
        if (
            cell.hidden == int(cfg.d_model)
            and cell.layers == int(cfg.n_layers)
            and cell.total_experts == int(cfg.n_experts)
            and cell.active_experts == int(cfg.top_k)
        ):
            return cell
    return None
