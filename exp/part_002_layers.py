from __future__ import annotations

import functools
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, List, Optional, Sequence, Tuple

from .part_000_config import Config


def document_segment_ids(
    input_ids: torch.Tensor,
    separator: Sequence[int],
) -> torch.Tensor:
    """Detect document separators in token stream, return per-token document IDs.

    New document starts at separator's first byte (doc 0 begins at window start).
    Multi-byte separators match full byte sequence; truncated separators at
    window boundaries are ignored (boundaries outside window don't affect
    visibility inside).

    Returns a tensor of same shape as input_ids, where each entry is the
    document ID (0, 1, 2, ...) for the corresponding token position.
    """
    batch, length = input_ids.shape
    byte_values = [int(byte) for byte in separator]
    if not byte_values or length <= 0:
        return torch.zeros(
            (batch, length),
            dtype=torch.long,
            device=input_ids.device,
        )

    span = length - len(byte_values) + 1
    if span <= 0:
        return torch.zeros(
            (batch, length),
            dtype=torch.long,
            device=input_ids.device,
        )

    # starts[row, pos] = True means a separator is found starting at pos.
    # We AND across byte positions to find full-separator matches.
    starts = torch.ones(
        (batch, span),
        dtype=torch.bool,
        device=input_ids.device,
    )
    for offset, value in enumerate(byte_values):
        starts &= input_ids[:, offset:offset + span] == value

    separator_bytes = bytes(byte_values)
    # Separators with overlapping borders (e.g., "\n\n", "aba") can produce
    # candidate positions that overlap. Group scanning uses non-overlapping
    # greedy matching; if overlapping borders are present we must select
    # non-overlapping matches manually to avoid inserting spurious boundaries.
    self_overlapping = any(
        separator_bytes[:border] == separator_bytes[-border:]
        for border in range(1, len(separator_bytes))
    )

    if self_overlapping and bool(starts.any()):
        # Manual non-overlapping selection for self-overlapping separators.
        starts_cpu = starts.cpu()
        selected_cpu = torch.zeros_like(starts_cpu)
        for row in range(batch):
            next_allowed = 0
            for position in torch.nonzero(
                starts_cpu[row], as_tuple=False
            ).flatten().tolist():
                if position < next_allowed:
                    continue
                selected_cpu[row, position] = True
                next_allowed = position + len(byte_values)
        starts = selected_cpu.to(input_ids.device)

    # boundary[row, pos] = doc_id for token at pos; cumsum along seq dim
    # gives each token its document number. First window token is forced to
    # doc 0 even if it matches the separator.
    boundary = torch.zeros(
        (batch, length),
        dtype=torch.long,
        device=input_ids.device,
    )
    boundary[:, :span] = starts.to(torch.long)
    boundary[:, 0] = 0
    return torch.cumsum(boundary, dim=1)



class CausalSelfAttention(nn.Module):
    """Causal self-attention with optional GQA (Grouped-Query Attention).

    When ``n_kv_heads == n_heads``: uses fused qkv linear (one GEMM, legacy
    checkpoint compatible, MHA saves one projection).
    When ``n_kv_heads < n_heads``: separate Q/K/V projections; K/V width is
    ``n_kv_heads * head_dim``, and GQA routing is applied in ``core()``.
    """

    def __init__(self, cfg: Config):
        """Causal self-attention with grouped-query attention (GQA).

        Parameters
        ----------
        cfg : Config
            Experiment configuration containing ``n_heads``, ``n_kv_heads``,
            ``d_model``, and other model hyperparameters.

        Sets up Q/K/V projection(s) and output projection. For standard MHA
        (``n_kv_heads == n_heads``) a single fused qkv Linear is used; for
        GQA (``n_kv_heads < n_heads``) separate Q, K, V projection layers are
        created and routing is handled in ``core()``.
        """
        super().__init__()

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.effective_n_kv_heads
        self.kv_repeat = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim

        # Fused qkv: n_kv_heads == n_heads preserves legacy checkpoint compat
        # and saves one GEMM. For GQA the K/V width is smaller, requiring
        # separate Q/K/V projections and explicit routing in core().
        if self.n_kv_heads == self.n_heads:
            self.qkv = nn.Linear(
                cfg.d_model,
                3 * cfg.d_model,
                bias=False,
            )
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
        else:
            self.qkv = None
            self.q_proj = nn.Linear(
                cfg.d_model,
                cfg.d_model,
                bias=False,
            )
            self.k_proj = nn.Linear(
                cfg.d_model,
                self.kv_dim,
                bias=False,
            )
            self.v_proj = nn.Linear(
                cfg.d_model,
                self.kv_dim,
                bias=False,
            )

        self.out = nn.Linear(
            cfg.d_model,
            cfg.d_model,
            bias=False,
        )

    def core(
        self,
        x: torch.Tensor,
        attn_mask: Optional["SegmentAttentionMask"] = None,
    ) -> torch.Tensor:
        """Attention core, returns [batch, length, dim] before output projection.

        Caller handles output projection and residual add.
        """
        batch, length, dim = x.shape

        if self.qkv is not None:
            q, k, v = F.linear(x, self.qkv.weight).view(
                batch, length, 3, self.n_heads, self.head_dim
            ).unbind(2)
        else:
            q = self.q_proj(x).view(
                batch,
                length,
                self.n_heads,
                self.head_dim,
            )
            k = self.k_proj(x).view(
                batch,
                length,
                self.n_kv_heads,
                self.head_dim,
            )
            v = self.v_proj(x).view(
                batch,
                length,
                self.n_kv_heads,
                self.head_dim,
            )

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # GQA routing: when kv_repeat > 1 and n_heads is divisible by
        # n_kv_heads, repeat each KV head across its contiguous Q heads
        # (the common case, e.g., n_heads=8, n_kv_heads=4 → each KV head
        # serves 2 Q heads). When n_kv_heads != n_heads but kv_repeat == 1,
        # use uniform index mapping (floor(i * n_kv / n_heads)) so that
        # arbitrary GQA ratios can precisely control KV cache layout; the
        # paper does not disclose head geometry, and budget matching needs
        # this freedom.
        if self.kv_repeat > 1 and self.n_heads % self.n_kv_heads == 0:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)
        elif self.n_kv_heads != self.n_heads:
            index = (
                (torch.arange(self.n_heads) * self.n_kv_heads)
                // self.n_heads
            ).to(device=k.device)
            k = k.index_select(1, index)
            v = v.index_select(1, index)

        if attn_mask is not None:
            # Segment mask includes causal constraint; do not set
            # is_causal=True on the masked path as that would be
            # inconsistent with the segment mask's own causality.
            y = attn_mask.attention(q, k, v)
        else:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=True,
            )

        y = y.transpose(1, 2).contiguous()
        return y.view(batch, length, dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[SegmentAttentionMask] = None,
    ) -> torch.Tensor:
        """Run causal self-attention forward.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``[batch, length, d_model]``.
        attn_mask : Optional[SegmentAttentionMask], optional
            Document-segment attention mask restricting attention within documents.
            If ``None``, a standard causal mask is used.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``[batch, length, d_model]``.
        """
        return F.linear(
            self.core(x, attn_mask), self.out.weight
        )



def _swiglu_backward(
    grad_hidden: torch.Tensor,
    gate_up: torch.Tensor,
    return_hidden: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Shared SwiGLU backward implementation (used by _SwiGLUDown).

    gate_up is [..., 2*hidden] with gate in the first half and up in the
    second half. Chunk splits them. The backward passes two gradients:

    * grad_gate : flows through silu backward into the gate path.
    * grad_up   : receives grad_hidden * up (element-wise mul).

    Both gradients are written into disjoint halves of the original
    gate_up tensor. When return_hidden=True the hidden recomputation
    ``silu(gate) * up`` is also returned for the down-projection weight
    gradient.
    """
    gate, up = gate_up.chunk(2, dim=-1)

    grad_gate_up = torch.empty_like(gate_up)
    grad_gate, grad_up = grad_gate_up.chunk(2, dim=-1)

    # Write grad_hidden * up into the up half of grad_gate_up as input
    # to silu backward; the gate half receives the silu gradient.
    torch.mul(grad_hidden, up, out=grad_up)
    torch.ops.aten.silu_backward.grad_input(
        grad_up,
        gate,
        grad_input=grad_gate,
    )

    # Write silu(gate) * up into the up half of grad_gate_up in-place.
    # Numerically identical to the fused path when gate_up does not
    # require grad (then SiLU is in-place into gate).
    torch.ops.aten.silu.out(gate, out=grad_up)
    hidden = None
    if return_hidden:
        hidden = torch.mul(grad_up, up)
    torch.mul(grad_hidden, grad_up, out=grad_up)
    if return_hidden:
        return grad_gate_up, hidden
    return grad_gate_up



class _SwiGLUDown(torch.autograd.Function):
    """Fused SwiGLU + down-projection autograd node.

    Forward: ``hidden = silu(gate) * up`` then ``down`` via linear or bmm.
    Hidden intermediate is NOT saved in autograd; it is recomputed from
    ``gate_up`` in the backward pass using the same operators, so that
    the backward graph uses minimal memory.

    ``down_weight`` supports two layouts:
    - ``[E, D, H]``: batched experts, down-projection via batch matrix multiply.
    - ``[D, H]``: single expert, down-projection via ``F.linear``.
    """

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_weight: torch.Tensor,
    ) -> torch.Tensor:
        # gate and up are views of gate_up's two halves; saving gate_up
        # enables hidden recomputation in backward. forward runs in
        # no_grad by default, so use requires_grad to decide what to save.
        # backward 需要对两个输入都回传梯度：只要任一输入参与训练
        # （例如冻结 gate_up、只训 down 投影的部分微调）就必须保存，
        # 否则 backward 里 ctx.saved_tensors 为空、以难懂的
        # ValueError 崩溃。
        gate, up = gate_up.chunk(2, dim=-1)

        if gate_up.requires_grad or down_weight.requires_grad:
            ctx.save_for_backward(gate_up, down_weight)

        # SiLU of gate, then element-wise multiply by up.
        hidden = (F.silu(gate) * up)

        # Under autocast the weight dtype may differ from activation dtype;
        # align them so the downstream linear/bmm is numerically identical.
        if down_weight.dtype != hidden.dtype:
            down_weight = down_weight.to(hidden.dtype)

        if down_weight.dim() == 3:
            return torch.bmm(hidden, down_weight)
        return F.linear(hidden, down_weight)

    @staticmethod
    def backward(
        ctx,
        grad_out: torch.Tensor,
    ) -> tuple:
        gate_up, down_weight = ctx.saved_tensors

        # Align weight dtype for the backward computation; restore on return.
        compute_weight = down_weight
        if compute_weight.dtype != grad_out.dtype:
            compute_weight = compute_weight.to(grad_out.dtype)

        if down_weight.dim() == 3:
            # bmm backward: grad_hidden = grad_out @ down_weight^T
            # (hidden: [E, rows, H], down_weight: [E, H, D],
            #  grad_out: [E, rows, D]).
            grad_hidden = torch.bmm(grad_out, compute_weight.swapaxes(-1, -2))
            # Also compute gate_up backward (SwiGLU) and weight gradient.
            grad_gate_up, hidden = _swiglu_backward(
                grad_hidden,
                gate_up,
                return_hidden=True,
            )
            # grad_down_weight = hidden^T @ grad_out
            grad_weight = torch.bmm(
                hidden.transpose(1, 2),
                grad_out,
            )
        else:
            # F.linear backward: grad_hidden = grad_out @ W^T
            # (input may have arbitrary leading dims, weight grad is summed
            # over all leading dims matching the flattened convention).
            grad_hidden = torch.matmul(grad_out, compute_weight)
            grad_gate_up, hidden = _swiglu_backward(
                grad_hidden,
                gate_up,
                return_hidden=True,
            )
            # Weight gradient: sum over all leading dims.
            grad_weight = torch.matmul(
                grad_out.reshape(
                    -1,
                    grad_out.size(-1),
                ).transpose(0, 1),
                hidden.reshape(-1, hidden.size(-1)),
            )

        if grad_weight.dtype != down_weight.dtype:
            grad_weight = grad_weight.to(down_weight.dtype)

        return grad_gate_up, grad_weight



class Expert(nn.Module):
    """SwiGLU Expert."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()

        # [dim, 2*hidden] linear split on last dim as [gate; up];
        # each output is still an independent dot product.
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused gate/up output goes directly into SwiGLU + down-projection.
        gate_up = F.linear(x, self.gate_up.weight)

        # In eval (no_grad/inference_mode), compute in-place for speed;
        # numerically identical to fused node forward.
        if gate_up.requires_grad:
            return _SwiGLUDown.apply(gate_up, self.down.weight)

        gate, up = gate_up.chunk(2, dim=-1)
        hidden = (F.silu(gate) * up)
        return F.linear(hidden, self.down.weight)

    def _load_from_state_dict(
        self,
        state_dict: dict,
        prefix: str,
        *args,
        **kwargs,
    ):
        # Legacy checkpoints saved gate.weight / up.weight separately;
        # concatenate in [gate; up] order to match forward's chunk split.
        old_gate = prefix + "gate.weight"
        old_up = prefix + "up.weight"

        if old_gate in state_dict and old_up in state_dict:
            state_dict[prefix + "gate_up.weight"] = torch.cat(
                [
                    state_dict.pop(old_gate),
                    state_dict.pop(old_up),
                ],
                dim=0,
            )

        super()._load_from_state_dict(
            state_dict,
            prefix,
            *args,
            **kwargs,
        )



# ============================================================
# Sparse MoE
# ============================================================

# 填充缓冲的全局额度。
_MOE_PADDED_CACHE_MAX_BYTES = 64 * 1024 * 1024


# 填充缓冲账本：{模块: 已用字节数}。
_MOE_PADDED_CACHE_REGISTRY: (
    "weakref.WeakKeyDictionary[object, int]"
) = weakref.WeakKeyDictionary()



# dispatch 行下标的额度（每模块）。
_MOE_ARANGE_CACHE_MAX_BYTES = 1024 * 1024



@functools.lru_cache(maxsize=None)
def _dtype_element_size(dtype: torch.dtype) -> int:
    """dtype 的每元素字节数。"""
    return torch.empty(0, dtype=dtype).element_size()



class _StackedExpertWeights(torch.autograd.Function):
    """
    专家权重 stack 的梯度出口。

    forward 原样返回 stack；backward 按专家把上游梯度切成
    逐专家切片返回，与 torch.stack 反向的语义一致。autocast
    下 stack 为 autocast dtype（bf16/fp16），反向先把上游梯度
    转换回参数 dtype 再切分，与「参数 -> 转换 -> stack」
    计算图中转换节点反向的数值完全一致。
    """

    @staticmethod
    def forward(ctx, stacked: torch.Tensor, *weights: torch.Tensor):
        # 逐专家切片的形状；stack 要求各专家权重同形。
        ctx.shapes = [weight.shape for weight in weights]
        # 参数 dtype；stack 可能已是 autocast dtype。
        ctx.weight_dtype = (
            weights[0].dtype if weights else stacked.dtype
        )
        return stacked

    @staticmethod
    def backward(ctx, grad_stacked: torch.Tensor) -> tuple:
        if grad_stacked.dtype != ctx.weight_dtype:
            grad_stacked = grad_stacked.to(ctx.weight_dtype)

        return (None,) + tuple(
            grad_stacked[index].reshape(shape)
            for index, shape in enumerate(ctx.shapes)
        )



class _MergeExpertOutputs(torch.autograd.Function):
    """
    dispatch 的输出侧：把各专家输出散射回原始 assignment 顺序。

    forward 把各专家输出写回原始 assignment 顺序的缓冲；
    backward 按 perm 收集梯度，再按计数切成各专家输出的
    梯度视图。
    """

    @staticmethod
    def forward(
        ctx,
        perm: torch.Tensor,
        counts: list,
        *expert_outputs: torch.Tensor,
    ) -> torch.Tensor:
        ctx.counts = counts

        perm_long = perm.to(torch.int64)
        if any(t.requires_grad for t in expert_outputs):
            ctx.save_for_backward(perm_long)

        first = expert_outputs[0]

        # 输出缓冲按非空专家输出分配 dtype；空段是 dispatch
        # 输入的空切片占位，不参与 dtype 判定。
        output_dtype = next(
            (
                tensor.dtype
                for tensor, count in zip(expert_outputs, counts)
                if count > 0
            ),
            first.dtype,
        )

        outputs = torch.zeros(
            perm.numel(),
            first.size(-1),
            dtype=output_dtype,
            device=first.device,
        )

        # 散射下标按计数切分，与各专家输出、计数对齐；
        # 空段仍按计数占位，不产生 index_copy_。
        for out, index, count in zip(
            expert_outputs,
            perm_long.split(counts),
            counts,
        ):
            if count == 0:
                continue

            outputs.index_copy_(0, index, out)

        return outputs

    @staticmethod
    def backward(
        ctx,
        grad_outputs: torch.Tensor,
    ) -> tuple:
        (perm,) = ctx.saved_tensors

        grad_sorted = grad_outputs.index_select(0, perm)

        segment_grads = grad_sorted.split(ctx.counts, dim=0)

        return (None, None) + tuple(segment_grads)



class _GatherPaddedExpertOutputs(torch.autograd.Function):
    """
    把填充缓冲中的各专家有效输出按原始 assignment 顺序取回。

    ``source[a]`` 是原始 assignment a 在填充缓冲中的行号；
    反向按同一映射把上游梯度写回填充缓冲，未使用的填充行
    梯度恒为 0。溢出路径中 ``source`` 的溢出行指向专家
    scratch 行，这些行的上游梯度在回退结果覆盖后恒为 0。
    """

    @staticmethod
    def forward(
        ctx,
        padded: torch.Tensor,
        source: torch.Tensor,
    ) -> torch.Tensor:
        ctx.shape = padded.shape
        ctx.dtype = padded.dtype
        ctx.device = padded.device

        source_long = source.to(torch.int64)
        final = padded.index_select(0, source_long)

        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(source_long)
        return final

    @staticmethod
    def backward(
        ctx,
        grad_final: torch.Tensor,
    ) -> tuple:
        (source,) = ctx.saved_tensors

        grad_padded = torch.zeros(
            ctx.shape,
            dtype=ctx.dtype,
            device=ctx.device,
        )
        grad_padded.index_copy_(0, source, grad_final)

        return grad_padded, None
