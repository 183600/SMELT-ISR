from __future__ import annotations

import contextlib
import functools
import hashlib
import math
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, List, Optional, Tuple

from .part_000_config import Config


class SparseMoE(nn.Module):
    """
    Token-level top-k MoE.

    Input:
        x: [batch, time, dim]

    Output:
        merged: [batch, time, dim]
        aux_loss: scalar
    """

    def __init__(self, cfg: Config):
        """Initialize SparseMoE module.

        Parameters
        ----------
        cfg : Config
            Experiment configuration. Required fields:
            - ``n_experts``: number of MoE experts
            - ``balance_coef``: load-balancing auxiliary loss coefficient
            - ``d_model``: transformer hidden dimension
            - ``n_heads``, ``n_kv_heads``: attention heads (for routing)
            - ``expert_hidden``: expert intermediate dimension

        Sets up the router linear layer, ModuleList of Expert modules,
        routing diagnostic probes (RQ3/RQ4), zero-padded inference buffers,
        weight-stack invalidation counters, and dispatch arange caches.
        """
        super().__init__()

        self.n_experts = cfg.n_experts
        self.balance_coef = cfg.balance_coef
        self.router = nn.Linear(
            cfg.d_model,
            cfg.n_experts,
            bias=False,
        )

        self.experts = nn.ModuleList([
            Expert(
                cfg.d_model,
                cfg.expert_hidden,
            )
            for _ in range(cfg.n_experts)
        ])

        # Routing diagnostic probe (RQ3/RQ4): None by default, attached only
        # during analyze_routing's diagnostic forward pass.
        self._routing_probe = None

        # Routing interventions (RQ4 functional verification): None by default.
        #   _routing_override(indices, weights, logits) returns rewritten
        #       (indices, weights) for counterfactuals like "routing shuffle";
        #   _expert_drop_index zeros out specified expert's output for causal
        #       importance measurement via "expert drop".
        # Only mounted on explicit eval paths; training path unaffected.
        self._routing_override = None
        self._expert_drop_index: Optional[int] = None

        # Zero-padded buffers for inference: used when grad disabled, keyed by
        # (device, dtype, rows, dim); training (grad enabled) needs fresh
        # buffers each forward since padded buffer enters graph via bmm.
        self._padded_buffers: Dict[tuple, torch.Tensor] = {}

        # Batched expert weight stacks: keys "gate_up" / "down", values
        # (param version signature, invalidation generation, stack buffer).
        self._weight_stacks: Dict[
            str, Tuple[tuple, int, torch.Tensor]
        ] = {}

        # Invalidation generation: incremented by invalidate_weight_cache.
        self._weight_cache_generation = 0

        # Expert weight parameter references.
        self._expert_gate_up_weights: List[torch.Tensor] = []
        self._expert_down_weights: List[torch.Tensor] = []
        self._refresh_expert_weight_lists()

        # dispatch row index aranges: key (device, dtype, n).
        self._aranges: Dict[
            Tuple[torch.device, torch.dtype, int], torch.Tensor
        ] = {}
        self._arange_bytes = 0

    def _refresh_expert_weight_lists(self) -> None:
        self._expert_gate_up_weights = [
            expert.gate_up.weight for expert in self.experts
        ]
        self._expert_down_weights = [
            expert.down.weight for expert in self.experts
        ]

    def _cached_arange(
        self,
        device: torch.device,
        n: int,
        dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        """
        Return dispatch row index arange.

        Tensor is read-only (consumers are out-of-place), total size capped
        by _MOE_ARANGE_CACHE_MAX_BYTES, cleared on device move via _apply.
        CUDA uses int32 indices, CPU keeps int64.
        """
        key = (device, dtype, n)
        cached = self._aranges.get(key)
        if cached is not None:
            return cached

        tensor = torch.arange(n, device=device, dtype=dtype)
        bytes_needed = n * tensor.element_size()
        if (
            self._arange_bytes + bytes_needed
            <= _MOE_ARANGE_CACHE_MAX_BYTES
        ):
            self._aranges[key] = tensor
            self._arange_bytes += bytes_needed
        return tensor

    def _apply(self, fn, recurse=True):
        # .to() / .float() etc. may replace param tensors wholesale (no
        # version bump); related stacks, padded buffers, and aranges must
        # be rebuilt.
        self._weight_stacks.clear()
        self.clear_padded_buffer_cache()
        self._aranges.clear()
        self._arange_bytes = 0
        result = super()._apply(fn, recurse=recurse)
        self._refresh_expert_weight_lists()
        return result

    def clear_padded_buffer_cache(self) -> None:
        """Release this module's inference padded buffers and return quota."""
        self._padded_buffers.clear()
        _MOE_PADDED_CACHE_REGISTRY.pop(self, None)

    def invalidate_weight_cache(self) -> None:
        """Mark stacks stale; next forward refreshes on first use."""
        self._weight_cache_generation += 1

    def _cached_weight_stack(
        self,
        key: str,
        weights: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Return [n_experts, ...] expert weight stack.

        Stack keyed by (autocast dtype, version, data_ptr): normal in-place
        updates (e.g., load_state_dict) advance version and trigger refresh;
        but fused AdamW in-place updates don't bump version, so training loop
        calls invalidate_weight_cache after optimizer.step() to increment
        invalidation generation; first use writes fresh params to buffer. Param
        tensor replacement or device move triggers rebuild via _apply. CUDA
        autocast uses autocast dtype. For backward, _StackedExpertWeights
        scatters gradients back to params, matching "torch.stack + bmm"
        semantics under autocast.
        """
        first = weights[0]
        target_dtype = self._autocast_target_dtype(first)
        if target_dtype is None:
            target_dtype = first.dtype

        shape = (len(weights), *first.shape)
        signature = (
            target_dtype,
            *(
                (weight._version, weight.data_ptr())
                for weight in weights
            ),
        )

        generation = self._weight_cache_generation
        cached = self._weight_stacks.get(key)

        # 反向路径不能使用 inference_mode 下创建的张量（不能
        # 作为保存张量入图），需要时重建。
        reusable_buffer = cached is not None and (
            not torch.is_grad_enabled()
            or not torch.is_inference(cached[2])
        )

        if (
            reusable_buffer
            and cached[0] == signature
            and cached[1] == generation
        ):
            stacked = cached[2]
        else:
            refreshable = (
                reusable_buffer
                and cached[2].shape == shape
                and cached[2].dtype == target_dtype
                and cached[2].device == first.device
            )

            # inference_mode(False) 保证缓冲不携带 inference 标记，
            # 之后可在 no_grad 与训练路径上原地刷新。
            with torch.inference_mode(False), torch.no_grad():
                if refreshable:
                    stacked = cached[2]
                else:
                    stacked = torch.empty(
                        shape,
                        dtype=target_dtype,
                        device=first.device,
                    )
                # 转换语义与 stack 后 .to() 相同；_foreach_copy_
                # 逐专家拷贝（不可用时回退循环）。
                if hasattr(torch, "_foreach_copy_"):
                    torch._foreach_copy_(
                        list(stacked.unbind(0)),
                        list(weights),
                    )
                else:
                    for index, weight in enumerate(weights):
                        stacked[index].copy_(weight)

            self._weight_stacks[key] = (
                signature,
                generation,
                stacked,
            )

        if not torch.is_grad_enabled() or not any(
            weight.requires_grad for weight in weights
        ):
            return stacked

        return _StackedExpertWeights.apply(stacked, *weights)

    def route(
        self,
        x: torch.Tensor,
        top_k: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        tokens_flat = self._cast_for_autocast(
            x.reshape(-1, x.size(-1))
        )

        router_logits = F.linear(
            tokens_flat,
            self.router.weight,
        ).float()

        top_logits, top_indices = router_logits.topk(
            top_k,
            dim=-1,
        )

        # top-k softmax equals renormalized full softmax; apply directly.
        #
        # For top_k == 1, can't set weight to constant 1: discrete argmax
        # is non-differentiable, constant weight blocks language modeling
        # loss gradient from router (only load-balancing loss would train it;
        # balance_coef=0 ablation arms would leave router stuck at init).
        # Use Switch Transformer convention: take selected expert's probability
        # from full softmax as gating weight; differentiable, gradients flow
        # back through gating scaling.
        if top_k == 1:
            full_probs = router_logits.softmax(dim=-1)
            top_weights = full_probs.gather(-1, top_indices)
        else:
            top_weights = top_logits.softmax(dim=-1)

        # Routing intervention (counterfactual eval only): rewrite selection
        # before counting/aux loss so dispatch and load stats use intervened
        # assignment.
        if self._routing_override is not None:
            top_indices, top_weights = self._routing_override(
                top_indices,
                top_weights,
                router_logits,
            )

        # Top-k Switch-style load-balancing loss.
        # f_i = "fraction of tokens assigned to expert i" (token-count
        # denominator); under uniform routing E * sum(f_i * P_i) = top_k,
        # so balancing strength grows linearly with routing width; when
        # comparing across k, scale balance_coef proportionally (keep
        # balance_coef * k constant). counts via bincount (no ones_like
        # allocation), output int64; dispatch index arithmetic matches
        # per-token counting semantics.
        flat_assignments = top_indices.reshape(-1)
        counts = torch.bincount(
            flat_assignments,
            minlength=self.n_experts,
        )

        # Aux load-balancing term only consumed when grad enabled (total loss,
        # training metrics); eval/inference paths (evaluate, measure_efficiency,
        # no_grad self-test) don't read this scalar, return zero directly.
        if torch.is_grad_enabled() and self.balance_coef > 0.0:
            router_probs = router_logits.softmax(dim=-1)

            # counts explicitly to fp32, matching soft_load (router_logits
            # already .float()); normalization done in-place.
            hard_load = counts.float()
            hard_load = hard_load / tokens_flat.size(0)

            soft_load = router_probs.mean(dim=0)

            # Sum f_i * P_i per expert.
            aux_loss = self.n_experts * torch.dot(
                hard_load,
                soft_load,
            )
        else:
            aux_loss = router_logits.new_zeros(())

        # Routing diagnostics (RQ3/RQ4): only recorded in explicitly probed
        # analysis forward; training path has _routing_probe = None.
        if self._routing_probe is not None:
            self._routing_probe.record(
                self,
                x,
                top_indices,
                top_weights,
                router_logits,
            )

        return (
            tokens_flat,
            top_indices,
            top_weights,
            counts,
            aux_loss,
        )

    def _autocast_target_dtype(
        self,
        tensor: torch.Tensor,
    ) -> Optional[torch.dtype]:
        """
        Under CUDA autocast, return target autocast dtype for tensor;
        otherwise return None (no conversion needed).
        """
        if not tensor.is_cuda or not torch.is_autocast_enabled():
            return None

        try:
            return torch.get_autocast_dtype("cuda")
        except AttributeError:
            return torch.get_autocast_gpu_dtype()

    def _cast_for_autocast(
        self,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert tensor to autocast dtype under CUDA autocast; otherwise
        return as-is.
        """
        dtype = self._autocast_target_dtype(tensor)
        if dtype is None:
            return tensor
        return tensor.to(dtype)

    def _padded_buffer(
        self,
        dtype: torch.dtype,
        device: torch.device,
        rows: int,
        dim: int,
    ) -> Optional[torch.Tensor]:
        """
        Return padded buffer when grad disabled, else None (training needs
        fresh buffer each forward since padded buffer enters graph via bmm).

        Eval path only reads rows written by index_copy_ (other rows' bmm
        outputs never gathered), so stale values (including NaN/Inf) in
        old buffers never enter results.
        """
        if torch.is_grad_enabled():
            return None

        key = (device, dtype, rows, dim)
        buffer = self._padded_buffers.get(key)
        if buffer is not None:
            return buffer

        bytes_needed = (
            rows * dim * _dtype_element_size(dtype)
        )
        cached_total = sum(_MOE_PADDED_CACHE_REGISTRY.values())
        if (
            cached_total + bytes_needed
            > _MOE_PADDED_CACHE_MAX_BYTES
        ):
            return None

        # inference_mode(False) ensures buffer has no inference flag,
        # usable under both inference_mode and no_grad.
        with torch.inference_mode(False), torch.no_grad():
            buffer = torch.zeros(
                rows,
                dim,
                dtype=dtype,
                device=device,
            )

        self._padded_buffers[key] = buffer
        _MOE_PADDED_CACHE_REGISTRY[self] = (
            _MOE_PADDED_CACHE_REGISTRY.get(self, 0) + bytes_needed
        )
        return buffer

    def _batched_experts_forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute expert computation on batched input [n_experts, rows, dim].

        Expert weights stacked into batched matrices, two-layer GEMM via
        bmm; backward scatters gradients to expert params via slices,
        checkpoint format unchanged. SwiGLU semantics match Expert.forward
        exactly. Padded rows' input is exact 0: forward output 0, weight
        gradient contribution always 0.
        """
        gate_up_weight = self._cached_weight_stack(
            "gate_up",
            self._expert_gate_up_weights,
        )

        gate_up = torch.bmm(
            inputs,
            gate_up_weight.swapaxes(-1, -2),
        )

        down_weight = self._cached_weight_stack(
            "down",
            self._expert_down_weights,
        )

        if gate_up.requires_grad:
            # SwiGLU 与下投影的组合节点。
            return _SwiGLUDown.apply(gate_up, down_weight.swapaxes(-1, -2))

        gate, up = gate_up.chunk(2, dim=-1)
        hidden = (F.silu(gate) * up)

        return torch.bmm(
            hidden,
            down_weight.swapaxes(-1, -2),
        )

    def dispatch(
        self,
        flat: torch.Tensor,
        top_indices: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute expert computation for each token-expert assignment.

        General path (n_experts > 1 and top_k != n_experts) allocates
        capacity cap per expert (actual max bucket under balanced routing,
        bounded mean upper bound under skewed; see notes below): sorted
        expert segments scattered into [n_experts, cap, dim] zero-padded
        buffer, batched bmm handles all in-capacity experts; overflow
        assignments computed separately via per-expert 2D forward.
        Semantics match per-expert loop (in-cap bmm, overflow per-expert
        linear, both exact).

        Returns:
            [num_tokens, top_k, dim]
        """
        num_tokens, top_k = top_indices.shape
        dim = flat.size(-1)

        # Single expert: all tokens route to same expert, sort is identity.
        if self.n_experts == 1:
            expert_flat = self._cast_for_autocast(flat)

            if top_k == 1:
                return self.experts[0].forward(expert_flat).unsqueeze(1)

            # All assignments point to same expert: compute [N, dim] then
            # expand slot dim. expand is stride=0 view, must use reshape
            # not view afterward.
            return self.experts[0].forward(expert_flat).unsqueeze(
                1
            ).expand(
                num_tokens,
                top_k,
                dim,
            )

        # Dense routing (top_k == n_experts): every token assigned to all
        # experts. All experts share same input; expand batch dim, batched
        # bmm computes all, then gather back to [token, slot] positions.
        if top_k == self.n_experts:
            expert_flat = self._cast_for_autocast(flat)

            per_expert = self._batched_experts_forward(
                expert_flat.unsqueeze(0).expand(
                    self.n_experts,
                    num_tokens,
                    dim,
                )
            ).transpose(0, 1)
            gather_index = top_indices.unsqueeze(-1).expand(
                num_tokens,
                top_k,
                dim,
            )
            return per_expert.gather(1, gather_index)

        flat_assignments = top_indices.reshape(-1)

        # Narrowing only applies to sort key: torch.sort returns int64
        # indices regardless of key dtype; subsequent index_select gathers
        # and index_copy_ scatters unaffected; CPU indices must stay int64,
        # so only narrow on CUDA.
        if flat_assignments.is_cuda:
            flat_assignments = flat_assignments.to(torch.int32)

        # Sort by expert id: each expert's inputs contiguous after sort,
        # sliced by segment. Row order within expert doesn't matter (experts
        # compute per-row independently, scatter indices disjoint), so no
        # stable sort needed; torch.sort is deterministic on equal inputs.
        # Sorted values = expert id per sorted row (sorted_expert_ids).
        sorted_expert_ids, sort_perm = torch.sort(flat_assignments)

        # Flattened assignment index j corresponds to token j // top_k;
        # top_k == 1: sort indices are token indices directly.
        if top_k == 1:
            sorted_token_positions = sort_perm
        elif top_k == 2:
            # Non-negative int64 div 2 == arithmetic right shift (exact, floor).
            sorted_token_positions = sort_perm >> 1
        else:
            sorted_token_positions = sort_perm.div(
                top_k,
                rounding_mode="floor",
            )

        # Gather input by sort indices. Under autocast, convert first then
        # gather: result is already target dtype, same as gather-then-convert.
        gather_source = self._cast_for_autocast(flat)
        tokens_sorted = gather_source.index_select(0, sorted_token_positions)

        total = tokens_sorted.size(0)
        device = tokens_sorted.device
        n_experts = self.n_experts

        # Capacity upper bound: base cap = ceil(total / n_experts), plus
        # 1-sigma static margin (depends only on assignment count). Actual
        # cap tightened by this step's max bucket, 32-aligned. Extra rows
        # are exact 0 padding (no output change); if max bucket exceeds
        # static cap, per-expert fallback below preserves semantics.
        static_cap = -(-total // max(n_experts, 1))
        static_cap += math.isqrt(max(1, static_cap)) + 1

        # Expert segment start rows in sorted sequence (exclusive prefix sum).
        starts = torch.cumsum(counts, dim=0)
        starts.sub_(counts)

        # Narrow indices to int32 on CUDA (matches sort key above).
        # Extreme row counts near int32 max still use int64 to avoid overflow.
        index_dtype = (
            torch.int32
            if device.type == "cuda" and total < 2 ** 31
            else torch.int64
        )
        if index_dtype == torch.int32:
            starts = starts.to(index_dtype)

        # Overflow check only needs per-expert assignment counts: each
        # expert's segment is contiguous in sorted sequence, local row
        # numbers 0..counts[e]-1, so "has overflow" <=> max(counts) > cap.
        counts_list = counts.tolist()
        bucket = max(counts_list) if counts_list else 0
        cap = static_cap
        if bucket > 0:
            cap = min(
                static_cap,
                -(-bucket // 32) * 32,
            )
        has_overflow = bucket > cap

        # Row indices.
        row_ids = self._cached_arange(
            device,
            total,
            index_dtype,
        )

        # Per-expert stride in padded buffer. With overflow, extra scratch
        # row: overflow writes to expert's scratch row (valid rows untouched),
        # output later overwritten by fallback result.
        stride = cap + 1 if has_overflow else cap

        # dest[j] = sorted_expert_ids[j] * stride + local[j]; overflow path
        # clamps local to cap so overflow rows land on scratch row.
        if has_overflow:
            local = (
                row_ids
                - starts.index_select(0, sorted_expert_ids)
            )
            dest = (
                sorted_expert_ids.to(index_dtype) * stride
                + local.clamp_(max=cap)
            )
        else:
            expert_offsets = (
                self._cached_arange(
                    device,
                    n_experts,
                    index_dtype,
                ) * stride
                - starts
            ).index_select(0, sorted_expert_ids)
            dest = row_ids + expert_offsets

        padded = self._padded_buffer(
            tokens_sorted.dtype,
            device,
            n_experts * stride,
            dim,
        )
        if padded is None:
            padded = tokens_sorted.new_zeros(
                n_experts * stride,
                dim,
            )

        dest_long = dest.to(torch.int64)
        # index_put out-of-place keeps tokens_sorted in the autograd graph so
        # expert-output gradients flow back to input x (index_copy_ would
        # sever the graph on the leaf padded buffer).
        padded = padded.index_put((dest_long,), tokens_sorted)

        # Zero out scratch rows for overflow to avoid double gradient.
        # Scratch row (index cap within each expert's stride) receives
        # inputs from multiple overflow assignments via index_copy_. During
        # batched forward it computes single output for last overflow input.
        # _GatherPaddedExpertOutputs gathers this single output for ALL
        # overflow positions, backward accumulates gradients from all
        # overflow positions into scratch row input (last overflow row's
        # input). Meanwhile fallback index_copy_ on final provides correct
        # per-overflow gradients via separate expert forwards. This causes
        # last overflow row to receive double gradients. Zeroing scratch
        # rows here makes batched forward output zeros for them, so
        # _GatherPaddedExpertOutputs gathers zeros and contributes no
        # gradient for overflow positions; fallback provides correct grads.
        if has_overflow:
            scratch_indices = (
                torch.arange(n_experts, device=device) * stride + cap
            )
            padded = padded.index_put(
                (scratch_indices,),
                torch.zeros(
                    n_experts, dim,
                    device=padded.device,
                    dtype=padded.dtype,
                ),
            )

        if not has_overflow:
            # Regular path: tokens_sorted no longer referenced by anyone
            # (index_select / index_copy_ backward only saves indices);
            # overflow path below still needs tokens_sorted, keep reference.
            del tokens_sorted

        out = self._batched_experts_forward(
            padded.view(n_experts, stride, dim)
        ).view(n_experts * stride, dim)

        # Scatter back to original (unsorted) assignment order: sort_perm[j]
        # is original position of sorted row j, so source[sort_perm[j]] = dest[j].
        source = dest.new_empty(total)
        source.scatter_(0, sort_perm.to(torch.int64), dest_long)
        final = _GatherPaddedExpertOutputs.apply(
            out,
            source.to(torch.int64),
        )

        # Overflow fallback: capacity-excess assignments computed by
        # corresponding expert's 2D forward, written to same buffer. Sorted
        # segments contiguous; overflow rows are exactly tail count-cap rows.
        if has_overflow:
            experts = self.experts
            segment_start = 0
            for expert_index, count in enumerate(counts_list):
                if count > cap:
                    rows = slice(
                        segment_start + cap,
                        segment_start + count,
                    )
                    expert_out = experts[expert_index].forward(
                        tokens_sorted[rows]
                    )
                    final = final.index_put(
                        (sort_perm[rows].to(torch.int64),),
                        expert_out,
                    )
                segment_start += count

        return final.view(num_tokens, top_k, dim)

    def unmerged(
        self,
        x: torch.Tensor,
        top_k: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        flat, top_indices, top_weights, counts, aux_loss = self.route(
            x,
            top_k,
        )

        expert_outputs = self.dispatch(
            flat,
            top_indices,
            counts,
        )

        # dispatch 的 n_experts == 1 分支返回 expand 视图，
        # 此处用 reshape 处理非连续输入。
        expert_outputs = expert_outputs.reshape(
            *x.shape[:-1],
            top_k,
            x.size(-1),
        )

        top_weights = top_weights.view(
            *x.shape[:-1],
            top_k,
        )

        top_indices = top_indices.view(
            *x.shape[:-1],
            top_k,
        )

        # Expert drop intervention: zero out specified expert's output (routing
        # and gating unchanged), measures "this expert's causal contribution
        # to current token". No mean replacement to avoid out-of-distribution
        # input; loss increase magnitude is direct evidence of expert's
        # functional importance.
        if self._expert_drop_index is not None:
            drop = int(self._expert_drop_index)
            mask = (top_indices == drop).to(
                expert_outputs.dtype
            )
            expert_outputs = expert_outputs * (
                1.0 - mask.unsqueeze(-1)
            )

        return (
            expert_outputs,
            top_weights,
            top_indices,
            aux_loss,
        )

    def merge(
        self,
        expert_outputs: torch.Tensor,
        top_weights: torch.Tensor,
        out_shape: torch.Size,
        residual: Optional[torch.Tensor] = None,
        residual_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Gating-weighted merge of expert outputs [..., top_k, dim].

        Weighted sum via per-slot mul + addcmul, equiv. to broadcast
        multiply then sum over top_k dim; dtype mismatch (autocast
        residual stream higher precision) handled by type promotion
        merging residual, semantics unchanged. All paths out-of-place,
        don't modify caller's tensors.
        """
        top_k = expert_outputs.size(-2)
        dim = expert_outputs.size(-1)

        # top_k == 1: gating weight is selected expert's full softmax prob
        # (Switch-style, see route comment), not identity 1.0; weighted
        # sum reduces to per-row multiply-by-prob then add residual.
        if top_k == 1:
            weighted = expert_outputs.reshape(-1, dim)
            gate_weights = top_weights.reshape(-1, 1).to(weighted.dtype)
            weighted = weighted * gate_weights

            if residual is not None:
                residual_flat = residual.reshape(-1, dim)

                # Same dtype: "scale + residual add" stays out-of-place.
                if weighted.dtype == residual_flat.dtype:
                    if residual_scale != 1.0:
                        weighted = weighted.mul(residual_scale)
                    return weighted.add(residual_flat).view(out_shape)

                return torch.add(
                    residual_flat,
                    weighted,
                    alpha=residual_scale,
                ).view(out_shape)

            return weighted.view(out_shape)

        # Expand weights to slot dim and convert dtype.
        gate_weights = top_weights.to(
            expert_outputs.dtype
        ).unsqueeze(-1)

        # Keep expert_outputs / gate_weights out-of-place; unbind slot
        # views equivalent to sequential select.
        expert_slots = expert_outputs.unbind(-2)
        gate_slots = gate_weights.unbind(-2)

        weighted_sum = expert_slots[0].mul(gate_slots[0])
        for index in range(1, top_k):
            weighted_sum = weighted_sum + expert_slots[index] * gate_slots[index]

        weighted_sum = weighted_sum.reshape(out_shape)

        if residual is not None:
            # Same dtype: in-place accumulate; dtype mismatch (autocast):
            # use add(alpha=) for "scale + residual add".
            if weighted_sum.dtype == residual.dtype:
                if residual_scale != 1.0:
                    weighted_sum = weighted_sum * residual_scale
                return weighted_sum + residual

            weighted_sum = torch.add(
                residual,
                weighted_sum,
                alpha=residual_scale,
            )

        return weighted_sum

    def forward(
        self,
        x: torch.Tensor,
        top_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run token-level top-k MoE forward.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``[batch, time, d_model]``.
        top_k : int
            Number of top experts to route each token to.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            ``(merged, aux_loss)`` where ``merged`` is the MoE output
            ``[batch, time, d_model]`` and ``aux_loss`` is the load-balancing
            auxiliary loss scalar.
        """
        expert_outputs, top_weights, _, aux_loss = self.unmerged(
            x,
            top_k,
        )

        merged = self.merge(
            expert_outputs,
            top_weights,
            x.shape,
        )

        return merged, aux_loss



# ============================================================
# Transformer block
# ============================================================

class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()

        self.norm_attn = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)

        self.norm_moe = RMSNorm(cfg.d_model)

        # Dense baseline: single dense SwiGLU FFN replaces SparseMoE,
        # rest of structure (attention, residual, norm) identical to MoE
        # mode, isolating gains from "MoE + middle-layer loop" itself.
        self.is_dense = cfg.mode == "dense"

        if self.is_dense:
            self.ffn = Expert(
                cfg.d_model,
                cfg.effective_dense_fnn_hidden,
            )
            self.moe = None
        else:
            self.ffn = None
            self.moe = SparseMoE(cfg)

        self.residual_scale = cfg.residual_scale

    def attention_step(
        self,
        x: torch.Tensor,
        scale: Optional[float] = None,
        attn_mask: Optional[SegmentAttentionMask] = None,
    ) -> torch.Tensor:
        # scale passed by LanguageModel per region: loop region uses
        # loop_residual_scale (paper = residual_scale/r), outside uses
        # residual_scale for historical behavior.
        scale = self.residual_scale if scale is None else scale
        core = self.attn.core(self.norm_attn(x), attn_mask)

        # Same dtype (non-autocast, e.g., CPU/fp32): use addmm for
        # "project + scale + residual add"; autocast dtype mismatch
        # falls back to regular project + residual.
        if core.dtype == x.dtype:
            batch, length, dim = x.shape
            return torch.addmm(
                x.reshape(-1, dim),
                core.reshape(-1, dim),
                self.attn.out.weight.t(),
                beta=1.0,
                alpha=scale,
            ).view(batch, length, dim)

        # add(alpha=) does "scale + add".
        return torch.add(
            x,
            F.linear(core, self.attn.out.weight),
            alpha=scale,
        )

    def moe_step(
        self,
        x: torch.Tensor,
        top_k: int,
        scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = self.residual_scale if scale is None else scale
        # Dense baseline: no routing, no aux loss; top_k ignored,
        # keeps call signature consistent with MoE mode.
        is_dense = getattr(self, "is_dense", False)
        if is_dense:
            y = self.ffn(self.norm_moe(x))
            return (
                torch.add(
                    x,
                    y,
                    alpha=scale,
                ),
                x.new_zeros(()),
            )

        expert_outputs, top_weights, _, aux_loss = (
            self.moe.unmerged(
                self.norm_moe(x),
                top_k,
            )
        )

        x = self.moe.merge(
            expert_outputs,
            top_weights,
            x.shape,
            residual=x,
            residual_scale=scale,
        )
        return x, aux_loss

    def forward(
        self,
        x: torch.Tensor,
        top_k: int,
        scale: Optional[float] = None,
        attn_mask: Optional[SegmentAttentionMask] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.attention_step(x, scale, attn_mask)
        return self.moe_step(x, top_k, scale)

    def first_branch_step(
        self,
        x: torch.Tensor,
        k1: int,
        scale: Optional[float] = None,
        attn_mask: Optional[SegmentAttentionMask] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        B's first-round first block.

        Input:
            x: [batch, time, dim]

        Output:
            branches: [batch, k1, time, dim]
            gates: [batch, time, k1]
            indices: [batch, time, k1]
            aux_loss: scalar
        """
        scale = self.residual_scale if scale is None else scale
        x = self.attention_step(x, scale, attn_mask)

        is_dense = getattr(self, "is_dense", False)
        if is_dense:
            y = self.ffn(self.norm_moe(x))
            out = torch.add(x, y, alpha=scale)
            branches = out.unsqueeze(1).expand(-1, k1, -1, -1).clone()
            gates = torch.ones_like(x[..., :k1]) / k1
            indices = torch.zeros_like(gates, dtype=torch.long)
            aux_loss = x.new_zeros(())
            return branches, gates, indices, aux_loss

        expert_outputs, gates, indices, aux_loss = self.moe.unmerged(
            self.norm_moe(x),
            k1,
        )

        # expert_outputs: [batch, time, k1, dim]
        #
        # Each branch retains full residual: x + scale * expert.
        # gate pre-multiplied only for k1==1: single-branch final
        # contraction is identity; without pre-multiply would lose
        # Switch-style gating prob. k1>1: final cross-branch contraction
        # already weights by same gates; pre-multiplying here would
        # make first-round expert contrib p_i^2 * expert (gating applied
        # twice).
        branch_experts = expert_outputs
        if int(k1) == 1:
            branch_experts = expert_outputs * gates.to(
                expert_outputs.dtype
            ).unsqueeze(-1)
        branches = torch.add(
            x.unsqueeze(1),
            branch_experts.permute(0, 2, 1, 3),
            alpha=scale,
        )

        return (
            branches,
            gates,
            indices,
            aux_loss,
        )

    def local_two_stage(
        self,
        x: torch.Tensor,
        k1: int,
        k2: int,
        delayed: bool,
        scale: Optional[float] = None,
        second_round_width: Optional[int] = None,
        attn_mask: Optional[SegmentAttentionMask] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Local controls for A/local_base/local_base_k2.

        Returns fixed tensor triple (x, aux1, aux2), matching
        _BlockCheckpoint's "output is tensor tuple" convention.

        second_round_width:
            None  -- local_base's equal-expert-compute: second round
                     width = min(n_experts, k1*k2);
            explicit -- mechanism control local_base_k2 uses k2, only
                     changes merge timing, not second-round width.
        """
        scale = self.residual_scale if scale is None else scale
        x = self.attention_step(x, scale, attn_mask)
        # Initialize aux2 to avoid UnboundLocalError in delayed mode
        aux2 = torch.tensor(0.0, dtype=torch.float32, device=x.device)

        is_dense = getattr(self, "is_dense", False)
        if is_dense:
            y1 = self.ffn(self.norm_moe(x))
            out1 = torch.add(x, y1, alpha=scale)
            branches = out1.unsqueeze(1).expand(-1, k1, -1, -1).permute(0, 2, 1, 3).clone()
            gates = torch.ones_like(x[..., :k1]) / k1
            aux1 = x.new_zeros(())

            if k1 == 1:
                x = out1.squeeze(1)
                y2 = self.ffn(self.norm_moe(x))
                x = torch.add(x, y2, alpha=scale)
                aux2 = x.new_zeros(())
                return x, aux1, aux2

            n_branches = branches.size(-2)
            branch_outputs = []
            aux2_parts: List[torch.Tensor] = []
            for branch_index in range(n_branches):
                branch_x = branches.select(-2, branch_index)
                branch_out = self.ffn(self.norm_moe(branch_x))
                branch_out = torch.add(branch_x, branch_out, alpha=scale)
                branch_outputs.append(branch_out)
                aux2_parts.append(branch_out.new_zeros(()))

            branch_stacked = torch.stack(branch_outputs, dim=-2)
            weights = gates.to(branch_stacked.dtype).unsqueeze(-1)

            x = branch_stacked.select(-2, 0).mul(weights.select(-2, 0))
            for index in range(1, n_branches):
                x = x + branch_stacked.select(-2, index) * weights.select(-2, index)

            if aux2_parts:
                aux2 = torch.stack(aux2_parts).mean()
            else:
                aux2 = x.new_zeros(())

            return x, aux1, aux2

        if not delayed:
            # 等专家计算量对照：A 在 k1 个分支上各路由 k2 个
            # 专家，单分支的第二轮相应取 min(E, k1*k2) 个专家。
            # 机制对照则固定第二轮为 k2（见 second_round_width）。
            matched_k2 = (
                min(self.moe.n_experts, k1 * k2)
                if second_round_width is None
                else int(second_round_width)
            )
            x, aux1 = self.moe_step(x, k1, scale)
            x, aux2 = self.moe_step(x, matched_k2, scale)
            # Second-round width is compute-aligned; aux loss scales ~linearly
            # with routing width (see SparseMoE.route comment). Scale local_base's
            # aux2 back to A/B's per-branch width k2, so balance_coef means
            # same balancing strength in full-factorial ablation, not accidentally
            # higher pressure on "immediate merge" arm. local_base_k2's second
            # round already k2, no rescaling needed.
            if (
                second_round_width is None
                and matched_k2 != k2
            ):
                aux2 = aux2 * (
                    float(k2) / float(matched_k2)
                )
            return x, aux1, aux2

        expert_outputs, gates, _, aux1 = self.moe.unmerged(
            self.norm_moe(x),
            k1,
        )

        # k1==1: final contraction is identity, must multiply first-round
        # gating here (top_k=1 weight is selected prob, not 1); k1>1:
        # final cross-branch contraction already weights by same gates,
        # pre-multiplying here makes first-round expert contrib p_i^2 *
        # expert (gating applied twice).
        if int(k1) == 1:
            expert_outputs = expert_outputs * gates.to(
                expert_outputs.dtype
            ).unsqueeze(-1)

        # Fold residual into expert_outputs: in-place when dtype matches
        # x + scale * (gate*expert); dtype mismatch uses add(alpha=).
        if expert_outputs.dtype == x.dtype:
            if scale != 1.0:
                expert_outputs = expert_outputs * scale
            expert_outputs = expert_outputs + x.unsqueeze(-2)
            branches = expert_outputs
        else:
            branches = torch.add(x.unsqueeze(-2), expert_outputs, alpha=scale)

        if branches.size(-2) == 1:
            # k1 == 1: branch already has full residual, first-round expert
            # output already scaled by p1; can't multiply by p1 again (would
            # scale residual).
            x = branches.squeeze(-2)
            # Second round: apply moe_step on the already-merged result.
            # This makes A with k1=1 equivalent to local_base with same params.
            x, aux2 = self.moe_step(x, k2, scale)
        else:
            # 第二轮：对每个分支独立路由 k2 个专家（延迟合并的核心）。
            # 每个分支状态已含第一轮 residual，moe_step 再加第二轮
            # residual：branch_out = branch + scale * moe_k2(branch)。
            n_branches = branches.size(-2)
            branch_outputs = []
            aux2_parts: List[torch.Tensor] = []
            for branch_index in range(n_branches):
                branch_x = branches.select(-2, branch_index)
                branch_out, branch_aux = self.moe_step(branch_x, k2, scale)
                branch_outputs.append(branch_out)
                aux2_parts.append(branch_aux)

            # 堆叠为 [batch, time, k1, dim]，再跨分支按第一轮 gates 加权。
            branch_stacked = torch.stack(branch_outputs, dim=-2)
            weights = gates.to(branch_stacked.dtype).unsqueeze(-1)

            x = branch_stacked.select(-2, 0).mul(weights.select(-2, 0))
            for index in range(1, n_branches):
                x = x + branch_stacked.select(-2, index) * weights.select(-2, index)

            # 第二轮负载均衡损失：各分支 aux_loss 平均（与 non-delayed
            # 路径的 aux2 口径一致，第二轮宽度固定 k2，无需缩放）。
            if aux2_parts:
                aux2 = torch.stack(aux2_parts).mean()
            else:
                aux2 = torch.tensor(
                    0.0, dtype=torch.float32, device=x.device
                )

        return x, aux1, aux2



# ============================================================
# Model
# ============================================================

def _checkpoint_discard(tensor: torch.Tensor):
    """
    前向期间丢弃全部中间激活：占位符不持有数据，前向图在
    _BlockCheckpoint.forward 返回时连同占位符一起释放。
    """
    return None



def _checkpoint_restore(packed):
    # 占位符不会被解包：反向走 _BlockCheckpoint 自己的重算
    # 路径；若被解包说明有代码试图使用被丢弃的前向图。
    raise RuntimeError(
        "_BlockCheckpoint 的中间激活占位符不可解包"
    )



def _autocast_snapshot() -> List[Tuple[str, bool, torch.dtype, bool]]:
    """
    Snapshot current process autocast state (CUDA / CPU each).

    _BlockCheckpoint forward may run under outer autocast context, but
    backward recompute happens in loss.backward() (outside autocast).
    Must re-enter autocast per forward's recorded state, else AMP training
    with grad checkpoint recomputes in fp32 dtype path, gradients differ
    from non-checkpoint training (torch.utils.checkpoint non-reentrant
    likewise saves/restores autocast state).
    """
    states: List[Tuple[str, bool, torch.dtype, bool]] = []

    for device_type in ("cuda", "cpu"):
        try:
            autocast_available = torch.amp.is_autocast_available(device_type)
        except AttributeError:
            # 旧版 torch 没有 torch.amp.is_autocast_available。
            # 使用独立变量名避免遮蔽后续使用的 available 变量。
            fallback_available = (
                device_type == "cpu" or torch.cuda.is_available()
            )
            if not fallback_available:
                continue
        else:
            if not autocast_available:
                continue

        try:
            enabled = torch.is_autocast_enabled(device_type)
        except TypeError:
            # 旧版 torch 的 is_autocast_enabled 不接受设备参数。
            enabled = (
                torch.is_autocast_cpu_enabled()
                if device_type == "cpu"
                else torch.is_autocast_enabled()
            )

        try:
            dtype = torch.get_autocast_dtype(device_type)
        except AttributeError:
            dtype = (
                torch.get_autocast_cpu_dtype()
                if device_type == "cpu"
                else torch.get_autocast_gpu_dtype()
            )

        try:
            cache_enabled = torch.is_autocast_cache_enabled()
        except AttributeError:
            cache_enabled = False

        states.append(
            (
                device_type,
                enabled,
                dtype,
                cache_enabled,
            )
        )

    return states



class _BlockCheckpoint(torch.autograd.Function):
    """
    Non-reentrant activation checkpointing for Block forward.

    Matches torch.utils.checkpoint(use_reentrant=False) semantics:
    forward runs with grad enabled as-is -- grad-dependent ops (e.g.,
    route's aux load-balancing loss) evaluate identically to direct
    call -- but saved_tensors_hooks replaces all intermediate activations
    with placeholders, so forward retains no activations for backward;
    backward recomputes forward with same inputs/operator order and
    backprops gradients to both inputs and recomputed graph's param
    leaves.

    All Blocks have no dropout or stochastic ops; output fixed as tensor
    tuple.
    """

    @staticmethod
    def forward(ctx, fn, *args):
        ctx.fn = fn
        ctx.args = args
        ctx.autocast_states = _autocast_snapshot()
        ctx.save_for_backward(
            *(arg for arg in args if torch.is_tensor(arg))
        )

        # autograd.Function.forward runs in no_grad by default; Block
        # has grad-dependent ops (route's aux load-balancing loss returns
        # zero per torch.is_grad_enabled()), so must explicitly enable
        # grad, else forward values differ from recorded training loss
        # and direct call (torch.utils.checkpoint(use_reentrant=False)
        # same).
        with torch.enable_grad(), (
            torch.autograd.graph.saved_tensors_hooks(
                _checkpoint_discard,
                _checkpoint_restore,
            )
        ):
            outputs = fn(*args)

        if not isinstance(outputs, tuple):
            outputs = (outputs,)

        # Detach from forward graph, keep values only; requires_grad set
        # by autograd per inputs; gradients entirely from this node's
        # backward recompute.
        return tuple(
            output.detach()
            if torch.is_tensor(output)
            else output
            for output in outputs
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        saved = iter(ctx.saved_tensors)
        rebuilt: List[object] = []
        grad_flags: List[bool] = []
        inputs: List[torch.Tensor] = []

        # Grad-requiring inputs rebuilt as new leaves; other params passed
        # through; recompute path matches direct call bit-for-bit.
        for arg in ctx.args:
            if not torch.is_tensor(arg):
                rebuilt.append(arg)
                grad_flags.append(False)
                continue

            tensor = next(saved)
            if tensor.requires_grad:
                tensor = tensor.detach().requires_grad_(True)
                inputs.append(tensor)
                grad_flags.append(True)
            else:
                grad_flags.append(False)
            rebuilt.append(tensor)

        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.enable_grad())
            # Restore forward's autocast state: AMP recompute's dtype
            # path must match forward for gradients to match non-checkpoint
            # training.
            for (
                device_type,
                enabled,
                dtype,
                cache_enabled,
            ) in ctx.autocast_states:
                stack.enter_context(
                    torch.autocast(
                        device_type=device_type,
                        dtype=dtype,
                        enabled=enabled,
                        cache_enabled=cache_enabled,
                    )
                )
            recomputed = ctx.fn(*rebuilt)

        # Backward outside autocast context: matches direct call path
        # (training loop's loss.backward() runs outside autocast), and
        # matches torch.utils.checkpoint non-reentrant -- recompute in
        # autocast, recompute graph's backward outside autocast.
        if not isinstance(recomputed, tuple):
            recomputed = (recomputed,)

        # Only backprop outputs that need grad AND received upstream grad;
        # other outputs (e.g., integer index tensors) have no grad term.
        pairs = [
            (output, grad)
            for output, grad in zip(recomputed, grad_outputs)
            if grad is not None
            and torch.is_tensor(output)
            and output.requires_grad
        ]

        if pairs:
            torch.autograd.backward(
                [output for output, _ in pairs],
                grad_tensors=[grad for _, grad in pairs],
            )

        grad_iter = iter(inputs)
        arg_grads = tuple(
            next(grad_iter).grad if flag else None
            for flag in grad_flags
        )

        return (None,) + arg_grads



def _tensor_content_sha256(tensor: torch.Tensor) -> str:
    """Stable sha256 of tensor content (convert to CPU fp32 contiguous first)."""
    array = (
        tensor.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
    )
    try:
        payload = array.numpy().tobytes()
    except (TypeError, RuntimeError):
        payload = bytes(
            array.reshape(-1).view(torch.uint8).tolist()
        )
    return hashlib.sha256(payload).hexdigest()
