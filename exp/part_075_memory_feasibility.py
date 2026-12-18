from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple


# ============================================================
# 训练前显存可行性预检（memory feasibility preflight）
# ============================================================
#
# 设计计划已有解析 token 预算、试点外推的墙钟估计与预注册的
# 墙钟上限（compute_budget.max_total_training_hours），但开跑前
# 没有任何机制回答「这个配置在训练设备上放不放得下」。套件一
# 跑十几个子进程，若某个臂（分支化 Attention 的 B、paper-cell
# 的大网格、加大 seq_len/batch 后）在计划中途 OOM，会造成：
# - 计划外的确定性脱落——OOM 由配置 × 设备决定，不是随机事件，
#   属于准备阶段就能发现的问题；
# - 区组内缺格，位置/一阶 carryover 平衡被破坏；
# - 差异化失败率（某臂系统性更容易崩），污染失败率报告。
#
# 本模块在设计计划阶段按完整计算图（mode_cost_profile 的
# Attention 执行次数 / MoE pass / 专家 assignment 口径）给出每
# mode 的训练峰值显存解析估计：
# - 参数/梯度/AdamW 状态按 fp32 精确计（本实现训练权重恒为
#   fp32；AMP 只影响激活 dtype，autocast 下权重与优化器状态
#   仍是 fp32）；
# - 激活按「每次子层执行保存给反向的张量」近似：Attention 按
#   SDPA flash/mem-efficient 口径（不物化 T×T 分数矩阵），
#   MoE 按 dispatch 保存的 gate_up 与专家输出计；
#   --grad-checkpoint 时只按块边界保存 + 单块重算峰值计；
# - 估计再乘安全系数（默认 1.25，覆盖分配器碎片与工作区）。
#
# 口径与限制（与解析 FLOPs 同样的诚实声明）：
# - 激活项是解析近似，不是逐张量审计；真实峰值受实现细节
#   （SDPA 后端选择、临时缓冲复用、cuBLAS 工作区）影响。估计
#   显著低于可用显存不代表绝对安全，显著高于时几乎必然 OOM。
# - 可用显存的来源按「显式声明 > 当前进程探测」解析：CLI
#   --device-memory-gb 与预注册 compute_budget.device_memory_gb
#   是研究者对训练设备的正式声明；CUDA 探测只在当前进程可见
#   该设备时使用（计划机器 ≠ 训练机器时必须显式声明）。
# - 启动门（design_memory_gate_error）只在可用显存来自声明或
#   CUDA 探测时拦截；主机内存探测只作信息字段，不做硬门
#   （CPU 训练的峰值 RAM 受 overcommit 影响，硬门会误报）。

_MEMORY_FEASIBILITY_SCHEMA = "smelt-isr/memory-feasibility/v1"

# 计划口径的安全系数：覆盖分配器碎片、cuBLAS/cuDNN 工作区与
# 解析激活近似低估的临时缓冲。权重/梯度/优化器状态是精确计的，
# 系数只作用在激活项上，避免把精确项也放大造成保守叠加。
_MEMORY_SAFETY_FACTOR = 1.25

_BYTES_PER_GIB = 1024.0**3


def _memory_config_for_item(
    args: object,
    item: Dict[str, object],
):
    """按计划条目构造该运行的 Config（与训练入口同一构造口径）。

    计划条目可能带逐臂的 dense_fnn_hidden（基线调参容量轴）；
    其余结构维度来自命令行（strip_sweep_args 只剥离
    --out/--seed/--mode 等逐运行覆盖项，结构参数原样透传，
    与正式子进程读到的完全一致）。
    """
    mode = str(item.get("mode") or getattr(args, "mode", "B"))
    dense_hidden = item.get("dense_fnn_hidden")
    if not isinstance(dense_hidden, int) or isinstance(
        dense_hidden, bool
    ):
        dense_hidden = getattr(args, "dense_fnn_hidden", None)
        if dense_hidden is None and mode == "dense":
            dense_hidden = (
                int(getattr(args, "top_k", 1))
                * int(getattr(args, "expert_hidden", 1))
            )
    return Config(
        seq_len=int(getattr(args, "seq_len", 128)),
        d_model=int(getattr(args, "d_model", 128)),
        n_heads=int(getattr(args, "n_heads", 4)),
        n_kv_heads=getattr(args, "n_kv_heads", None),
        n_layers=int(getattr(args, "n_layers", 8)),
        n_experts=int(getattr(args, "n_experts", 8)),
        expert_hidden=int(getattr(args, "expert_hidden", 256)),
        top_k=int(getattr(args, "top_k", 2)),
        k1=int(getattr(args, "k1", 2)),
        k2=int(getattr(args, "k2", 2)),
        mode=mode,
        dense_fnn_hidden=dense_hidden,
        balance_coef=float(getattr(args, "balance_coef", 0.01)),
        residual_scale=float(getattr(args, "residual_scale", 1.0)),
        residual_scaling=str(
            getattr(args, "residual_scaling", "paper")
        ),
    )


def _memory_dense_param_counts(cfg) -> Dict[str, int]:
    """dense 模式的参数统计（无 MoE：无 router/专家）。

    与 _analytic_param_counts 同一结构口径：每层
    attn(2D²+2D·kv_dim) + 2 个 norm(2D) + SwiGLU FFN(3D·H)，
    加 final_norm(D)。embedding 与位置嵌入由调用方统一加。
    """
    dim = int(cfg.d_model)
    head_dim = dim // int(cfg.n_heads)
    kv_dim = int(cfg.effective_n_kv_heads) * head_dim
    layers = int(cfg.n_layers)
    hidden = int(cfg.effective_dense_fnn_hidden)
    per_layer = 2 * dim * dim + 2 * dim * kv_dim + 2 * dim
    total = layers * (
        per_layer + 3 * dim * hidden
    ) + dim
    return {
        "total": int(total),
        "kv_dim": int(kv_dim),
        "head_dim": int(head_dim),
    }


def analytic_training_memory_bytes(
    cfg,
    batch_size: int,
    *,
    device_type: str = "cpu",
    amp: Optional[bool] = None,
    grad_checkpoint: bool = False,
) -> Dict[str, object]:
    """单个训练步的峰值显存解析估计（字节）。

    组件：
    - ``param_bytes``：全部参数 × 4（fp32；token/位置 embedding
      与共享 lm_head 按一份计）；
    - ``grad_bytes``：与参数同尺寸（fp32 梯度）；
    - ``optimizer_bytes``：AdamW 两个动量状态 × 8（fp32 m/v）；
    - ``activation_bytes``：按 mode_cost_profile 的完整计算图
      （Attention 执行次数 / MoE pass / 专家 assignment）累加
      各子层保存给反向的张量；``--grad-checkpoint`` 时只按块
      边界 + 单块重算峰值计；
    - ``attention_score_bytes``：SDPA 数学后端（物化 T×T 分数
      矩阵）的最坏情形增量，**不计入** estimated_peak——CUDA
      默认走 flash/mem-efficient 后端；CPU/未知后端时它才可能
      兑现，字段随报告落盘供人工复核。

    AMP 下激活按 2 字节/元素计（autocast bf16/fp16），logits
    与交叉熵恒按 4 字节计（fp32 口径）。
    """
    batch = max(1, int(batch_size))
    tokens = batch * int(cfg.seq_len)
    dim = int(cfg.d_model)
    vocab = int(cfg.vocab_size)
    hidden = int(cfg.expert_hidden)

    if str(cfg.mode) == "dense":
        counts = _memory_dense_param_counts(cfg)
        params_non_embedding = int(counts["total"])
        kv_dim = int(counts["kv_dim"])
    else:
        counts = _analytic_param_counts(cfg)
        params_non_embedding = int(counts["total"])
        kv_dim = int(counts["kv_dim"])
    # token embedding 与 lm_head 共享同一权重（一份）；
    # 位置嵌入单独一份。
    params_total = (
        params_non_embedding + vocab * dim + int(cfg.seq_len) * dim
    )

    profile = mode_cost_profile(cfg)
    attention_visits = int(profile["attention_executions_per_token"])
    moe_passes = int(profile["moe_passes_per_token"])
    assignments_per_token = int(profile["expert_assignments_per_token"])

    act_element_bytes = 2 if (device_type == "cuda" and amp) else 4

    if grad_checkpoint:
        # 块边界保存：每个 Block 一个 B·T·D 激活；反向重算时
        # 单块峰值 ≈ 一次 Attention + 一次 MoE/dense-FFN 访问。
        per_block = tokens * (6 * dim + 2 * kv_dim)
        if moe_passes > 0:
            per_moe = (
                tokens * (3 * dim + int(cfg.n_experts))
                + assignments_per_token
                * tokens
                // max(1, moe_passes)
                * (2 * hidden + dim)
            )
        else:
            per_moe = tokens * (
                3 * dim + 2 * int(cfg.effective_dense_fnn_hidden)
            )
        activation_bytes = (
            int(cfg.n_layers) * tokens * dim
            + per_block
            + per_moe
        ) * act_element_bytes
    else:
        # 每次 Attention 访问保存：输入 x、qkv 投影输出、SDPA
        # 输出与 contiguous 副本、out 投影输出、norm/残差中间量。
        attention_bytes = (
            attention_visits
            * tokens
            * (6 * dim + 2 * kv_dim)
            * act_element_bytes
        )
        # MoE：router logits + dispatch 保存的 gate_up（2H）+
        # 专家输出（D）+ 合并输出与 norm/残差中间量；assignment
        # 的专家缓冲按完整计算图的 assignment 总数计。
        if moe_passes > 0:
            moe_bytes = (
                moe_passes
                * tokens
                * (3 * dim + int(cfg.n_experts))
                + assignments_per_token
                * tokens
                * (2 * hidden + dim)
            ) * act_element_bytes
        else:
            # dense：每层 FFN 保存 gate_up（2H）+ 输出与 norm/残差。
            dense_hidden = int(cfg.effective_dense_fnn_hidden)
            moe_bytes = (
                int(cfg.n_layers)
                * tokens
                * (3 * dim + 2 * dense_hidden)
                * act_element_bytes
            )
        # 嵌入输出 + final norm（激活 dtype）与 logits/交叉熵
        # （恒按 fp32 计）。
        embedding_bytes = 2 * tokens * dim * act_element_bytes
        logit_bytes = 2 * tokens * vocab * 4
        activation_bytes = int(
            attention_bytes + moe_bytes + embedding_bytes + logit_bytes
        )

    param_bytes = params_total * 4
    grad_bytes = params_total * 4
    optimizer_bytes = params_total * 8

    # 数学后端 SDPA 的最坏情形：分数与 softmax 输出各一张
    # B·H·T·T（每次 Attention 访问）；不计入峰值估计。
    score_bytes = (
        attention_visits
        * batch
        * int(cfg.n_heads)
        * int(cfg.seq_len)
        * int(cfg.seq_len)
        * act_element_bytes
        * 2
    )

    estimated_peak_bytes = int(
        param_bytes + grad_bytes + optimizer_bytes + activation_bytes
    )
    planning_bytes = int(
        math.ceil(
            estimated_peak_bytes
            + activation_bytes * (_MEMORY_SAFETY_FACTOR - 1.0)
        )
    )
    return {
        "mode": str(cfg.mode),
        "params_total": int(params_total),
        "params_non_embedding": int(params_non_embedding),
        "param_bytes": int(param_bytes),
        "grad_bytes": int(grad_bytes),
        "optimizer_bytes": int(optimizer_bytes),
        "activation_bytes": int(activation_bytes),
        "activation_dtype_bytes": int(act_element_bytes),
        "attention_score_bytes_worst_case": int(score_bytes),
        "estimated_peak_bytes": int(estimated_peak_bytes),
        "planning_bytes": int(planning_bytes),
        "grad_checkpoint": bool(grad_checkpoint),
    }


def _memory_host_ram_bytes() -> Optional[int]:
    """主机物理内存（信息字段；不用于硬门）。"""
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        count = os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None
    try:
        return int(page) * int(count)
    except (TypeError, ValueError, OverflowError):
        return None


def _memory_available_bytes(
    args: object,
    prereg: Dict[str, object],
) -> Tuple[Optional[int], Optional[str], Optional[Dict[str, object]]]:
    """解析可用显存（字节）与来源。

    优先级：CLI --device-memory-gb > 预注册
    compute_budget.device_memory_gb > CUDA 探测 > 主机内存
    （仅信息字段，不参与硬门）。
    """
    declared_gb: Optional[float] = None
    source: Optional[str] = None
    cli_gb = _finite_float(getattr(args, "device_memory_gb", None))
    if cli_gb is not None and cli_gb > 0.0:
        declared_gb = cli_gb
        source = "cli"
    if declared_gb is None:
        budget = prereg.get("compute_budget")
        if isinstance(budget, dict):
            prereg_gb = _finite_float(
                budget.get("device_memory_gb")
            )
            if prereg_gb is not None and prereg_gb > 0.0:
                declared_gb = prereg_gb
                source = "preregistration"
    if declared_gb is not None:
        return (
            int(declared_gb * _BYTES_PER_GIB),
            source,
            None,
        )
    device = str(getattr(args, "device", "cpu") or "cpu")
    if device.startswith("cuda"):
        try:
            import torch  # noqa: PLC0415  组合命名空间内延迟导入

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                return (
                    int(props.total_memory),
                    "cuda_probe",
                    {"device_name": str(props.name)},
                )
        except (TypeError, ValueError, OverflowError, KeyError):
                        pass
        return (
            None,
            None,
            {
                "device_name": None,
                "note": (
                    "--device 指向 cuda 但当前进程探测不到 CUDA"
                    "设备：计划机器可能不是训练机器，请在 CLI 或"
                    "预注册显式声明 device_memory_gb"
                ),
            },
        )
    host = _memory_host_ram_bytes()
    return (
        host,
        "host_probe" if host is not None else None,
        None,
    )


def memory_feasibility_report(
    args: object,
    plan: List[Dict[str, object]],
) -> Dict[str, object]:
    """设计计划的显存可行性块（training_budget.memory_feasibility）。

    按计划中出现的每个处理单元（mode × dense_fnn_hidden）给出
    单个训练步的峰值估计与计划口径（×安全系数），对照可用显存
    判定 ``within``；``binding_mode`` 是最吃显存的单元。
    """
    prereg = getattr(args, "preregistration_record", None)
    if not isinstance(prereg, dict):
        prereg = {}
    available_bytes, source, extra = _memory_available_bytes(
        args, prereg
    )
    device = str(getattr(args, "device", "cpu") or "cpu")
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    amp = device_type == "cuda"
    batch_size = int(getattr(args, "batch_size", 0) or 0)
    grad_checkpoint = bool(
        getattr(args, "grad_checkpoint", False)
    )

    unit_counts: Dict[str, int] = {}
    unit_items: Dict[str, Dict[str, object]] = {}
    for item in plan:
        if not isinstance(item, dict):
            continue
        mode = item.get("mode")
        if mode is None:
            continue
        dense_hidden = item.get("dense_fnn_hidden")
        if not isinstance(dense_hidden, int) or isinstance(
            dense_hidden, bool
        ):
            key = str(mode)
        else:
            key = f"{mode}(dense_fnn_hidden={dense_hidden})"
        unit_counts[key] = unit_counts.get(key, 0) + 1
        unit_items.setdefault(key, item)

    per_unit: Dict[str, Dict[str, object]] = {}
    binding_key: Optional[str] = None
    binding_bytes = 0
    estimate_failed: Optional[str] = None
    for key, item in sorted(unit_items.items()):
        try:
            cfg = _memory_config_for_item(args, item)
            estimate = analytic_training_memory_bytes(
                cfg,
                batch_size,
                device_type=device_type,
                amp=amp,
                grad_checkpoint=grad_checkpoint,
            )
        except (TypeError, ValueError, OverflowError, KeyError) as error:
            estimate_failed = (
                f"{key}: {error}; 该单元不计入显存判定"
            )
            continue
        entry: Dict[str, object] = dict(estimate)
        entry["planned_runs"] = unit_counts[key]
        if available_bytes is not None:
            entry["headroom_bytes"] = (
                int(available_bytes)
                - int(estimate["planning_bytes"])
            )
            entry["within"] = (
                int(estimate["planning_bytes"]) <= int(available_bytes)
            )
        else:
            entry["headroom_bytes"] = None
            entry["within"] = None
        per_unit[key] = entry
        planning = int(estimate["planning_bytes"])
        if planning > binding_bytes:
            binding_bytes = planning
            binding_key = key

    within_budget: Optional[bool] = None
    if available_bytes is not None and binding_key is not None:
        within_budget = binding_bytes <= int(available_bytes)
    gate_available = source in ("cli", "preregistration", "cuda_probe")
    report: Dict[str, object] = {
        "schema": _MEMORY_FEASIBILITY_SCHEMA,
        "available": binding_key is not None,
        "device_type": device_type,
        "device_arg": device,
        "available_memory_bytes": available_bytes,
        "available_memory_gib": (
            round(available_bytes / _BYTES_PER_GIB, 3)
            if available_bytes is not None
            else None
        ),
        "available_source": source,
        "gate_enforced": bool(gate_available and binding_key is not None),
        "safety_factor": _MEMORY_SAFETY_FACTOR,
        "batch_size": batch_size,
        "grad_checkpoint": grad_checkpoint,
        "per_unit": per_unit,
        "binding_unit": binding_key,
        "binding_planning_bytes": (
            binding_bytes if binding_key is not None else None
        ),
        "binding_planning_gib": (
            round(binding_bytes / _BYTES_PER_GIB, 3)
            if binding_key is not None
            else None
        ),
        "within_budget": within_budget,
        "estimate_error": estimate_failed,
        "note": (
            "显存峰值估计：参数/梯度/AdamW 状态按 fp32 精确计，"
            "激活按完整计算图（mode_cost_profile）的子层保存量"
            "解析近似并乘安全系数 "
            f"{_MEMORY_SAFETY_FACTOR:g}（覆盖分配器碎片与工作区）；"
            "SDPA 按 flash/mem-efficient 口径不物化 T×T 分数矩阵"
            "（worst_case 增量单列）。可用显存来源："
            "CLI --device-memory-gb / 预注册 compute_budget."
            "device_memory_gb / CUDA 探测；主机内存探测只作信息"
            "字段，不参与启动硬门。估计是设计阶段近似，不是逐"
            "张量审计：显著低于可用显存不代表绝对安全，显著"
            "高于时几乎必然 OOM，应减 batch/seq 或减小时先在"
            "单运行上实测。"
        ),
    }
    if extra:
        report["probe_detail"] = extra
    return _json_safe(report)


def design_memory_gate_error(
    design: Dict[str, object],
    allow_over_budget: bool = False,
) -> Optional[str]:
    """训练前的硬门：显存峰值估计是否超出可用显存。

    与 ``design_budget_gate_error``（墙钟）同一语义：估计超出
    可用显存且未显式豁免时，在第一个子进程启动前拒绝——OOM
    是配置 × 设备的确定性失败，跑到中途只会留下缺格区组与
    差异化失败率。豁免随报告落盘，本轮不能称为按显存预算
    执行的设计。可用显存缺失（未声明且无法探测）时不拦截，
    但设计摘要会提示显式声明。
    """
    budget = design.get("training_budget")
    if not isinstance(budget, dict):
        return None
    memory = budget.get("memory_feasibility")
    if not isinstance(memory, dict):
        return None
    if not memory.get("available"):
        return None
    if not memory.get("gate_enforced"):
        return None
    if memory.get("within_budget") is not False:
        return None
    if allow_over_budget:
        memory["acknowledged_over_memory_budget"] = True
        return None
    binding = str(memory.get("binding_unit") or "?")
    planning_gib = memory.get("binding_planning_gib")
    available_gib = memory.get("available_memory_gib")
    source = str(memory.get("available_source") or "?")
    planning_text = (
        f"{planning_gib:.2f} GiB"
        if isinstance(planning_gib, (int, float))
        else "未知"
    )
    available_text = (
        f"{available_gib:.2f} GiB"
        if isinstance(available_gib, (int, float))
        else "未知"
    )
    return (
        "设计计划的显存峰值估计超出可用显存：最吃显存的单元 "
        f"{binding} 估计约 {planning_text}（含安全系数），可用 "
        f"{available_text}（来源 {source}）。显存 OOM 是配置 × "
        "设备的确定性失败，跑到中途会留下缺格区组与差异化"
        "失败率。请减小 --batch-size/--seq-len 或模型规模、"
        "开启 --grad-checkpoint，或更新预注册 compute_budget."
        "device_memory_gb 为真实训练设备显存（属于修改研究"
        "协议，必须重新冻结、用新的 --out 重新生成设计计划）；"
        "确需照原样运行，可显式加 --allow-over-memory-budget，"
        "豁免会随报告落盘，本轮不能称为按显存预算执行的设计"
    )
