from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


# ============================================================
# 预算约束下的设计协商（budget-constrained design planning）
# ============================================================
#
# 准备阶段的两个既有判定是各自独立回答问题的：
#
# 1. 先验功效（power 块）回答「检出预注册 min_effect 需要
#    多少启动种子」（required_seeds_with_attrition），不足时
#    拒绝启动；
# 2. 算力预算门回答「计划设计的墙钟估计是否超出预注册
#    compute_budget.max_total_training_hours」，超限时拒绝启动。
#
# 当两者冲突——按功效需要的种子数跑不完申报的预算——研究者
# 只能手工协商一个可行设计。这恰恰是「悄悄砍种子」的入口：
# 砍完种子后忘了同步更新 power 块，或看到可行域后才反向放大
# min_effect，设计就这样在冻结前被稀释。本模块把协商本身变成
# 计划阶段可机器核对的一步：在申报预算内回答
#
# - 预算最多支撑多少个种子区组（affordable_seed_blocks）；
# - 在该可行设计下，80% 功效的最小可检出效应（MDE）是多大，
#   还能不能支撑预注册的 min_effect（主张等价性时还包括
#   TOST 在声明界内的精度）；
# - 要按预注册功效完整执行原设计，需要申报多少小时
#   （required_budget_hours）；
# - 以及三条合法出路（全部都是新研究阶段）：申报更多预算、
#   重新设计（减臂/减对比类型/减步数）、或在新预注册里显式
#   承认功效不足。
#
# 口径与限制：
#
# - 每种子区组的小时数直接取设计计划自己的墙钟估计
#   （试点 efficiency.training_ms_per_step 按 mode 取最大值
#   外推，见 _wall_clock_estimate）：区间组数 = 计划种子数，
#   因此 hours_per_seed_block = estimated_total / 种子区组数
#   与逐 mode 汇总口径一致，且天然继承「未覆盖 mode 不计入、
#   估计为下界」的保守性说明。
# - 墙钟估计只含前向+反向。规划预算时乘一个规划余量系数
#   （默认 1.5，覆盖评估、优化器更新、checkpoint I/O 与排队），
#   得到「有效预算」；余量是规划假设不是测量值，必须随块落盘
#   供评审复核。
# - 本模块只生成协商证据，不新增启动门：预算超限与功效不足
#   仍由既有硬门（design_budget_gate_error / design_power_gate_error）
#   在第一个子进程前拒绝。可行设计信息用于冻结前重新协商，
#   任何调整都必须作为新预注册重新冻结，不能在同一份预注册下
#   悄悄换设计。

_BUDGET_DESIGN_SCHEMA = "smelt-isr/budget-design/v1"

# 规划余量系数默认值：墙钟估计只含前向+反向（见
# _wall_clock_estimate.note），评估、优化器更新、checkpoint I/O
# 与排队都未计入。规划按估计 / 1.5 折算有效预算，即「申报的
# 小时里只有约 2/3 用来跑前向+反向」。它是规划假设，不是实测；
# 有试点全流程计时时应显式传入更贴近实测的值。
_BUDGET_PLANNING_OVERHEAD_DEFAULT = 1.5

_BUDGET_PLANNING_OVERHEAD_MIN = 1.0
_BUDGET_PLANNING_OVERHEAD_MAX = 20.0


def _budget_finite(value: object) -> Optional[float]:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def plan_budget_design(
    power: Optional[Dict[str, object]],
    prereg: Dict[str, object],
    wall_clock: Optional[Dict[str, object]],
    planned_seed_blocks: int,
    *,
    planning_overhead: float = _BUDGET_PLANNING_OVERHEAD_DEFAULT,
) -> Dict[str, object]:
    """
    在预注册申报的墙钟预算内，回答「最多能跑多少种子区组、
    该设计能支撑多大的效应」。

    ``power`` 是设计计划已对齐实际家族/对比类型（并按试点
    证据上调过输入）的先验功效记录；``wall_clock`` 是设计计划
    的试点外推墙钟估计；``planned_seed_blocks`` 是计划中的种子
    区组数（随机化区组设计下等于计划种子数，每个区组跑全部
    处理臂一次）。

    返回带 ``schema``/``available`` 的块；输入不足以协商
    （未申报算力预算、没有试点墙钟估计、没有 power 块）时
    ``available=false`` 并写明原因，供调用方打印指引而不是
    静默跳过。
    """
    block: Dict[str, object] = {
        "schema": _BUDGET_DESIGN_SCHEMA,
        "available": False,
    }
    if not isinstance(power, dict):
        block["unavailable_reason"] = "no_power_block"
        block["note"] = (
            "预注册未声明 power 块：没有先验功效需求就无法判断"
            "预算内可行设计能否支撑研究主张。先在预注册中声明"
            " expected_seed_sd_relative 与 min_effect 再规划"
        )
        return block
    compute_budget = prereg.get("compute_budget")
    declared_hours: Optional[float] = None
    if isinstance(compute_budget, dict):
        declared_hours = _budget_finite(
            compute_budget.get("max_total_training_hours")
        )
        if declared_hours is not None and declared_hours <= 0.0:
            declared_hours = None
    if declared_hours is None:
        block["unavailable_reason"] = "no_declared_budget"
        block["note"] = (
            "预注册未声明 compute_budget.max_total_training_hours："
            "预算协商需要训练前申报的墙钟上限，探测/估计值不能"
            "代替申报"
        )
        return block
    if not isinstance(wall_clock, dict) or not wall_clock.get(
        "available"
    ):
        block["unavailable_reason"] = "no_wall_clock_estimate"
        block["note"] = (
            "没有试点效率记录外推的墙钟估计（--design-pilot-runs"
            " 提供已完成运行，或正式试点的 efficiency."
            "training_ms_per_step）：只有解析 token 预算时无法"
            "把申报小时数折算成可行种子数。先按 pilot_size_plan "
            "跑一个够大的试点，再重新生成设计计划"
        )
        return block
    estimated_hours = _budget_finite(
        wall_clock.get("estimated_total_training_hours")
    )
    if (
        estimated_hours is None
        or estimated_hours <= 0.0
        or planned_seed_blocks <= 0
    ):
        block["unavailable_reason"] = "wall_clock_not_scalable"
        block["note"] = (
            "墙钟估计缺少可折算的总小时数或计划种子区组数为 0："
            "无法回答「每个种子区组要多少小时」"
        )
        return block

    overhead = _budget_finite(planning_overhead)
    if (
        overhead is None
        or overhead < _BUDGET_PLANNING_OVERHEAD_MIN
        or overhead > _BUDGET_PLANNING_OVERHEAD_MAX
    ):
        overhead = _BUDGET_PLANNING_OVERHEAD_DEFAULT
    hours_per_seed_block = estimated_hours / float(
        planned_seed_blocks
    )
    effective_hours = declared_hours / overhead
    affordable_blocks = int(
        math.floor(effective_hours / hours_per_seed_block)
    )
    if affordable_blocks < 0:
        affordable_blocks = 0

    min_effect = _budget_finite(power.get("min_effect_relative"))
    target = _budget_finite(power.get("target_power"))
    alpha = _budget_finite(power.get("alpha"))
    attrition = _budget_finite(
        power.get("expected_attrition_rate")
    )
    if attrition is None or not 0.0 <= attrition < 1.0:
        attrition = 0.0
    alpha_adjusted = _budget_finite(power.get("alpha_bonferroni"))
    contrast_power = power.get("contrast_power")
    contrast_entries: Dict[str, Dict[str, object]] = (
        dict(contrast_power)
        if isinstance(contrast_power, dict)
        else {}
    )
    plan_equivalence = bool(power.get("plan_equivalence"))
    equivalence_margin = _budget_finite(
        power.get("equivalence_margin_relative")
    )

    # 功效需求侧：按最吃种子的对比类型（与启动门同一 binding
    # 口径），等价性主张单独取最吃种子的等价性需求。
    required_blocks: Optional[int] = None
    binding_required: Optional[str] = None
    for name, entry in contrast_entries.items():
        if not isinstance(entry, dict):
            continue
        value = entry.get("required_seeds_with_attrition")
        if not isinstance(value, int) or isinstance(value, bool):
            # None 表示有限种子数内不可达：比任何有限需求都严格。
            required_blocks = None
            binding_required = str(name)
            break
        if required_blocks is None or value > required_blocks:
            required_blocks = int(value)
            binding_required = str(name)
    equivalence = power.get("equivalence")
    eq_required_blocks: Optional[int] = None
    if (
        plan_equivalence
        and isinstance(equivalence, dict)
    ):
        eq_value = equivalence.get("required_seeds_with_attrition")
        if isinstance(eq_value, int) and not isinstance(
            eq_value, bool
        ):
            eq_required_blocks = int(eq_value)
        else:
            # 等价性需求不可达时同样按不可行处理，但不覆盖
            # 显著性需求（两类主张分开报告）。
            eq_required_blocks = None

    # 可行设计侧：在 affordable_seed_blocks 下重算各对比类型
    # 的 MDE（与等价性精度），判断能否支撑预注册主张。
    affordable_usable = int(
        math.floor(affordable_blocks * (1.0 - attrition))
    )
    mde_by_contrast: Dict[str, Optional[float]] = {}
    binding_mde: Optional[float] = None
    eq_margin_at_affordable: Optional[float] = None
    if affordable_usable >= 3 and contrast_entries:
        se_base = _budget_finite(
            power.get("expected_seed_sd_relative")
        )
        for name, entry in contrast_entries.items():
            if not isinstance(entry, dict):
                continue
            entry_sd = _budget_finite(
                entry.get("expected_seed_sd_relative")
            )
            if entry_sd is None:
                entry_sd = se_base
            if (
                entry_sd is None
                or alpha_adjusted is None
                or alpha_adjusted <= 0.0
                or target is None
            ):
                mde_by_contrast[str(name)] = None
                continue
            se = entry_sd / math.sqrt(float(affordable_usable))
            mde = _minimum_detectable_effect(
                se,
                float(affordable_usable - 1),
                float(target),
                float(alpha_adjusted),
            )
            mde_by_contrast[str(name)] = mde
            if mde is not None and (
                binding_mde is None or mde > binding_mde
            ):
                binding_mde = mde
        if plan_equivalence and equivalence_margin is not None:
            # 等价性按其 binding 对比的方差乘数取最保守精度。
            eq_binding_name = None
            if isinstance(equivalence, dict):
                eq_binding_name = equivalence.get("binding_contrast")
            eq_entry = contrast_entries.get(
                str(eq_binding_name)
                if eq_binding_name is not None
                else ""
            )
            entry_sd = (
                _budget_finite(
                    eq_entry.get("expected_seed_sd_relative")
                )
                if isinstance(eq_entry, dict)
                else None
            )
            if entry_sd is None:
                entry_sd = se_base
            if entry_sd is not None and (
                alpha_adjusted is not None
                and alpha_adjusted > 0.0
                and target is not None
            ):
                se = entry_sd / math.sqrt(
                    float(affordable_usable)
                )
                eq_margin_at_affordable = _tost_margin_for_power(
                    se,
                    float(affordable_usable - 1),
                    float(target),
                    float(alpha_adjusted),
                )

    feasible = (
        required_blocks is not None
        and affordable_blocks >= required_blocks
    )
    if required_blocks is None:
        feasible = False
    if plan_equivalence and eq_required_blocks is not None:
        feasible = feasible and (
            affordable_blocks >= eq_required_blocks
        )
    supports_min_effect: Optional[bool] = None
    if (
        min_effect is not None
        and min_effect > 0.0
        and binding_mde is not None
    ):
        supports_min_effect = binding_mde <= min_effect
    supports_equivalence: Optional[bool] = None
    if (
        plan_equivalence
        and equivalence_margin is not None
        and equivalence_margin > 0.0
        and eq_margin_at_affordable is not None
    ):
        supports_equivalence = (
            eq_margin_at_affordable <= equivalence_margin
        )

    required_budget_hours: Optional[float] = None
    binding_for_budget = required_blocks
    if eq_required_blocks is not None and (
        binding_for_budget is None
        or eq_required_blocks > binding_for_budget
    ):
        binding_for_budget = eq_required_blocks
    if binding_for_budget is not None and binding_for_budget > 0:
        required_budget_hours = (
            float(binding_for_budget)
            * hours_per_seed_block
            * overhead
        )

    actions: List[str] = []
    if not feasible:
        actions.extend(
            [
                "申报更多算力：把预注册 compute_budget."
                "max_total_training_hours 提高到 "
                '"required_budget_hours_for_declared_design" 后'
                "重新冻结（算力申请材料同步更新）",
                "或重新设计以缩小每区组成本：减少处理臂/对比类型"
                "（planned_comparisons 同步下调）、减少 steps，"
                "作为新预注册重新冻结",
                "或在新的预注册中显式写 "
                "underpowered_acknowledged=true 与非空 "
                "justification：承认按预算内种子数运行，报告不得"
                "把它写成「计划功效充足」",
                "不允许在同一份预注册下直接砍种子后照跑：那会把"
                "功效不足的设计伪装成已批准的设计",
            ]
        )
    else:
        actions.append(
            "预算内可行：核对 affordable 设计的 MDE 仍能支撑"
            "预注册 min_effect（supports_min_effect），再冻结"
        )

    block.update(
        {
            "available": True,
            "declared_max_total_training_hours": declared_hours,
            "planning_overhead_factor": overhead,
            "effective_budget_hours": effective_hours,
            "wall_clock_basis": {
                "estimated_total_training_hours": estimated_hours,
                "planned_seed_blocks": int(planned_seed_blocks),
                "hours_per_seed_block": hours_per_seed_block,
                "covered_runs": wall_clock.get("covered_runs"),
                "planned_runs": wall_clock.get("planned_runs"),
                "uncovered_modes": wall_clock.get(
                    "uncovered_modes"
                ),
            },
            "planned_seed_blocks": int(planned_seed_blocks),
            "affordable_seed_blocks": affordable_blocks,
            "affordable_usable_seeds": affordable_usable,
            "required_seed_blocks": required_blocks,
            "required_binding_contrast": binding_required,
            "equivalence_required_seed_blocks": eq_required_blocks,
            "feasible_within_budget": feasible,
            "mde_at_affordable_seeds_relative": (
                mde_by_contrast if mde_by_contrast else None
            ),
            "binding_mde_at_affordable_seeds_relative": binding_mde,
            "min_effect_relative": min_effect,
            "supports_preregistered_min_effect": (
                supports_min_effect
            ),
            "equivalence_margin_at_affordable_seeds_relative": (
                eq_margin_at_affordable
            ),
            "supports_preregistered_equivalence_margin": (
                supports_equivalence
            ),
            "required_budget_hours_for_declared_design": (
                required_budget_hours
            ),
            "actions": actions,
            "note": (
                "hours_per_seed_block 取设计计划自己的墙钟估计"
                "（试点步耗时按 mode 取最大值外推，未覆盖 mode "
                "不计入、估计为下界）除以计划种子区组数；规划按"
                "估计 / planning_overhead_factor 折算有效预算，"
                "余量覆盖评估、优化器更新、checkpoint I/O 与排队，"
                "是规划假设不是实测。affordable 设计的 MDE 按与"
                "启动门同一口径重算（Holm 首步 α/m、按预期脱落率"
                "折算可用种子数）。本块只提供协商证据，不新增"
                "启动门；任何调整（改预算/改设计/承认功效不足）"
                "都必须作为新预注册重新冻结"
            ),
        }
    )
    return block


def print_budget_design_summary(block: object) -> None:
    """打印预算协商摘要（--plan-design / 套件设计阶段可见）。"""
    if not isinstance(block, dict) or not block.get("available"):
        return
    declared = _budget_finite(
        block.get("declared_max_total_training_hours")
    )
    overhead = _budget_finite(
        block.get("planning_overhead_factor")
    )
    affordable = block.get("affordable_seed_blocks")
    required = block.get("required_seed_blocks")
    feasible = block.get("feasible_within_budget")
    required_hours = _budget_finite(
        block.get("required_budget_hours_for_declared_design")
    )
    if feasible:
        print(
            "[design][budget-feasible] 预算可行：申报 "
            + (
                f"{declared:.2f} 小时"
                if declared is not None
                else "NA"
            )
            + f"（规划余量 ×{overhead:g}）≈ 支撑 "
            f"{affordable} 个种子区组，功效需求 "
            f"{required} 个（binding="
            f"{block.get('required_binding_contrast')}）；"
            "冻结前核对 affordable 设计的 MDE 仍支撑 min_effect"
        )
        return
    binding_mde = _budget_finite(
        block.get("binding_mde_at_affordable_seeds_relative")
    )
    min_effect = _budget_finite(block.get("min_effect_relative"))
    supports = block.get("supports_preregistered_min_effect")
    print(
        "[design][budget-feasible][warn] 预算与功效需求冲突："
        "申报 "
        + (f"{declared:.2f} 小时" if declared is not None else "NA")
        + f"（规划余量 ×{overhead:g}）只支撑 "
        f"{affordable} 个种子区组，功效需求 {required} 个"
        + (
            f"（等价性需求 {block.get('equivalence_required_seed_blocks')} 个）"
            if block.get("equivalence_required_seed_blocks")
            is not None
            else ""
        )
        + "；按预注册功效完成本设计约需 "
        + (
            f"{required_hours:.2f} 小时"
            if required_hours is not None
            else "NA"
        )
    )
    if binding_mde is not None:
        tail = (
            "，可支撑 min_effect"
            if supports
            else (
                f"，不足以支撑 min_effect={min_effect:g}"
                if min_effect is not None
                else ""
            )
        )
        print(
            "[design][budget-feasible][warn] 预算内可行设计的 "
            f"MDE ≈ {binding_mde:g}（相对基线均值）{tail}；"
            "出路只有三条且都是新研究阶段：申报更多算力、"
            "重新设计（减臂/减步数）、或在新预注册中显式承认"
            "功效不足；不允许砍种子后沿用同一份预注册"
        )
    else:
        print(
            "[design][budget-feasible][warn] 预算内种子数不足以"
            "计算 MDE（可用配对数 <3）：预算内设计连 t 检验都"
            "撑不起来，必须重新协商预算或设计"
        )
