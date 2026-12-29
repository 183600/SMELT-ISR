#!/usr/bin/env python3
"""设计评审摘要导出：把 design_plan.json 渲染成单页 Markdown（只读工具）。

背景（docs/design_improvements.md G7）：``design_plan.json`` 是设计-
准备阶段的机器口径产物——运行矩阵、先验功效、停止规则、试点校准、
预算协商都以嵌套 JSON 字段落盘，供子进程核对与归档审计。但合作者
与统计评审在**冻结前**需要的是可读口径：哪些臂进计划、功效是否
达标、停在哪里、试点校准承接了什么。JSON 无法逐字签收；本工具把
它渲染成单页 Markdown 评审摘要，与 JSON 一起归档，评审人对着摘要
签字即为「看过这份设计」的留证。

设计原则：

- **只读**：不修改 design_plan.json，不参与 plan_id，不改变任何
  训练协议；渲染内容是输入的确定函数（不含生成时间戳），同一份
  计划两次渲染逐字节一致，摘要本身可被哈希核对。
- **评审警告**：渲染时并行做冻结前可机器核对的评审检查（区组
  完整性、(模式, 种子) 伪重复、停止规则越界、功效不达标、
  plan_id 指纹形态），逐条列入「评审警告」小节。警告不阻断渲染
  （退出码仍为 0）——是否放行由评审人判断，工具只负责把问题
  摆到纸面上。
- **缺口如实**：旧协议计划没有 power/试点/预算块时，对应小节
  写「未声明」，并按 replication_ladder 的确证前置口径提示评审
  人补齐，而不是静默留白。

退出码：0 = 摘要已渲染；2 = 输入错误（文件缺失/损坏/结构不符）。

用法：
    python scripts/design_summary.py \\
        --from-plan runs/confirm/design_plan.json \\
        --out runs/confirm/design_summary.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

DESIGN_SUMMARY_SCHEMA = "smelt-isr/design-summary/v1"

_RUN_EXTRA_KEYS = (
    "lr",
    "dense_fnn_hidden",
    "weight_decay",
    "tuning_axis",
    "tuning_value",
    "cleaning_arm",
    "cleaning",
    "extra_cli",
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# 运行条目里只标识「哪一次运行」而非「哪个处理」的键。处理单元身份
# 必须排除它们（与 exp/part_042_checkpoint_tracking.py 的
# _PLAN_IDENTITY_KEYS 同口径）：调参/消融计划里同一种子下的多个不同
# 配置是合法区组臂，不是伪重复；反过来真正缺臂的区组也必须能被查出来。
_RUN_IDENTITY_KEYS = frozenset({"label", "seed", "order_index", "block", "position_in_block"})


class _InputError(ValueError):
    """输入不可用（文件缺失/结构损坏），退出码 2。"""


def _as_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _fmt(value: object, digits: int = 4) -> str:
    """评审口径的数值格式化：None/缺失 → 「—」，浮点保留有效位。"""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _check(value: object) -> str:
    """布尔核对项的评审记号。"""
    if value is True:
        return "✓"
    if value is False:
        return "✗"
    return "—"


def _treatment_key(item: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """处理单元身份：去掉运行标签/种子/顺序等非处理轴后的稳定表示。"""
    return tuple(
        (
            str(key),
            json.dumps(
                item.get(key),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        for key in sorted(item, key=str)
        if str(key) not in _RUN_IDENTITY_KEYS
    )


def _treatment_label(item: dict[str, Any]) -> str:
    """处理单元的可读标签（用于评审警告）。"""
    preferred = ("mode", "balance_coef", *_RUN_EXTRA_KEYS)
    keys = [key for key in preferred if key in item]
    keys.extend(
        sorted(
            str(key) for key in item if str(key) not in _RUN_IDENTITY_KEYS and str(key) not in keys
        )
    )
    rendered = [f"{key}={_fmt(item.get(key))}" for key in keys]
    return ",".join(rendered) if rendered else _fmt(item.get("label"))


def load_plan(path: Path) -> tuple[dict[str, Any], str]:
    """读取并结构校验 design_plan.json，返回 (payload, 文件 SHA-256)。"""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise _InputError(f"无法读取 {path}: {error}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _InputError(f"{path} 不是有效的 UTF-8 JSON: {error}") from None
    if not isinstance(payload, dict):
        raise _InputError(f"{path} 顶层必须是 JSON 对象")
    if "runs" not in payload:
        raise _InputError(f"{path} 缺少 runs 字段：不是 design_plan.json")
    if not isinstance(payload["runs"], list):
        raise _InputError(f"{path} 的 runs 字段不是列表")
    return payload, hashlib.sha256(raw).hexdigest()


def design_review_warnings(plan: dict[str, Any]) -> list[str]:
    """冻结前可机器核对的评审检查；每条对应一个既有协议概念。"""
    warnings: list[str] = []
    runs = _as_list(plan.get("runs"))

    # 1) plan_id 形态：设计内容的规范化指纹缺失/损坏意味着计划
    #    可能是手写或被改写过，子进程核对会拒绝执行。
    plan_id = plan.get("plan_id")
    if not isinstance(plan_id, str) or not _HEX64.fullmatch(plan_id):
        warnings.append(
            "plan_id 缺失或不是 64 位十六进制指纹：计划可能被手写或"
            "改写过，子进程开跑前的核对会拒绝该计划"
        )

    # 2) 区组完整性：同一区组必须覆盖同一组处理（臂），否则
    #    配对差值会跨处理单元不可用（design_preparation.md §3）。
    #    处理单元由全部处理轴决定（mode/balance_coef/调参轴/清洗臂…），
    #    只看 mode 会把同一模式下的不同调参配置当成同一臂，既漏报
    #    缺臂区组，又误把合法配置当成重复。
    block_treatments: dict[str, dict[tuple[tuple[str, str], ...], str]] = {}
    for item in (_as_dict(run) for run in runs):
        block = _fmt(item.get("block"))
        treatments = block_treatments.setdefault(block, {})
        treatments.setdefault(_treatment_key(item), _treatment_label(item))
    if len(block_treatments) > 1:
        reference_block = max(block_treatments.values(), key=len)
        reference = set(reference_block)
        for block, treatments in sorted(block_treatments.items()):
            observed = set(treatments)
            if observed != reference:
                missing = sorted(reference_block[key] for key in reference - observed)
                extra = sorted(treatments[key] for key in observed - reference)
                warnings.append(
                    f"区组 {block} 的处理集与主区组不一致"
                    f"（缺 {missing or '—'}，多 {extra or '—'}）："
                    "区组完整性受损，配对差值在该区组不可用"
                )

    # 3) (处理单元, 种子) 伪重复：同一处理在同一颗种子上重复出现是
    #    伪复制不是独立重复（DATA_PROCESSING_REVIEW_CHECKLIST.md §5）。
    #    同模式同种子但调参/消融配置不同的条目是合法区组臂。
    pair_counts: dict[tuple[tuple[tuple[str, str], ...], str], int] = {}
    pair_labels: dict[tuple[tuple[tuple[str, str], ...], str], str] = {}
    for item in (_as_dict(run) for run in runs):
        pair = (_treatment_key(item), _fmt(item.get("seed")))
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        pair_labels.setdefault(pair, _treatment_label(item))
    duplicated = sorted(
        (pair for pair, count in pair_counts.items() if count > 1),
        key=lambda pair: (pair_labels[pair], pair[1]),
    )
    if duplicated:
        rendered = "、".join(f"({pair_labels[pair]}, seed={pair[1]})" for pair in duplicated)
        warnings.append(
            f"重复的（处理单元, 种子）组合：{rendered}——"
            "同一种子上的同一处理是伪重复，不增加独立观测数"
        )

    # 4) 停止规则越界：计划运行数超过预注册 max_total_runs 时，
    #    write_design_plan 会拒绝冻结；此处按回显块独立复核，
    #    手写/改写过的计划可能绕过了训练入口的核对。
    stopping = _as_dict(plan.get("stopping_rules"))
    if stopping:
        max_total = stopping.get("max_total_runs")
        planned = plan.get("planned_runs")
        if isinstance(max_total, int) and isinstance(planned, int):
            if planned > max_total or stopping.get("within_max_total_runs") is False:
                warnings.append(
                    f"计划运行数 {planned} 超出预注册 max_total_runs="
                    f"{max_total}：增加种子/臂必须重新预注册，"
                    "不能在同一份预注册下扩展"
                )
        elif stopping.get("within_max_total_runs") is None:
            warnings.append("stopping_rules 回显缺少可复核的 max_total_runs/planned_runs")

    # 5) 功效：adequate=False 或重算失败的计划不应带着「稳健主张
    #    可行」的印象进入冻结（design_preparation.md §2）。
    power = _as_dict(plan.get("power"))
    if power:
        if power.get("adequate") is False:
            warnings.append(
                "先验功效 adequate=False：按声明的预期种子间标准差，"
                "计划种子数不足以在最小效应上达到目标功效"
            )
        if power.get("power_recompute_failed") is True:
            warnings.append(
                "功效重算失败（power_recompute_failed）：报告中的"
                " required_seeds/achieved_power 已被冻结为过期值"
            )
        if _as_dict(power.get("stale_derived_fields")):
            warnings.append(
                "存在 stale_derived_fields：旧派生功效字段不可信，冻结前应修正功效输入重新生成计划"
            )
    else:
        warnings.append(
            "计划未声明先验功效（power 块缺失）：确证研究应在冻结前"
            "声明 power / stopping_rules / exclusion_criteria"
            "（replication_ladder 的确证前置口径）"
        )

    # 5b) 预算-功效协商：申报预算不足以支撑功效需求时，即使
    #     wall_clock 估计未超上限，也必须作为冻结前评审警告暴露。
    budget_design = _as_dict(plan.get("budget_design"))
    if (
        budget_design
        and budget_design.get("available") is True
        and budget_design.get("feasible_within_budget") is False
    ):
        warnings.append(
            "预算-功效协商判定预算不足（feasible_within_budget=False）："
            f"申报预算最多支撑 {budget_design.get('affordable_seed_blocks')} 个"
            "种子区组，功效需求 "
            f"{budget_design.get('required_seed_blocks')} 个；提高预算、"
            "重新设计或承认功效不足都属于新研究阶段"
        )

    # 6) 种子计划：重复种子与稳健主张下界直接来自 seed_plan。
    seed_plan = _as_dict(plan.get("seed_plan"))
    if seed_plan:
        duplicates = _as_list(seed_plan.get("duplicate_seeds"))
        if duplicates:
            warnings.append(
                f"seed_plan 记录重复种子 {duplicates}：按独立观测去重"
                f"后仅 {seed_plan.get('n_seeds')} 个种子"
            )
        if seed_plan.get("robust_claim_possible") is False:
            warnings.append(
                "计划种子数低于精确符号翻转的稳健主张下界"
                f"（{seed_plan.get('min_seeds_for_robust_sign_flip')}）："
                "significant_robust 在该设计下数学上不可能"
            )

    # 7) 顺序平衡审计：失衡/畸形位置会混入时间效应。
    balance = _as_dict(plan.get("order_balance"))
    if balance and balance.get("available") is True:
        if balance.get("balanced") is False:
            warnings.append("顺序平衡审计 balanced=False：区组内位置/相邻处理对失衡")
        # 生产方（part_043 的顺序平衡报告）把位置重复/跳号等畸形条目
        # 折算进 complete_blocks，并没有单独的 malformed 计数；此前读取
        # 不存在的 ``malformed`` 键，这条告警永远不会触发。
        if balance.get("complete_blocks") is False:
            warnings.append("顺序平衡审计发现不完整的区组（位置重复/跳号或处理缺失）")
    elif balance:
        reason = _fmt(balance.get("reason"))
        warnings.append(f"顺序平衡审计不可用：{reason}")

    # 8) 试点校准承接：试点臂覆盖不全或协议不可比时，校准值
    #    不能当作真实 sigma（design_preparation.md §2.3）。
    pilot = _as_dict(plan.get("pilot_evidence"))
    if pilot:
        comparability = _as_dict(pilot.get("comparability"))
        if comparability.get("usable_for_calibration") is False:
            warnings.append(
                "试点协议与正式协议不可比（usable_for_calibration=False）："
                "试点观测值不能作为正式设计的功效输入"
            )
        arm_coverage = _as_dict(pilot.get("arm_coverage"))
        missing_modes = _as_list(arm_coverage.get("missing_modes"))
        if missing_modes:
            warnings.append(f"试点未覆盖计划臂 {missing_modes}：这些臂的种子间方差没有试点证据支撑")

    return warnings


def _power_rows(power: dict[str, Any]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [
        ("最小有意义效应 min_effect_relative", _fmt(power.get("min_effect_relative"))),
        (
            "预期种子间标准差 expected_seed_sd_relative",
            _fmt(power.get("expected_seed_sd_relative")),
        ),
        ("显著性水平 alpha", _fmt(power.get("alpha"))),
        ("Bonferroni 校正后 alpha", _fmt(power.get("alpha_bonferroni"))),
        ("计划比较数（家族）", _fmt(power.get("planned_comparisons"))),
        (
            "对比类型",
            "、".join(str(item) for item in _as_list(power.get("planned_contrasts"))) or "—",
        ),
        ("判定对比（binding_contrast）", _fmt(power.get("binding_contrast_label"))),
        ("所需种子数（配对 t）", _fmt(power.get("required_seeds_for_t"))),
        ("所需种子数（稳健符号翻转）", _fmt(power.get("required_seeds_for_robust_sign_flip"))),
        (
            "计划种子数 / 折算可用",
            _fmt(power.get("planned_seeds")) + " / " + _fmt(power.get("planned_usable_seeds")),
        ),
        ("计入脱落所需种子数", _fmt(power.get("required_seeds_with_attrition"))),
        ("最小效应处达成功效", _fmt(power.get("achieved_power_at_min_effect"))),
        ("最小可检出效应 MDE", _fmt(power.get("minimum_detectable_effect_relative"))),
        ("功效达标 adequate", _check(power.get("adequate"))),
    ]
    if power.get("plan_equivalence") is True:
        rows.append(("等价性主张 plan_equivalence", "是"))
        rows.append(
            (
                "预注册等价界 equivalence_margin_relative",
                _fmt(power.get("equivalence_margin_relative")),
            )
        )
        equivalence = _as_dict(power.get("equivalence"))
        if equivalence:
            rows.append(("等价性功效达标", _check(equivalence.get("adequate"))))
    return rows


def _sensitivity_rows(power: dict[str, Any]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    sensitivity = _as_list(power.get("power_sensitivity"))
    for item in sensitivity:
        entry = _as_dict(item)
        label = _fmt(entry.get("expected_seed_sd_relative"))
        rows.append(
            (
                label,
                _fmt(entry.get("required_seeds_with_attrition")),
                _fmt(entry.get("achieved_power_at_min_effect")),
            )
        )
    return rows


def render_design_summary(
    plan: dict[str, Any],
    source_path: Path,
    source_sha256: str,
) -> str:
    """把 design_plan.json 渲染为单页 Markdown（输入的确定函数）。"""
    runs = [_as_dict(item) for item in _as_list(plan.get("runs"))]
    power = _as_dict(plan.get("power"))
    stopping = _as_dict(plan.get("stopping_rules"))
    seed_plan = _as_dict(plan.get("seed_plan"))
    balance = _as_dict(plan.get("order_balance"))
    pilot = _as_dict(plan.get("pilot_evidence"))
    budget = _as_dict(plan.get("training_budget"))
    budget_design = _as_dict(plan.get("budget_design"))
    meta = _as_dict(plan.get("meta_analysis"))
    simulation = _as_dict(plan.get("design_simulation"))
    pilot_size = _as_dict(plan.get("pilot_size_plan"))
    warnings = design_review_warnings(plan)

    lines: list[str] = []
    lines.append(f"# 设计评审摘要：{_fmt(plan.get('study_id'))}")
    lines.append("")
    lines.append(f"- 源文件：`{source_path.name}`（SHA-256 `{source_sha256}`）")
    lines.append(f"- plan_id（设计内容规范化指纹）：`{_fmt(plan.get('plan_id'))}`")
    lines.append(f"- 计划生成时间（created_utc）：{_fmt(plan.get('created_utc'))}")
    lines.append(
        f"- schema_version：{_fmt(plan.get('schema_version'))}；计划类型：{_fmt(plan.get('kind'))}"
    )
    lines.append(f"- 预注册文件 SHA-256：`{_fmt(plan.get('preregistration_file_sha256'))}`")
    lines.append("")
    lines.append(
        "> 本摘要由 `scripts/design_summary.py` 从 design_plan.json 只读渲染："
        "JSON 是机器口径，本页是评审口径，两者随设计计划一起归档。"
        "渲染是输入的确定函数（不含生成时间戳），同一份计划两次渲染"
        "逐字节一致。评审在冻结前进行：本页通过不代表协议合法，"
        "冻结 → 预注册 → 统一解封链（docs/experiment_protocol.md）"
        "仍是最终约束。"
    )
    lines.append("")

    lines.append("## 1. 设计概览")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    order = _as_dict(plan.get("order"))
    lines.append(
        f"| 顺序方案 | {_fmt(order.get('scheme'))}（order_seed={_fmt(order.get('seed'))}） |"
    )
    lines.append(f"| 失败策略 | {_fmt(plan.get('failure_policy'))} |")
    lines.append(f"| 计划运行数 | {_fmt(plan.get('planned_runs'))} |")
    lines.append(f"| 计划比较数（家族） | {_fmt(plan.get('planned_comparisons'))} |")
    lines.append(
        "| 对比类型 | "
        + ("、".join(str(item) for item in _as_list(plan.get("planned_contrasts"))) or "—")
        + " |"
    )
    lines.append("")

    lines.append("## 2. 运行矩阵")
    lines.append("")
    extra_keys = [key for key in _RUN_EXTRA_KEYS if any(key in run for run in runs)]
    header = ["顺序", "区组", "位置", "标签", "模式", "种子", "balance_coef", *extra_keys]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for run in runs:
        cells = [
            _fmt(run.get("order_index")),
            _fmt(run.get("block")),
            _fmt(run.get("position_in_block")),
            f"`{_fmt(run.get('label'))}`",
            _fmt(run.get("mode")),
            _fmt(run.get("seed")),
            _fmt(run.get("balance_coef")),
        ]
        cells.extend(_fmt(run.get(key)) for key in extra_keys)
        lines.append("| " + " | ".join(cells) + " |")
    if not runs:
        lines.append("（计划为空）")
    lines.append("")

    lines.append("## 3. 先验功效")
    lines.append("")
    if power:
        lines.append("| 项 | 值 |")
        lines.append("|---|---|")
        for name, value in _power_rows(power):
            lines.append(f"| {name} | {value} |")
        lines.append("")
        sensitivity = _sensitivity_rows(power)
        if sensitivity:
            lines.append("功效敏感性（种子间标准差 → 所需种子 / 达成功效）：")
            lines.append("")
            lines.append(
                "| expected_seed_sd_relative | required_seeds_with_attrition | achieved_power |"
            )
            lines.append("|---|---|---|")
            for sd, seeds, achieved in sensitivity:
                lines.append(f"| {sd} | {seeds} | {achieved} |")
            lines.append("")
        note = power.get("note")
        if isinstance(note, str) and note.strip():
            lines.append(f"> {note}")
            lines.append("")
    else:
        lines.append("未声明先验功效（power 块缺失，旧协议计划）。")
        lines.append("")

    lines.append("## 4. 停止规则")
    lines.append("")
    if stopping:
        lines.append(
            f"- max_total_runs={_fmt(stopping.get('max_total_runs'))}，"
            f"计划运行数 {_fmt(stopping.get('planned_runs'))} "
            f"（上限内：{_check(stopping.get('within_max_total_runs'))}）"
        )
        lines.append(
            f"- 超出计划的扩展须重新预注册："
            f"{_check(stopping.get('extension_requires_new_preregistration'))}"
        )
    else:
        lines.append("未声明停止规则（stopping_rules）：确证研究建议在预注册中声明。")
    lines.append("")

    lines.append("## 5. 种子计划")
    lines.append("")
    if seed_plan:
        lines.append(
            f"- 独立种子数：{_fmt(seed_plan.get('n_seeds'))}"
            f"（{_fmt(seed_plan.get('seeds'))}）；重复种子："
            f"{_fmt(seed_plan.get('duplicate_seeds'))}"
        )
        lines.append(
            f"- 配对 t 最低种子数：{_fmt(seed_plan.get('min_seeds_for_significance'))}；"
            f"稳健符号翻转最低：{_fmt(seed_plan.get('min_seeds_for_robust_sign_flip'))}"
        )
        lines.append(
            f"- 稳健主张可行（significant_robust）："
            f"{_check(seed_plan.get('robust_claim_possible'))}"
        )
        if seed_plan.get("underpowered_override") is True:
            lines.append("- 注意：`--allow-underpowered` 覆盖已启用（计划种子数低于统计下限）")
    else:
        lines.append("未记录种子计划（seed_plan 缺失）。")
    lines.append("")

    lines.append("## 6. 顺序与平衡审计")
    lines.append("")
    if balance and balance.get("available") is True:
        lines.append(f"- 位置/相邻处理对平衡：{_check(balance.get('balanced'))}")
        lines.append(f"- 区组完整（无位置重复/跳号）：{_check(balance.get('complete_blocks'))}")
        max_position_imbalance = balance.get("max_position_imbalance")
        if max_position_imbalance is not None:
            lines.append(f"- 位置最大失衡：{_fmt(max_position_imbalance)}")
        note = balance.get("note")
        if isinstance(note, str) and note.strip():
            lines.append(f"> {note}")
    else:
        reason = _fmt(balance.get("reason")) if balance else "—"
        lines.append(f"平衡审计不可用：{reason}")
    lines.append("")

    lines.append("## 7. 试点校准")
    lines.append("")
    if pilot:
        lines.append(f"- 试点证据 schema：{_fmt(pilot.get('schema'))}")
        lines.append(
            f"- 观测配对 sd（相对）：{_fmt(pilot.get('observed_paired_sd_relative'))}"
            f"（置信上界 {_fmt(pilot.get('observed_paired_sd_relative_upper_confidence_bound'))}），"
            f"声明值 {_fmt(pilot.get('declared_expected_seed_sd_relative'))}"
        )
        lines.append(
            f"- 观测脱落率：{_fmt(pilot.get('observed_attrition_rate'))}"
            f"（置信上界 {_fmt(pilot.get('observed_attrition_rate_upper_confidence_bound'))}），"
            f"声明值 {_fmt(pilot.get('declared_expected_attrition_rate'))}"
        )
        comparability = _as_dict(pilot.get("comparability"))
        if comparability:
            lines.append(
                f"- 试点-正式协议可比性：usable_for_calibration="
                f"{_check(comparability.get('usable_for_calibration'))}"
            )
        uncertainty = _as_dict(pilot.get("uncertainty"))
        by_conf = _as_dict(uncertainty.get("by_confidence_level"))
        if by_conf:
            lines.append("")
            lines.append("置信水平敏感性（UCB）：")
            lines.append("")
            lines.append("| confidence_level | sd_ucb | attrition_ucb |")
            lines.append("|---|---|---|")
            for level, entry in sorted(by_conf.items()):
                row = _as_dict(entry)
                sd_ucb = row.get("paired_sd_relative")
                if sd_ucb is None:
                    sd_ucb = row.get("sd")
                attrition_ucb = row.get("attrition_rate")
                if attrition_ucb is None:
                    attrition_ucb = row.get("attrition")
                lines.append(f"| {_fmt(level)} | {_fmt(sd_ucb)} | {_fmt(attrition_ucb)} |")
    else:
        lines.append("未提供试点证据（pilot_evidence）：功效输入完全来自先验声明。")
    if pilot_size:
        lines.append("")
        lines.append(
            f"- 试点规模规划：{json.dumps(pilot_size, ensure_ascii=False, sort_keys=True)}"
        )
    lines.append("")

    lines.append("## 8. 训练预算")
    lines.append("")
    if budget:
        lines.append(
            f"- 每 run：steps={_fmt(budget.get('steps'))} × "
            f"batch_size={_fmt(budget.get('batch_size'))} × "
            f"seq_len={_fmt(budget.get('seq_len'))} = "
            f"{_fmt(budget.get('tokens_per_run'))} tokens"
        )
        lines.append(
            f"- 全计划：{_fmt(budget.get('runs'))} runs × "
            f"{_fmt(budget.get('tokens_per_run'))} = "
            f"{_fmt(budget.get('total_tokens'))} tokens（解析口径，非墙钟）"
        )
        wall_clock = _as_dict(budget.get("wall_clock"))
        if wall_clock and wall_clock.get("available") is True:
            lines.append(
                f"- 墙钟外推：{_fmt(wall_clock.get('estimated_total_training_hours'))} 小时"
                f"（依据：{_fmt(wall_clock.get('basis'))}）"
            )
    else:
        lines.append("未记录训练预算（training_budget 缺失）。")
    if budget_design:
        lines.append("")
        if budget_design.get("available") is True:
            feasible = budget_design.get("feasible_within_budget")
            if feasible is True:
                verdict_text = "预算内可行"
            elif feasible is False:
                verdict_text = "预算不足"
            else:
                verdict_text = _fmt(budget_design.get("verdict"))
            actions = _as_list(budget_design.get("actions"))
            recommendation = (
                "；".join(str(action) for action in actions)
                if actions
                else budget_design.get("recommendation")
            )
            lines.append(f"- 预算-功效协商：{verdict_text}（建议：{_fmt(recommendation)}）")
        else:
            lines.append(f"- 预算-功效协商不可用：{_fmt(budget_design.get('unavailable_reason'))}")
    if simulation:
        lines.append("")
        lines.append(
            f"- 设计模拟（--design-simulate）：{json.dumps(simulation, ensure_ascii=False, sort_keys=True)}"
        )
    lines.append("")

    lines.append("## 9. 元分析前置声明")
    lines.append("")
    if meta:
        lines.append("```json")
        lines.append(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2))
        lines.append("```")
    else:
        lines.append("未声明 meta_analysis 块（单研究设计；跨研究合并须另行声明）。")
    lines.append("")

    lines.append("## 10. 评审警告")
    lines.append("")
    if warnings:
        for index, warning in enumerate(warnings, start=1):
            lines.append(f"{index}. {warning}")
    else:
        lines.append("无：冻结前可机器核对的检查项全部通过。")
    lines.append("")

    lines.append("## 11. 评审记录（冻结前填写）")
    lines.append("")
    lines.append("- 评审人：")
    lines.append("- 评审日期：")
    lines.append("- 结论（通过 / 需修改）：")
    lines.append("- 备注：")
    lines.append("")
    return "\n".join(lines)


def _emit(markdown: str, out: str | None, warnings: list[str]) -> None:
    if out:
        destination = Path(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        print(f"[design-summary] 已写入 {destination}（sha256={digest[:16]}...）")
    else:
        print(markdown, end="" if markdown.endswith("\n") else "\n")
    if warnings:
        print(
            f"[design-summary][warn] {len(warnings)} 条评审警告，见摘要「评审警告」小节",
            file=sys.stderr,
        )


def cmd_render(args: argparse.Namespace) -> int:
    plan_path = Path(args.from_plan)
    plan, source_sha256 = load_plan(plan_path)
    markdown = render_design_summary(plan, plan_path, source_sha256)
    _emit(markdown, args.out, design_review_warnings(plan))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把 design_plan.json 渲染成单页设计评审摘要（只读工具）",
    )
    parser.add_argument(
        "--from-plan",
        required=True,
        help="write_design_plan 产出的 design_plan.json",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="摘要输出路径（缺省打印到 stdout）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return cmd_render(args)
    except _InputError as error:
        print(f"[design-summary][error] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
