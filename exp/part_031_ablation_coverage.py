from __future__ import annotations

import ast

import numpy as np

from typing import Dict, List, Optional, Tuple

# 本 part 不再重复定义以下共享名字，统一复用共享命名空间里的
# 权威实现（重复定义会在 exec 组合时静默覆盖权威版本）：
#   * _COMMON_STEP_* / _CURVE_MEAN_METRIC —— part_019_diagnostics
#   * _common_step_metric_name / _common_step_metric_base —— part_019_diagnostics
#   * _factor_sort_rank                  —— part_023_factorial_helpers
#   * _stable_factor_key / _row_factor_value / _finite_float /
#     _finite_values / _mean / _sample_std —— exp._helpers

_DELAYED_MERGE_MODES: Tuple[str, ...] = ("A", "B")

_DELAYED_MERGE_MECHANISM_CONTROLS: Dict[str, str] = {
    "A": "local_base_k2",
    "B": "B_early",
}

_ABLATION_STRUCTURAL_KEYS: Tuple[str, ...] = (
    "k1",
    "k2",
    "top_k",
    "residual_scale",
)

_COST_RATIO_MATERIAL = 1.5


def ablation_coverage(
    rows: List[Dict[str, object]],
    factors: List[str],
    ablation_modes: Optional[List[str]] = None,
    allow_partial: bool = False,
) -> Dict[str, object]:
    """
    消融完整性检查：延迟合并（立即合并对照 local_base → 各延迟
    合并方案 A/B）与负载均衡损失（balance_coef 开/关）构成
    (1 + N) × 2 全因子（N = 声明的延迟合并方案数）。每个方案
    的两档均衡臂与立即合并对照都必须覆盖，才能支撑「各创新点
    各自有用」；只报告部分组合（例如漏掉 B 或漏掉 balance=0
    的关闭臂）会被显式列为缺失。

    预期覆盖的方案由 ``ablation_modes`` 显式声明
    （--suite-ablation --ablation-modes）。未声明时不能按
    「运行集中实际出现的方案」推断，否则只跑了 A 的对比会把
    自己当成完整消融；只要运行集涉及延迟合并（存在 local_base
    或 A/B），默认按项目声明的全部方案 A、B 核对，缺少的
    方案会进入 missing_cells。``allow_partial`` 只用于显式
    允许阶段性消融：此时仍记录 ``partial`` 与未覆盖的项目方案，
    报告不会把部分覆盖说成全部创新点都已验证。

    报告缺失的组合、种子数不足的单元、会让主效应无法归因的
    结构混杂（各单元之间 k1/k2/top_k/residual_scale 不一致
    时，「延迟合并」的收益混入了分支几何/路由宽度/残差缩放；
    开启臂使用了不同的 balance 取值时主效应混入均衡强度），
    以及「B 与 smelt 计算量不等价」这类会把额外计算误解释为
    方法收益的提醒。
    """
    factor_set = set(factors)

    declared: Optional[List[str]] = None
    if ablation_modes is not None:
        declared = []
        for mode in ablation_modes:
            if mode not in _DELAYED_MERGE_MODES:
                raise ValueError(
                    "未知的延迟合并方案: "
                    + str(mode)
                    + "（可用: "
                    + ", ".join(_DELAYED_MERGE_MODES)
                    + "）"
                )
            if mode not in declared:
                declared.append(mode)

    legend = "无=local_base/b=off, 仅延迟合并=A|B/b=off, 仅均衡损失=local_base/b=on, 两者=A|B/b=on"

    report: Dict[str, object] = {
        "legend": legend,
        "applicable": ("mode" in factor_set or "balance_coef" in factor_set),
        "expected_delayed_modes": [],
        "project_delayed_modes": list(_DELAYED_MERGE_MODES),
        "undeclared_project_modes": [],
        "partial": False,
        "partial_allowed": bool(allow_partial),
        "expected_cells": [],
        "present_cells": [],
        "missing_cells": [],
        "low_replicate_cells": [],
        "structural_confounds": [],
        "width_confounds": [],
        "seed_alignment": [],
        "mechanism_controls": [],
        "mechanism_missing_cells": [],
        "compute_parity": [],
        "capacity_parity": [],
        "numerical_attrition": [],
        "attrition_confounds": [],
        "advisories": [],
        "n_rows": len(rows),
        "n_failed_rows_excluded": 0,
        "failed_runs": [],
    }

    # 数值失败/发散的运行会在下面被排除；必须先按消融单元
    # 记录「计划内尝试过多少运行、失败多少」，否则只看幸存
    # 运行会把「某臂更容易崩溃」伪装成该臂均值更好（attrition
    # bias）。这里用排除前的 rows 计数，不能等过滤后再补。
    ablation_related = {"local_base", *_DELAYED_MERGE_MODES}
    # 机制对照臂（local_base_k2 / B_early）是延迟合并的单因素
    # 归因证据：它们不参与 (1+N)×2 全因子，但失败率、种子
    # 对齐与结构一致性必须单独核对，否则残缺或被混杂的对照
    # 会被当成完整证据。
    mechanism_related = {
        str(control) for control in _DELAYED_MERGE_MECHANISM_CONTROLS.values() if control
    }
    attempted_cells: Dict[tuple, int] = {}
    failed_cells: Dict[tuple, int] = {}
    failed_runs_by_cell: Dict[tuple, List[str]] = {}
    attempted_ablation_modes: List[str] = []
    for row in rows:
        mode = str(_row_factor_value(row, "mode"))
        if mode not in ablation_related and mode not in mechanism_related:
            continue
        balance = _finite_float(_row_factor_value(row, "balance_coef"))
        if balance is None:
            continue
        cell_key = (mode, "off" if balance == 0.0 else "on")
        attempted_cells[cell_key] = attempted_cells.get(cell_key, 0) + 1
        if mode in ablation_related and mode not in attempted_ablation_modes:
            attempted_ablation_modes.append(mode)
        if row.get("numerical_status") == "failed":
            failed_cells[cell_key] = failed_cells.get(cell_key, 0) + 1
            failed_runs_by_cell.setdefault(cell_key, []).append(str(row.get("run")))

    failed_rows = [row for row in rows if row.get("numerical_status") == "failed"]
    if failed_rows:
        # 数值失败/发散运行不能作为「该消融单元格已覆盖」或
        # 「已有 N 个配对种子」的证据：fallback 指标与中断的
        # 训练轨迹都不代表该配置可用。排除后若单元格变空，
        # 会自然进入 missing_cells，而不是虚报组合齐全。
        report["n_failed_rows_excluded"] = len(failed_rows)
        report["failed_runs"] = [str(row.get("run")) for row in failed_rows]
        rows = [row for row in rows if row.get("numerical_status") != "failed"]
        report["n_rows"] = len(rows)
        report["advisories"].append(
            f"{len(failed_rows)} 个运行存在 NaN/Inf、数值停止"
            "或发散，已从消融覆盖与配对种子核对中排除（"
            + ", ".join(report["failed_runs"])
            + "）：数值失败运行不能充当消融单元格覆盖证据"
        )

    if not report["applicable"]:
        report["advisories"].append(
            "对比因子未包含 mode/balance_coef，无法检查延迟合并与均衡损失的消融覆盖"
        )
        return report

    modes_present: Dict[str, int] = {}
    balance_by_mode: Dict[str, List[object]] = {}
    merge_pair_cells: Dict[tuple, int] = {}
    merge_pair_seeds: Dict[tuple, List[object]] = {}
    mechanism_pair_cells: Dict[tuple, int] = {}
    mechanism_pair_seeds: Dict[tuple, List[object]] = {}
    rows_by_mode: Dict[str, List[Dict[str, object]]] = {}
    structural_signatures: Dict[str, int] = {}
    balance_values_on: set = set()
    unknown_balance = False
    missing_structural_units: set = set()
    missing_structural_keys: set = set()

    for row in rows:
        mode = str(_row_factor_value(row, "mode"))
        balance = _row_factor_value(row, "balance_coef")
        modes_present[mode] = modes_present.get(mode, 0) + 1
        rows_by_mode.setdefault(mode, []).append(row)
        if mode in ablation_related or mode in mechanism_related:
            # 精确签名：用稳定键而不是 %g 文本，浮点细微差异
            # 不能被格式化抹平；缺失值显式记录，不能把「未记录」
            # 当成「一致」。
            raw_structural = [_row_factor_value(row, name) for name in _ABLATION_STRUCTURAL_KEYS]
            missing_names = [
                name
                for name, value in zip(_ABLATION_STRUCTURAL_KEYS, raw_structural)
                if value is None
            ]
            if missing_names:
                missing_structural_units.add(str(row.get("run")))
                missing_structural_keys.update(missing_names)
            structural_label = repr(tuple(_stable_factor_key(value) for value in raw_structural))
            structural_signatures[structural_label] = (
                structural_signatures.get(structural_label, 0) + 1
            )
            balance_by_mode.setdefault(mode, [])
            if balance not in balance_by_mode[mode]:
                balance_by_mode[mode].append(balance)
            if balance is None:
                # 未记录的 balance_coef 不能算作开启/关闭任何
                # 一档，否则消融覆盖表会虚报组合存在。
                unknown_balance = True
                continue
            key = (
                mode,
                "off" if balance == 0 else "on",
            )
            if mode in mechanism_related:
                # 机制对照臂单独记账：不进入 (1+N)×2 全因子的
                # 单元计数，但失败率与种子对齐要单独核对。
                mechanism_pair_cells[key] = mechanism_pair_cells.get(key, 0) + 1
                seed = _row_factor_value(row, "seed")
                if seed is not None:
                    mechanism_pair_seeds.setdefault(key, []).append(seed)
                continue
            merge_pair_cells[key] = merge_pair_cells.get(key, 0) + 1
            seed = _row_factor_value(row, "seed")
            if seed is not None:
                merge_pair_seeds.setdefault(key, []).append(seed)
            if balance != 0:
                balance_values_on.add(_stable_factor_key(balance))

    if unknown_balance:
        report["low_replicate_cells"].append(
            "存在未记录 balance_coef 的 local_base/A/B 运行，其消融单元格无法判定"
        )

    # 消融的受控变量纪律：延迟合并与均衡损失两轴之外，
    # k1/k2/top_k/residual_scale 必须保持恒定。不一致时主效应
    # 与分支几何/路由宽度/残差缩放混杂，组合覆盖再齐全也不能
    # 支撑「各设计各自有用」。
    if missing_structural_units:
        report["structural_confounds"].append(
            {
                "type": "missing_structural_settings",
                "missing_keys": sorted(missing_structural_keys),
                "affected_runs": sorted(missing_structural_units),
                "message": (
                    "消融单元存在未记录的结构设置："
                    + ", ".join(sorted(missing_structural_keys))
                    + "；涉及 "
                    + ", ".join(sorted(missing_structural_units))
                    + "：无法核对结构设置在单元间一致，"
                    "主效应不能归因到待验证的设计上"
                ),
            }
        )

    if len(structural_signatures) > 1:
        signatures_summary = "; ".join(
            f"{label} ×{count}" for label, count in sorted(structural_signatures.items())
        )
        report["structural_confounds"].append(
            {
                "type": "structural_variation_across_cells",
                "signatures": signatures_summary,
                "message": (
                    "消融单元（含单因素机制对照臂）之间 "
                    + "/".join(_ABLATION_STRUCTURAL_KEYS)
                    + " 的设置不一致："
                    + signatures_summary
                    + "：延迟合并/均衡损失的主效应会与分支几何、"
                    "路由宽度或残差缩放混杂，机制对照也不再是"
                    "只差一个因子的对比，无法归因到待验证的设计上"
                ),
            }
        )

    ablation_rows = [
        row
        for row in rows
        if str(_row_factor_value(row, "mode")) in (ablation_related | mechanism_related)
    ]

    # 额外结构混杂诊断：检查各结构键的具体取值范围
    for structural_key in _ABLATION_STRUCTURAL_KEYS:
        values = {
            _stable_factor_key(_row_factor_value(row, structural_key)) for row in ablation_rows
        }
        if len(values) > 1:
            # 记录具体的取值范围，帮助用户理解混杂的本质
            sorted_values = sorted(values, key=_factor_sort_rank)
            report["structural_confounds"].append(
                f"结构因子 {structural_key} 在消融单元间变化"
                f"（{len(values)} 个取值: {', '.join(str(v) for v in sorted_values)}）："
                "当该结构参数在单元间变化时，延迟合并/均衡损失的"
                "主效应与交互会与该参数的差异混杂，不能单纯归因"
                "于延迟合并机制"
            )

    # 全因子设计只允许 mode × balance_coef 两轴变化。调用方若
    # 把其它键显式声明为实验因子（如 n_kv_heads、split_policy），
    # 受控变量检查会因「已声明因子」跳过它们；这些键在消融
    # 单元间实际变化时，主效应/交互同样不是单因子对比，必须在
    # 这里按实际取值再核对一次。
    ablation_rows = [
        row
        for row in rows
        if str(_row_factor_value(row, "mode")) in (ablation_related | mechanism_related)
    ]
    design_axes = {
        "mode",
        "balance_coef",
        "seed",
        *_ABLATION_STRUCTURAL_KEYS,
    }
    for factor in factors:
        if factor in design_axes:
            continue
        values = {_stable_factor_key(_row_factor_value(row, factor)) for row in ablation_rows}
        if len(values) <= 1:
            continue
        report["structural_confounds"].append(
            f"声明的实验因子 {factor} 在消融单元间也发生变化"
            f"（{len(values)} 个取值）：延迟合并/均衡损失的主效应"
            "与交互不是单因子对比，不能归因到待验证的设计上"
        )

    # 均衡损失轴自身必须只有一档开启值：A 与 B 的开启臂若用了
    # 不同 balance_coef，方案比较会混入均衡强度差异。
    if len(balance_values_on) > 1:
        report["structural_confounds"].append(
            "均衡损失开启臂使用了不同的 balance_coef 取值（"
            + ", ".join(sorted(str(value) for value in balance_values_on))
            + "）：各消融单元之间的比较混杂了均衡强度差异，"
            "方案收益无法与均衡损失强度分离"
        )

    # 主效应/交互的配对推断要求四个单元格共享同一组种子。
    # 每格种子数达标不代表可以做配对：若各格跑的是不同种子，
    # 交互只能在不同种子的独立样本上估计，方差会明显变大。
    coverage_modes = (
        list(declared)
        if declared is not None
        else [merge_mode for merge_mode in _DELAYED_MERGE_MODES if merge_mode in modes_present]
    )
    for mode in coverage_modes:
        cell_keys = [
            (mode, "off"),
            (mode, "on"),
            ("local_base", "off"),
            ("local_base", "on"),
        ]
        if not all(key in merge_pair_cells for key in cell_keys):
            continue
        raw_by_key: Dict[object, object] = {}
        seed_sets = []
        per_cell_seed_counts: Dict[str, int] = {}
        for key in cell_keys:
            seeds = merge_pair_seeds.get(key, [])
            seed_sets.append({_stable_factor_key(seed) for seed in seeds})
            per_cell_seed_counts[key] = len(seeds)
            for seed in seeds:
                raw_by_key.setdefault(_stable_factor_key(seed), seed)
        common = set.intersection(*seed_sets)
        aligned = all(seed_set == common for seed_set in seed_sets)
        common_raw = sorted(
            (raw_by_key[key] for key in common),
            key=_factor_sort_rank,
        )
        seed_alignment_entry = {
            "delayed_mode": mode,
            "cells": [f"{cell_mode}/b={level}" for cell_mode, level in cell_keys],
            "common_seeds": common_raw,
            "n_common_seeds": len(common),
            "aligned": aligned,
            "per_cell_seed_counts": per_cell_seed_counts,
        }
        # 记录种子对齐质量诊断
        if len(common) < _MIN_SEEDS_FOR_STATS:
            seed_alignment_entry["quality"] = "insufficient_seeds"
            report["low_replicate_cells"].append(
                f"{mode} 的 2×2 消融共同随机种子只有 {len(common)} 个种子"
                f"（< {_MIN_SEEDS_FOR_STATS}）：主效应/交互"
                "无法做配对检验，不能据此声称各组件有效"
            )
        elif not aligned:
            seed_alignment_entry["quality"] = "misaligned"
            report["advisories"].append(
                f"{mode} 的 2×2 消融各单元格种子集合不一致"
                f"（共同种子 {len(common)} 个）：主效应/交互"
                "只在该共同子集上可配对，未对齐的种子不能"
                "当作额外重复"
            )
        else:
            seed_alignment_entry["quality"] = "aligned"
        report["seed_alignment"].append(seed_alignment_entry)

    # 机制对照臂（local_base_k2 / B_early）是延迟合并的单因素
    # 归因证据：它们与对应的延迟合并方案必须共用同一组随机
    # 种子、覆盖同样的均衡档，否则「只改合并时机/位置」的
    # 对比无法按种子配对，或只在部分水平上成立。
    #
    # 对照臂完全缺席时不在这里报「缺格」——机制对照是显式
    # opt-in 的额外臂，缺席由机制对照报告点名（归因未就绪）；
    # 但对照臂只跑了一半时必须点名，否则残缺的单因素对比会
    # 被当成完整证据。
    for mode in coverage_modes:
        control = _DELAYED_MERGE_MECHANISM_CONTROLS.get(mode)
        if control is None:
            continue
        if control not in modes_present:
            continue
        delayed_levels = [level for level in ("off", "on") if (mode, level) in merge_pair_cells]
        control_levels = [
            level for level in ("off", "on") if (control, level) in mechanism_pair_cells
        ]
        missing_levels = [level for level in delayed_levels if level not in control_levels]
        alignment: List[Dict[str, object]] = []
        for level in control_levels:
            delayed_seeds = {
                _stable_factor_key(seed) for seed in merge_pair_seeds.get((mode, level), [])
            }
            control_seeds = {
                _stable_factor_key(seed) for seed in mechanism_pair_seeds.get((control, level), [])
            }
            common = delayed_seeds & control_seeds
            alignment.append(
                {
                    "level": level,
                    "delayed_cell": f"{mode}/b={level}",
                    "control_cell": f"{control}/b={level}",
                    "n_common_seeds": len(common),
                    "aligned": bool(common and delayed_seeds == common and control_seeds == common),
                }
            )
            if len(common) < _MIN_SEEDS_FOR_STATS:
                report["low_replicate_cells"].append(
                    f"{mode} 与机制对照 {control} 在 b={level} 档"
                    f"的共同随机种子只有 {len(common)} 个"
                    f"（< {_MIN_SEEDS_FOR_STATS}）：单因素对比"
                    "无法做配对检验，不能据此声称延迟合并机制有用"
                )
        attrition: List[Dict[str, object]] = []
        for level in control_levels:
            cell_key = (control, level)
            attempted = attempted_cells.get(cell_key, 0)
            if attempted <= 0:
                continue
            failed = failed_cells.get(cell_key, 0)
            attrition.append(
                {
                    "cell": f"{control}/b={level}",
                    "mode": control,
                    "level": level,
                    "attempted_runs": attempted,
                    "failed_runs": failed,
                    "usable_runs": mechanism_pair_cells.get(cell_key, 0),
                    "failure_rate": float(failed) / float(attempted),
                    "failed_run_names": list(failed_runs_by_cell.get(cell_key, [])),
                }
            )
        report["mechanism_controls"].append(
            {
                "delayed_mode": mode,
                "control_mode": control,
                "delayed_levels": delayed_levels,
                "control_levels": control_levels,
                "missing_control_levels": missing_levels,
                "seed_alignment": alignment,
                "attrition": attrition,
            }
        )
        for level in missing_levels:
            report["mechanism_missing_cells"].append(f"{control}/b={level}")
        if missing_levels:
            report["advisories"].append(
                f"{mode} 的机制对照 {control} 缺少 "
                + "、".join(f"b={level}" for level in missing_levels)
                + " 档：单因素对比只在对照覆盖到的均衡档上成立，"
                "不能当成完整的两档证据"
            )

    # 计算量也是受控变量：B 在整个中间区域按 k1 个分支执行，
    # 与立即合并对照 local_base 的 FLOPs 天然不同。B 相对
    # local_base 的差异若直接解释为延迟合并收益，会把额外
    # 计算一并算进方法本身。这里从运行记录核对倍率，要求
    # 用等训练计算量指标复核。
    def _rows_cost_mean(
        mode_name: str,
        field: str,
    ) -> Optional[float]:
        values = [
            number
            for row in rows_by_mode.get(mode_name, [])
            for number in [_finite_float(row.get(field))]
            if number is not None and number > 0.0
        ]
        return _mean(values)

    for mode in coverage_modes:
        if "local_base" not in modes_present or mode not in modes_present:
            continue
        field = None
        for candidate in (
            "flops_per_forward",
            "n_params",
        ):
            if (
                _rows_cost_mean("local_base", candidate) is not None
                and _rows_cost_mean(mode, candidate) is not None
            ):
                field = candidate
                break
        if field is None:
            continue
        baseline_cost = _rows_cost_mean("local_base", field)
        variant_cost = _rows_cost_mean(mode, field)
        if baseline_cost is None or variant_cost is None or baseline_cost <= 0.0:
            continue
        ratio = variant_cost / baseline_cost
        if not math.isfinite(ratio):
            # 两个有限成本仍可能相除溢出（如 1e150 / 1e-308）。
            # 不写 inf，也不把它伪装成某个有限的「未匹配倍率」。
            report["compute_parity"].append(
                {
                    "delayed_mode": mode,
                    "field": field,
                    "baseline_value": baseline_cost,
                    "variant_value": variant_cost,
                    "ratio": None,
                    "matched": False,
                }
            )
            report["advisories"].append(
                f"{mode} 的 {field} 相对 local_base 的倍率超出"
                "可表示的 float 范围：差异极端，不能归因于延迟"
                "合并；请核对成本记录/单位是否损坏"
            )
            continue
        matched = ratio < _COST_RATIO_MATERIAL
        # 记录详细的成本比分析
        cost_analysis = {
            "delayed_mode": mode,
            "field": field,
            "baseline_value": baseline_cost,
            "variant_value": variant_cost,
            "ratio": ratio,
            "matched": matched,
            "ratio_description": (
                f"{ratio:.2f}×"
                if ratio != ratio  # NaN guard
                else f"{ratio:.4f}"
            ),
            "materiality_threshold": _COST_RATIO_MATERIAL,
        }
        report["compute_parity"].append(cost_analysis)
        if not matched:
            report["advisories"].append(
                f"{mode} 的 {field} 是 local_base 的 "
                f"{ratio:.2f} 倍：全因子中 {mode} vs "
                "local_base 的差异混入了计算量，不能直接"
                "归因于延迟合并；请用 "
                "--compare-metric val_loss_at_matched_flops "
                "在等训练计算量点复核，或报告等计算对照"
            )

    # FLOPs 对齐不等于容量对齐：A/B 与 local_base 若参数量
    # 相差很多，多出的容量本身就能改善 loss，等 FLOPs 指标也
    # 无法排除。这里单独核对 n_params 倍率。
    for mode in coverage_modes:
        if "local_base" not in modes_present or mode not in modes_present:
            continue
        baseline_params = _rows_cost_mean("local_base", "n_params")
        variant_params = _rows_cost_mean(mode, "n_params")
        if baseline_params is None or variant_params is None or baseline_params <= 0.0:
            continue
        parameter_ratio = variant_params / max(baseline_params, 1e-8)
        if not math.isfinite(parameter_ratio):
            report["capacity_parity"].append(
                {
                    "delayed_mode": mode,
                    "field": "n_params",
                    "baseline_value": baseline_params,
                    "variant_value": variant_params,
                    "ratio": None,
                    "matched": False,
                }
            )
            report["advisories"].append(
                f"{mode} 的 n_params 相对 local_base 的倍率"
                "超出可表示的 float 范围：不能归因于延迟合并，"
                "请核对参数记录/单位是否损坏"
            )
            continue
        parameter_matched = parameter_ratio < _COST_RATIO_MATERIAL
        # 记录详细的容量比分析
        capacity_analysis = {
            "delayed_mode": mode,
            "field": "n_params",
            "baseline_value": baseline_params,
            "variant_value": variant_params,
            "ratio": parameter_ratio,
            "matched": parameter_matched,
            "ratio_description": (
                f"{parameter_ratio:.2f}×"
                if parameter_ratio != parameter_ratio  # NaN guard
                else f"{parameter_ratio:.4f}×"
            ),
            "materiality_threshold": _COST_RATIO_MATERIAL,
        }
        report["capacity_parity"].append(capacity_analysis)
        if not parameter_matched:
            report["advisories"].append(
                f"{mode} 的 n_params 是 local_base 的 "
                f"{parameter_ratio:.2f} 倍：等 FLOPs 也不等于"
                "等容量，主效应混入参数容量差异，不能归因"
                "到延迟合并"
            )

    # A 的第二轮宽度是 k1 个分支各路由 k2 个专家，而
    # local_base 的单分支宽度被截断到 min(n_experts, k1*k2)。
    # k1*k2 超过专家总数时，两者不再严格等计算；即使实测
    # FLOPs 倍率未达到 1.5×，也不能把差值全部归因于延迟合并。
    for mode in ("A",):
        if mode not in rows_by_mode or "local_base" not in rows_by_mode:
            continue
        row = rows_by_mode[mode][0]
        k1_value = row.get("k1")
        k2_value = row.get("k2")
        n_experts_value = row.get("n_experts")
        if not all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in (k1_value, k2_value, n_experts_value)
        ):
            continue
        if int(k1_value) * int(k2_value) > int(n_experts_value):
            report["width_confounds"].append(
                {
                    "delayed_mode": mode,
                    "k1_times_k2": int(k1_value) * int(k2_value),
                    "n_experts": int(n_experts_value),
                }
            )
            report["advisories"].append(
                "A 的第二轮专家宽度 k1×k2="
                f"{int(k1_value) * int(k2_value)} 超过专家总数 "
                f"n_experts={int(n_experts_value)}：local_base 的"
                "第二轮宽度被截断，两者不再严格等计算，"
                "A vs local_base 的差值混入计算量差异"
            )

    # 宽度/容量综合提示：如果 A 的 k1×k2 超过 n_experts，
    # 且 A 的 FLOPs/参数 相对于 local_base 达到 _COST_RATIO_MATERIAL
    # 倍率，则差异很可能由容量而非延迟合并本身驱动。
    if "A" in modes_present:
        a_cells = {k: v for k, v in merge_pair_cells.items() if k[0] == "A"}
        a_has_on = ("A", "on") in a_cells
        a_has_off = ("A", "off") in a_cells
        if a_has_on or a_has_off:
            # 检查是否存在 k1*k2 > n_experts 情形
            a_k1k2_exceeds = False
            for row in rows:
                if str(_row_factor_value(row, "mode")) == "A":
                    k1v = row.get("k1")
                    k2v = row.get("k2")
                    nexpv = row.get("n_experts")
                    if (
                        isinstance(k1v, int)
                        and isinstance(k2v, int)
                        and isinstance(nexpv, int)
                        and k1v * k2v > nexpv
                    ):
                        a_k1k2_exceeds = True
                        break
            if a_k1k2_exceeds:
                report["advisories"].append(
                    "综合诊断：A 方案出现 k1×k2 > n_experts 情形，"
                    "其第二轮专家宽度显著超过专家总数，"
                    " A vs local_base 的差异极可能由容量差异驱动，"
                    "而非延迟合并本身的效应"
                )
    if "B" in modes_present and "smelt" in modes_present:
        report["advisories"].append(
            "B 在第一轮按 k1 个分支执行后续 Attention/MoE，"
            "与 smelt 直接比较会把计算量差异混入路由机制："
            "应同时报告等计算的 A vs local_base 对照"
            "（或按 FLOPs 对齐比较）"
        )

    if declared is not None:
        expected_delayed = list(declared)
    elif "mode" in factor_set and any(
        mode in modes_present for mode in ("local_base", *_DELAYED_MERGE_MODES)
    ):
        # 未显式声明时不能只按实际出现的方案推断：项目声明了
        # A 与 B 两个延迟合并创新点，只跑 A 的对比必须点名
        # 缺少 B，否则部分覆盖会被误当成完整消融。
        expected_delayed = list(_DELAYED_MERGE_MODES)
    else:
        # 存活模式与「尝试过但全部数值失败」的模式都必须保留为
        # expected：只按存活模式推断时，若 A 存活而 B 全部失败，
        # expected_delayed 非空，B 会从 expected_cells 与
        # numerical_attrition 中消失，缺口报告仍把「整模式尝试后
        # 全部失败」误报成「从未运行」或未声明方案。
        expected_delayed = [
            mode
            for mode in _DELAYED_MERGE_MODES
            if mode in modes_present or mode in attempted_ablation_modes
        ]

    ablation_in_scope = any(mode in modes_present for mode in ablation_related)
    undeclared_project_modes = [
        mode for mode in _DELAYED_MERGE_MODES if ablation_in_scope and mode not in expected_delayed
    ]
    report["expected_delayed_modes"] = expected_delayed
    report["undeclared_project_modes"] = undeclared_project_modes
    report["partial"] = bool(undeclared_project_modes)
    if undeclared_project_modes:
        report["advisories"].append(
            "本轮未覆盖项目声明的延迟合并方案 "
            + ", ".join(undeclared_project_modes)
            + "：结论只能支持已覆盖方案，不能支撑"
            "「全部创新点各自有用」。"
            + (
                "已显式允许部分消融（--allow-partial-ablation），报告会保留 partial 标记。"
                if allow_partial
                else "请补齐这些方案，或显式声明为部分消融。"
            )
        )

    if rows and declared is None and "local_base" not in modes_present and not expected_delayed:
        # 运行集里没有任何延迟合并相关模式（无 local_base/A/B）：
        # 这不是「消融缺失」，而是当前对比与延迟合并消融无关
        # （如 smelt 对比统计基线），给出提醒但不虚报缺失组合。
        report["advisories"].append(
            "当前运行集不含 local_base/A/B，消融覆盖不适用；"
            "若要验证延迟合并，需补充立即合并对照 "
            "local_base 与延迟合并方案 A/B（全因子另加 "
            "balance 开关两档）"
        )
        return report

    if "mode" in factor_set:
        if "local_base" not in modes_present:
            report["missing_cells"].append(
                "缺少立即合并对照模式 local_base：无法隔离延迟合并本身带来的收益"
            )
        for mode in expected_delayed:
            if mode not in modes_present:
                report["missing_cells"].append(
                    f"缺少延迟合并方案 {mode} 的运行：无法证明该方案各自有用"
                )
        # 除了整体缺方案，还要把具体缺失的消融单元格
        # （mode / balance 开关组合）逐条列入 missing_cells，
        # 供跑报与摘要按“全因子组合”统计缺失数量。
        for mode, level in (
            (mode, level) for mode in ("local_base", *expected_delayed) for level in ("off", "on")
        ):
            if (mode, level) not in merge_pair_cells:
                report["missing_cells"].append(f"{mode}/b={level}")

    expected_cells = [
        f"{mode}/b={level}" for mode in ("local_base", *expected_delayed) for level in ("off", "on")
    ]
    report["expected_cells"] = expected_cells

    # 已覆盖单元格：从 merge_pair_cells（幸存运行的 mode × balance
    # 计数）回填，按 expected_cells 顺序排列。此前恒为空列表，导致
    # 分析流的「已覆盖组合」摘要永不打印、全因子完备性判定
    # （len(present_cells) == len(expected_cells)）永远为 False、
    # 补跑计划把已覆盖的模式全部误报为 missing_mode。
    expected_pairs = [
        (mode, level) for mode in ("local_base", *expected_delayed) for level in ("off", "on")
    ]
    report["present_cells"] = [
        {"cell": f"{mode}/b={level}", "n_runs": merge_pair_cells[(mode, level)]}
        for mode, level in expected_pairs
        if (mode, level) in merge_pair_cells
    ]

    # 每个消融单元的计划内失败率：过滤后的均值/配对检验只覆盖
    # 幸存运行。若某格失败更多，该格的均值条件在「没有崩掉」
    # 上，组件效应会混入幸存者偏差；失败率只在单元间不平衡时
    # 阻塞归因，完全平衡的失败仍单独披露。
    attrition_entries: List[Dict[str, object]] = []
    for mode, level in expected_pairs:
        cell_key = (mode, level)
        attempted = attempted_cells.get(cell_key, 0)
        if attempted <= 0:
            continue
        failed = failed_cells.get(cell_key, 0)
        attrition_entries.append(
            {
                "cell": f"{mode}/b={level}",
                "mode": mode,
                "level": level,
                "attempted_runs": attempted,
                "failed_runs": failed,
                "usable_runs": merge_pair_cells.get(cell_key, 0),
                "failure_rate": float(failed) / float(attempted),
                "failed_run_names": list(failed_runs_by_cell.get(cell_key, [])),
            }
        )
    report["numerical_attrition"] = attrition_entries
    failure_rates = {
        str(entry["cell"]): float(entry["failure_rate"]) for entry in attrition_entries
    }
    if any(rate > 0.0 for rate in failure_rates.values()):
        unbalanced = len(set(failure_rates.values())) > 1
        details = "; ".join(
            f"{entry['cell']}={entry['failed_runs']}/{entry['attempted_runs']}"
            for entry in attrition_entries
        )
        if unbalanced:
            affected_modes = sorted(
                {
                    str(entry["mode"])
                    for entry in attrition_entries
                    if float(entry["failure_rate"]) > 0.0
                }
            )
            report["attrition_confounds"].append(
                {
                    "failure_rates": failure_rates,
                    "affected_modes": affected_modes,
                    "details": details,
                }
            )
            report["advisories"].append(
                "数值失败/发散的运行在消融单元间不平衡（"
                + details
                + "）：被剔除的失败运行不是方法效果，但失败率"
                "本身可能是方法稳定性差异。仅比较幸存运行会把"
                "「某臂更容易崩」误读成该臂更好，主效应/交互"
                "不能归因到组件"
            )
        else:
            report["advisories"].append(
                "数值失败/发散运行在各消融单元间数量相同（"
                + details
                + "）：失败率已平衡，但单元均值仍只覆盖幸存"
                "运行；结论应同时报告失败率，不能只看均值"
            )

    # 全因子共享种子：每个方案的 2×2 内部对齐还不够，A、B 与
    # local_base 之间也必须使用同一组种子。否则 A 的组件效应与
    # B 的组件效应是在不同种子子集上估计的，「各创新点各自
    # 有用」就不再是同一批重复实验里的联合结论。
    global_alignment: Dict[str, object] = {
        "applicable": False,
        "cells": expected_cells,
        "all_expected_present": False,
        "complete_seed_records": True,
        "common_seeds": [],
        "n_common_seeds": 0,
        "aligned": False,
        "per_cell_seed_counts": {},
        "misaligned_cells": [],
    }
    if "balance_coef" in factor_set and "mode" in factor_set:
        expected_pairs = [
            (mode, level) for mode in ("local_base", *expected_delayed) for level in ("off", "on")
        ]
        missing_pairs = [pair for pair in expected_pairs if pair not in merge_pair_cells]
        seed_sets: List[set] = []
        raw_by_key: Dict[object, object] = {}
        complete_records = True
        per_cell: Dict[tuple, int] = {}
        for pair in expected_pairs:
            seeds = merge_pair_seeds.get(pair, [])
            if pair in merge_pair_cells and (len(seeds) != merge_pair_cells[pair]):
                complete_records = False
            seed_set = {_stable_factor_key(seed) for seed in seeds}
            seed_sets.append(seed_set)
            for seed in seeds:
                raw_by_key.setdefault(_stable_factor_key(seed), seed)
                per_cell[pair] = per_cell.get(pair, 0) + 1
        common = set.intersection(*seed_sets) if seed_sets else set()
        all_present = not missing_pairs
        aligned = bool(
            all_present and complete_records and all(seed_set == common for seed_set in seed_sets)
        )
        common_raw = sorted(
            (raw_by_key[key] for key in common),
            key=_factor_sort_rank,
        )
        global_alignment = {
            "applicable": True,
            "cells": expected_cells,
            "all_expected_present": all_present,
            "missing_cells": [f"{mode}/b={level}" for mode, level in missing_pairs],
            "complete_seed_records": complete_records,
            "common_seeds": common_raw,
            "n_common_seeds": len(common),
            "aligned": aligned,
            "per_cell_seed_counts": {
                f"{mode}/b={level}": count for (mode, level), count in per_cell.items()
            },
        }
        # 详细的种子对齐诊断：哪些单元格对齐，哪些不对齐
        for pair in expected_pairs:
            seeds = merge_pair_seeds.get(pair, [])
            seed_set = {_stable_factor_key(seed) for seed in seeds}
            is_aligned = all(seed_set == common for seed_set in seed_sets) if seed_sets else False
            if not is_aligned:
                own_seeds = merge_pair_seeds.get(pair, [])
                own_set = {_stable_factor_key(s) for s in own_seeds}
                misaligned_against = set()
                for other_pair in expected_pairs:
                    if other_pair == pair:
                        continue
                    other_seeds = merge_pair_seeds.get(other_pair, [])
                    other_set = {_stable_factor_key(s) for s in other_seeds}
                    if own_set & other_set:
                        misaligned_against.add(f"{other_pair[0]}/b={other_pair[1]}")
                if misaligned_against:
                    report["advisories"].append(
                        f"种子对齐诊断：{f'{pair[0]}/b={pair[1]}'} 与 "
                        f"{', '.join(misaligned_against)} 的种子集交集非空，"
                        "表明不同消融格共享部分种子但非完全对齐，"
                        "组件效应只在共同子集上可配对"
                    )
        if all_present and not complete_records:
            report["advisories"].append(
                "全因子存在未记录随机种子的运行：无法核对各格"
                "是否共享同一组种子，主效应/交互不能按同种子"
                "配对解读"
            )
        if all_present and len(common) < _MIN_SEEDS_FOR_STATS:
            report["low_replicate_cells"].append(
                "全因子各格共同种子只有 "
                f"{len(common)} 个种子（< {_MIN_SEEDS_FOR_STATS}）"
                "：方案之间的组件效应不再来自同一批重复实验，"
                "不能支撑「各创新点各自有用」"
            )
        elif all_present and not aligned:
            report["advisories"].append(
                "全因子各格的随机种子集合不一致："
                f"共同种子 {len(common)} 个；A/B/local_base "
                "的组件效应只在共同子集上可配对，未对齐的种子"
                "不能当作额外重复"
            )
    report["global_seed_alignment"] = global_alignment

    # 综合摘要：汇总缺失组件、阻塞条件与关键诊断，供阅读者快速评估
    # 「各创新点各自有用」的整体结论状态。
    summary_parts: List[str] = []
    if report["missing_cells"]:
        summary_parts.append(f"缺少 {len(report['missing_cells'])} 个全因子组合")
    if report["structural_confounds"]:
        summary_parts.append(f"结构混杂 {len(report['structural_confounds'])} 项")
    if report["low_replicate_cells"]:
        summary_parts.append(f"种子不足 {len(report['low_replicate_cells'])} 项")
    if report["compute_parity"]:
        summary_parts.append(f"计算量不匹配 {len(report['compute_parity'])} 项")
    if report["capacity_parity"]:
        summary_parts.append(f"容量不匹配 {len(report['capacity_parity'])} 项")
    if report["width_confounds"]:
        summary_parts.append(f"宽度混杂 {len(report['width_confounds'])} 项")
    if report["attrition_confounds"]:
        summary_parts.append(f"attrition 诊断 {len(report['attrition_confounds'])} 项")
    if report["mechanism_missing_cells"]:
        summary_parts.append(f"机制对照缺格 {len(report['mechanism_missing_cells'])} 项")
    if report["advisories"]:
        summary_parts.append(f"提醒 {len(report['advisories'])} 条")
    if not summary_parts:
        summary_parts.append("全因子设计齐全，无显著诊断提醒")
    report["_summary"] = "； ".join(summary_parts)

    if "balance_coef" in factor_set and "mode" in factor_set:
        expected_cell_count = 2 * (1 + len(expected_delayed))
        all_cells_present = len(merge_pair_cells) == expected_cell_count
        no_missing = not report["missing_cells"]
        no_structural = not report["structural_confounds"]
        no_partial = not report["partial"]
        if all_cells_present and no_missing and no_structural and no_partial:
            report["_summary_status"] = "complete"
        else:
            report["_summary_status"] = "incomplete"
    else:
        report["_summary_status"] = "partial"

    if report["_summary_status"] == "complete":
        n_modes = 1 + len(expected_delayed)
        report["advisories"].append(f"{n_modes}×2 全因子组合齐全")

    return report


# ------------------------------------------------------------
# 基线合理性与假设纪律检查（对比分析阶段）
# ------------------------------------------------------------

# 无上下文参考基线（unigram）在各对比指标上的对应字段名。
# 它们由每个运行在训练开始时用 train 统计量在 val 固定窗口上
# 算出并随 config.json 的 reference_baselines 存档，用于核对
# 「所声明的基线是否真的强于无上下文预测器」。没有对应参考的
# 指标（如 PR-AUC / ROC-AUC）只提示无法核对，不虚报通过。
_TRIVIAL_REFERENCE_FIELDS: Dict[str, str] = {
    "val_loss": "unigram_loss",
    # 等计算量 loss 与 val_loss 同口径（同一验证窗口、
    # 同一 NLL 单位），只是取自不同的训练计算量点；无上下文
    # unigram 参考仍然是它的稻草人下界。
    "val_loss_at_matched_flops": "unigram_loss",
    "val_loss_at_common_step": "unigram_loss",
    # 时均验证损失与 val_loss 同单位：unigram 的验证曲线是
    # 常数，因此其窗口均值仍是同一个 unigram_loss 稻草人。
    # 注意：此处必须使用字符串字面量而非变量引用，因为本文件可能被
    # ``from .part_031_ablation_coverage import ...`` 方式直接导入，
    # 此时 _CURVE_MEAN_METRIC（定义在 part_019_diagnostics.py 中）
    # 不在本模块命名空间内。
    "val_loss_curve_mean_to_common_step": "unigram_loss",
    "val_ppl": "unigram_loss",
    "val_bits_per_byte": "unigram_loss",
    # 类平衡似然：稻草人参考是同口径的 unigram macro NLL
    # （对出现类等权平均每类 -log p(c)）。
    "val_macro_nll": "unigram_macro_nll",
    "val_token_accuracy": "unigram_token_accuracy",
    "val_micro_f1": "unigram_token_accuracy",
    "val_macro_f1": "unigram_macro_f1",
    "val_weighted_f1": "unigram_weighted_f1",
    "val_precision_macro": "unigram_precision_macro",
    "val_precision_weighted": "unigram_precision_weighted",
    "val_recall_macro": "unigram_recall_macro",
    "val_recall_weighted": "unigram_recall_weighted",
    # 排序指标同样要有稻草人守卫：PR-AUC 的常数预测器水平 =
    # 纳入类平均 prevalence（unigram_pr_auc_macro_chance），
    # ROC-AUC 的常数预测器水平 = 0.5。否则按项目自己的建议
    # 切到 PR-AUC 对比时，基线合理性检查会静默降级为
    # 「无法核对」。旧运行缺这些参考字段时按缺记录处理。
    "val_pr_auc_macro": "unigram_pr_auc_macro_chance",
    # lift 的随机水平恒为 0（常数预测器的 AP = prevalence），
    # 与具体运行/评估集无关；仍登记参考口径，基线守卫才不会
    # 在切到 lift 主指标时静默降级为「无法核对」。
    "val_pr_auc_macro_lift": "unigram_pr_auc_macro_lift",
    "val_roc_auc_macro": "unigram_roc_auc_macro",
}


# 共同步数派生指标与原始周期指标同单位，稻草人参考沿用同一
# unigram 字段（例如 val_macro_f1_at_common_step 对应
# unigram_macro_f1）；否则基线守卫会在派生指标上静默失效。
# 注意：此处必须使用本地定义而非跨 part 变量引用，因为本文件可能被
# ``from .part_031_ablation_coverage import ...`` 方式直接导入，
# 此时 _COMMON_STEP_BASE_METRICS / _common_step_metric_name
# （定义在 part_019_diagnostics.py 中）不在本模块命名空间内。
_LOCAL_COMMON_STEP_BASE_METRICS: Tuple[str, ...] = (
    "val_loss",
    "val_ppl",
    "val_bits_per_byte",
    "val_macro_nll",
    "val_token_accuracy",
    "val_micro_f1",
    "val_macro_f1",
    "val_weighted_f1",
    "val_precision_macro",
    "val_precision_weighted",
    "val_recall_macro",
    "val_recall_weighted",
    "val_pr_auc_macro",
    "val_pr_auc_macro_lift",
    "val_roc_auc_macro",
)
for _base_metric in _LOCAL_COMMON_STEP_BASE_METRICS:
    _derived_metric = _base_metric + "_at_common_step"
    if _derived_metric is not None and _derived_metric not in _TRIVIAL_REFERENCE_FIELDS:
        _TRIVIAL_REFERENCE_FIELDS[_derived_metric] = _TRIVIAL_REFERENCE_FIELDS[_base_metric]


# 类别不平衡提示阈值：最高频类的 support 占比达到第一个值时，
# accuracy / micro 口径已被「永远预测多数类」的常数预测器
# 主导；超过第二个值时 accuracy 的参考价值已经有限；达到
# 第三个值（多数类 ≈ 99.9%，约 1:1000 以上的不平衡）时排序
# 判定只能看 PR-AUC——ROC-AUC 的 FPR 分母由海量负样本决定，
# 随机水平仍是 0.5，会显著高估可用性，而随机 PR-AUC 只有
# 约 1/1000，两者不可直接比较。
_IMBALANCE_EXTREME_MAJORITY = 0.999

_IMBALANCE_DOMINANT_MAJORITY = 0.9

_IMBALANCE_WEAK_MAJORITY = 0.5


def _trivial_reference_value(
    metric: str,
    reference: Optional[Dict[str, object]],
) -> Optional[float]:
    """
    取 unigram 参考基线在指定指标上的同口径值，供「基线是否
    强于稻草人」的核对使用；没有对应参考口径、参考缺失或
    非有限时返回 None。
    """
    if not isinstance(reference, dict):
        return None

    field = _TRIVIAL_REFERENCE_FIELDS.get(metric)
    if field is None:
        return None

    base_metric = _common_step_metric_base(metric) or metric
    if base_metric == "val_pr_auc_macro_lift":
        # PR-AUC lift 的随机水平定义为 0；旧运行参考记录里
        # 没有该字段也应能完成稻草人核对。
        return 0.0

    # 参考基线来自 config.json：JSON 允许 10**400 这类超出
    # float 范围的整数。按不可用参考处理，而不是让 float()
    # 在基线合理性核对里抛 OverflowError。
    value = _finite_float(reference.get(field))
    if value is None:
        return None

    # unigram_loss 换算到其他口径时与 evaluate / 曲线诊断一致；
    # 共同步数派生指标沿用其原始指标的换算口径。
    if base_metric == "val_ppl":
        return math.exp(min(value, 80.0))
    if base_metric == "val_bits_per_byte":
        return value / math.log(max(2.0, 1e-10))
    return value


def _baseline_tuning_seed_count(
    seed_plan: object,
) -> Optional[int]:
    """
    读取调参报告 seed_plan 中的独立种子数。

    缺失、bool 或非整数都返回 None，表示无法核对统计功效；
    调用方不能把「字段缺失」当作「种子数足够」。
    """
    if not isinstance(seed_plan, dict):
        return None

    count = seed_plan.get("n_seeds")
    if isinstance(count, int) and not isinstance(count, bool):
        return count
    return None


def _baseline_tuning_seed_values(
    record: Dict[str, object],
) -> List[int]:
    """
    读取调参报告/来源记录里的调参种子列表。

    新版报告在 ``seed_plan.seeds`` 保存完整种子集合，旧版在
    顶层 ``seeds``；两者都缺失时返回空列表，表示无法核对
    调参种子与最终评估种子是否重合。只接受整数（排除 bool），
    不做字符串猜测。
    """
    candidates: List[object] = []
    seed_plan = record.get("seed_plan")
    if isinstance(seed_plan, dict):
        candidates = seed_plan.get("seeds") or []
    if not candidates:
        candidates = record.get("seeds") or []
    if not isinstance(candidates, list):
        return []
    values: List[int] = []
    for seed in candidates:
        if isinstance(seed, int) and not isinstance(seed, bool):
            values.append(int(seed))
    return values


def tuning_seed_overlap_report(
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """
    核对「调参时用于选 winner 的种子」与「最终评估种子」是否
    重合。

    同一批随机种子先被用来选择学习率/其他超参数，又用来评估
    最终基线或挑战臂，会把 winner's curse 带进对比：被选中的
    配置在这批种子上本来就更占优，后续评估不再独立。调参仍可
    证明「配置被调过」，但该运行的指标不能当作独立验证。

    返回结构化报告；没有调参记录，或存在无法取得调参种子/
    最终评估种子的运行且未发现重合时 ``ok=None``（不虚报通过）；
    发现重合时 ``ok=False``。
    """
    entries: List[Dict[str, object]] = []
    unverifiable_runs: List[Dict[str, object]] = []
    advisories: List[str] = []
    with_tuning = 0
    verifiable = 0
    overlapping = 0
    for row in rows:
        record = row.get("baseline_tuning")
        if not isinstance(record, dict):
            continue
        with_tuning += 1
        run_name = str(row.get("run"))
        tuning_seeds = _baseline_tuning_seed_values(record)
        evaluation_seed = row.get("seed")
        evaluation_seed_valid = isinstance(evaluation_seed, int) and not isinstance(
            evaluation_seed, bool
        )
        if not tuning_seeds or not evaluation_seed_valid:
            if not tuning_seeds and not evaluation_seed_valid:
                reason = "调参记录缺少可解析的种子列表，且运行缺少可解析的最终评估种子"
            elif not tuning_seeds:
                reason = "调参记录缺少可解析的种子列表"
            else:
                reason = "运行缺少可解析的最终评估种子"
            unverifiable_runs.append(
                {
                    "run": run_name,
                    "mode": row.get("mode"),
                    "reason": reason,
                }
            )
            advisories.append(
                f"{run_name} 的调参种子独立性无法核对"
                f"（{reason}）：不能假设调参种子与最终评估"
                "种子不相交"
            )
            continue
        verifiable += 1
        overlap = sorted(set(tuning_seeds) & {int(evaluation_seed)})
        if not overlap:
            continue
        overlapping += 1
        entry = {
            "run": run_name,
            "mode": row.get("mode"),
            "evaluation_seed": int(evaluation_seed),
            "tuning_seeds": tuning_seeds,
            "overlap": overlap,
        }
        entries.append(entry)
        advisories.append(
            f"{entry['run']} 的最终评估种子 "
            f"{entry['evaluation_seed']} 也参与了调参 winner 的"
            f"选择（调参种子 {tuning_seeds}）：同一批种子既选"
            "超参数又评估最终结果，winner's curse 会让该运行"
            "指标偏乐观，不能当作独立验证；请把调参种子与"
            "评估种子分开（如调参用 7/8/9，最终基线用 "
            "42/43/44）"
        )

    report: Dict[str, object] = {
        "n_runs_with_tuning": with_tuning,
        "n_verifiable_runs": verifiable,
        "n_overlapping_runs": overlapping,
        "n_unverifiable_runs": len(unverifiable_runs),
        "overlap_share": (overlapping / verifiable if verifiable else None),
        "entries": entries,
        "unverifiable_runs": unverifiable_runs,
        "advisories": advisories,
        "ok": (
            None
            if with_tuning == 0
            else (False if overlapping else (None if unverifiable_runs else True))
        ),
    }
    return report


def _baseline_tuning_axis_error(
    record: Dict[str, object],
) -> Optional[str]:
    """
    核对坐标式多轴调参报告是否覆盖了每个声明的轴。

    某个轴没有有效 winner 时，推荐配置只会回退到该轴的基线值：
    报告仍可能因为学习率轴有 winner 而被读回，但缺失轴并没有
    被调过参。调用方不能把这种不完整报告当成「基线已充分调参」
    的证据。单轴旧报告没有 axes 字段，返回 None 保持兼容。

    完整报告的 ``axes`` 含逐轴 winner；写入 config.json 的紧凑
    来源记录不重复保存完整轴记录，只保存 ``axis_winners`` 与
    ``recommended_config``——此时逐个核对推荐配置里的轴是否都有
    winner，避免紧凑记录绕过同一检查。
    """
    multi_axis = record.get("multi_axis") is True or record.get("design") == "coordinate"
    axis_reports = record.get("axes")
    if axis_reports is not None:
        if not isinstance(axis_reports, list):
            return "调参报告的 axes 格式非法：无法核对每个轴是否都有 winner"
        if not axis_reports:
            if multi_axis:
                return "调参报告声明为多轴设计但 axes 为空：无法核对调参轴"
            return None
        for axis_report in axis_reports:
            if not isinstance(axis_report, dict):
                return "调参报告的轴记录格式非法：无法核对每个轴是否都有 winner"
            key = axis_report.get("protocol_key")
            if not isinstance(key, str) or not key:
                return "调参报告存在缺少 protocol_key 的轴记录：无法核对调参轴"
            axis_winner = axis_report.get("winner")
            if not isinstance(axis_winner, dict) or axis_winner.get("value") is None:
                label = str(axis_report.get("label", key))
                return (
                    f"调参报告的轴 {label}（{key}）没有有效 winner："
                    "该轴没有可用的候选结果，推荐配置只是回退到"
                    "基线值，不能作为该轴已调参的证据"
                )
        return None

    if not multi_axis:
        return None

    axis_winners = record.get("axis_winners")
    recommended = record.get("recommended_config")
    if not isinstance(axis_winners, dict) or not axis_winners:
        return "调参报告声明为多轴设计但缺少 axis_winners：无法核对调参轴"
    if not isinstance(recommended, dict) or not recommended:
        return "多轴调参来源缺少 recommended_config：无法核对推荐配置中的每个轴是否都有 winner"
    missing = [
        str(name)
        for name in recommended
        if name not in axis_winners or axis_winners.get(name) is None
    ]
    if missing:
        return (
            "多轴调参来源缺少轴 "
            + ", ".join(missing)
            + " 的有效 winner：推荐配置在该轴只是回退到基线值，"
            "该轴实际没有调参证据"
        )
    return None


def _gap_cell_label(cell: object) -> str:
    """把 per_cell_seed_counts 的键（(mode, level) 元组或字符串）转成标签。

    进程内键是 ``(mode, level)`` 元组；报告经 JSON 往返后可能变成
    ``"('A', 'off')"`` 字符串，两种形态都归一成 ``mode/level``。
    """
    if isinstance(cell, (list, tuple)):
        return "/".join(str(part) for part in cell)
    text = str(cell)
    if text.startswith("(") and text.endswith(")"):
        try:
            literal = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            literal = None
        if isinstance(literal, tuple) and len(literal) == 2:
            return "/".join(str(part) for part in literal)
    return text


def ablation_gap_fill_plan(
    coverage_report: Dict[str, object],
    *,
    base_command: Optional[str] = None,
    target_seeds: int = 6,
    min_seeds: int = 3,
    balance_coef: Optional[float] = None,
    ablation_modes: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    从 ablation_coverage 报告生成可复现的消融缺格补跑计划。

    消融覆盖只告诉「哪些单元格缺/哪些格种子不够」，不告诉「下一步
    该跑什么命令」。本函数把缺失/低复制单元格合并成最小的 CLI 片段：
    - 缺失的整体模式（local_base 或某延迟合并方案）→ 并入
      ``--suite-ablation --ablation-modes``；
    - 缺失的具体 ``mode/b=level`` 单元格 → 标注缺的是 balance=off（0）
      还是 balance=on（当前 --balance-coef），与缺失模式一起给出补齐
      建议；
    - 低复制单元格（共同随机种子不足）→ 给出种子缺口
      ``max(0, target_seeds - n_common_seeds)``，下限 min_seeds；
    - 机制对照缺格（local_base_k2 / B_early）→ 建议开启
      ``--ablation-mechanism-controls`` 并补齐缺层。

    返回结构：
    - ``plan``：按「缺单元格 / 低复制 / 机制对照缺格」分类的补跑条目；
    - ``command_fragment``：可直接粘贴到训练命令里的最小 CLI 片段；
    - ``suggested_command``：把 base_command 与 command_fragment 组装后的
      完整建议命令（base_command 缺失时只输出 fragment）；
    - ``seed_gaps``：每个低复制单元格当前共同种子数与建议补齐数；
    - ``fillable``：全部缺格是否都能通过同一次 --suite-ablation 补齐。

    示例（把 fragment 追加到已有训练命令）：:

        python experiment.py --data corpus.txt --out runs/rq1 \
          --seeds 42 43 44 45 46 47 \
          --suite-ablation --ablation-modes A B \
          --ablation-mechanism-controls \
          --balance-coef 0.01 --common-step 2000 --budget-match smelt
    """
    if not isinstance(coverage_report, dict):
        return {
            "plan": [],
            "command_fragment": "",
            "suggested_command": "",
            "seed_gaps": [],
            "fillable": False,
            "advisories": ["coverage_report 不是有效的 ablation_coverage 报告"],
        }

    target_seeds = int(target_seeds) if target_seeds is not None else 6
    min_seeds = int(min_seeds) if min_seeds is not None else 3
    if target_seeds < min_seeds:
        target_seeds = min_seeds

    missing_cells = coverage_report.get("missing_cells") or []
    low_replicate = coverage_report.get("low_replicate_cells") or []
    mechanism_missing = coverage_report.get("mechanism_missing_cells") or []
    seed_alignment = coverage_report.get("seed_alignment") or []
    expected_delayed = coverage_report.get("expected_delayed_modes") or []
    declared = ablation_modes if ablation_modes is not None else expected_delayed

    plan: List[Dict[str, object]] = []
    seed_gaps: List[Dict[str, object]] = []
    advisories: List[str] = []

    # 1. 缺失的整体模式：把未出现的延迟合并方案 / local_base 并入 modes。
    modes_present: List[str] = []
    present_cells = coverage_report.get("present_cells") or []
    for cell in present_cells:
        # 条目既可能是 "mode/b=level" 字符串，也可能是
        # {"cell": "mode/b=level", "n_runs": N} 结构（ablation_coverage
        # 现行输出）。
        if isinstance(cell, dict):
            cell = cell.get("cell")
        if isinstance(cell, str) and "/" in cell:
            mode = cell.split("/", 1)[0]
            if mode not in modes_present:
                modes_present.append(mode)

    missing_modes: List[str] = []
    for mode in ("local_base", *(declared or _DELAYED_MERGE_MODES)):
        if mode not in modes_present and mode not in missing_modes:
            missing_modes.append(mode)
    if missing_modes:
        plan.append(
            {
                "kind": "missing_mode",
                "modes": missing_modes,
                "action": (
                    "把以下模式加入 --suite-ablation --ablation-modes，使全因子"
                    " (mode × balance) 完整：" + ", ".join(missing_modes)
                ),
            }
        )
        advisories.append(
            "缺失整体模式：" + ", ".join(missing_modes) + "；未覆盖的方案不能声称「各自有效」。"
        )

    # 2. 缺失的具体单元格 mode/b=level：标注缺 balance off/on。
    missing_cells_detail: List[str] = []
    for entry in missing_cells:
        if not isinstance(entry, str):
            continue
        if entry.startswith("缺少"):
            # 文本式缺失提示（如「缺少延迟合并方案 A 的运行」），已被
            # missing_mode 条目覆盖，这里不再重复，只记录。
            continue
        if "/" in entry and entry.endswith(("/b=off", "/b=on")):
            missing_cells_detail.append(entry)
    if missing_cells_detail:
        plan.append(
            {
                "kind": "missing_cells",
                "cells": missing_cells_detail,
                "action": (
                    "以下消融单元格缺失，需补跑对应的 mode 与 balance 档："
                    + ", ".join(missing_cells_detail)
                    + "（off=balance_coef=0，on=当前 --balance-coef）"
                ),
            }
        )
        advisories.append(
            "缺失具体消融单元格："
            + ", ".join(missing_cells_detail)
            + "；缺格的 2×2 不能估计主效应/交互。"
        )

    # 3. 低复制单元格：配对检验要求四格共享同一组种子。每格跑了多少种子
    #    不等于能配对多少：各格种子集合互不重合时共同种子可以是 0，此时
    #    逐格计数都达标也会让主效应/交互无法配对。缺口按文档口径
    #    ``max(0, target_seeds - n_common_seeds)`` 计算，并为每个单元格
    #    生成 seed_gaps；逐格计数保留在 per_cell_seeds 中，用于区分
    #    「整格缺种子」与「种子集不对齐」。
    for entry in seed_alignment:
        if not isinstance(entry, dict):
            continue
        mode = str(entry.get("delayed_mode") or "")
        per_cell = entry.get("per_cell_seed_counts") or {}
        n_common = entry.get("n_common_seeds")
        n_common = _finite_float(n_common)
        if n_common is None:
            continue
        n_common_int = max(0, int(n_common))
        common_gap = max(0, target_seeds - n_common_int)
        min_gap = max(0, min_seeds - n_common_int)
        if isinstance(per_cell, dict) and per_cell:
            cell_items = list(per_cell.items())
        else:
            # 兼容手工构造/旧报告：没有逐格计数时仍按 cells 列表给出每个
            # 单元格的缺口，避免共同种子不足时计划为空。
            cell_items = [(cell, None) for cell in (entry.get("cells") or [])]
        aligned_flag = entry.get("aligned")
        quality = entry.get("quality")
        for cell_key, count in cell_items:
            count_value = _finite_float(count) if count is not None else None
            per_cell_gap = (
                max(0, target_seeds - int(count_value)) if count_value is not None else None
            )
            # 共同缺口已覆盖逐格缺口（共同种子是每格种子的子集）；取较大值
            # 可兼容逐格计数异常小于共同计数的坏报告。
            gap = max(common_gap, per_cell_gap or 0)
            if gap <= 0:
                continue
            cell_label = _gap_cell_label(cell_key)
            gap_entry: Dict[str, object] = {
                "delayed_mode": mode,
                "cell": cell_key,
                "cell_label": cell_label,
                "current_seeds": n_common_int,
                "target_seeds": target_seeds,
                "seed_gap": gap,
                "min_seed_gap": min_gap,
                "gap_reason": (
                    "seed_sets_not_aligned"
                    if count_value is not None and n_common_int < int(count_value)
                    else "insufficient_seeds"
                ),
                "action": (
                    f"为 {mode} 的 {cell_label} 单元格补跑 {gap} 个共同随机种子"
                    f"（建议共 {target_seeds} 个，下限 {min_seeds} 个；当前共同 "
                    f"{n_common_int} 个"
                    + (
                        f"，该格已跑 {int(count_value)} 个"
                        if count_value is not None
                        else ""
                    )
                    + "）；每个新种子必须在全部 2×2 单元格上以同一组种子重复运行，"
                    "否则仍无法做配对检验"
                ),
            }
            if count_value is not None:
                gap_entry["per_cell_seeds"] = int(count_value)
                gap_entry["per_cell_seed_gap"] = int(per_cell_gap or 0)
            if aligned_flag is not None:
                gap_entry["aligned"] = bool(aligned_flag)
            if quality is not None:
                gap_entry["quality"] = str(quality)
            seed_gaps.append(gap_entry)
        if n_common < _MIN_SEEDS_FOR_STATS:
            advisories.append(
                f"{mode} 的 2×2 消融共同种子只有 {int(n_common)} 个（"
                f"< {_MIN_SEEDS_FOR_STATS}）：无法做配对检验。"
            )

    # 3b. 低复制单元格进入补跑计划：共同种子缺口汇总成一个条目；覆盖报告
    #     里没有逐格计数的「种子不足」提示（机制对照配对、未记录
    #     balance_coef、全因子共同种子）在无法解析出 seed_gaps 时保守地
    #     转成一条低复制计划，避免共同种子不足却报告「无可补跑」。
    # 单元格键自带模式（(mode, level) 或 "mode/b=level"）。
    low_replicate_cells = sorted({_gap_cell_label(gap["cell"]) for gap in seed_gaps})
    if low_replicate_cells:
        plan.append(
            {
                "kind": "low_replicate_cells",
                "cells": low_replicate_cells,
                "action": (
                    "以下消融单元格的共同随机种子不足，按 seed_gaps 补跑新随机"
                    "种子：" + ", ".join(low_replicate_cells)
                    + f"（建议每个单元格 {target_seeds} 个，下限 {min_seeds} 个）；"
                    "新种子必须在全部 2×2 单元格上以同一组种子重复运行，"
                    "未对齐的旧种子不能当作额外重复"
                ),
            }
        )
    elif low_replicate:
        low_replicate_messages = [str(message) for message in low_replicate]
        plan.append(
            {
                "kind": "low_replicate_cells",
                "cells": [],
                "messages": low_replicate_messages,
                "action": (
                    "覆盖报告列出以下种子不足/低复制项，但未给出可解析的 2×2 "
                    "共同种子计数；请按提示补充独立种子，并确保新种子在全部 "
                    "2×2 单元格上以同一组种子重复运行："
                    + "；".join(low_replicate_messages)
                ),
            }
        )
    advisories.extend(str(message) for message in low_replicate)

    # 4. 机制对照缺格：建议开启 --ablation-mechanism-controls 并补齐缺层。
    if mechanism_missing:
        plan.append(
            {
                "kind": "mechanism_missing_cells",
                "cells": list(mechanism_missing),
                "action": (
                    "以下机制对照单元格缺失，请开启 --ablation-mechanism-controls "
                    "并补齐："
                    + ", ".join(mechanism_missing)
                    + "；没有单因素对照，延迟合并的机制归因未就绪。"
                ),
            }
        )
        advisories.append(
            "机制对照缺格：" + ", ".join(mechanism_missing) + "；补齐后再做单因素延迟合并归因。"
        )

    # 5. 组装最小 CLI 片段。
    fragment_parts: List[str] = ["--suite-ablation"]
    modes_to_add = []
    for p in plan:
        if p["kind"] == "missing_mode":
            modes_to_add.extend(p["modes"])
    if modes_to_add:
        fragment_parts.append("--ablation-modes")
        fragment_parts.extend(modes_to_add)
    if any(p["kind"] == "mechanism_missing_cells" for p in plan):
        fragment_parts.append("--ablation-mechanism-controls")
    if balance_coef is not None:
        fragment_parts.append("--balance-coef")
        fragment_parts.append(str(balance_coef))
    # 种子缺口：把最大 gap 所需的总种子数体现为 --seeds 的建议。
    max_gap = max((g["seed_gap"] for g in seed_gaps), default=0)
    if max_gap > 0:
        fragment_parts.append("--seeds")
        fragment_parts.append(f"<当前已跑种子> + {max_gap} 个新种子（建议共 {target_seeds} 个）")
    command_fragment = " ".join(fragment_parts)

    suggested_command = ""
    if base_command:
        suggested_command = (
            base_command.rstrip() + " \\\n  " + command_fragment.replace(" ", " \\\n  ")
        )
    else:
        suggested_command = (
            "python experiment.py --data <corpus> --out <out> \\\n  "
            + command_fragment.replace(" ", " \\\n  ")
        )

    fillable = bool(
        missing_modes or missing_cells_detail or mechanism_missing or seed_gaps or low_replicate
    )

    return _json_safe(
        {
            "plan": plan,
            "seed_gaps": seed_gaps,
            "command_fragment": command_fragment,
            "suggested_command": suggested_command,
            "fillable": fillable,
            "target_seeds": target_seeds,
            "min_seeds": min_seeds,
            "advisories": advisories,
            "n_missing_modes": len(missing_modes),
            "n_missing_cells": len(missing_cells_detail),
            "n_mechanism_missing": len(mechanism_missing),
            "n_seed_gaps": len(seed_gaps),
        }
    )


__all__ = [
    "ablation_coverage",
    "ablation_gap_fill_plan",
    "tuning_seed_overlap_report",
]
