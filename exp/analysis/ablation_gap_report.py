"""消融缺口矩阵报告。

``ablation_coverage`` 已按 (mode × balance_coef) 核对 (1+N)×2 全因子
的单元格覆盖、结构混杂、机制对照与计算量等价，但以扁平字典
返回，缺失单元与结构不一致分散在多个字段中，分析者难以一眼
判断「哪些组合必须补跑、哪些结构键正在混杂主效应」。

本模块把 ``ablation_coverage`` 的报告转化为结构化的缺口矩阵：

- ``gap_matrix``：行=模式，列=balance 开/关，每格标注 present/missing/failed/insufficient；
- ``structural_drift_matrix``：行=结构键（k1/k2/top_k/residual_scale），列=单元格，标注各单元内是否一致；
- ``mechanism_gap``：每个延迟合并方案的对照臂是否完整（两档 balance 都有、种子对齐、单因素核对通过）；
- ``required_runs``：可操作的补跑清单（mode × balance × 缺失种子数）；
- ``blocked_claims``：因缺失/混杂/种子不足而被阻断的组件主张。

全部为纯函数，不读写文件。
"""

from __future__ import annotations

import ast
import re
from typing import Dict, List, Optional, Tuple

from exp._helpers import _finite_float, _row_factor_value, _stable_factor_key
from exp.part_022_comparison_protocol import _MIN_SEEDS_FOR_STATS
from exp.part_031_ablation_coverage import ablation_coverage
from exp.part_030_factorial import _DELAYED_MERGE_MODES

# 消融全因子的两轴。
_MODES: Tuple[str, ...] = ("local_base", *_DELAYED_MERGE_MODES)
_BALANCE_LEVELS: Tuple[str, ...] = ("off", "on")

# ablation_coverage 的单元格标签形态：``mode/b=level``。
_CELL_LABEL_RE = re.compile(r"^([^/]+)/b=(off|on)$")


def _parse_cell_label(entry: object) -> Optional[Tuple[str, str]]:
    """把 ``mode/b=level`` 单元格标签解析成 ``(mode, level)``；其它形态返回 None。"""
    if not isinstance(entry, str):
        return None
    match = _CELL_LABEL_RE.match(entry)
    return (match.group(1), match.group(2)) if match else None


def _normalize_cell_key(key: object) -> Optional[Tuple[str, str]]:
    """``per_cell_seed_counts`` 的键归一化为 ``(mode, level)``。

    进程内该键是 ``(mode, level)`` 元组；报告经 JSON 往返后变成
    ``"('A', 'off')"`` 字符串（或列表）。两种形态都要能读，否则
    落盘后再读取的报告取不到任何种子数。
    """
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return (str(key[0]), str(key[1]))
    parsed = _parse_cell_label(key)
    if parsed is not None:
        return parsed
    if isinstance(key, str) and key.startswith("("):
        try:
            literal = ast.literal_eval(key)
        except (ValueError, SyntaxError):
            return None
        if isinstance(literal, tuple) and len(literal) == 2:
            return (str(literal[0]), str(literal[1]))
    return None


def _cell_seed_counts(coverage_report: Dict[str, object]) -> Dict[Tuple[str, str], int]:
    """各单元格的运行数，取自 ``seed_alignment[*].per_cell_seed_counts``。"""
    counts: Dict[Tuple[str, str], int] = {}
    for entry in coverage_report.get("seed_alignment") or []:
        if not isinstance(entry, dict):
            continue
        per_cell = entry.get("per_cell_seed_counts")
        if not isinstance(per_cell, dict):
            continue
        for key, value in per_cell.items():
            cell = _normalize_cell_key(key)
            if cell is None or isinstance(value, bool) or not isinstance(value, int):
                continue
            counts[cell] = max(counts.get(cell, 0), value)
    return counts


def _as_int(value: object) -> int:
    """计数字段窄化：bool / 非整数 / 负数一律按 0 处理。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _failed_only_cells(coverage_report: Dict[str, object]) -> set:
    """仅有数值失败运行、没有任何可用观测的消融单元格。

    ``ablation_coverage`` 会把失败运行从覆盖计数中剔除，因此这类
    单元格会同时出现在 ``missing_cells`` 里；仅看 missing 会把
    「尝试过但全部数值失败」误报成「完全没有运行」。逐单元失败
    计数保存在 ``numerical_attrition`` 中，这里据此还原真实原因。
    """
    failed: set = set()
    for entry in coverage_report.get("numerical_attrition") or []:
        if not isinstance(entry, dict):
            continue
        cell = _parse_cell_label(entry.get("cell"))
        if cell is None:
            mode = entry.get("mode")
            level = entry.get("level") or entry.get("balance_level")
            if mode is None or level not in ("off", "on"):
                continue
            cell = (str(mode), str(level))
        failed_count = _as_int(entry.get("failed_runs"))
        if failed_count <= 0:
            continue
        usable = entry.get("usable_runs")
        usable_count = (
            _as_int(usable)
            if usable is not None
            else max(_as_int(entry.get("attempted_runs")) - failed_count, 0)
        )
        if usable_count == 0:
            failed.add(cell)
    return failed


def _cell_common_seeds(coverage_report: Dict[str, object]) -> Dict[Tuple[str, str], int]:
    """各单元格所属 2×2 消融的共同种子数（``seed_alignment[*].cells``）。"""
    common: Dict[Tuple[str, str], int] = {}
    for entry in coverage_report.get("seed_alignment") or []:
        if not isinstance(entry, dict):
            continue
        labels = entry.get("cells")
        if not isinstance(labels, (list, tuple)):
            continue
        n_common = _as_int(entry.get("n_common_seeds"))
        for label in labels:
            parsed = _parse_cell_label(label)
            if parsed is not None:
                common[parsed] = n_common
    return common


def build_gap_matrix(
    coverage_report: Dict[str, object],
) -> Dict[str, object]:
    """把 coverage 报告转为 (mode × balance) 缺口矩阵。

    返回的矩阵每格为：
    - "present"：单元格存在且有可用运行；
    - "missing"：计划内但无任何运行；
    - "failed"：仅有数值失败运行，无可用观测；
    - "insufficient_seed"：有运行但种子数 < 3，统计可靠性不足。

    同时给出每格的运行名与种子，供补跑时精确定位。
    """
    expected = coverage_report.get("expected_cells") or []
    present = coverage_report.get("present_cells") or []
    missing = coverage_report.get("missing_cells") or []
    low_replicate = coverage_report.get("low_replicate_cells") or []
    failed_runs = coverage_report.get("failed_runs") or []
    failed_set = _failed_only_cells(coverage_report)

    # 把 missing_cells / expected_cells 中的 "mode/b=level" 字符串
    # 解析为 (mode, balance) 元组；忽略非该模式的长文本条目。
    def _parse_cell(entry) -> Optional[Tuple[str, str]]:
        return _parse_cell_label(entry)

    missing_set: set = set()
    for entry in missing:
        parsed = _parse_cell(entry)
        if parsed is not None:
            missing_set.add(parsed)

    expected_set: set = set()
    for entry in expected:
        parsed = _parse_cell(entry)
        if parsed is not None:
            expected_set.add(parsed)

    # 低复制单元：ablation_coverage 在 seed_alignment 里记录了每个
    # 方案 2×2 消融的共同种子数；共同种子不足时这四格都无法做配对
    # 推断。low_replicate_cells 是给人读的自由文本提示，不是
    # "mode/b=level" 标签——此前只按标签解析它，任何单元格都不会
    # 被标成 insufficient_seed。
    low_set: set = {
        cell
        for cell, n_common in _cell_common_seeds(coverage_report).items()
        if n_common < _MIN_SEEDS_FOR_STATS
    }
    for entry in low_replicate:
        if isinstance(entry, dict):
            mode = entry.get("mode")
            level = entry.get("balance_level") or entry.get("level")
            if mode is not None and level is not None:
                low_set.add((str(mode), str(level)))

    matrix: Dict[str, Dict[str, Dict[str, object]]] = {}
    for mode in _MODES:
        row_map: Dict[str, Dict[str, object]] = {}
        for level in _BALANCE_LEVELS:
            cell = (mode, level)
            if cell in failed_set:
                status = "failed"
            elif cell in missing_set:
                status = "missing"
            elif cell in low_set:
                status = "insufficient_seed"
            else:
                is_expected = cell in expected_set
                status = "present" if is_expected else "missing"
            row_map[level] = {
                "status": status,
                "mode": mode,
                "balance": level,
            }
        matrix[mode] = row_map

    n_missing = sum(1 for m in matrix.values() for c in m.values() if c["status"] == "missing")
    n_failed = sum(1 for m in matrix.values() for c in m.values() if c["status"] == "failed")
    n_insufficient = sum(
        1 for m in matrix.values() for c in m.values() if c["status"] == "insufficient_seed"
    )
    n_present = sum(1 for m in matrix.values() for c in m.values() if c["status"] == "present")

    return {
        "modes": list(_MODES),
        "balance_levels": list(_BALANCE_LEVELS),
        "matrix": matrix,
        "n_missing": n_missing,
        "n_failed": n_failed,
        "n_insufficient_seed": n_insufficient,
        "n_present": n_present,
        "total_expected": len(_MODES) * len(_BALANCE_LEVELS),
        "coverage_ratio": (
            round(n_present / (len(_MODES) * len(_BALANCE_LEVELS)), 4)
            if (_MODES and _BALANCE_LEVELS)
            else 0.0
        ),
        "missing_cells": sorted(missing_set - failed_set),
        "failed_cells": sorted(failed_set),
        "insufficient_cells": sorted(low_set),
        "failed_runs": [str(r) for r in failed_runs],
    }


def structural_drift_matrix(
    coverage_report: Dict[str, object],
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """检查各消融单元格内结构键（k1/k2/top_k/residual_scale）是否一致。

    若同一单元格内不同运行的结构键取值不同，主效应会混入分支
    几何/路由宽度/残差缩放，组合覆盖再齐全也不能支撑组件主张。

    返回:
        每个结构键的「单元格 → 是否一致」矩阵，以及涉及混杂的单元格清单。
    """
    structural_keys = ("k1", "k2", "top_k", "residual_scale")
    cells: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for row in rows:
        mode = str(_row_factor_value(row, "mode"))
        balance = _finite_float(_row_factor_value(row, "balance_coef"))
        if mode not in _MODES or balance is None:
            continue
        level = "off" if balance == 0.0 else "on"
        cells.setdefault((mode, level), []).append(row)

    drift: Dict[str, Dict[Tuple[str, str], bool]] = {}
    inconsistent_cells: List[Dict[str, object]] = []
    for key in structural_keys:
        drift[key] = {}

    for cell, cell_rows in cells.items():
        for key in structural_keys:
            values = {
                _stable_factor_key(_row_factor_value(r, key))
                for r in cell_rows
                if _row_factor_value(r, key) is not None
            }
            consistent = len(values) <= 1
            drift[key][cell] = consistent
            if not consistent:
                inconsistent_cells.append(
                    {
                        "cell": cell,
                        "key": key,
                        "values": sorted(str(v) for v in values),
                        "n_runs": len(cell_rows),
                    }
                )

    return {
        "structural_keys": list(structural_keys),
        "drift": drift,
        "inconsistent_cells": inconsistent_cells,
        "n_inconsistent_cells": len(inconsistent_cells),
        "note": "任一结构键在单元格内不一致 → 该单元格的主效应混入结构差异，组件主张须被阻断。",
    }


def _mechanism_alignment_status(
    entry: Dict[str, object],
    delayed_mode: str,
    control_mode: str,
) -> Tuple[str, List[str], List[str]]:
    """从 ``mechanism_controls`` 条目的真实字段推导对照臂状态。

    返回 ``(status, blockers, warnings)``。对照臂的完整性由
    ``seed_alignment``（逐档的共同种子数、是否对齐）描述；
    ``ablation_coverage`` 不写 ``status`` 字段。
    """
    blockers: List[str] = []
    warnings: List[str] = []
    alignment = [item for item in (entry.get("seed_alignment") or []) if isinstance(item, dict)]
    if not alignment:
        blockers.append(f"{delayed_mode} 对照臂 {control_mode} 没有可用运行")
        return "insufficient_data", blockers, warnings
    status = "supported"
    for item in alignment:
        level = str(item.get("level"))
        n_common = _as_int(item.get("n_common_seeds"))
        if n_common < _MIN_SEEDS_FOR_STATS:
            status = "insufficient_seeds"
            blockers.append(
                f"{control_mode}/b={level} 与 {delayed_mode}/b={level} 的共同种子"
                f"只有 {n_common} 个（< {_MIN_SEEDS_FOR_STATS}），单因素对比无法配对"
            )
        elif not item.get("aligned"):
            # 种子集合不一致但共同种子足够：只在共同子集上可配对，
            # 是提示而不是阻断。
            warnings.append(
                f"{control_mode}/b={level} 与 {delayed_mode}/b={level} 的种子集合"
                f"不一致：只在 {n_common} 个共同种子上可配对"
            )
    return status, blockers, warnings


def mechanism_gap(
    coverage_report: Dict[str, object],
) -> Dict[str, object]:
    """逐方案核对机制对照臂（A ↔ local_base_k2，B ↔ B_early）的完整性。

    对照臂缺任何一档（balance off/on）、种子未对齐、或单因素协议
    未通过，都会导致延迟合并的收益无法归因到机制本身。

    返回:
        每个延迟合并方案的对照状态、缺失单元、种子对齐情况、是否阻断。
    """
    mechanism_controls = coverage_report.get("mechanism_controls") or []
    mechanism_missing = coverage_report.get("mechanism_missing_cells") or []

    mode_control_map: Dict[str, str] = {
        "A": "local_base_k2",
        "B": "B_early",
    }

    report: Dict[str, Dict[str, object]] = {}
    for delayed_mode, control_mode in mode_control_map.items():
        # 从 mechanism_controls 中找该方案的条目。
        entry: Optional[Dict[str, object]] = None
        for item in mechanism_controls:
            if isinstance(item, dict) and str(item.get("delayed_mode")) == delayed_mode:
                entry = item
                break

        # mechanism_missing_cells 是 "control/b=level" 字符串标签（兼容
        # 旧的字典形态）；此前只接受字典，缺失的对照档从未被报告。
        missing_cells_for_mode: List[Dict[str, object]] = []
        for missing in mechanism_missing:
            level: object = None
            if isinstance(missing, dict):
                related = (
                    str(missing.get("delayed_mode")) == delayed_mode
                    or str(missing.get("control_mode")) == control_mode
                )
                if not related:
                    continue
                level = missing.get("balance_level") or missing.get("level")
            else:
                parsed = _parse_cell_label(missing)
                if parsed is None or parsed[0] != control_mode:
                    continue
                level = parsed[1]
            missing_cells_for_mode.append(
                {
                    "cell": f"{control_mode}/b={level}",
                    "control_mode": control_mode,
                    "balance_level": level,
                }
            )

        status = "missing_control"
        blockers: List[str] = []
        warnings: List[str] = []
        if entry is None:
            status = "no_control_defined"
            blockers.append(f"未登记 {delayed_mode} 的机制对照 {control_mode}")
        else:
            entry_status = str(entry.get("status") or "")
            if entry_status == "confounded":
                status = "confounded"
                blockers.append(f"{delayed_mode} 与 {control_mode} 除 mode 外仍有协议项差异")
            elif entry_status == "unverifiable":
                status = "unverifiable"
                blockers.append(f"{delayed_mode} 与 {control_mode} 一侧缺协议记录，无法核对单因素")
            else:
                # ablation_coverage 不写 status：对照臂的完整性由
                # missing_control_levels 与 seed_alignment（逐档的共同
                # 种子数、是否对齐）描述。此前读不到 status 就一律
                # 判成「对照臂没有可用运行」，完整的对照臂也被阻断。
                (
                    status,
                    alignment_blockers,
                    alignment_warnings,
                ) = _mechanism_alignment_status(entry, delayed_mode, control_mode)
                blockers.extend(alignment_blockers)
                warnings.extend(alignment_warnings)

        if missing_cells_for_mode:
            status = "missing_levels"
            for mc in missing_cells_for_mode:
                blockers.append(f"{control_mode}/balance={mc.get('balance_level')} 缺失")

        report[delayed_mode] = {
            "control_mode": control_mode,
            "status": status,
            "blockers": blockers,
            "warnings": warnings,
            "blocked": bool(blockers),
            "missing_cells": missing_cells_for_mode,
        }

    return {
        "mode_control_map": mode_control_map,
        "schemes": report,
        "n_blocked": sum(1 for v in report.values() if v["blocked"]),
        "note": "任一方案的机制对照未通过 → 该方案的延迟合并收益"
        "不能归因到机制本身，组件主张被阻断。",
    }


def required_runs(
    gap_matrix: Dict[str, object],
    coverage_report: Dict[str, object],
    min_seeds_per_cell: int = 3,
    structural_drift: Optional[Dict[str, object]] = None,
) -> List[Dict[str, object]]:
    """生成可操作的补跑清单。

    对每个 missing/failed/insufficient 单元格，给出需要补跑的模式、balance
    档、建议补跑种子数（达到 min_seeds_per_cell）。若结构混杂，
    还需统一结构键后重跑。

    ``structural_drift`` 是 :func:`structural_drift_matrix` 的输出；
    给出时，单元格内结构键不一致的单元格会带上对应的原因。

    返回:
        按优先级排序的补跑条目列表，每个条目包含 mode、balance、
        当前种子数、建议补跑数、原因。
    """
    matrix = gap_matrix.get("matrix", {})
    structural = coverage_report.get("structural_confounds") or []
    confounded_cells: set = set()
    for item in structural:
        if isinstance(item, dict):
            cell = item.get("cell")
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                confounded_cells.add((str(cell[0]), str(cell[1])))
    # ablation_coverage 的 structural_confounds 是整段文字提示，不带
    # 单元格；逐单元格的结构漂移由 structural_drift_matrix 给出。
    for item in (structural_drift or {}).get("inconsistent_cells") or []:
        if isinstance(item, dict):
            cell = _normalize_cell_key(item.get("cell"))
            if cell is not None:
                confounded_cells.add(cell)

    # 各单元格的运行数：seed_alignment[*].per_cell_seed_counts（键是
    # (mode, level) 单元格）。此前按 delayed_mode / balance_level 逐条
    # 匹配 seed_alignment 条目，而条目是按方案（一次四个单元格）记录
    # 的，current_seeds 恒为 0。
    seed_counts = _cell_seed_counts(coverage_report)
    common_seeds = _cell_common_seeds(coverage_report)

    entries: List[Dict[str, object]] = []
    for mode in _MODES:
        for level in _BALANCE_LEVELS:
            cell = matrix.get(mode, {}).get(level, {})
            status = cell.get("status")
            if status == "present":
                continue
            reason: List[str] = []
            if status == "insufficient_seed" and (mode, level) in common_seeds:
                # 种子不足的判定依据是 2×2 消融的共同种子数，不是该格
                # 自己的运行数（后者可以多于共同种子数）。
                current_seeds = common_seeds[(mode, level)]
                reason.append(
                    f"2×2 消融的共同种子只有 {current_seeds} 个，需 ≥ {min_seeds_per_cell}"
                )
            else:
                current_seeds = seed_counts.get((mode, level), 0)
                if status == "insufficient_seed":
                    reason.append(f"仅 {current_seeds} 个种子，需 ≥ {min_seeds_per_cell}")

            needed = max(0, min_seeds_per_cell - current_seeds)
            if status == "missing":
                reason.append("单元格无任何运行")
            elif status == "failed":
                reason.append("仅有数值失败运行，没有可用观测，需要排查失败原因后重跑")
            if (mode, level) in confounded_cells:
                reason.append("结构键不一致（k1/k2/top_k/residual_scale 漂移）")

            entries.append(
                {
                    "mode": mode,
                    "balance": level,
                    "status": status,
                    "current_seeds": current_seeds,
                    "min_seeds_required": min_seeds_per_cell,
                    "additional_seeds_needed": needed,
                    "reason": "; ".join(reason),
                    "priority": "high" if status in ("missing", "failed") else "medium",
                }
            )

    # 缺失整格优先于种子不足。
    entries.sort(
        key=lambda e: (
            0 if e["priority"] == "high" else 1,
            e["additional_seeds_needed"],
            e["mode"],
            e["balance"],
        )
    )
    return entries


def blocked_claims(
    coverage_report: Dict[str, object],
    gap_matrix: Dict[str, object],
    mechanism: Dict[str, object],
    structural_drift: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """汇总因缺失、混杂、种子不足而被阻断的组件主张。

    返回:
        每个延迟合并方案的主张状态（supported/blocked/contradicted/...）
        与阻断原因，供顶层报告决定是否宣称「各创新点各自有用」。
    """
    delayed_modes = list(_DELAYED_MERGE_MODES)
    advisories = coverage_report.get("advisories") or []
    mechanism_schemes = mechanism.get("schemes", {})

    claims: Dict[str, Dict[str, object]] = {}
    for mode in delayed_modes:
        mech = mechanism_schemes.get(mode, {})
        blocked_reasons: List[str] = list(mech.get("blockers", []))

        # 检查该方案的两个 balance 单元格是否都 present。
        mode_matrix = gap_matrix.get("matrix", {}).get(mode, {})
        missing_levels = [
            level
            for level, cell in mode_matrix.items()
            if cell.get("status") in ("missing", "failed", "insufficient_seed")
        ]
        if missing_levels:
            blocked_reasons.append(f"单元格缺失/失败/种子不足: {', '.join(sorted(missing_levels))}")

        # 检查结构混杂。
        structural = coverage_report.get("structural_confounds") or []
        for item in structural:
            if (
                isinstance(item, dict)
                and isinstance(item.get("cell"), (list, tuple))
                and len(item["cell"]) >= 2
                and str(item["cell"][0]) == mode
            ):
                blocked_reasons.append(f"结构混杂于 {item['cell'][1]} 档：{item.get('reason', '')}")
        # 逐单元格的结构键漂移（structural_drift_matrix 的输出）：
        # 单元格内 k1/k2/top_k/residual_scale 不一致时，该方案在
        # 这一档的主效应混入了结构差异。
        for item in (structural_drift or {}).get("inconsistent_cells") or []:
            if not isinstance(item, dict):
                continue
            cell = _normalize_cell_key(item.get("cell"))
            if cell is not None and cell[0] == mode:
                blocked_reasons.append(
                    f"结构键 {item.get('key')} 在 {cell[0]}/b={cell[1]} 单元格内不一致"
                )

        if mech.get("blocked") or missing_levels:
            status = "blocked"
        elif mech.get("status") == "contradicted":
            status = "contradicted"
        elif mech.get("status") in ("supported", "partial"):
            status = "supported" if not blocked_reasons else "blocked"
        else:
            status = "not_supported"

        claims[mode] = {
            "status": status,
            "blocked_reasons": blocked_reasons,
            "mechanism_status": mech.get("status"),
            "can_claim_component": status == "supported" and not blocked_reasons,
        }

    any_blocked = any(not v["can_claim_component"] for v in claims.values())
    return {
        "claims": claims,
        "any_blocked": any_blocked,
        "n_blocked": sum(1 for v in claims.values() if not v["can_claim_component"]),
        "advisories": list(advisories),
        "note": "没有单因素对照通过时，不得宣称「延迟合并方案 A/B 各自有用」；"
        "缺对照不是「机制无效」，只是归因未就绪。",
    }


def ablation_gap_report(
    rows: List[Dict[str, object]],
    ablation_modes: Optional[List[str]] = None,
    min_seeds_per_cell: int = 3,
    allow_partial: bool = False,
) -> Dict[str, object]:
    """一站式消融缺口报告：先跑 ablation_coverage，再转为缺口矩阵。

    参数:
        rows: ``compare_runs`` 的输出行列表。
        ablation_modes: 声明的延迟合并方案（默认 A、B）。
        min_seeds_per_cell: 每个单元格的最小共同种子数。
        allow_partial: 是否允许阶段性消融（部分覆盖）。

    返回:
        包含 gap_matrix、structural_drift、mechanism_gap、required_runs、
        blocked_claims、coverage 原始报告的完整字典。
    """
    coverage = ablation_coverage(
        rows=rows,
        factors=["mode", "balance_coef"],
        ablation_modes=ablation_modes,
        allow_partial=allow_partial,
    )
    gap = build_gap_matrix(coverage)
    structural = structural_drift_matrix(coverage, rows)
    mechanism = mechanism_gap(coverage)
    required = required_runs(
        gap,
        coverage,
        min_seeds_per_cell=min_seeds_per_cell,
        structural_drift=structural,
    )
    blocked = blocked_claims(coverage, gap, mechanism, structural_drift=structural)

    return {
        "coverage": coverage,
        "gap_matrix": gap,
        "structural_drift": structural,
        "mechanism_gap": mechanism,
        "required_runs": required,
        "blocked_claims": blocked,
        "n_required_runs": len(required),
        "n_blocked_claims": blocked["n_blocked"],
        "summary": {
            "coverage_ratio": gap["coverage_ratio"],
            "n_missing": gap["n_missing"],
            "n_failed": gap["n_failed"],
            "n_insufficient_seed": gap["n_insufficient_seed"],
            "n_structural_drift": structural["n_inconsistent_cells"],
            "n_mechanism_blocked": mechanism["n_blocked"],
            "n_blocked_claims": blocked["n_blocked"],
        },
    }


def format_gap_matrix_text(
    gap_matrix: Dict[str, object],
) -> str:
    """把缺口矩阵格式化为人类可读的文本表，适合落盘到报告或打印。"""
    modes = gap_matrix.get("modes", [])
    levels = gap_matrix.get("balance_levels", [])
    matrix = gap_matrix.get("matrix", {})

    header = "  " + "  ".join(f"{level:>12}" for level in levels)
    lines = [header, "  " + "-" * (12 * len(levels))]
    status_emoji = {
        "present": "✓",
        "missing": "✗",
        "insufficient_seed": "?",
        "failed": "!",
    }
    for mode in modes:
        row_cells = []
        for level in levels:
            cell = matrix.get(mode, {}).get(level, {})
            status = cell.get("status", "unknown")
            mark = status_emoji.get(status, "?")
            row_cells.append(f"{mark}{level[:2]}:{status[:4]:<4}")
        lines.append(f"{mode:>12} " + "  ".join(row_cells))
    lines.append(
        f"\n覆盖率: {gap_matrix.get('coverage_ratio', 0):.0%}  "
        f"(缺失 {gap_matrix.get('n_missing', 0)} 格, "
        f"失败 {gap_matrix.get('n_failed', 0)} 格, "
        f"种子不足 {gap_matrix.get('n_insufficient_seed', 0)} 格)"
    )
    return "\n".join(lines)
