"""TOST 等价界敏感性分析（equivalence margin robustness）。

主统计管线用预注册等价界跑一次 TOST（``part_026_equivalence._tost_test``），
并用 ``equivalence_margin_preregistration`` 阻止分析期事后放宽等价界。
这道门保证**判定**不可操纵，但读者仍然不知道：等价结论对等价界本身
有多敏感——如果换一个同样可辩护的等价界，结论会不会翻转？

本模块对每个对比在预注册等价界的若干**倍率**上重算 TOST（默认
0.25×～4×，始终包含 1.0× 参照点），回答：

- **临界倍率**：等价判定在哪个倍率处翻转（等价界宽到多少倍开始
  判等价 / 窄到多少倍不再等价）；
- **预注册邻域稳健性**：判定在 [0.75×, 1.5×] 的「同样可辩护」
  邻域内是否翻转——翻转则等价结论本质上由等价界选择驱动，而不是
  由数据驱动。

口径声明（必须随结果一起报告）：

- 本分析是**描述性敏感性审计**，不改变任何预注册判定：正式的
  等价结论仍以预注册等价界 + Holm 校正后的 ``equivalent`` 为准；
- 扫描全程使用未校正 TOST p 值（逐倍率同一基准，翻转判据不受
  多重比较校正影响）；Holm 家族只在预注册等价界那一档有意义，
  对整条曲线重新校正既无预注册依据也会稀释扫描目的；
- 倍率网格覆盖「等价界更严」与「更宽」两侧：更严一侧回答
  「等价结论是否只是界放得太宽」，更宽一侧回答「不等价结论是否
  只是界收得太紧」。

本模块是独立可导入模块，ruff 与 mypy 都会检查。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence
from exp.analysis._format import format_finite as _format_number
from exp.part_022_comparison_protocol import _SIGNIFICANCE_LEVEL
from exp.part_026_equivalence import _tost_test

MARGIN_SENSITIVITY_SCHEMA = "smelt-isr/margin-sensitivity/v1"

# 默认倍率网格：覆盖「更严（0.25/0.5/0.75）」与「更宽（1.5/2/4）」
# 两侧，1.0 为预注册参照点（无论用户是否显式给出都会注入）。
_DEFAULT_RATIOS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)

# 合法倍率范围：>0 且有限；上限 100 倍只是防呆（防把比例打成
# 百分数或把绝对界打成相对界），不是方法学边界。
_MIN_RATIO = 1e-6
_MAX_RATIO = 100.0

# 「同样可辩护」的等价界邻域：预注册值 ±25%。邻域内翻转说明
# 等价结论由等价界选择驱动；邻域外翻转只说明存在更严/更宽的界。
_NEIGHBORHOOD_LOW = 0.75
_NEIGHBORHOOD_HIGH = 1.5


def validate_margin_sensitivity_options(
    *,
    ratios: Sequence[float] = _DEFAULT_RATIOS,
) -> str | None:
    """校验倍率网格选项；非法时返回错误信息。"""
    values: list[float] = []
    for ratio in ratios:
        number = as_finite_float(ratio)
        if number is None:
            return f"--margin-sensitivity-ratios 必须是有限正数序列（当前 {ratio!r}）"
        values.append(number)
    if not values:
        return "--margin-sensitivity-ratios 至少需要一个倍率"
    for number in values:
        if not _MIN_RATIO <= number <= _MAX_RATIO:
            return (
                "--margin-sensitivity-ratios 的每个倍率必须落在 "
                f"[{_MIN_RATIO}, {_MAX_RATIO}]（当前 {number!r}）"
            )
    return None


def _contrast_label(contrast: Mapping[str, Any]) -> str:
    return f"{contrast.get('baseline')}→{contrast.get('variant')}"


def _sweep_one_contrast(
    contrast: Mapping[str, Any],
    ratios: Sequence[float],
    alpha: float,
) -> dict[str, Any]:
    """对单个对比做等价界倍率扫描；不可评估时返回带原因的记录。"""
    entry: dict[str, Any] = {
        "label": _contrast_label(contrast),
        "baseline": contrast.get("baseline"),
        "variant": contrast.get("variant"),
        "factor": contrast.get("factor"),
        "available": False,
        "reason": None,
        "preregistered_margin": None,
        "preregistered_equivalent_raw": None,
        "preregistered_equivalent_holm": None,
        "points": [],
        "reference_ratio": None,
        "flips": [],
        "equivalent_ratio_range": None,
        "largest_equivalent_ratio": None,
        "verdict": "not_evaluable",
        "verdict_reason": None,
    }
    delta = as_finite_float(contrast.get("delta"))
    se = as_finite_float(contrast.get("se"))
    df = as_finite_float(contrast.get("df"))
    margin = as_finite_float(contrast.get("tost_margin"))
    if contrast.get("confounded"):
        entry["reason"] = "confounded_contrast"
        entry["verdict_reason"] = "混杂对比无法归因，不做等价界扫描"
        return entry
    if delta is None or se is None or se < 0.0 or df is None or df <= 0.0:
        entry["reason"] = "missing_or_invalid_effect_se_df"
        entry["verdict_reason"] = "缺少 delta/se/df（或 se 为负），无法重算 TOST"
        return entry
    if margin is None or margin <= 0.0:
        entry["reason"] = "missing_preregistered_margin"
        entry["verdict_reason"] = "对比记录缺少预注册等价界（tost_margin）"
        return entry
    entry["preregistered_margin"] = margin
    entry["preregistered_equivalent_holm"] = bool(contrast.get("equivalent", False))
    # 预注册的未校正判定：优先用管线留下的 equivalent_raw；缺字段
    # 时以 1.0 倍率重算（同一公式、同一 alpha）。
    raw = contrast.get("equivalent_raw")
    if raw is None:
        reference_tost = _tost_test(delta, se, df, margin, alpha)
        raw = bool(reference_tost.get("tost_p_value", 1.0) <= alpha)
    entry["preregistered_equivalent_raw"] = bool(raw)

    points: list[dict[str, Any]] = []
    for ratio in ratios:
        margin_r = ratio * margin
        tost = _tost_test(delta, se, df, margin_r, alpha)
        tost_p = as_finite_float(tost.get("tost_p_value"))
        equivalent = bool(tost_p is not None and tost_p <= alpha)
        points.append(
            {
                "ratio": float(ratio),
                "margin": margin_r,
                "tost_p_value": tost_p,
                "equivalent": equivalent,
            }
        )
    entry["points"] = points

    reference_ratio = min(points, key=lambda point: abs(point["ratio"] - 1.0))
    entry["reference_ratio"] = reference_ratio["ratio"]
    reference_equivalent = bool(reference_ratio["equivalent"])
    flips = [point["ratio"] for point in points if point["equivalent"] != reference_equivalent]
    entry["flips"] = flips
    equivalent_ratios = [point["ratio"] for point in points if point["equivalent"]]
    if equivalent_ratios:
        entry["equivalent_ratio_range"] = [min(equivalent_ratios), max(equivalent_ratios)]
        entry["largest_equivalent_ratio"] = max(equivalent_ratios)

    if not flips:
        entry["verdict"] = (
            "equivalent_throughout" if reference_equivalent else "never_equivalent"
        )
        entry["verdict_reason"] = (
            "整个扫描范围内等价判定不变"
            if reference_equivalent
            else "整个扫描范围内都不等价"
        )
    elif _NEIGHBORHOOD_LOW <= reference_ratio["ratio"] <= _NEIGHBORHOOD_HIGH and any(
        _NEIGHBORHOOD_LOW <= ratio <= _NEIGHBORHOOD_HIGH for ratio in flips
    ):
        entry["verdict"] = "sensitive_near_preregistration"
        entry["verdict_reason"] = (
            f"等价判定在预注册邻域 [{_NEIGHBORHOOD_LOW}×, {_NEIGHBORHOOD_HIGH}×] 内翻转，"
            "结论主要由等价界选择驱动"
        )
    else:
        entry["verdict"] = "robust_neighborhood"
        entry["verdict_reason"] = (
            f"预注册邻域 [{_NEIGHBORHOOD_LOW}×, {_NEIGHBORHOOD_HIGH}×] 内判定稳定，"
            f"仅在 {min(flips):g}×～{max(flips):g}× 的更严/更宽一侧翻转"
        )
    entry["available"] = True
    return entry


def run_margin_sensitivity_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    ratios: Sequence[float] = _DEFAULT_RATIOS,
    alpha: float = _SIGNIFICANCE_LEVEL,
) -> dict[str, Any]:
    """对全部对比做 TOST 等价界敏感性扫描。

    ``contrasts`` 是 ``--compare`` 的对比记录（主对比 + 参考基线
    对比）。只读：不改写任何已有统计量，只在
    ``comparison_analysis.json`` 里追加 ``margin_sensitivity`` 字段。

    返回结构：

    - ``entries``：逐对比的扫描记录（各倍率的 TOST p 值、翻转点、
      临界倍率与裁决）；
    - ``verdict_counts``：裁决计数分布；
    - ``ratios`` / ``alpha``：扫描口径；
    - ``note``：口径声明（描述性审计，不改变预注册判定）。
    """
    clean_ratios = sorted({float(ratio) for ratio in ratios})
    if 1.0 not in clean_ratios:
        clean_ratios.append(1.0)
        clean_ratios.sort()
    payload: dict[str, Any] = {
        "schema": MARGIN_SENSITIVITY_SCHEMA,
        "available": False,
        "reason": None,
        "ratios": clean_ratios,
        "alpha": float(alpha),
        "n_contrasts": 0,
        "n_evaluable": 0,
        "entries": [],
        "verdict_counts": {},
        "note": (
            "等价界敏感性扫描是描述性审计：不改变任何预注册判定，"
            "正式等价结论仍以预注册等价界 + Holm 校正后的 equivalent "
            "为准；扫描使用未校正 TOST p 值，翻转判据与多重比较校正无关。"
        ),
    }
    error = validate_margin_sensitivity_options(ratios=clean_ratios)
    if error is not None:
        payload["reason"] = error
        return payload
    records = [contrast for contrast in contrasts if isinstance(contrast, Mapping)]
    payload["n_contrasts"] = len(records)
    if not records:
        payload["reason"] = "没有可分析的对比"
        return payload
    entries = [_sweep_one_contrast(contrast, clean_ratios, alpha) for contrast in records]
    payload["entries"] = entries
    payload["n_evaluable"] = sum(1 for entry in entries if entry["available"])
    verdict_counts: dict[str, int] = {}
    for entry in entries:
        key = str(entry.get("verdict") or "not_evaluable")
        verdict_counts[key] = verdict_counts.get(key, 0) + 1
    payload["verdict_counts"] = dict(sorted(verdict_counts.items()))
    payload["available"] = payload["n_evaluable"] > 0
    if not payload["available"]:
        payload["reason"] = "没有可评估的对比（需要 delta/se/df 与预注册等价界）"
    return payload


def format_margin_sensitivity_summary(report: Mapping[str, Any]) -> list[str]:
    """把等价界敏感性分析渲染成终端可打印的多行文本。"""
    ratios = as_sequence(report.get("ratios"))
    ratio_text = ", ".join(f"{as_finite_float(ratio):g}" for ratio in ratios if as_finite_float(ratio) is not None)
    lines = [
        "[margin-sensitivity] TOST 等价界敏感性扫描（倍率 "
        f"{ratio_text}，可评估 {report.get('n_evaluable')}/{report.get('n_contrasts')} 个对比）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
        return lines
    verdict_counts = report.get("verdict_counts") or {}
    if verdict_counts:
        lines.append(
            "  裁决分布: "
            + ", ".join(f"{key}={value}" for key, value in sorted(verdict_counts.items()))
        )
    for raw in as_sequence(report.get("entries")):
        entry = as_mapping(raw)
        label = str(entry.get("label"))
        if not entry.get("available"):
            lines.append(f"  [skipped] {label}：{entry.get('reason')}")
            continue
        margin = as_finite_float(entry.get("preregistered_margin"))
        verdict = str(entry.get("verdict"))
        flips = [as_finite_float(value) for value in as_sequence(entry.get("flips"))]
        flip_values = [value for value in flips if value is not None]
        if flip_values:
            flip_text = f"，翻转倍率 {min(flip_values):g}×～{max(flip_values):g}×"
        else:
            flip_text = "，无翻转点"
        largest = as_finite_float(entry.get("largest_equivalent_ratio"))
        largest_text = (
            f"，等价上限 {_format_number(largest, '.3g')}×" if largest is not None else ""
        )
        lines.append(
            f"  [{verdict}] {label}：预注册界 {_format_number(margin, '.4g')}"
            f"{flip_text}{largest_text}"
        )
    note = report.get("note")
    if note:
        lines.append(f"  说明：{note}")
    return lines


__all__ = [
    "MARGIN_SENSITIVITY_SCHEMA",
    "format_margin_sensitivity_summary",
    "run_margin_sensitivity_analysis",
    "validate_margin_sensitivity_options",
]
