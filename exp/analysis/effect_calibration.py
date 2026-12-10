"""效应量解释阈值的领域校准（ANALYSIS_IMPROVEMENTS.md §1.3）。

Cohen 的 0.2 / 0.5 / 0.8「small / medium / large」阈值来自行为
科学的小样本经验值；MoE 路由消融这类「同架构、只改一个模块」的
对比里，效应普遍偏小，直接套通用阈值会把「领域内其实很大」的
差异读成「small」，或把普遍存在的中等差异当成噪声。

本模块把通用阈值与**本领域效应分布**并排校准：

- 领域分布来自显式提供的历史对比报告（``--effect-size-calibration-
  from`` 指向的 ``comparison_analysis.json``），没有历史时退回当前
  分析自身的对比（此时是**样本内校准**，报告会显式声明这一点，
  不能当作独立的领域基准）；
- 输出领域 |g| 的分位数（P25/P50/P75/P90）、Cohen 各阈值在领域
  分布中的分位位置，以及每个当前对比的 |g| 领域内分位数；
- 「small/medium/large」标签只被重新解释，不改变任何显著性或
  等价性判定——本模块是描述性校准，不是新的检验。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence

EFFECT_CALIBRATION_SCHEMA = "smelt-isr/effect-size-calibration/v1"

# Cohen 通用阈值（1988）：仅作为并排参考，不作为判定依据。
COHEN_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("small", 0.2),
    ("medium", 0.5),
    ("large", 0.8),
)

# 领域分布分位数：展示效应量在这个领域「通常有多大」。
_QUANTILE_LEVELS: tuple[float, ...] = (0.25, 0.5, 0.75, 0.9)

# 领域内分位数低于/高于该值时的描述性标签阈值。
_DOMAIN_SMALL_QUANTILE = 0.25
_DOMAIN_LARGE_QUANTILE = 0.9

# 有效的领域效应量条目下限：低于该值时分位数不可判读。
_MIN_DOMAIN_EFFECTS = 3

_QUANTILE_LABELS = {
    0.25: "p25",
    0.5: "p50",
    0.75: "p75",
    0.9: "p90",
}


def _percentile(sorted_values: Sequence[float], level: float) -> float:
    """线性插值分位数（输入必须已升序排序且非空）。"""
    if not sorted_values:
        raise ValueError("分位数要求非空序列")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = level * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[int(low)]
    weight = position - low
    return sorted_values[low] + weight * (
        sorted_values[high] - sorted_values[low]
    )


def _percentile_rank(sorted_values: Sequence[float], value: float) -> float:
    """值在已排序序列中的分位位置（0~1；经验 CDF 口径）。

    采用 ``P(|g| ≤ x)`` 的经验分布约定：领域最大值位于 100 分位、
    最小值位于 1/n 分位。这保证「领域内最大」的效应总能被判为
    ``domain_large``，不会被并入自身的平局稀释到阈值之下。
    """
    if not sorted_values:
        raise ValueError("分位位置要求非空序列")
    below_or_equal = sum(1 for item in sorted_values if item <= value)
    return below_or_equal / len(sorted_values)


def _effect_entries(
    analysis: Mapping[str, Any],
    *,
    label: str,
) -> list[dict[str, Any]]:
    """从对比报告结构中收集带有限 Hedges' g 的对比条目。

    覆盖单因子对比（``contrasts``）、基线直接对比
    （``reference_contrasts``）与全因子效应（``factorial.effects``）；
    混杂对比（``confounded``）不收集——其效应量无法归因，不能
    进领域分布。
    """
    entries: list[dict[str, Any]] = []
    sources: tuple[tuple[str, Sequence[Any]], ...] = (
        ("single_factor", as_sequence(analysis.get("contrasts"))),
        ("baseline", as_sequence(analysis.get("reference_contrasts"))),
        (
            "factorial",
            as_sequence(as_mapping(analysis.get("factorial")).get("effects")),
        ),
    )
    metric = analysis.get("metric")
    for family, items in sources:
        for item in items:
            if not isinstance(item, Mapping):
                continue
            if item.get("confounded"):
                continue
            g = as_finite_float(item.get("hedges_g"))
            if g is None:
                continue
            entry: dict[str, Any] = {
                "label": (
                    f"{item.get('baseline')}→{item.get('variant')}"
                    if item.get("baseline") is not None
                    else str(
                        item.get("effect_name")
                        or item.get("cells")
                        or item.get("variant")
                    )
                ),
                "family": family,
                "metric": (
                    item.get("metric") if item.get("metric") else metric
                ),
                "hedges_g": g,
                "source": label,
            }
            entries.append(entry)
    return entries


def _load_historical_effects(
    paths: Sequence[object],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """读取历史对比报告里的效应量条目与不可读来源记录。

    单个文件损坏/结构不对不会中断整轮分析：该文件被记入
    ``unreadable_sources``（带原因），其余文件继续。
    """
    effects: list[dict[str, Any]] = []
    unreadable: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(str(raw_path))
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            unreadable.append({"source": str(path), "reason": str(error)})
            continue
        if not isinstance(payload, Mapping):
            unreadable.append(
                {"source": str(path), "reason": "顶层不是 JSON 对象"}
            )
            continue
        entries = _effect_entries(payload, label=str(path))
        if not entries:
            unreadable.append(
                {"source": str(path), "reason": "没有可用的 hedges_g 条目"}
            )
            continue
        effects.extend(entries)
    return effects, unreadable


def _domain_verdict(percentile: float) -> str:
    if percentile < _DOMAIN_SMALL_QUANTILE:
        return "domain_small"
    if percentile > _DOMAIN_LARGE_QUANTILE:
        return "domain_large"
    return "domain_typical"


def run_effect_size_calibration(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    historical_reports: Sequence[object] = (),
    metric: str | None = None,
) -> dict[str, Any]:
    """把 Cohen 通用阈值与本领域效应分布并排校准。

    ``contrasts`` 是当前分析的全部对比（单因子 + 基线 + 全因子
    效应），``historical_reports`` 是历史 ``comparison_analysis.json``
    路径列表（推荐提供：当前分析自身的效应量做基准是样本内循环，
    不能当作独立领域参照）。

    返回结构：

    - ``domain``：领域分布来源、样本量与 |g| 分位数；
    - ``cohen_thresholds``：各通用阈值在领域分布中的分位位置；
    - ``contrasts``：逐对比的 |g| 与领域内分位数；
    - ``note``：解释边界（描述性校准，不改变显著性/等价性判定）。
    """
    payload: dict[str, Any] = {
        "schema": EFFECT_CALIBRATION_SCHEMA,
        "available": False,
        "reason": None,
        "metric": metric,
        "domain": None,
        "cohen_thresholds": [],
        "contrasts": [],
        "unreadable_sources": [],
        "note": (
            "效应量的 small/medium/large 标签按领域效应分布重新"
            "解释；本模块是描述性校准，不改变 Holm 显著性、TOST "
            "等价性或任何其它判定。历史基准与当前分析共享实验"
            "设置时，领域分位数不是独立证据。"
        ),
    }
    current = _effect_entries(
        {"contrasts": list(contrasts), "metric": metric},
        label="current",
    )
    historical, unreadable = _load_historical_effects(historical_reports)
    payload["unreadable_sources"] = unreadable
    if metric is not None:
        historical = [
            entry
            for entry in historical
            if entry.get("metric") in (None, metric)
        ]
    if historical:
        domain_source = "historical_reports"
        domain_entries = historical
    else:
        domain_source = "current_analysis"
        domain_entries = current
    absolute = sorted(abs(float(entry["hedges_g"])) for entry in domain_entries)
    if len(absolute) < _MIN_DOMAIN_EFFECTS:
        payload["reason"] = (
            f"可用效应量条目不足（{len(absolute)} < "
            f"{_MIN_DOMAIN_EFFECTS}）：无法估计领域分布分位数"
        )
        payload["n_current_effects"] = len(current)
        payload["n_historical_effects"] = len(historical)
        return payload
    quantiles = {
        _QUANTILE_LABELS[level]: _percentile(absolute, level)
        for level in _QUANTILE_LEVELS
    }
    payload["available"] = True
    payload["domain"] = {
        "source": domain_source,
        "n_effects": len(absolute),
        "metric_scope": metric,
        "abs_g_quantiles": quantiles,
        "abs_g_min": absolute[0],
        "abs_g_max": absolute[-1],
        "note": (
            "样本内校准（没有历史报告，用当前分析的效应量做基准）："
            "领域分位数只能描述本批对比的相对大小，不能当作独立"
            "领域基准"
            if domain_source == "current_analysis"
            else "历史对比报告提供领域基准"
        ),
    }
    payload["cohen_thresholds"] = [
        {
            "name": name,
            "g": threshold,
            "percentile_in_domain": _percentile_rank(absolute, threshold),
        }
        for name, threshold in COHEN_THRESHOLDS
    ]
    entries: list[dict[str, Any]] = []
    for entry in current:
        g = float(entry["hedges_g"])
        abs_g = abs(g)
        percentile = _percentile_rank(absolute, abs_g)
        entries.append(
            {
                "label": entry["label"],
                "family": entry["family"],
                "hedges_g": g,
                "abs_hedges_g": abs_g,
                "percentile_in_domain": percentile,
                "domain_verdict": _domain_verdict(percentile),
                "cohen_label": _cohen_label(abs_g),
            }
        )
    payload["contrasts"] = entries
    payload["n_contrasts"] = len(entries)
    return payload


# Cohen effect size labels (non‑parametric)
_COHEN_NEGLIGIBLE = 0.2
_COHEN_SMALL = 0.5
_COHEN_MEDIUM = 0.8

def _cohen_label(abs_g: float) -> str:
    """Cohen 通用标签（原口径，仅供并排对照）。"""
    if abs_g < _COHEN_NEGLIGIBLE:
        return "negligible"
    if abs_g < _COHEN_SMALL:
        return "small"
    if abs_g < _COHEN_MEDIUM:
        return "medium"
    return "large"


def format_effect_calibration_summary(report: Mapping[str, Any]) -> list[str]:
    """把效应量校准结果渲染成终端可打印的多行文本。"""
    lines = ["[effect-calibration] 效应量解释阈值的领域校准"]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
        unreadable = as_sequence(report.get("unreadable_sources"))
        for item in unreadable:
            if isinstance(item, Mapping):
                lines.append(
                    f"  [unreadable] {item.get('source')}：{item.get('reason')}"
                )
        return lines
    domain = as_mapping(report.get("domain"))
    quantiles = as_mapping(domain.get("abs_g_quantiles"))
    lines.append(
        f"  领域分布（{domain.get('source')}，n={domain.get('n_effects')}）："
        f"P25={_format(quantiles.get('p25'))}，P50={_format(quantiles.get('p50'))}，"
        f"P75={_format(quantiles.get('p75'))}，P90={_format(quantiles.get('p90'))}"
    )
    if domain.get("source") == "current_analysis":
        lines.append("  [warn] " + str(domain.get("note")))
    thresholds = [
        item
        for item in as_sequence(report.get("cohen_thresholds"))
        if isinstance(item, Mapping)
    ]
    if thresholds:
        parts = [
            f"{item.get('name')}(|g|={_format(item.get('g'))})→领域分位"
            f"{_format(item.get('percentile_in_domain'), '.0%', 1.0)}"
            for item in thresholds
        ]
        lines.append("  Cohen 通用阈值在领域分布中的位置: " + "; ".join(parts))
    for entry in as_sequence(report.get("contrasts")):
        if not isinstance(entry, Mapping):
            continue
        lines.append(
            f"  {entry.get('label')}: g={_format(entry.get('hedges_g'))}，"
            f"领域内分位={_format(entry.get('percentile_in_domain'), '.0%', 1.0)}"
            f"（{entry.get('domain_verdict')}；Cohen 标签={entry.get('cohen_label')}）"
        )
    for item in as_sequence(report.get("unreadable_sources")):
        if isinstance(item, Mapping):
            lines.append(
                f"  [unreadable] {item.get('source')}：{item.get('reason')}"
            )
    lines.append(f"  说明：{report.get('note')}")
    return lines


def _format(
    value: object,
    spec: str = ".4g",
    scale: float = 1.0,
) -> str:
    number = as_finite_float(value)
    if number is None:
        return "NA"
    return format(number * scale, spec)
