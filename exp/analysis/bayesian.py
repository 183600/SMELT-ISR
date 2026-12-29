r"""JZS 贝叶斯补充分析（频率论判定的互补证据）。

本项目已有完备的频率论管线（Holm 校正 t/Welch 检验、TOST 等价性、
MDE/功效、Wilcoxon/Cliff's δ、符号翻转）。频率论 p 值只能回答
「数据与零假设的不相容程度」，不能直接回答「效应存在的概率」
或「零假设得到支持的程度」。本模块用 Jeffreys-Zellner-Siow (JZS)
Cauchy 先验对每个配对/Welch t 对比计算贝叶斯补充量：

- **BF10**：H1（存在效应）对 H0（无效应）的证据比，量化数据
  多大程度上偏向「有效应」而非「无效应」；
- **P(H1\|D)**：等先验几率下 H1 的后验概率 = BF10/(1+BF10)，模型层面
  的「证据支持有效应」的概率；
- **P(δ>0\|D)**：效应为正的后验概率，直接回答方向可信度；
- **后验均值/95% HDI/ETI**：标准化效应 δ 的后验区间，与频率论置信
  区间并排解读。

所有计算只读复用 ``exp.part_025_statistics._bayesian_contrast`` 的已有
结果（t 值、自由度、样本量），不重新训练、不改写任何频率论
判定，也不进入 Holm 家族。贝叶斯因子是**证据强度的补充度量**，不
改变任何显著性/等价性结论；先验尺度是分析者选择，必须随结果
一起声明，不得看到数据后再调整。

本模块是独立可导入模块，ruff 与 mypy 都会检查。
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any

from exp._helpers import _finite_float
from exp.analysis._coerce import count_labels
from exp.analysis._format import format_count_pairs as _count_text
from exp.part_025_statistics import (
    _JZS_DEFAULT_PRIOR_SCALE,
    _bayesian_contrast,
)

BAYESIAN_SCHEMA = "smelt-isr/bayesian-analysis/v1"

# Jeffreys (1961) / Lee & Wagenmakers (2013) 贝叶斯因子证据标签阈值
# （仅作描述性标签，不作为二元判定）。
_BF_ANECDOTAL = 0.0  # 1~3 轶事性
_BF_SUBSTANTIAL = math.log(3.0)
_BF_STRONG = math.log(10.0)
_BF_VERY_STRONG = math.log(30.0)
_BF_DECISIVE = math.log(100.0)

# P(H1|D) 的等价概率带标签（与 BF 标签对齐，只作描述）。
_POST_WEAK = 0.75
_POST_MODERATE = 0.90
_POST_STRONG = 0.95
_POST_VERY_STRONG = 0.99
_POST_NULL_EVIDENCE = 0.05

# 后验均值与 HDI 端点非有限时的兜底。
_FALLBACK_NONE = "unavailable"

# math.exp 的安全上界（超过则按 inf 处理，避免 OverflowError）。
_MAX_SAFE_EXP = 709.0


def validate_bayesian_options(
    *,
    prior_scale: float = _JZS_DEFAULT_PRIOR_SCALE,
) -> str | None:
    """校验贝叶斯分析选项；非法时返回错误信息。"""
    scale = _finite_float(prior_scale)
    if scale is None or scale <= 0.0:
        return f"--bayesian-prior-scale 必须是有限正数（Cauchy 先验尺度 r，当前 {prior_scale!r}）"
    return None


def _bf_evidence_label(log_bf: float | None) -> str:
    """把 log BF10 映射成 Jeffreys 证据强度标签（描述性）。"""
    if log_bf is None:
        return _FALLBACK_NONE
    if log_bf <= _BF_SUBSTANTIAL:
        return "anecdotal"
    if log_bf <= _BF_STRONG:
        return "substantial"
    if log_bf <= _BF_VERY_STRONG:
        return "strong"
    if log_bf <= _BF_DECISIVE:
        return "very_strong"
    return "decisive"


def _posterior_prob_label(prob: float | None) -> str:
    """把 P(H1|D) 映射成概率带标签（描述性）。

    只适用于以 0 为无信息点的模型层面概率：P(H1|D) 越大，支持
    「存在效应」的证据越强。方向概率 P(δ>0|D) 以 0.5 为无信息点，
    必须用 ``_direction_prob_label``。
    """
    if prob is None:
        return _FALLBACK_NONE
    if prob < _POST_WEAK:
        return "weak"
    if prob < _POST_MODERATE:
        return "moderate"
    if prob < _POST_STRONG:
        return "strong"
    if prob < _POST_VERY_STRONG:
        return "very_strong"
    return "decisive"


def _direction_prob_label(prob: float | None) -> str:
    """把方向概率 P(δ>0|D) 映射成「强度_方向」标签（描述性）。

    方向概率以 0.5 为无信息点：0.01 与 0.99 是同等决定性的证据，
    只是方向相反；拿 P(H1|D) 的标签带去套会把 0.01（决定性的
    负效应证据）归入「weak」。这里把同一组阈值（0.75/0.90/0.95/
    0.99）作用在离 0.5 的距离 max(p, 1−p) 上，再按 p 在 0.5 的哪一
    侧标注正/负方向（δ 的符号，不是「更好/更差」）。
    """
    if prob is None:
        return _FALLBACK_NONE
    if prob == 0.5:
        return "undetermined"
    confidence = max(prob, 1.0 - prob)
    if confidence < _POST_WEAK:
        strength = "weak"
    elif confidence < _POST_MODERATE:
        strength = "moderate"
    elif confidence < _POST_STRONG:
        strength = "strong"
    elif confidence < _POST_VERY_STRONG:
        strength = "very_strong"
    else:
        strength = "decisive"
    direction = "positive" if prob > 0.5 else "negative"
    return f"{strength}_{direction}"


def _contrast_bayesian(
    contrast: Mapping[str, Any],
    prior_scale: float,
) -> dict[str, Any]:
    """单个对比的 JZS 贝叶斯补充记录。"""
    label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
    entry: dict[str, Any] = {
        "label": label,
        "baseline": contrast.get("baseline"),
        "variant": contrast.get("variant"),
        "factor": contrast.get("factor"),
        "design": None,
        "test": None,
        "t": None,
        "df": None,
        "n_effective": None,
        "delta": None,
        "prior": {"family": "cauchy", "scale": float(prior_scale)},
        "available": False,
        "reason": None,
        "log_bayes_factor_10": None,
        "bayes_factor_10": None,
        "evidence_category": None,
        "posterior_prob_alternative": None,
        "posterior_prob_alternative_label": None,
        "posterior_prob_superior": None,
        "posterior_mean": None,
        "posterior_sd": None,
        "posterior_hdi95_low": None,
        "posterior_hdi95_high": None,
        "posterior_eti95_low": None,
        "posterior_eti95_high": None,
        "posterior_summaries_available": False,
        "posterior_summaries_reason": None,
        "verdict": "not_evaluable",
        "verdict_reason": None,
    }
    result = _bayesian_contrast(dict(contrast), prior_scale=prior_scale)
    if result is None:
        entry["reason"] = "bayes_contrast_returned_none"
        entry["verdict_reason"] = "无法构造贝叶斯条目"
        return entry
    if not result.get("available"):
        entry["reason"] = str(result.get("reason") or "不可用")
        entry["verdict_reason"] = entry["reason"]
        return entry
    entry["available"] = True
    entry["design"] = result.get("design")
    entry["test"] = result.get("test")
    entry["t"] = result.get("t")
    entry["df"] = result.get("df")
    entry["n_effective"] = result.get("n_effective")
    entry["delta"] = result.get("delta")
    log_bf10 = _finite_float(result.get("log_bayes_factor_10"))
    bf10 = _finite_float(result.get("bayes_factor_10"))
    entry["log_bayes_factor_10"] = log_bf10
    entry["bayes_factor_10"] = bf10
    entry["evidence_category"] = result.get("evidence_category")
    entry["posterior_prob_alternative"] = _finite_float(result.get("posterior_prob_alternative"))
    entry["posterior_prob_alternative_label"] = _posterior_prob_label(
        entry["posterior_prob_alternative"]
    )
    summaries_available = bool(result.get("posterior_summaries_available"))
    entry["posterior_summaries_available"] = summaries_available
    entry["posterior_summaries_reason"] = result.get("posterior_summaries_reason")
    if summaries_available:
        entry["posterior_prob_superior"] = _finite_float(result.get("posterior_prob_superior"))
        entry["posterior_mean"] = _finite_float(result.get("posterior_mean"))
        entry["posterior_sd"] = _finite_float(result.get("posterior_sd"))
        entry["posterior_hdi95_low"] = _finite_float(result.get("posterior_hdi95_low"))
        entry["posterior_hdi95_high"] = _finite_float(result.get("posterior_hdi95_high"))
        entry["posterior_eti95_low"] = _finite_float(result.get("posterior_eti95_low"))
        entry["posterior_eti95_high"] = _finite_float(result.get("posterior_eti95_high"))
    # 裁决：BF 证据强度 + 方向一致性。不作为显著性替代。
    prob_alt = entry["posterior_prob_alternative"]
    if prob_alt is not None and prob_alt >= _POST_STRONG:
        entry["verdict"] = "evidence_for_effect"
        entry["verdict_reason"] = f"P(H1|D)≈{prob_alt:.3f}，证据支持存在非零效应"
    elif prob_alt is not None and prob_alt <= _POST_NULL_EVIDENCE:
        entry["verdict"] = "evidence_for_null"
        entry["verdict_reason"] = f"P(H1|D)≈{prob_alt:.3f}，证据支持零假设（无效应）"
    else:
        entry["verdict"] = "inconclusive"
        entry["verdict_reason"] = (
            f"P(H1|D)≈{prob_alt if prob_alt is not None else 'NA'}，证据不足以偏向任一假设"
        )
    return entry


def run_bayesian_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    prior_scale: float = _JZS_DEFAULT_PRIOR_SCALE,
) -> dict[str, Any]:
    """对全部对比做 JZS 贝叶斯补充分析并汇总证据强度分布。

    ``contrasts`` 是 ``--compare`` 的对比记录（单因子 +
    ``--compare-baseline`` 直接对比）。只读：不改写任何已有统计量，
    只在 ``comparison_analysis.json`` 里追加 ``bayesian`` 字段。

    返回结构：

    - ``entries``：逐对比的贝叶斯记录（BF10、后验概率、后验区间等）；
    - ``evidence_distribution``：BF10 证据标签的计数分布；
    - ``posterior_direction_distribution``：P(δ>0|D) 的方向带计数分布，
      标签为「强度_正/负」（如 ``decisive_negative``，见
      ``_direction_prob_label``；δ 的符号，不是「更好/更差」）；
    - ``verdict_counts``：逐对比裁决的计数分布；
    - ``max_bf10`` / ``max_posterior_prob_alternative``：极值，供快速浏览；
    - ``n_evaluable`` / ``n_contrasts`` / ``available``。
    """
    error = validate_bayesian_options(prior_scale=prior_scale)
    payload: dict[str, Any] = {
        "schema": BAYESIAN_SCHEMA,
        "available": False,
        "reason": error,
        "prior": {"family": "cauchy", "scale": float(prior_scale)},
        "n_contrasts": 0,
        "n_evaluable": 0,
        "entries": [],
        "skipped": [],
        "verdict_counts": {},
        "evidence_distribution": {},
        "posterior_direction_distribution": {},
        "max_bf10": None,
        "max_bf10_saturated": False,
        "max_posterior_prob_alternative": None,
        "note": (
            "JZS 贝叶斯补充分析是描述性证据：不进入 Holm 家族、不改变"
            "任何显著性/等价性判定；BF10 与 P(H1|D) 是证据强度的补充"
            "度量，先验尺度必须随结果一起声明，不得看到数据后再调整。"
        ),
    }
    if error is not None:
        return payload
    records = [contrast for contrast in contrasts if isinstance(contrast, Mapping)]
    payload["n_contrasts"] = len(records)
    if not records:
        payload["reason"] = "没有可分析的对比"
        return payload
    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for contrast in records:
        entry = _contrast_bayesian(contrast, prior_scale)
        if not entry["available"]:
            skipped.append({"label": entry["label"], "reason": entry.get("reason")})
        else:
            entries.append(entry)
    payload["entries"] = entries
    payload["skipped"] = skipped
    payload["n_evaluable"] = len(entries)
    verdict_counts: dict[str, int] = {}
    evidence_distribution: dict[str, int] = {}
    posterior_direction_distribution: dict[str, int] = {}
    bf_values: list[float] = []
    prob_values: list[float] = []
    for entry in entries:
        count_labels(verdict_counts, entry.get("verdict"))
        count_labels(evidence_distribution, entry.get("evidence_category") or "unavailable")
        prob_alt = entry.get("posterior_prob_alternative")
        if isinstance(prob_alt, (int, float)):
            prob_values.append(float(prob_alt))
        # 方向分布按 P(δ>0|D)（posterior_prob_superior）分带，与
        # 字段名与文档口径一致；P(H1|D) 是模型层面概率，已由逐条
        # posterior_prob_alternative_label 覆盖。方向概率以 0.5 为
        # 无信息点，必须用 _direction_prob_label：_posterior_prob_label
        # 会把 P(δ>0|D)=0.01（决定性的负效应证据）归入「weak」。
        prob_sup = entry.get("posterior_prob_superior")
        if isinstance(prob_sup, (int, float)):
            count_labels(
                posterior_direction_distribution,
                _direction_prob_label(float(prob_sup)),
            )
        log_bf = entry.get("log_bayes_factor_10")
        if isinstance(log_bf, (int, float)):
            bf_values.append(float(log_bf))
    payload["verdict_counts"] = dict(sorted(verdict_counts.items()))
    payload["evidence_distribution"] = dict(sorted(evidence_distribution.items()))
    payload["posterior_direction_distribution"] = dict(
        sorted(posterior_direction_distribution.items())
    )
    if bf_values:
        # max_bf10 与条目级 bayes_factor_10 同为线性尺度（BF10 本身，
        # 不是 log BF10）；log 域取最大值后需指数化还原。log 值超过
        # exp 安全上界时与 _bayesian_contrast 同口径饱和到有限值，
        # 并显式标记 saturated：写 inf 会破坏严格 JSON，也会让终端
        # 摘要打印 "inf"。
        max_log_bf = max(bf_values)
        if max_log_bf >= _MAX_SAFE_EXP:
            payload["max_bf10"] = math.exp(_MAX_SAFE_EXP)
            payload["max_bf10_saturated"] = True
        else:
            payload["max_bf10"] = math.exp(max_log_bf)
    if prob_values:
        payload["max_posterior_prob_alternative"] = max(prob_values)
    payload["available"] = bool(entries)
    if not entries:
        payload["reason"] = "没有可评估的对比（需要配对/Welch t 的 t 值、df 与样本量）"
    return payload


def format_bayesian_summary(report: Mapping[str, Any]) -> list[str]:
    """把贝叶斯补充分析渲染成终端可打印的多行文本。"""
    prior_scale = (
        report.get("prior", {}).get("scale")
        if isinstance(report.get("prior"), Mapping)
        else report.get("prior_scale", _JZS_DEFAULT_PRIOR_SCALE)
    )
    prior_scale_str = _finite_float(prior_scale)

    def _format_prior_line():
        return f"[bayesian] JZS 贝叶斯补充分析（Cauchy 先验 r={prior_scale_str}，可评估 {report.get('n_evaluable')}/{report.get('n_contrasts')} 个对比）"

    lines = [_format_prior_line()]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
        return lines
    verdict_counts = report.get("verdict_counts") or {}
    lines.append(f"  裁决分布: {_count_text(verdict_counts)}")
    evidence = report.get("evidence_distribution") or {}
    if evidence:
        lines.append(f"  BF10 证据强度分布: {_count_text(evidence)}")
    post = report.get("posterior_direction_distribution") or {}
    if post:
        lines.append(f"  P(δ>0|D) 概率带分布: {_count_text(post)}")
    max_bf = report.get("max_bf10")
    max_post = report.get("max_posterior_prob_alternative")
    if max_bf is not None:
        # max_bf10 已是线性尺度（BF10）；对数尺度仅作展示补充，线性
        # 值非正（下溢到 0）时不再取 log。
        if max_bf > 0.0:
            suffix = "，已饱和" if report.get("max_bf10_saturated") else ""
            lines.append(f"  最大 BF10: {max_bf:.3g}（log BF10={math.log(max_bf):.3f}{suffix}）")
        else:
            lines.append(f"  最大 BF10: {max_bf:.3g}（log BF10=NA）")
    if max_post is not None:
        lines.append(f"  最大 P(H1|D): {max_post:.3f}")
    for entry in report.get("entries", []):
        if not isinstance(entry, Mapping):
            continue
        label = str(entry.get("label"))
        if not entry.get("available"):
            lines.append(f"  [skipped] {label}：{entry.get('reason')}")
            continue
        bf10 = entry.get("bayes_factor_10")
        prob_alt = entry.get("posterior_prob_alternative")
        prob_sup = entry.get("posterior_prob_superior")
        mean = entry.get("posterior_mean")
        hdi_low = entry.get("posterior_hdi95_low")
        hdi_high = entry.get("posterior_hdi95_high")
        bf_text = f"BF10={bf10:.3f}" if isinstance(bf10, (int, float)) else "BF10=NA"
        post_text = (
            f"P(H1|D)={prob_alt:.3f}" if isinstance(prob_alt, (int, float)) else "P(H1|D)=NA"
        )
        sup_text = (
            f"P(δ>0|D)={prob_sup:.3f}" if isinstance(prob_sup, (int, float)) else "P(δ>0|D)=NA"
        )
        interval_text = ""
        if all(isinstance(v, (int, float)) for v in (mean, hdi_low, hdi_high)):
            interval_text = f"，后验均值={mean:+.4g}，95% HDI [{hdi_low:+.4g}, {hdi_high:+.4g}]"
        lines.append(
            f"  [{entry.get('verdict')}] {label}: {bf_text}，{post_text}，{sup_text}{interval_text}（{entry.get('design')}, df={entry.get('df')}）"
        )
    lines.append(f"  说明：{report.get('note')}")
    return lines
