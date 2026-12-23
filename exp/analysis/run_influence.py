"""逐运行影响归因与稳健位置敏感性（headline 效应由谁驱动的审计）。

现有方法学保障各自回答「结论稳不稳」的一个侧面，但没有一处回答
「**哪一个运行**把 headline 效应拉动了多少、换一个不依赖均值的
位置估计结论是否还成立」：

- ``fragility``（part_025）：删 k 个种子后失去显著性——显著性层
  面的敏感度，不指认具体运行，也不量化单次删除对**效应量级**的
  拉动；
- ``paired_diagnostics`` / ``assumptions``：差值分布的偏度/峰度形
  态诊断——只说「分布可能不正常」，不说「谁在拉」；
- ``wilcoxon`` / ``restricted_permutation``：非参检验 p 值——检验
  结论层面，不给出稳健位置估计的量级；
- ``seed_stability``：对半切分与下一种子预测区间——抽样层面。

本模块补上这一块：对每个携带逐种子配对差值的对比，计算

1. **逐运行影响（DFBETA 口径）**：删除第 i 个运行后配对均值差
   Δ 的变化 Δ − Δ_(−i)。截断点用**删除该运行后**的标准误
   SE_(−i)（externally studentized 口径；Belsley–Kuh–Welsch 的
   DFBITS 用 MSE_(i) 同理）：全样本 SE 会被主导运行自己抬高，
   造成「离群点掩蔽」（masking），LOO 口径没有这个问题。另给
   出影响占比 |Δ − Δ_(−i)| / |Δ|，|share| ≥ 0.5 的运行单独标记
   「headline 效应的一多半来自一个运行」这类报告风险；两条判据
   任一触发即记 ``influence_sensitive``。
2. **稳健位置估计**：Hodges–Lehmann 估计（Walsh 平均
   (d_i+d_j)/2, i≤j 的中位数，Wilcoxon 符号秩对应的总体位移
   估计）、对称截尾均值与中位数。与均值口径并排给出方向一致
   性与量级衰减判定：
   - ``agree``：方向一致且 |HL| ≥ 0.5·|Δ|；
   - ``direction_flip``：方向相反（结论方向依赖估计量选择）；
   - ``attenuated``：方向一致但 |HL| < 0.5·|Δ|（量级可能被
     重尾差值抬高）；
   - ``degenerate``：Δ ≈ 0 或样本不足，无方向可对齐。
3. **配对秩双列相关**（matched-pairs rank-biserial）：非参效应
   量 r ∈ [-1, 1]，把「方向一致性」读成带量纲的效应量，与
   Hedges' g（均值口径）互补。

判定（单对比 ``verdict``，按严重度取最高）：

- ``direction_sensitive``（major）：稳健位置估计与均值方向相反；
- ``magnitude_attenuated``（major）：方向一致但稳健估计不足均值
  一半；
- ``influence_sensitive``（minor）：存在 |DFBETA| ≥ 2·SE_(−i) 或
  影响占比 ≥ 0.5 的运行；
- ``robust``：无上述标记（方向与量级对估计量选择不敏感）；
- ``zero_effect``：Δ 精确为 0（无可归因的影响）；
- ``not_evaluable``：无配对差值或 n < 3（删一个运行后剩 1-2 个
  值，LOO 影响退化）。

口径声明：

- headline 判定仍是预注册口径（配对 t + 符号翻转 + Holm）；本
  模块只回答「结论对估计量选择与个别运行的依赖程度」，不产生新
  的 p 值家族、不改任何已有判定；
- DFBETA 截断点（2·SE_(−i)）与影响占比阈值（0.5）都是描述性
  惯例，不是检验；报告同时给出原始量，读者可自行换阈值；
- 删除一个运行 = 删除一个种子（区组 = 种子的随机化设计）；配对
  差值顺序即 ``paired_seeds`` 顺序，标签缺失时按索引标注；
- 本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导
  入模块，ruff 会检查这里的代码；纯函数、无随机性、逐位可复现。
"""

from __future__ import annotations

import math
import statistics
from typing import TYPE_CHECKING, Any

from ._coerce import as_finite_float, as_mapping, as_sequence, count_labels

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

RUN_INFLUENCE_SCHEMA = "smelt-isr/run-influence/v1"
RUN_INFLUENCE_POSTHOC_SCHEMA = "smelt-isr/run-influence-posthoc/v1"

# 影响分析要求 n ≥ 3：n=2 时删一个运行只剩 1 个值，LOO 均值就是
# 那个值本身，DFBETA 退化为逐值复读，影响占比没有解释意义。
_MIN_RUNS = 3

# 经典 DFBETA 截断点倍数（Belsley–Kuh–Welsch 惯例）：单个观测的
# 删除使估计量变化超过 2 倍标准误时标记为有影响；标准误按
# externally studentized 口径取「删除该运行后」的 SE_(−i)，
# 避免主导运行自己抬高 SE 造成掩蔽（masking）。
_DEFAULT_DFBETA_CUTOFF = 2.0

# 影响占比阈值：单个运行的删除改变超过一半的 headline 效应时，
# 无论 SE 口径如何都单独标记（SE 判据在强信号小样本下会漏报）。
_DEFAULT_SHARE_CUTOFF = 0.5

# 稳健位置量级一致性阈值：方向一致但稳健估计不足均值一半时，
# 认为量级主要由差值分布的尾部抬高。
_DEFAULT_ATTENUATION_RATIO = 0.5

# 对称截尾均值的默认截尾比例（每侧）；n<5 时按比例折算后为 0，
# 自动退化为普通均值。
_DEFAULT_TRIM_FRACTION = 0.2

_VERDICT_SEVERITY = {
    "robust": 0,
    "zero_effect": 1,
    "influence_sensitive": 2,
    "magnitude_attenuated": 3,
    "direction_sensitive": 4,
    "not_evaluable": 5,
}


def validate_run_influence_options(
    *,
    trim_fraction: float = _DEFAULT_TRIM_FRACTION,
    dfbeta_cutoff: float = _DEFAULT_DFBETA_CUTOFF,
) -> str | None:
    """校验影响分析选项；返回 None 表示可用，否则返回错误说明。"""
    trim = as_finite_float(trim_fraction)
    if trim is None or not 0.0 <= trim < 0.5:
        return f"trim_fraction 必须在 [0, 0.5) 内（当前: {trim_fraction!r}）"
    cutoff = as_finite_float(dfbeta_cutoff)
    if cutoff is None or cutoff <= 0.0:
        return f"dfbeta_cutoff 必须为正数（当前: {dfbeta_cutoff!r}）"
    return None


def hodges_lehmann_estimate(values: Sequence[float]) -> float | None:
    """Hodges–Lehmann 位移估计：Walsh 平均 (x_i+x_j)/2 (i≤j) 的中位数。

    Wilcoxon 符号秩检验对应的总体位移估计；对单个异常值有界
    （一个极端点最多影响 n+1 个 Walsh 平均的中位位置），而均值
    会被无界拉动。空输入返回 None。
    """
    n = len(values)
    if n == 0:
        return None
    walsh = [(values[i] + values[j]) / 2.0 for i in range(n) for j in range(i, n)]
    return float(statistics.median(walsh))


def trimmed_mean(values: Sequence[float], trim_fraction: float) -> float | None:
    """对称截尾均值：两侧各截去 floor(trim_fraction·n) 个极端值。

    空输入返回 None；``trim_fraction < 0.5`` 时截尾后至少保留 1 个
    值（floor(t·n) ≤ (n−1)/2），不会静默变成中位数。
    """
    n = len(values)
    if n == 0:
        return None
    trim_each = math.floor(trim_fraction * n)
    kept = sorted(values)[trim_each : n - trim_each]
    if not kept:
        return None
    return float(statistics.fmean(kept))


def rank_biserial_correlation(values: Sequence[float]) -> float | None:
    """配对秩双列相关（matched-pairs rank-biserial）r ∈ [-1, 1]。

    对非零差值的绝对值排秩：r = (W⁺ − W⁻)/(W⁺ + W⁻)，W⁺/W⁻ 为
    正/负差值的秩和。+1 = 全部差值同向为正，-1 = 全部反向；
    全零差值时无秩可排，返回 None。
    """
    nonzero = [abs(value) for value in values if value != 0.0]
    if not nonzero:
        return None
    ranks = _average_ranks(nonzero)
    w_plus = 0.0
    w_minus = 0.0
    position = 0
    for value in values:
        if value == 0.0:
            continue
        rank = ranks[position]
        if value > 0.0:
            w_plus += rank
        else:
            w_minus += rank
        position += 1
    total = w_plus + w_minus
    if total <= 0.0:
        return None
    return (w_plus - w_minus) / total


def _average_ranks(values: Sequence[float]) -> list[float]:
    """平均秩（并列取平均），输入非空。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    return ranks


def run_influence_profile(
    differences: Sequence[float],
    labels: Sequence[object] | None = None,
    *,
    trim_fraction: float = _DEFAULT_TRIM_FRACTION,
    dfbeta_cutoff: float = _DEFAULT_DFBETA_CUTOFF,
) -> dict[str, Any]:
    """单个对比的逐运行影响画像与稳健位置敏感性。

    ``differences`` 是逐种子配对差值（variant − baseline 口径，与
    主管线一致）；``labels`` 是对应的运行/种子标签（缺失时按索
    引标注）。输出包含逐运行 DFBETA、影响占比与标记、稳健位置
    估计（中位数 / Hodges–Lehmann / 截尾均值）、秩双列相关与
    ``robust_agreement`` 判定。
    """
    profile: dict[str, Any] = {
        "schema": RUN_INFLUENCE_SCHEMA,
        "n": len(differences),
        "available": False,
        "runs": [],
        "influential_labels": [],
        "mean_diff": None,
        "median_diff": None,
        "hodges_lehmann": None,
        "trimmed_mean": None,
        "trimmed_fraction": float(trim_fraction),
        "dfbeta_cutoff": float(dfbeta_cutoff),
        "se_diff": None,
        "max_abs_dfbeta": None,
        "max_influence_share": None,
        "rank_biserial": None,
        "robust_agreement": "degenerate",
        "n_nonzero": 0,
        "n_zero": 0,
    }
    finite: list[float] = []
    finite_labels: list[str] = []
    for index, value in enumerate(differences):
        number = as_finite_float(value)
        if number is None:
            continue
        finite.append(float(number))
        label = labels[index] if labels is not None and index < len(labels) else index
        finite_labels.append(str(label))
    profile["n"] = len(finite)
    if len(finite) < _MIN_RUNS:
        profile["reason"] = (
            "no_paired_differences" if not finite else "insufficient_paired_differences"
        )
        return profile
    n = len(finite)
    mean_diff = float(statistics.fmean(finite))
    se_diff = None
    if n >= 2:
        std = statistics.stdev(finite)
        se_diff = std / math.sqrt(n)
    profile.update(
        {
            "available": True,
            "mean_diff": mean_diff,
            "median_diff": float(statistics.median(finite)),
            "hodges_lehmann": hodges_lehmann_estimate(finite),
            "trimmed_mean": trimmed_mean(finite, trim_fraction),
            "se_diff": se_diff,
            "rank_biserial": rank_biserial_correlation(finite),
            "n_nonzero": sum(1 for value in finite if value != 0.0),
            "n_zero": sum(1 for value in finite if value == 0.0),
        }
    )
    runs: list[dict[str, Any]] = []
    influential_labels: list[str] = []
    max_abs_dfbeta: float | None = None
    max_influence_share: float | None = None
    for index, value in enumerate(finite):
        remaining = finite[:index] + finite[index + 1 :]
        loo_mean = float(statistics.fmean(remaining))
        dfbeta = mean_diff - loo_mean
        share = dfbeta / mean_diff if mean_diff != 0.0 else None
        loo_se = (
            float(statistics.stdev(remaining)) / math.sqrt(len(remaining))
            if len(remaining) >= 2
            else None
        )
        criteria: list[str] = []
        if loo_se is not None and loo_se > 0.0 and abs(dfbeta) >= dfbeta_cutoff * loo_se:
            criteria.append("dfbeta_ge_cutoff_se_minus_i")
        if share is not None and abs(share) >= _DEFAULT_SHARE_CUTOFF:
            criteria.append("share_ge_half_effect")
        influential = bool(criteria)
        entry: dict[str, Any] = {
            "label": finite_labels[index],
            "value": value,
            "dfbeta": dfbeta,
            "loo_mean": loo_mean,
            "loo_se": loo_se,
            "influence_share": share,
            "influence_criteria": criteria,
            "influential": influential,
        }
        runs.append(entry)
        if influential:
            influential_labels.append(finite_labels[index])
        if max_abs_dfbeta is None or abs(dfbeta) > max_abs_dfbeta:
            max_abs_dfbeta = abs(dfbeta)
        if share is not None and (max_influence_share is None or abs(share) > max_influence_share):
            max_influence_share = abs(share)
    profile["runs"] = runs
    profile["influential_labels"] = influential_labels
    profile["max_abs_dfbeta"] = max_abs_dfbeta
    profile["max_influence_share"] = max_influence_share
    profile["robust_agreement"] = _robust_agreement_verdict(
        mean_diff=mean_diff,
        hodges_lehmann=profile["hodges_lehmann"],
        attenuation_ratio=_DEFAULT_ATTENUATION_RATIO,
    )
    return profile


def _robust_agreement_verdict(
    *,
    mean_diff: float,
    hodges_lehmann: float | None,
    attenuation_ratio: float,
) -> str:
    """均值口径与 Hodges–Lehmann 口径的方向/量级一致性判定。"""
    if hodges_lehmann is None or mean_diff == 0.0:
        return "degenerate"
    same_sign = (mean_diff > 0.0) == (hodges_lehmann > 0.0)
    if not same_sign:
        return "direction_flip"
    if abs(hodges_lehmann) < attenuation_ratio * abs(mean_diff):
        return "attenuated"
    return "agree"


def run_contrast_influence_entry(
    contrast: Mapping[str, Any],
    *,
    trim_fraction: float = _DEFAULT_TRIM_FRACTION,
    dfbeta_cutoff: float = _DEFAULT_DFBETA_CUTOFF,
) -> dict[str, Any]:
    """对比行的逐运行影响条目（含 verdict 与严重度）。"""
    row = as_mapping(contrast)
    paired = [
        number
        for number in (as_finite_float(v) for v in as_sequence(row.get("paired_differences")))
        if number is not None
    ]
    seeds = [str(seed) for seed in as_sequence(row.get("paired_seeds"))]
    if len(seeds) != len(paired):
        seeds = []
    profile = run_influence_profile(
        paired,
        seeds or None,
        trim_fraction=trim_fraction,
        dfbeta_cutoff=dfbeta_cutoff,
    )
    entry: dict[str, Any] = {
        "baseline": row.get("baseline"),
        "variant": row.get("variant"),
        "confounded": bool(row.get("confounded")),
        "n": profile.get("n"),
        "available": bool(profile.get("available")),
        "profile": profile,
    }
    if not profile.get("available"):
        entry["verdict"] = "not_evaluable"
        entry["reason"] = profile.get("reason", "no_paired_differences")
        return entry
    flags: list[str] = []
    if profile.get("mean_diff") == 0.0:
        flags.append("zero_effect")
    if profile.get("influential_labels"):
        flags.append("influence_sensitive")
    agreement = str(profile.get("robust_agreement"))
    if agreement == "direction_flip":
        flags.append("direction_sensitive")
    elif agreement == "attenuated":
        flags.append("magnitude_attenuated")
    entry["flags"] = flags
    entry["verdict"] = max(flags, key=lambda flag: _VERDICT_SEVERITY[flag]) if flags else "robust"
    if entry.get("confounded"):
        entry["note"] = "混杂对比：影响画像仅供参考，结论本身不可归因"
    return entry


def run_run_influence_analysis(
    contrasts: Sequence[object],
    *,
    metric: str = "val_loss",
    trim_fraction: float = _DEFAULT_TRIM_FRACTION,
    dfbeta_cutoff: float = _DEFAULT_DFBETA_CUTOFF,
) -> dict[str, Any]:
    """对全部对比逐项做影响归因与稳健位置敏感性分析。

    输入是 ``comparison_analysis.json`` 的 ``contrasts`` /
    ``reference_contrasts`` 对比行。输出可落盘报告：headline 判定
    不变，只回答「headline 效应由哪些运行驱动、换成稳健位置估计
    后方向/量级是否还成立」。
    """
    option_error = validate_run_influence_options(
        trim_fraction=trim_fraction, dfbeta_cutoff=dfbeta_cutoff
    )
    if option_error is not None:
        return {
            "schema": RUN_INFLUENCE_SCHEMA,
            "metric": str(metric),
            "trim_fraction": float(trim_fraction),
            "dfbeta_cutoff": float(dfbeta_cutoff),
            "available": False,
            "entries": [],
            "verdict_counts": {},
            "n_influential_runs": 0,
            "advisories": [],
            "reason": option_error,
        }
    report: dict[str, Any] = {
        "schema": RUN_INFLUENCE_SCHEMA,
        "metric": str(metric),
        "trim_fraction": float(trim_fraction),
        "dfbeta_cutoff": float(dfbeta_cutoff),
        "available": False,
        "entries": [],
        "verdict_counts": {},
        "n_influential_runs": 0,
        "advisories": [],
    }
    entries: list[dict[str, Any]] = []
    verdict_counts: dict[str, int] = {}
    for contrast in as_sequence(contrasts):
        entry = run_contrast_influence_entry(
            contrast, trim_fraction=trim_fraction, dfbeta_cutoff=dfbeta_cutoff
        )
        entries.append(entry)
        count_labels(verdict_counts, entry.get("verdict"))
        profile = as_mapping(entry.get("profile"))
        report["n_influential_runs"] = int(report["n_influential_runs"]) + len(
            as_sequence(profile.get("influential_labels"))
        )
    n_analyzed = sum(1 for entry in entries if entry.get("available"))
    advisories: list[str] = []
    if verdict_counts.get("direction_sensitive"):
        advisories.append(
            "存在均值口径与稳健位置估计（Hodges–Lehmann）方向相反的对比："
            "结论方向依赖估计量选择，通常由单个/少数运行主导均值；报告"
            "必须同时给出两种口径，并结合 fragility 与逐种子差值核查"
        )
    if verdict_counts.get("magnitude_attenuated"):
        advisories.append(
            "存在稳健位置估计不足均值一半的对比：headline 量级可能被"
            "重尾差值抬高，效应量解读应以区间与稳健估计并排为准"
        )
    if verdict_counts.get("influence_sensitive"):
        advisories.append(
            f"存在删除单个运行后效应变化超过 {dfbeta_cutoff:g}·SE_(−i) 或影响占比 ≥ 0.5 的"
            "对比（DFBETA 截断点 / 占比阈值）：headline 效应由个别运行"
            "拉动；影响的种子已逐条列出，增加独立种子比引用该点估计"
            "更能稳定结论"
        )
    report.update(
        {
            "available": n_analyzed > 0,
            "n_contrasts": len(entries),
            "n_analyzed": n_analyzed,
            "entries": entries,
            "verdict_counts": verdict_counts,
            "advisories": advisories,
        }
    )
    if not n_analyzed:
        report["reason"] = "no_contrasts_with_paired_differences"
    return report


def format_run_influence_summary(report: Mapping[str, Any]) -> list[str]:
    """把影响归因报告渲染成终端摘要行。"""
    if not report.get("available"):
        return [f"[run-influence] 不可用：{report.get('reason', 'unknown')}"]
    lines = [
        (
            f"[run-influence] metric={report.get('metric')} "
            f"对比 {report.get('n_contrasts')} 项 / 可分析 {report.get('n_analyzed')} 项 / "
            f"有影响运行标记 {report.get('n_influential_runs')} 个"
        ),
        "  判定分布: "
        + ", ".join(
            f"{key}={value}" for key, value in sorted(report.get("verdict_counts", {}).items())
        ),
    ]
    for entry in as_sequence(report.get("entries")):
        row = as_mapping(entry)
        if not row.get("available"):
            continue
        verdict = str(row.get("verdict"))
        profile = as_mapping(row.get("profile"))
        pair = f"{row.get('baseline')}→{row.get('variant')}"
        mean_text = _fmt(profile.get("mean_diff"))
        hl_text = _fmt(profile.get("hodges_lehmann"))
        rb_text = _fmt(profile.get("rank_biserial"), ".2f")
        # 比例本身在 [0, 1]：百分比格式已经乘 100，不能再传 scale=100
        # （此前打印值是真实占比的 100 倍）。
        share_text = _fmt(profile.get("max_influence_share"), ".0%")
        line = (
            f"  [{verdict}] {pair} Δ={mean_text} HL={hl_text} "
            f"r_rb={rb_text} max|DFBETA|/|Δ|={share_text}"
        )
        influential = as_sequence(profile.get("influential_labels"))
        if influential:
            line += "（影响运行: " + ", ".join(str(label) for label in influential) + "）"
        if row.get("confounded"):
            line += " [混杂]"
        lines.append(line)
    for advisory in as_sequence(report.get("advisories")):
        lines.append(f"  [warn] {advisory}")
    lines.append(
        "  [note] headline 判定仍以预注册口径为准；本报告回答"
        "「效应由哪些运行驱动、稳健位置估计下方向/量级是否成立」"
    )
    return lines


def _fmt(value: object, spec: str = ".4f", scale: float = 1.0) -> str:
    number = as_finite_float(value)
    if number is None:
        return "NA"
    return format(number * scale, spec)
