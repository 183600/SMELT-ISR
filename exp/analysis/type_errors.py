"""Type S（符号）/ Type M（量级）错误分析。

功效/MDE 回答的是「这个设计能不能检出效应」（检出前的视角）；
本模块回答的是它的镜像问题——**当一份对比被判为显著并写进
结论时，这个「显著」结果的符号与幅度有多可信**（Gelman &
Carlin 2014, "Beyond Power Calculations: Assessing Type S (Sign)
and Type M (Magnitude) Errors"）。

显著阈值本身就是一道选择过滤器：低功效设计下，通过过滤器的
估计值系统性地偏向「幅值更大、偶尔方向相反」。本项目已有
winner's curse 的两处局部防护（调参种子与评估种子独立性核对、
checkpoint 选型偏差披露），但没有量化「统计显著性选择」本身
对已报告效应的扭曲。本模块用设计状态量（标准误、自由度、
alpha）给出闭式计算：

- **Type S 错误**：P(sign(δ̂) ≠ sign(δ) | 显著)。把「显著」读成
  「方向已知」时，有多大概率方向本来就是错的；
- **Type M 错误**（夸大因子）：E[|δ̂| / |δ| | 显著]。显著结论里
  报告的幅度平均被夸大多少倍。

设计状态的「真实效应」按以下优先级解析（来源随结果落盘）：

1. 预注册最小效应（``--hypothesis-min-effect`` 折算成绝对量，
   经 ``hypothesis_alignment`` 的 ``min_effect_abs`` 复用）；
2. CLI 显式给定的相对效应（``--type-sm-effect`` × |基线均值|）；
3. 回退：观测 delta 本身（plug-in）。此时结果是「若真实效应
   恰为观测值」的条件估计，必须当作下界解读，不能写成无偏。

计算用标准正态近似（非中心 t 的 df 只影响临界值的小幅修正；
自由度随条目落盘供读者判断近似质量）。这是描述性的设计诊断，
不改变任何显著性/等价性判定，也不进入 Holm 家族。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any, cast

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence, count_labels
from exp.analysis._format import format_finite as _format_number

TYPE_SM_SCHEMA = "smelt-isr/type-sm-error/v1"

_ALPHA = 0.05
# 夸大因子的解读阈值：≤1.1 基本无夸大；(1.1, 1.5] 中等；>1.5 高
# 夸大——报告的幅度平均超过真实效应的一半以上，只应作方向证据。
_EXAGGERATION_MODERATE = 1.1
_EXAGGERATION_HIGH = 1.5
# Type S 错误的警示阈值：显著结论里有超过 5% 的概率方向相反时，
# 「显著 = 方向已知」的读法不再成立。
_TYPE_S_WARNING = 0.05
_T_TESTS = ("paired_t", "welch_t")


def _normal_cdf(value: float) -> float:
    """标准正态 CDF（math.erfc 实现，无 SciPy 依赖）。"""
    scaled = value / math.sqrt(2.0)
    if scaled < 0.0:
        return 0.5 * math.erfc(-scaled)
    return 1.0 - 0.5 * math.erfc(scaled)


def _normal_pdf(value: float) -> float:
    """标准正态密度。"""
    return math.exp(-0.5 * value * value) / math.sqrt(2.0 * math.pi)


def _normal_quantile(probability: float) -> float:
    """双侧检验临界值 z_{1-α/2}（Acklam 分位数逼近 + 一次 Newton 精化）。

    只用于把 alpha 换成临界值；精度到 1e-9 量级即可（后续量对
    临界值连续可微，误差不放大）。
    """
    if not 0.0 < probability < 1.0:
        raise ValueError("分位数概率必须落在 (0, 1)")
    _MIN_PROBABILITY_THRESHOLD = 0.02425
    # Acklam 的有理逼近系数（标准算法，公开常数）。
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    p_low = probability
    p_high = 1.0 - probability
    if p_low < _MIN_PROBABILITY_THRESHOLD:
        q = math.sqrt(-2.0 * math.log(p_low))
        value = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p_high < _MIN_PROBABILITY_THRESHOLD:
        q = math.sqrt(-2.0 * math.log(p_high))
        value = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    else:
        q = p_low - 0.5
        r = q * q
        value = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    # Newton 精化两步：把逼近误差从 ~1e-3 压到 float 精度。
    for _ in range(2):
        error = _normal_cdf(value) - probability
        density = _normal_pdf(value)
        if density == 0.0 or not math.isfinite(density) or abs(density) < 1e-300:
            break
        step = error / density
        if not math.isfinite(step):
            break
        value -= step
    return value


def compute_type_sm_error(
    design_effect: float,
    se: float,
    *,
    alpha: float = _ALPHA,
) -> dict[str, Any]:
    """设计状态下的 Type S / Type M 错误（标准正态近似，闭式）。

    设真实效应为 ``design_effect``（符号任意；内部按 |D| 镜像）、
    估计量的标准误为 ``se``，双侧检验水平 ``alpha`` 的临界值为
    z_c，非中心参数 λ = |D| / se，则 Ẑ = δ̂/se ~ N(λ, 1)：

    - power = P(|Ẑ| > z_c) = Φ(−z_c − λ) + Φ(λ − z_c)；
    - Type S = P(Ẑ < −z_c) / power（|D| > 0 时；D = 0 时恒为 0.5，
      因为正负两个方向的错误完全对称）；
    - E[|Ẑ|·1{显著}] = φ(λ−z_c) + φ(λ+z_c)
      + λ·[Φ(λ−z_c) − Φ(−z_c−λ)]（截尾正态一阶矩的闭式），
      除以 power 再乘 se 得数据单位的 E[|δ̂| | 显著]；
    - 夸大因子 = E[|δ̂| | 显著] / |D|。

    ``design_effect`` 为 0 时夸大因子无定义（除以零），显式返回
    ``None`` 并给出原因；``se`` 非正或非有限时整体不可评估。
    """
    payload: dict[str, Any] = {
        "power": None,
        "type_s_error": None,
        "expected_abs_effect": None,
        "exaggeration_factor": None,
        "design_effect": None,
        "abs_design_effect": None,
        "se": None,
        "noncentrality": None,
        "critical_z": None,
        "alpha": alpha,
        "evaluable": False,
        "reason": None,
    }
    effect = as_finite_float(design_effect)
    se_value = as_finite_float(se)
    if effect is None or se_value is None or alpha <= 0.0 or alpha >= 1.0:
        payload["reason"] = "design_effect/se/alpha 非有限或 alpha 越界"
        return payload
    payload["design_effect"] = effect
    payload["abs_design_effect"] = abs(effect)
    payload["se"] = se_value
    if se_value <= 0.0:
        payload["reason"] = "se 必须为正（零标准误意味着无测量噪声，显著性选择不起作用）"
        return payload
    abs_effect = abs(effect)
    critical = _normal_quantile(1.0 - alpha / 2.0)
    noncentrality = abs_effect / se_value
    payload["critical_z"] = critical
    payload["noncentrality"] = noncentrality
    # 极大 λ 时 1 - Φ(z_c - λ) 会因相减抵消丢尾；与 part_025 的
    # _normal_interval_probability 同思路，正尾直接用 erfc 计算。
    right_tail = 0.5 * math.erfc((critical - noncentrality) / math.sqrt(2.0))
    left_tail = _normal_cdf(-critical - noncentrality)
    power = left_tail + right_tail
    payload["power"] = power
    if abs_effect == 0.0:
        # 真实效应为 0 时「方向」无定义；显著结果的错误方向概率
        # 由对称性恰为 0.5，夸大因子除以 0 无定义。
        payload["type_s_error"] = 0.5
        payload["expected_abs_effect"] = None
        payload["exaggeration_factor"] = None
        payload["evaluable"] = True
        payload["reason"] = "design_effect=0：夸大因子无定义，Type S 由对称性恒为 0.5"
        return payload
    if power <= 0.0:
        payload["reason"] = "该设计状态下显著概率为 0：条件错误率无定义"
        return payload
    # 截尾正态一阶矩：E[|Ẑ|·1{显著}] 的闭式。Ẑ = δ̂/se 无量纲，
    # 乘回 se 才是数据单位的 E[|δ̂| | 显著]；夸大因子再除以 |D|
    # 即 E[|Ẑ| | 显著] / λ，对指标量纲缩放不变。
    density_right = _normal_pdf(noncentrality - critical)
    density_left = _normal_pdf(noncentrality + critical)
    mean_abs_gated = density_right + density_left + noncentrality * (right_tail - left_tail)
    expected_abs = mean_abs_gated / power * se_value
    exaggeration = expected_abs / abs_effect
    type_s = left_tail / power
    payload["expected_abs_effect"] = expected_abs
    payload["exaggeration_factor"] = exaggeration
    payload["type_s_error"] = type_s
    payload["evaluable"] = True
    return payload


def _contrast_label(contrast: Mapping[str, Any]) -> str:
    return "{}→{}".format(contrast.get("baseline"), contrast.get("variant"))


def _contrast_family_size(contrast: Mapping[str, Any]) -> int | None:
    size = as_finite_float(contrast.get("significance_family_size"))
    if size is None or size < 1.0:
        return None
    return int(size)


def _design_effect_candidates(
    contrast: Mapping[str, Any],
    *,
    relative_effect: float | None,
    alignment_by_label: Mapping[str, Mapping[str, Any]],
) -> tuple[float | None, str | None, str | None]:
    """按优先级解析设计状态的「真实效应」与来源。"""
    label = _contrast_label(contrast)
    alignment = alignment_by_label.get(label)
    if alignment is not None:
        min_effect_abs = as_finite_float(alignment.get("min_effect_abs"))
        if min_effect_abs is not None and min_effect_abs > 0.0:
            direction = str(alignment.get("expected_direction") or "")
            # 方向声明的语义：decrease = 变体指标应下降，即
            # δ = 变体 − 对照 < 0。设计效应取带符号的门槛，
            # 与逐对比的 delta 同号系。
            sign = -1.0 if direction == "decrease" else 1.0
            return sign * min_effect_abs, "preregistered_min_effect", None
    if relative_effect is not None:
        baseline_mean = as_finite_float(contrast.get("mean_baseline"))
        if baseline_mean is not None and baseline_mean != 0.0:
            candidate = relative_effect * abs(baseline_mean)
            if math.isfinite(candidate) and candidate > 0.0:
                return candidate, "cli_relative_effect", None
    delta = as_finite_float(contrast.get("delta"))
    if delta is not None and delta != 0.0:
        note = (
            "未提供预注册最小效应或 --type-sm-effect：以观测 delta 为"
            "设计状态（plug-in）。显著选择已经作用于该值，夸大因子"
            "是「真实效应恰为观测值」时的条件估计，只应作下界解读"
        )
        return abs(delta), "observed_delta_plugin", note
    return None, None, "没有可用的设计效应（缺预注册最小效应、--type-sm-effect 与非零观测 delta）"


def run_type_sm_analysis(  # noqa: PLR0915
    contrasts: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    alpha: float = _ALPHA,
    relative_effect: float | None = None,
    hypothesis_alignment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """对 ``--compare`` 的全部对比做 Type S / M 设计诊断。

    单一编排入口：逐对比分类（可用/混杂/缺 se/df）+ 设计效应
    三级回退 + 家族校正，步骤固定且有先后依赖，拆分会打散分类
    与回退顺序，故对复杂度告警整体豁免（见 def 行 noqa）。

    只读：复用每个对比已算出的 delta / se / df / 家族规模，不重算
    主判定。混杂对比、非 t 检验与缺 se/df 的对比显式记录原因后
    跳过，不静默丢弃。家族规模 > 1 时额外给出 Bonferroni 首步
    阈值（alpha/m）下的保守变体——显著性判定实际用的是 Holm
    校正，名义 alpha 的结果是下界口径。
    """
    payload: dict[str, Any] = {
        "schema": TYPE_SM_SCHEMA,
        "metric": metric,
        "alpha": alpha,
        "available": False,
        "reason": None,
        "n_contrasts": 0,
        "n_evaluable": 0,
        "n_significant": 0,
        "entries": [],
        "verdict_counts": {},
        "max_exaggeration_factor": None,
        "max_type_s_error": None,
        "advisories": [],
        "note": (
            "Type S/M 是设计状态的条件诊断，不改变显著性/等价性判定："
            "它回答「当这个设计报告显著时，方向与幅度有多可信」，"
            "与功效（检出概率）互补。正态近似在小 df 下偏乐观，"
            "逐条目的 df 随结果落盘供读者判断"
        ),
    }
    advisories: list[str] = payload["advisories"]
    alignment_by_label: dict[str, Mapping[str, Any]] = {}
    for check in as_sequence(as_mapping(hypothesis_alignment or {}).get("checks")):
        if not isinstance(check, Mapping):
            continue
        label = _contrast_label(check)
        if label and label not in alignment_by_label:
            alignment_by_label[label] = check
    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for contrast in contrasts:
        if not isinstance(contrast, Mapping):
            continue
        payload["n_contrasts"] += 1
        label = _contrast_label(contrast)
        if contrast.get("confounded"):
            skipped.append({"label": label, "reason": "混杂对比无法归因，设计诊断不适用"})
            continue
        test = str(contrast.get("test") or "")
        if test and test not in _T_TESTS:
            skipped.append(
                {"label": label, "reason": f"检验类型 {test} 不是配对/Welch t，无设计标准误"}
            )
            continue
        se = as_finite_float(contrast.get("se"))
        df = as_finite_float(contrast.get("df"))
        if se is None or df is None:
            skipped.append(
                {"label": label, "reason": "缺少 se/df（样本不足或旧运行），无法确定设计精度"}
            )
            continue
        design_effect, source, resolve_note = _design_effect_candidates(
            contrast,
            relative_effect=relative_effect,
            alignment_by_label=alignment_by_label,
        )
        if design_effect is None or source is None:
            skipped.append({"label": label, "reason": resolve_note or "设计效应不可解析"})
            continue
        analysis = compute_type_sm_error(design_effect, se, alpha=alpha)
        if not analysis.get("evaluable"):
            skipped.append(
                {
                    "label": label,
                    "reason": str(analysis.get("reason") or "设计诊断不可评估"),
                }
            )
            continue
        entry: dict[str, Any] = {
            "label": label,
            "metric": metric,
            "delta": as_finite_float(contrast.get("delta")),
            "se": se,
            "df": df,
            "n_pairs": contrast.get("n_pairs"),
            "significant": bool(contrast.get("significant")),
            "family_size": _contrast_family_size(contrast),
            "design_effect": design_effect,
            "design_effect_source": source,
            "nominal": analysis,
        }
        if resolve_note:
            entry["design_effect_note"] = resolve_note
        family_size = entry["family_size"]
        if family_size is not None and family_size > 1:
            entry["bonferroni"] = compute_type_sm_error(
                design_effect, se, alpha=alpha / family_size
            )
        entry["verdict"] = _entry_verdict(entry)
        entries.append(entry)
    payload["entries"] = entries
    payload["skipped"] = skipped
    payload["n_evaluable"] = len(entries)
    verdict_counts: dict[str, int] = {}
    for entry in entries:
        count_labels(verdict_counts, entry["verdict"])
    payload["verdict_counts"] = dict(sorted(verdict_counts.items()))
    exaggerations = [
        as_finite_float(entry["nominal"].get("exaggeration_factor")) for entry in entries
    ]
    exaggerations = [value for value in exaggerations if value is not None]
    type_s_values = [as_finite_float(entry["nominal"].get("type_s_error")) for entry in entries]
    type_s_values = [value for value in type_s_values if value is not None]
    if exaggerations:
        payload["max_exaggeration_factor"] = max(cast("list[float]", exaggerations))
    if type_s_values:
        payload["max_type_s_error"] = max(cast("list[float]", type_s_values))
    payload["n_significant"] = sum(1 for entry in entries if entry["significant"])
    payload["available"] = bool(entries)
    if not entries:
        payload["reason"] = "没有可评估的对比（需要配对/Welch t 的 se、df 与可解析的设计效应）"
    already_flagged: set[str] = set()
    for entry in entries:
        if not entry["significant"]:
            continue
        nominal = as_mapping(entry["nominal"])
        exaggeration = as_finite_float(nominal.get("exaggeration_factor"))
        type_s = as_finite_float(nominal.get("type_s_error"))
        if type_s is not None and type_s > _TYPE_S_WARNING:
            advisories.append(
                f"{entry['label']}：显著结果的 Type S 错误 ≈ {type_s:.1%}——"
                "「显著 = 方向已知」的读法不成立，方向应同时以置信区间与"
                "置换检验复核"
            )
        if exaggeration is not None and exaggeration > _EXAGGERATION_HIGH:
            already_flagged.add(str(entry["label"]))
            advisories.append(
                f"{entry['label']}：显著结果的预期夸大因子 ≈ {exaggeration:.2f}×——"
                "报告的幅度平均被显著性选择推高一半以上，应作方向证据而不是"
                "量级承诺，量级以预注册最小效应与后续复现为准"
            )
    bonferroni_flagged = []
    for entry in entries:
        bonferroni = entry.get("bonferroni")
        if not bonferroni:
            continue
        exaggeration = as_finite_float(as_mapping(bonferroni).get("exaggeration_factor"))
        if exaggeration is not None and exaggeration > _EXAGGERATION_HIGH:
            bonferroni_flagged.append(entry["label"])
    newly_flagged = [label for label in bonferroni_flagged if label not in already_flagged]
    if newly_flagged:
        advisories.append(
            "家族校正阈值下夸大因子更高（"
            + "; ".join(newly_flagged)
            + "）：名义 alpha 的结果是下界口径，多重校正后的显著性选择更激进"
        )
    return payload


def _entry_verdict(entry: Mapping[str, Any]) -> str:
    """把设计诊断合成机器可读裁决（描述性，不改判定）。"""
    nominal = as_mapping(entry.get("nominal"))
    exaggeration = as_finite_float(nominal.get("exaggeration_factor"))
    type_s = as_finite_float(nominal.get("type_s_error"))
    if exaggeration is None:
        return "exaggeration_undefined"
    if exaggeration > _EXAGGERATION_HIGH:
        return "exaggeration_risk_high"
    if exaggeration > _EXAGGERATION_MODERATE:
        return "exaggeration_risk_moderate"
    if type_s is not None and type_s > _TYPE_S_WARNING:
        return "sign_risk_elevated"
    return "design_adequate"


def format_type_sm_summary(report: Mapping[str, Any]) -> list[str]:
    """把 Type S/M 分析渲染成终端可打印的多行文本。"""
    lines = [
        f"[type-sm] Type S/M 错误分析（设计状态：α={_format_alpha(report.get('alpha'))}；"
        f"可评估 {report.get('n_evaluable')}/{report.get('n_contrasts')} 个对比，"
        f"其中显著 {report.get('n_significant')} 个）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
    lines.extend(
        f"  [skipped] {skipped.get('label')}：{skipped.get('reason')}"
        for skipped in as_sequence(report.get("skipped"))
        if isinstance(skipped, Mapping)
    )
    source_text = {
        "preregistered_min_effect": "预注册最小效应",
        "cli_relative_effect": "--type-sm-effect 相对效应",
        "observed_delta_plugin": "观测 delta（plug-in，下界口径）",
    }
    for entry in as_sequence(report.get("entries")):
        if not isinstance(entry, Mapping):
            continue
        nominal = as_mapping(entry.get("nominal"))
        type_s = as_finite_float(nominal.get("type_s_error"))
        exaggeration = as_finite_float(nominal.get("exaggeration_factor"))
        power = as_finite_float(nominal.get("power"))
        type_s_text = f"{type_s:.1%}" if type_s is not None else "NA"
        exag_text = f"{exaggeration:.2f}×" if exaggeration is not None else "NA"
        power_text = f"{power:.0%}" if power is not None else "NA"
        source = source_text.get(
            str(entry.get("design_effect_source")),
            str(entry.get("design_effect_source")),
        )
        marker = ""
        if entry.get("significant"):
            marker = " [significant]"
        bonferroni = as_mapping(entry.get("bonferroni"))
        bonferroni_text = ""
        bonferroni_exag = as_finite_float(bonferroni.get("exaggeration_factor"))
        if bonferroni_exag is not None:
            bonferroni_text = f"，Bonferroni 首步阈值下夸大 {bonferroni_exag:.2f}×"
        lines.append(
            f"  [{entry.get('verdict')}] {entry.get('label')}{marker}："
            f"设计效应={_format_number(entry.get('design_effect'), '+.4g')}（{source}），"
            f"power={power_text}，Type S={type_s_text}，预期夸大={exag_text}"
            f"{bonferroni_text}（se={_format_number(entry.get('se'), '.4g')}, "
            f"df={entry.get('df')}）"
        )
        note = entry.get("design_effect_note")
        if note:
            lines.append(f"    [note] {note}")
    lines.extend(f"  [warn] {advisory}" for advisory in as_sequence(report.get("advisories")))
    lines.append(f"  说明：{report.get('note')}")
    return lines


def _format_alpha(value: object) -> str:
    return _format_number(value, "g")
