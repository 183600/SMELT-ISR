"""p-curve 分析：选择性汇报检测与证据价值评估。

p-curve（Simonsohn, Nelson & Simmons, 2014）检视所有**统计显著**（p < 0.05）
的检验所形成的 p 值分布：

- 存在真实效应时，显著 p 值应**右偏**（靠近 0.001 的比重高于靠近 0.05）；
- 无效应或仅 p-hacking 时，显著 p 值在 [0.025, 0.05) 与 [0.001, 0.025)
  之间近似均匀，甚至左偏（拍扁）。

本模块给出四条经典诊断（只读，复用 ``--compare`` 已算出的 p 值，不重算检验）：

1. **右偏检验（right-skew）**：单侧 binomial 检验，原假设为显著 p 值
   在 [0.025, 0.05) 的比例 ≤ 50%（“不右偏”）；拒绝原假设 → 存在证据价值。
2. **平坦检验（flatness）**：单侧 binomial 检验，原假设为显著 p 值
   在 [0.001, 0.025) 的比例 ≥ 50%（“不平坦”）；拒绝原假设 → 存在拍扁/选
   择性汇报的证据。
3. **30% 检验**：显著 p 值中 p < 0.025 的比例应 ≥ 30%（有证据价值的下限）。
4. **90% 检验**：显著 p 值中 p < 0.025 的比例应 ≥ 90%（强证据价值）。

输出还包括 z-值版本的 p-curve（将 p 值换为 z 统计量，更稳健），
以及按 Holm 校正后的家族内显著 p 值子集（若可用）。

口径声明：

- p-curve 是**描述性证据价值评估**，不是新的确证检验；不进入
  Holm 家族、不改变任何显著性/等价性判定；
- 只对「已报告的显著结果」建立分布，未报告的零结果不可见，
  因此 p-curve 无法直接估计文件柜效应大小，只能说明「可见的显著
  结果集是否具有证据价值」；
- 显著 p 值少于 4 个时诊断不可判读（统计功效极低），返回
  ``not_evaluable`` 而不强制给出结论。

本模块是独立可导入模块，ruff 与 mypy 都会检查。
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any

from exp.analysis._coerce import as_finite_float
from exp.analysis._format import format_finite as _format_number

PCURVE_SCHEMA = "smelt-isr/pcurve/v1"

_ALPHA = 0.05
_PCURVE_BIN_EDGE = 0.025  # [0, 0.025) vs [0.025, 0.05) 的分界
_PCURVE_UPPER = 0.05  # 显著性截断
_PCURVE_LOWER = 0.001  # 可解释下限（小于此视为 z 曲线尾部）
_MIN_PCURVE_N = 4  # 显著 p 值不足此数时不可判读
# Binomial 检验的期望比例：右偏/平坦检验均以 50% 作为无证据/拍扁的分界。
_BINOMIAL_NULL_P = 0.5
# 30% / 90% 检验阈值（Simonsohn et al. 2014）。
_P30_THRESHOLD = 0.30
_P90_THRESHOLD = 0.90


def _binomial_tail_probability(k: int, n: int, p: float) -> float:
    """Binomial(n, p) 上尾 P(X >= k)，精确求和（无 SciPy 依赖）。"""
    if n <= 0 or not 0.0 < p < 1.0:
        return 0.0
    k = max(0, min(int(k), n))
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    total = 0.0
    # 递推计算 C(n, j) * p^j * q^(n-j)，从 j=k 到 n 累加。
    log_comb = math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(
        n - k + 1.0
    )
    term = math.exp(log_comb + k * log_p + (n - k) * log_q)
    total += term
    for j in range(k + 1, n + 1):
        # C(n, j+1)/C(n, j) = (n-j)/(j+1)
        term *= (n - j) / float(j + 1)
        total += term
        if not math.isfinite(total):
            return 1.0
    return min(1.0, total)


def _binomial_lower_tail_probability(k: int, n: int, p: float) -> float:
    """Binomial(n, p) 下尾 P(X <= k)，精确求和。"""
    if n <= 0 or not 0.0 < p < 1.0:
        return 0.0
    k = max(0, min(int(k), n))
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    log_comb = math.lgamma(n + 1.0) - math.lgamma(0.0 + 1.0) - math.lgamma(
        n + 1.0
    )
    term = math.exp(log_comb + 0.0 * log_p + n * log_q)
    total = term
    for j in range(1, k + 1):
        term *= (n - j + 1) / float(j)
        total += term
        if not math.isfinite(total):
            return 1.0
    return min(1.0, total)


def _z_from_p(p_value: float) -> float | None:
    """双侧 p 值换为标准正态 z 统计量（|z| = Φ^{-1}(1 - p/2)）。"""
    p = as_finite_float(p_value)
    if p is None or not 0.0 < p < 1.0:
        return None
    # 两侧 p：P(|Z| > z) = p → z = Φ^{-1}(1 - p/2)
    tail = p / 2.0
    # 用反 erFC 近似正态分位数（Acklam 等价，自给自足）。
    if tail <= 0.0:
        return None
    if tail >= 1.0:
        return None
    # 简化：对 p∈(0,1) 用二分法对标准正态生存函数求逆。
    low, high = 0.0, 40.0
    for _ in range(80):
        mid = (low + high) / 2.0
        sf = 0.5 * math.erfc(mid / math.sqrt(2.0))
        if sf > tail:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _pcurve_tests(
    p_values: Sequence[float],
) -> dict[str, Any]:
    """对显著 p 值集合做四条 p-curve 诊断。"""
    sig = sorted(
        float(p)
        for p in p_values
        if (pv := as_finite_float(p)) is not None and 0.0 < pv < _PCURVE_UPPER
    )
    n = len(sig)
    payload: dict[str, Any] = {
        "n_significant": n,
        "p_values": sig,
        "right_skew_test": None,
        "flatness_test": None,
        "p30_test": None,
        "p90_test": None,
        "verdict": "not_evaluable",
        "reasons": [],
    }
    if n < _MIN_PCURVE_N:
        payload["reasons"].append(
            f"显著 p 值不足（{n} < {_MIN_PCURVE_N}）：p-curve 诊断不可判读"
        )
        return payload
    n_below = sum(1 for p in sig if p < _PCURVE_BIN_EDGE)
    n_above = n - n_below  # [0.025, 0.05)
    # 右偏检验：P(X >= n_below | n, 0.5) 小 → 拒绝“无右偏”原假设 → 存在证据
    # 价值（更多 p 值集中在 0 附近）。
    p_right_skew = _binomial_tail_probability(n_below, n, _BINOMIAL_NULL_P)
    # 平坦检验：P(X <= n_below | n, 0.5) 小 → 拒绝“不平坦”原假设 → 存在
    # 拍扁/选择性汇报证据（p 值不向 0 偏）。
    p_flatness = _binomial_lower_tail_probability(n_below, n, _BINOMIAL_NULL_P)
    share_below = n_below / n
    p30_p_value = _binomial_tail_probability(
        n_below, n, _P30_THRESHOLD
    )  # P(X >= n_below | n, 0.30)
    p90_p_value = _binomial_tail_probability(
        n_below, n, _P90_THRESHOLD
    )  # P(X >= n_below | n, 0.90)
    payload["right_skew_test"] = {
        "n_below_0.025": n_below,
        "n_0.025_to_0.05": n_above,
        "share_below_0.025": round(share_below, 4),
        "p_value": p_right_skew,
        "null_share": _BINOMIAL_NULL_P,
        "significant": p_right_skew <= _ALPHA,
        "interpretation": (
            "存在证据价值（右偏）"
            if p_right_skew <= _ALPHA
            else "未通过右偏检验（证据价值不足或不可判读）"
        ),
    }
    payload["flatness_test"] = {
        "n_below_0.025": n_below,
        "n_0.025_to_0.05": n_above,
        "share_below_0.025": round(share_below, 4),
        "p_value": p_flatness,
        "null_share": _BINOMIAL_NULL_P,
        "significant": p_flatness <= _ALPHA,
        "interpretation": (
            "存在拍扁/选择性汇报证据（不平坦）"
            if p_flatness <= _ALPHA
            else "未通过平坦检验（无拍扁证据）"
        ),
    }
    payload["p30_test"] = {
        "share_below_0.025": round(share_below, 4),
        "threshold": _P30_THRESHOLD,
        "p_value": p30_p_value,
        "passes": share_below >= _P30_THRESHOLD,
        "interpretation": (
            f"超过 {_P30_THRESHOLD:.0%} 的显著 p 值落在 [0, 0.025)"
            if share_below >= _P30_THRESHOLD
            else f"低于 {_P30_THRESHOLD:.0%}：证据价值弱于下限"
        ),
    }
    payload["p90_test"] = {
        "share_below_0.025": round(share_below, 4),
        "threshold": _P90_THRESHOLD,
        "p_value": p90_p_value,
        "passes": share_below >= _P90_THRESHOLD,
        "interpretation": (
            f"超过 {_P90_THRESHOLD:.0%} 的显著 p 值落在 [0, 0.025)：强证据价值"
            if share_below >= _P90_THRESHOLD
            else f"低于 {_P90_THRESHOLD:.0%}：未达强证据阈值"
        ),
    }
    reasons: list[str] = []
    if p_right_skew <= _ALPHA:
        reasons.append(
            f"右偏检验通过（p={p_right_skew:.4g}）：显著 p 值向 0 偏，"
            "可见结果集具有证据价值"
        )
    else:
        reasons.append(
            f"右偏检验未通过（p={p_right_skew:.4g}）：不存在足够证据价值"
        )
    if p_flatness <= _ALPHA:
        reasons.append(
            f"平坦检验通过（p={p_flatness:.4g}）：存在拍扁/选择性汇报"
            "证据，显著结果可能被选择性汇报"
        )
    else:
        reasons.append(
            f"平坦检验未通过（p={p_flatness:.4g}）：无拍扁证据"
        )
    if share_below >= _P90_THRESHOLD:
        payload["verdict"] = "strong_evidential_value"
    elif share_below >= _P30_THRESHOLD and p_right_skew <= _ALPHA:
        payload["verdict"] = "evidential_value"
    elif p_flatness <= _ALPHA:
        payload["verdict"] = "flat_or_p_hacked"
    else:
        payload["verdict"] = "no_evidential_value"
    payload["reasons"] = reasons
    return payload


def _z_curve_tests(
    p_values: Sequence[float],
) -> dict[str, Any] | None:
    """基于 z 统计量的 p-curve（右偏/平坦），对极小 p 值更稳健。"""
    z_values: list[float] = []
    for p in p_values:
        z = _z_from_p(p)
        if z is not None:
            z_values.append(z)
    n = len(z_values)
    if n < _MIN_PCURVE_N:
        return None
    # z > 1.96 对应 p < 0.05（双侧）；z 曲线右偏即 z 分布向大值偏。
    z_below_edge = _z_from_p(_PCURVE_BIN_EDGE)  # ≈ 1.96
    if z_below_edge is None:
        return None
    # 这里的 z>1.96 与 p<0.05 对应；把 [0,0.025) 的 p 换成 z>1.96？不对：
    # p∈[0,0.025) ↔ z>2.24，p∈[0.025,0.05) ↔ z∈(1.96,2.24]。改用 z 阈值 2.24。
    z_0_025 = _z_from_p(_PCURVE_BIN_EDGE)
    z_0_05 = _z_from_p(_PCURVE_UPPER)
    if z_0_025 is None or z_0_05 is None:
        return None
    n_beyond_0_025 = sum(1 for z in z_values if z > z_0_025)
    n_between = n - n_beyond_0_025
    p_right_skew_z = _binomial_tail_probability(
        n_beyond_0_025, n, _BINOMIAL_NULL_P
    )
    p_flatness_z = _binomial_lower_tail_probability(
        n_beyond_0_025, n, _BINOMIAL_NULL_P
    )
    share = n_beyond_0_025 / n
    return {
        "n_significant": n,
        "z_0.025": round(z_0_025, 4),
        "z_0.05": round(z_0_05, 4),
        "n_z_above_0.025_threshold": n_beyond_0_025,
        "n_z_between_0.025_and_0.05": n_between,
        "share_z_above_0.025": round(share, 4),
        "right_skew_test_p_value": p_right_skew_z,
        "flatness_test_p_value": p_flatness_z,
        "right_skew_significant": p_right_skew_z <= _ALPHA,
        "flatness_significant": p_flatness_z <= _ALPHA,
    }


def validate_pcurve_options(
    *,
    alpha: float = _ALPHA,
) -> str | None:
    """校验 p-curve 分析选项；非法时返回错误信息。"""
    alpha_value = as_finite_float(alpha)
    if alpha_value is None or not 0.0 < alpha_value < 1.0:
        return (
            f"--p-curve-alpha 必须落在 (0, 1)（当前 {alpha!r}）"
        )
    return None


def run_pcurve_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    metric: str | None = None,
    use_holm_corrected: bool = False,
) -> dict[str, Any]:
    """对全部对比做 p-curve 分析。

    从每个对比记录读取 p 值（优先 ``p_value_holm``，回退 ``p_value``）；
    只保留统计显著（p < 0.05）的检验构建 p-curve。混杂对比与缺 p 值
    的对比显式记录在 ``skipped`` 里，不静默丢弃。

    参数：
    - ``contrasts``：``--compare`` 的对比记录；
    - ``metric``：所属指标名（仅用于标记）；
    - ``use_holm_corrected``：是否优先使用 Holm 校正后的 p 值（若为 False，
      用名义 p 值，这与大多数 p-curve 实践一致；开启后可评估多重比较
      校正后的证据价值）。

    返回结构含 ``pcurve_tests``、``z_curve_tests``、``verdict``、
    ``reasons``、``skipped``、``n_contrasts``、``n_significant``、
    ``available``。
    """
    payload: dict[str, Any] = {
        "schema": PCURVE_SCHEMA,
        "available": False,
        "reason": None,
        "metric": metric,
        "alpha": _ALPHA,
        "use_holm_corrected": bool(use_holm_corrected),
        "n_contrasts": 0,
        "n_significant": 0,
        "n_skipped": 0,
        "entries": [],
        "skipped": [],
        "pcurve_tests": None,
        "z_curve_tests": None,
        "verdict": "not_evaluable",
        "reasons": [],
        "note": (
            "p-curve 是描述性证据价值评估：只对已报告的显著结果建立分"
            "布，不进入 Holm 家族、不改变任何显著性/等价性判定；"
            "显著 p 值少于 4 个时不可判读。未报告的零结果不可见，"
            "p-curve 无法直接估计文件柜效应大小。"
        ),
    }
    records = [contrast for contrast in contrasts if isinstance(contrast, Mapping)]
    payload["n_contrasts"] = len(records)
    if not records:
        payload["reason"] = "没有可分析的对比"
        return payload
    p_key = "p_value_holm" if use_holm_corrected else "p_value"
    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    significant_p_values: list[float] = []
    for contrast in records:
        label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
        if contrast.get("confounded"):
            skipped.append(
                {"label": label, "reason": "混杂对比不参与 p-curve"}
            )
            continue
        p_value = as_finite_float(contrast.get(p_key))
        if p_value is None:
            p_value = as_finite_float(contrast.get("p_value"))
            source = "p_value_fallback"
        else:
            source = p_key
        if p_value is None:
            skipped.append(
                {"label": label, "reason": "缺少 p 值"}
            )
            continue
        significant = p_value < _PCURVE_UPPER
        entry: dict[str, Any] = {
            "label": label,
            "baseline": contrast.get("baseline"),
            "variant": contrast.get("variant"),
            "factor": contrast.get("factor"),
            "p_value": p_value,
            "p_source": source,
            "significant": significant,
            "in_pcurve": significant,
        }
        entries.append(entry)
        if significant:
            significant_p_values.append(p_value)
            payload["n_significant"] += 1
    payload["entries"] = entries
    payload["skipped"] = skipped
    payload["n_skipped"] = len(skipped)
    pcurve = _pcurve_tests(significant_p_values)
    payload["pcurve_tests"] = pcurve
    z_curve = _z_curve_tests(significant_p_values)
    payload["z_curve_tests"] = z_curve
    # 综合裁决：优先 p-curve，z-curve 作佐证。
    verdict = pcurve.get("verdict", "not_evaluable")
    if z_curve is not None:
        if verdict == "evidential_value" and not z_curve[
            "right_skew_significant"
        ]:
            verdict = "weak_evidential_value"
        elif verdict == "no_evidential_value" and z_curve[
            "right_skew_significant"
        ]:
            verdict = "mixed_evidence"
    payload["verdict"] = verdict
    reasons = list(pcurve.get("reasons", []))
    if z_curve is not None:
        reasons.append(
            f"z-curve 右偏检验 p={z_curve['right_skew_test_p_value']:.4g}"
            + (
                "（通过）"
                if z_curve["right_skew_significant"]
                else "（未通过）"
            )
        )
    payload["reasons"] = reasons
    payload["available"] = pcurve["n_significant"] >= _MIN_PCURVE_N
    if not payload["available"]:
        payload["reason"] = (
            f"统计显著 p 值不足（{payload['n_significant']} < {_MIN_PCURVE_N}）："
            "p-curve 需要至少 4 个显著结果才能判读"
        )
    return payload


def format_pcurve_summary(report: Mapping[str, Any]) -> list[str]:
    """把 p-curve 分析渲染成终端可打印的多行文本。"""
    lines = [
        f"[p-curve] p-curve 证据价值评估（α={report.get('alpha')}，"
        f"{report.get('n_significant')}/{report.get('n_contrasts')} 个对比显著，"
        f"p 取自 {'Holm 校正' if report.get('use_holm_corrected') else '名义'} 值）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
        return lines
    pcurve = report.get("pcurve_tests") or {}
    lines.append(f"  综合裁决：{pcurve.get('verdict')}")
    rs = pcurve.get("right_skew_test") or {}
    lines.append(
        f"  右偏检验：p={_format_number(rs.get('p_value'))}，"
        f"p<0.025 占比={_format_number(rs.get('share_below_0.025'), '.0%', 1.0)} "
        f"({rs.get('n_below_0.025')}/{rs.get('n_significant') if rs.get('n_significant') is not None else pcurve.get('n_significant')})"
        + (" → 通过" if rs.get("significant") else " → 未通过")
    )
    ft = pcurve.get("flatness_test") or {}
    lines.append(
        f"  平坦检验：p={_format_number(ft.get('p_value'))}，"
        + (" → 有拍扁证据" if ft.get("significant") else " → 无拍扁证据")
    )
    p30 = pcurve.get("p30_test") or {}
    lines.append(
        f"  30% 检验：p<0.025 占比={_format_number(p30.get('share_below_0.025'), '.0%', 1.0)}"
        + (
            f"（≥{_format_number(p30.get('threshold'), '.0%', 1.0)}，通过）"
            if p30.get("passes")
            else f"（<{_format_number(p30.get('threshold'), '.0%', 1.0)}，未通过）"
        )
    )
    p90 = pcurve.get("p90_test") or {}
    lines.append(
        f"  90% 检验：p<0.025 占比={_format_number(p90.get('share_below_0.025'), '.0%', 1.0)}"
        + (
            f"（≥{_format_number(p90.get('threshold'), '.0%', 1.0)}，强证据）"
            if p90.get("passes")
            else f"（<{_format_number(p90.get('threshold'), '.0%', 1.0)}，非强证据）"
        )
    )
    zc = report.get("z_curve_tests")
    if zc:
        lines.append(
            f"  z-curve 右偏：p={_format_number(zc.get('right_skew_test_p_value'))}，"
            + ("通过" if zc.get("right_skew_significant") else "未通过")
        )
    lines.extend(f"  {reason}" for reason in report.get("reasons", []))
    lines.append(f"  说明：{report.get('note')}")
    return lines
