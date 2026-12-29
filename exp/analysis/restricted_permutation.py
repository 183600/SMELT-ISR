r"""种子区组内的受限置换零分布（配对符号翻转）。

``part_054`` 的全局标签置换把所有运行值 pool 后整体重排。在随机化
区组设计（同一 seed 跨臂成对）下，**种子效应**会在重排中被拆散：
可交换性假设在「运行」这一层级并不成立，置换 p 值会失真——臂间
差异里混着种子间差异，pool 后的重排把两者都当成了可交换的标签。

本模块给出保留区组结构的替代零分布：对每个共同 seed 的配对差值
做符号翻转（H0 下差值分布关于 0 对称）：

- 统计量：配对差值均值 T = mean(d_s)；
- 零分布：ε_s ∈ {±1} 均匀翻转，T(ε·d)；
- n ≤ 16 时精确枚举 2^n 个翻转模式（无随机数，逐位可复现）；
  n > 16 时种子化蒙特卡洛（局部 ``random.Random`` 实例，不触碰
  全局 RNG 状态——续跑/检查点依赖全局状态存档）；
- p 值按保守约定：精确口径 P = #{|T(ε·d)| ≥ |T_obs|} / 2^n（恒等
  翻转必然计入，p ≥ 1/2^n）；蒙特卡洛口径 (k+1)/(R+1)。

与 ``part_023`` 的配对符号翻转检验同口径；差异在于本模块直接从
运行记录行构造配对（跨对比批量），供 ``run_negative_controls``
与全局置换零分布并列报告。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence

RESTRICTED_PERMUTATION_SCHEMA = "smelt-isr/restricted-permutation/v1"

#: 精确枚举的最大配对数（2^16 = 65536 个翻转模式）。
MAX_EXACT_PAIRS = 16

_MIN_PAIRS = 2


def _resolve_arm(label: Any, modes: Sequence[str]) -> str | None:
    """把对比记录里的臂标签解析成运行行的 ``mode`` 值。

    约定（与 ``--compare`` 的行生成一致）：标签形如 ``mode=smelt``
    时取 ``=`` 右侧；无法解析或不在可用 mode 里时返回 ``None``。
    """
    if label is None:
        return None
    text = str(label)
    if text in modes:
        return text
    if "=" in text:
        candidate = text.split("=", 1)[1].strip()
        if candidate in modes:
            return candidate
    return None


def _parse_arm_spec(label: Any) -> dict[str, str] | None:
    """把臂标签解析成 ``{因子名: 值文本}``（至少包含 ``mode``）。

    ``--compare`` 的单元标签是全部变化因子的 ``name=value`` 对，用
    ``", "`` 连接（如 ``mode=A, balance_coef=0.01``）。只取第一个
    ``=`` 之后的内容会得到 ``A, balance_coef=0.01``，映射不到任何
    mode：多因子设计下受限置换对全部对比都「不可用」，而负对照
    报告又要求以它为准。
    """
    if label is None:
        return None
    text = str(label).strip()
    if "=" not in text:
        return {"mode": text}
    spec: dict[str, str] = {}
    for part in text.split(", "):
        key, separator, value = part.partition("=")
        if not separator:
            continue
        spec[key.strip()] = value.strip()
    if "mode" not in spec:
        return None
    return spec


def _row_matches_spec(row: Mapping[str, Any], spec: Mapping[str, str]) -> bool:
    """运行行是否满足标签里的全部因子取值（与标签生成同一格式化口径）。"""
    from exp._helpers import _format_factor_value, _row_factor_value

    for name, expected in spec.items():
        if _format_factor_value(_row_factor_value(row, name)) != expected:
            return False
    return True


def _paired_deltas(
    rows: Sequence[Mapping[str, Any]],
    baseline_spec: Mapping[str, str],
    variant_spec: Mapping[str, str],
    metric: str,
) -> tuple[list[float], list[str], dict[str, int]]:
    """按共同 seed 配对两个臂，返回 (差值列表, 种子列表, 诊断)。

    臂由标签里的全部因子确定：同一 mode 下 balance 等其它因子不同
    的运行属于不同实验单元，不能混在一起取均值。
    """
    by_arm_seed: dict[tuple[str, int], list[float]] = {}
    seen_rows = 0
    for row in rows:
        seed = row.get("seed")
        value = as_finite_float(row.get(metric))
        if seed is None or value is None:
            continue
        if _row_matches_spec(row, baseline_spec):
            arm = "baseline"
        elif _row_matches_spec(row, variant_spec):
            arm = "variant"
        else:
            continue
        seen_rows += 1
        key = (arm, int(seed))
        by_arm_seed.setdefault(key, []).append(value)
    diagnostics = {
        "rows_with_metric": seen_rows,
        "baseline_cells": sum(1 for key in by_arm_seed if key[0] == "baseline"),
        "variant_cells": sum(1 for key in by_arm_seed if key[0] == "variant"),
    }
    baseline_seeds = {seed for arm, seed in by_arm_seed if arm == "baseline"}
    variant_seeds = {seed for arm, seed in by_arm_seed if arm == "variant"}
    common = sorted(baseline_seeds & variant_seeds)
    deltas: list[float] = []
    seeds: list[str] = []
    for seed in common:
        baseline_values = by_arm_seed[("baseline", seed)]
        variant_values = by_arm_seed[("variant", seed)]
        # 同一单元同一 seed 有重复运行时取均值，保持配对结构不变。
        baseline_mean = math.fsum(baseline_values) / len(baseline_values)
        variant_mean = math.fsum(variant_values) / len(variant_values)
        deltas.append(variant_mean - baseline_mean)
        seeds.append(str(seed))
    return deltas, seeds, diagnostics


def _exact_sign_flip_p_value(deltas: Sequence[float]) -> tuple[float, int]:
    """精确枚举 2^n 个翻转模式的两侧 p 值（无随机数）。"""
    n = len(deltas)
    total = 1 << n
    # p 值对整体尺度不变：按 2 的整数次幂缩放（frexp/ldexp，只改
    # 指数不改尾数，无额外舍入）后再比较，避免大数求和溢出与极小
    # 量级下溢。每个翻转模式的统计量与观测统计量都用 math.fsum
    # 求和；容差只覆盖 fsum 末位舍入（见 _sign_flip_tolerance），
    # 不再用 Σ|差值| 做尺度——正负大幅抵消时它比观测值大十几个
    # 数量级，会把真实小残差判成并列并把 p 值抬成 1。
    scaled = _scale_deltas(deltas)
    observed = abs(math.fsum(scaled))
    tolerance = _sign_flip_tolerance(scaled, observed)
    count = 0
    for pattern in range(total):
        statistic = math.fsum(
            -delta if pattern >> index & 1 else delta for index, delta in enumerate(scaled)
        )
        if abs(statistic) >= observed - tolerance:
            count += 1
    return count / total, total


def _scale_deltas(deltas: Sequence[float]) -> list[float]:
    """按 2 的整数次幂缩放差值；全零/非有限时保持原值。"""
    scaled, _exponent = _scale_deltas_with_exponent(deltas)
    return scaled


def _scale_deltas_with_exponent(deltas: Sequence[float]) -> tuple[list[float], int]:
    """按 2 的整数次幂缩放差值，并返回还原原始尺度所需的指数。"""
    max_abs = max((abs(delta) for delta in deltas), default=0.0)
    if not (max_abs > 0.0 and math.isfinite(max_abs)):
        return list(deltas), 0
    exponent = math.frexp(max_abs)[1]
    return [math.ldexp(delta, -exponent) for delta in deltas], exponent


def _sign_flip_tolerance(scaled: Sequence[float], observed: float) -> float:
    """翻转统计量比较容差：只覆盖 ``math.fsum`` 的末位舍入。

    全部模式统计量与观测值都用 ``math.fsum`` 正确舍入，且缩放
    是 2 的幂、不引入舍入误差；因此只需按观测和的 ulp 留出
    末位比较余量。不能再用 ``Σ|scaled|`` 做尺度：正负大幅抵消时
    观测和可能只有 1e-16，而 Σ|差值| 仍接近 n，1e-12×Σ|差值|
    会把所有翻转模式都算成达到观测值（p 值错误地等于 1）。
    """
    if not (observed > 0.0 and math.isfinite(observed)):
        return 0.0
    return 8.0 * math.ulp(observed)


def _monte_carlo_sign_flip_p_value(
    deltas: Sequence[float],
    n_permutations: int,
    seed: int,
) -> tuple[float, int]:
    """种子化蒙特卡洛符号翻转 p 值（保守 (k+1)/(R+1) 约定）。"""
    n = len(deltas)
    scaled = _scale_deltas(deltas)
    observed = abs(math.fsum(scaled))
    tolerance = _sign_flip_tolerance(scaled, observed)
    rng = random.Random(int(seed))
    count = 0
    for _ in range(int(n_permutations)):
        bits = rng.getrandbits(n)
        statistic = math.fsum(
            -delta if bits >> index & 1 else delta for index, delta in enumerate(scaled)
        )
        if abs(statistic) >= observed - tolerance:
            count += 1
    return (count + 1) / (int(n_permutations) + 1), int(n_permutations)


def paired_sign_flip_null(
    rows: Sequence[Mapping[str, Any]],
    contrasts: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    n_permutations: int = 1000,
    seed: int = 20261129,
    max_exact_pairs: int = MAX_EXACT_PAIRS,
) -> dict[str, Any]:
    """对所有可配对对比做种子区组内的受限置换（配对符号翻转）。

    返回逐对比条目与聚合结果；没有任何对比能配出 ≥ 2 个共同 seed
    时 ``available=False`` 并给出原因，不抛异常（负对照不可用本身
    是需要报告的方法学信息）。
    """
    payload: dict[str, Any] = {
        "schema": RESTRICTED_PERMUTATION_SCHEMA,
        "available": False,
        "reason": None,
        "method": "paired_sign_flip_within_seed_block",
        "metric": metric,
        "n_permutations": int(n_permutations),
        "max_exact_pairs": int(max_exact_pairs),
        "n_contrasts": 0,
        "entries": [],
        "unresolved": [],
        "min_p_value": None,
        "n_significant": 0,
    }
    run_rows = [as_mapping(row) for row in rows if isinstance(row, Mapping)]
    run_rows = [row for row in run_rows if row is not None]
    modes = sorted({str(row.get("mode")) for row in run_rows if row.get("mode") is not None})
    entries: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for contrast in contrasts:
        if not isinstance(contrast, Mapping):
            continue
        label = (
            f"{contrast.get('baseline')}→{contrast.get('variant')}"
            if contrast.get("baseline") is not None
            else "contrast"
        )
        baseline_spec = _parse_arm_spec(contrast.get("baseline"))
        variant_spec = _parse_arm_spec(contrast.get("variant"))
        if (
            baseline_spec is None
            or variant_spec is None
            or baseline_spec.get("mode") not in modes
            or variant_spec.get("mode") not in modes
        ):
            unresolved.append(
                {
                    "label": label,
                    "reason": (f"臂标签无法映射到运行行的 mode（可用: {modes}）"),
                }
            )
            continue
        deltas, seeds, diagnostics = _paired_deltas(run_rows, baseline_spec, variant_spec, metric)
        if len(deltas) < _MIN_PAIRS:
            unresolved.append(
                {
                    "label": label,
                    "reason": (
                        f"共同 seed 配对数不足（{len(deltas)} < "
                        f"{_MIN_PAIRS}）；baseline/variant 单元数: "
                        f"{diagnostics['baseline_cells']}/"
                        f"{diagnostics['variant_cells']}"
                    ),
                }
            )
            continue
        # 与 _exact/_monte_carlo 相同的精确 2 的幂缩放：大数值不会在
        # math.fsum(deltas) 处触发 intermediate overflow，均值还原后
        # 仍保持原始指标单位。
        scaled_deltas, scale_exponent = _scale_deltas_with_exponent(deltas)
        observed_mean = math.ldexp(
            math.fsum(scaled_deltas) / len(deltas),
            scale_exponent,
        )
        if len(deltas) <= max(2, int(max_exact_pairs)):
            p_value, n_flips = _exact_sign_flip_p_value(deltas)
            flip_mode = "exact"
        else:
            p_value, n_flips = _monte_carlo_sign_flip_p_value(deltas, n_permutations, seed)
            flip_mode = "monte_carlo"
        entries.append(
            {
                "label": label,
                "baseline": contrast.get("baseline"),
                "variant": contrast.get("variant"),
                "n_pairs": len(deltas),
                "seeds": seeds,
                "observed_mean_delta": observed_mean,
                "p_value": p_value,
                "flip_mode": flip_mode,
                "n_flips": n_flips,
            }
        )
    payload["n_contrasts"] = len(entries)
    payload["entries"] = entries
    payload["unresolved"] = unresolved
    if entries:
        payload["available"] = True
        p_values = [entry["p_value"] for entry in entries]
        payload["min_p_value"] = min(p_values)
        payload["n_significant"] = sum(1 for p in p_values if p <= 0.05)
    elif unresolved:
        payload["reason"] = "；".join(f"{item['label']}: {item['reason']}" for item in unresolved)
    else:
        payload["reason"] = "没有可用的对比记录"
    return payload


def format_paired_permutation_summary(report: Mapping[str, Any]) -> str:
    """把受限置换结果渲染成单行可打印文本。"""
    if not report.get("available"):
        return f"受限置换不可用：{report.get('reason', '未知原因')}"
    significant = int(report.get("n_significant") or 0)
    total = int(report.get("n_contrasts") or 0)
    return (
        f"种子区组受限置换（配对符号翻转）：{total} 个可配对对比，"
        f"{significant} 个 p ≤ 0.05，最小 p="
        f"{(report.get('min_p_value') or 1.0):.4g}"
    )
