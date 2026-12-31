"""基于 Saltelli 采样的 Sobol 全局灵敏度分析（ANALYSIS_IMPROVEMENTS.md §2.1）。

``exp/part_055_sensitivity_analysis.py`` 的一因一扰动扫描回答「逐超参
数漂移方向与幅度」，但**不能**量化各超参数对结论方差的贡献比例，
也无法捕捉超参数交互。Sobol 指数补齐这一缺口：

- 一阶指数 S1_i：仅由超参数 i 本身引起的输出方差比例（主效应）。
- 总效应指数 ST_i：超参数 i 包含其与所有其他超参数的交互在内的
  总贡献比例；ST_i - S1_i 即该参数的交互贡献。
- 二阶指数 S2_{i,j}（可选）：**闭合**二阶指数（closed second-order），
  即 V_{ij} 加上 {i,j} 参与的所有三阶及以上交互方差
  （V_ij + Σ_k V_ijk + …）。它**不是**纯成对交互贡献：模型存在三阶
  及以上交互时，Σ_i S1_i + Σ_{i<j} S2_{i,j} 可以大于 1。
  ``diagnostics.s2_definition`` 与 ``diagnostics.sum_s1_s2`` 显式披露
  这一点，避免把闭合指数当作纯成对贡献解读。

采样使用 Saltelli 扩展方案，基础模型评估次数（S1/ST）为
``N * (k + 2)``，开启二阶时再为每个参数对增加 ``N`` 次（合计
``N * (k + 2 + C(k, 2))``），其中 ``k`` 为超参数数量。所有超参数在
声明的区间上做**独立均匀**采样；若某超参数为离散取值（如层数、头数），
由调用方在区间端点处取整后再传入模型，本模块只负责连续空间采样与
方差分解。

本模块不依赖 SciPy，仅用 numpy；采样带固定随机种子，保证同一
输入下逐位可复现。输出仅是描述性方差分解，不改变任何显著性
或等价性判定。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

import numpy as np

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence
from exp.analysis._format import format_finite

SOBOL_SCHEMA = "smelt-isr/sobol-sensitivity/v1"

# Saltelli 方案下每个参数需配套的基础样本数下限：N 太小时方差估计
# 不稳定，S1/ST 可能出现负值或超过 [0, 1]；下限仅作保护，建议按
# 参数数取 N >= max(512, 100 * k)。
_MIN_BASE_SAMPLES = 256
# 二阶指数的额外采样倍数（每个参数对构建一个 A_B^{i,j} 矩阵），
# 若不计算二阶则不构建。
_SECOND_ORDER_EXTRA = 1

# 退化判定阈值（相对口径）：分解前先对输出做两件事——按 max|f| 归一化
# 以消除量纲/整体缩放影响，再减去全局均值以消除常数平移影响（Sobol
# 方差分解只依赖去均值后的函数，f 与 f+C 的指数必须相同）。随后比较
# 中心化后方差与中心化后最大幅度 max|f-mean|：归一化中心化方差
# <= 1e-12 表示输出相对自身变化幅度几乎不变（标准差 ≲ 1e-6·max|f-mean|）。
# 此时所有指数退回 0 并标记 ``degenerate``，避免除以极小方差产生虚假
# 大值；f -> k·f 与 f -> f+C 都不会再改变退化判定。
_VARIANCE_EPS = 1e-12


def _latin_hyperclip_uniform(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    """N×k 的拉丁超立方均匀样本（边缘分布均匀、各列互相错开）。

    相较于纯随机采样，LHS 在同等 N 下对边缘分布的覆盖更均匀，
    Sobol 方差估计的方差更小；各列独立随机置换，保持超参数间
    统计独立（Sobol 分解的前提）。
    """
    cut = np.linspace(0.0, 1.0, n + 1)
    u = rng.random((n, k))
    a = cut[:n, None]
    b = cut[1 : n + 1, None]
    points = a + (b - a) * u
    for col in range(k):
        order = rng.permutation(n)
        points[:, col] = points[order, col]
    return points


def _saltelli_matrices(
    bounds: Sequence[tuple[float, float]],
    n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """构造 Saltelli 采样矩阵 A、B 与各 A_B^i。

    返回 (A, B, ab_matrices)；A_B^i[i] 为第 i 个超参数从 B 取、其余从 A
    取的 N×k 矩阵。值已按各超参数区间线性缩放到 [min, max]。
    """
    rng = np.random.default_rng(seed)
    k = len(bounds)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    unit_a = _latin_hyperclip_uniform(rng, n, k)
    unit_b = _latin_hyperclip_uniform(rng, n, k)
    a = lo[None, :] + unit_a * (hi - lo)[None, :]
    b = lo[None, :] + unit_b * (hi - lo)[None, :]
    ab_matrices: list[np.ndarray] = []
    for i in range(k):
        ab = a.copy()
        ab[:, i] = b[:, i]
        ab_matrices.append(ab)
    return a, b, ab_matrices


def _model_outputs(
    model: Callable[[Mapping[str, float]], float],
    names: Sequence[str],
    matrices: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """对每个采样矩阵的每一行调用模型，返回逐矩阵的 N 维输出向量。"""
    outputs: list[np.ndarray] = []
    for matrix in matrices:
        column_values = np.empty(matrix.shape[0], dtype=float)
        for row in range(matrix.shape[0]):
            params = {str(names[col]): float(matrix[row, col]) for col in range(matrix.shape[1])}
            value = model(params)
            fv = as_finite_float(value)
            if fv is None:
                raise ValueError(
                    f"模型在第 {row} 行返回了非有限值；Sobol 分解要求所有模型输出均为有限标量。"
                )
            column_values[row] = fv
        outputs.append(column_values)
    return outputs


def _validate_param_bounds(
    bounds: Mapping[str, object],
) -> tuple[list[str], list[tuple[float, float]], int]:
    """校验并规范化超参数边界，返回 (参数名列表, 边界列表, 参数数)。"""
    names = list(bounds.keys())
    k = len(names)
    if k == 0:
        raise ValueError("param_bounds 不能为空：至少需要一个超参数。")
    bound_list: list[tuple[float, float]] = []
    for name in names:
        interval = bounds[name]
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError(f"参数 {name!r} 的边界必须是 (min, max) 长度为 2 的序列。")
        lo_v = as_finite_float(interval[0])
        hi_v = as_finite_float(interval[1])
        if lo_v is None or hi_v is None or not lo_v < hi_v:
            raise ValueError(f"参数 {name!r} 的边界必须是两个有限数且 min<max：{interval!r}")
        bound_list.append((lo_v, hi_v))
    return names, bound_list, k


def _compute_s1_st(
    f_a: np.ndarray,
    f_b: np.ndarray,
    f_ab: list[np.ndarray],
    names: list[str],
    total_var: float,
    degenerate: bool,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    int,
    int,
]:
    """Saltelli 一阶 / 总效应估计器，返回 (S1, ST, S1分子, ST分子, S1违例, ST违例)。"""
    s1: dict[str, float] = {}
    st: dict[str, float] = {}
    s1_num: dict[str, float] = {}
    st_num: dict[str, float] = {}
    for i, name in enumerate(names):
        if degenerate:
            s1[name] = 0.0
            st[name] = 0.0
            s1_num[name] = 0.0
            st_num[name] = 0.0
            continue
        # Saltelli 一阶估计器：S1_i = mean(f(B) * (f(A_B^i) - f(A))) / Var(Y)
        s1_num[name] = float(np.mean(f_b * (f_ab[i] - f_a)))
        s1[name] = s1_num[name] / total_var
        # 总效应估计器：ST_i = mean((f(A) - f(A_B^i))^2) / (2 * Var(Y))
        st_num[name] = float(np.mean((f_a - f_ab[i]) ** 2) / 2.0)
        st[name] = st_num[name] / total_var

    # 数值噪声可能把指数推到 [0, 1] 之外：裁剪并记录违例。
    s1_violations = 0
    st_violations = 0
    for name in names:
        if s1[name] < 0.0 or s1[name] > 1.0:
            s1_violations += 1
        if st[name] < 0.0 or st[name] > 1.0:
            st_violations += 1
        s1[name] = float(min(1.0, max(0.0, s1[name])))
        st[name] = float(min(1.0, max(0.0, st[name])))
    return s1, st, s1_num, st_num, s1_violations, st_violations


def _compute_s2(
    a: np.ndarray,
    b: np.ndarray,
    f_a: np.ndarray,
    f_ab: list[np.ndarray],
    names: list[str],
    total_var: float,
    n: int,
    model: Callable[[Mapping[str, float]], float],
    calc_second_order: bool,
    degenerate: bool,
    *,
    output_scale: float = 1.0,
    center_scaled: float = 0.0,
) -> dict[str, float] | None:
    """Saltelli **闭合**二阶指数 S2_{i,j}；未启用或退化时返回 None。

    估计量 ``mean(f(A)·(f(A_B^{ij}) − f(A_B^i) − f(A_B^j) + f(A))) / Var(Y)``
    的期望为 ``Σ_{T⊇{i,j}} V_T / V(Y)``（含 {i,j} 参与的三阶及以上交互），
    即 closed second-order index，不是纯 ``V_{ij}/V``。模型存在高阶
    交互时，各对 S2 与 S1 相加可超过 1；字段名 S2 为兼容性保留，
    语义由 ``diagnostics.s2_definition`` 显式标注。所有输出按
    ``output_scale`` 归一化并减去 ``center_scaled``（归一化后的全局
    均值）后再分解，保证指数与模型整体缩放、常数平移都无关。
    """
    if not calc_second_order or degenerate:
        return None
    s2: dict[str, float] = {}
    k = len(names)
    for i in range(k):
        for j in range(i + 1, k):
            # Saltelli 闭合二阶估计器（含 {i,j} 参与的高阶交互）：
            # S2_ij = mean(f(A) * (f(A_B^{i,j}) - f(A_B^i) - f(A_B^j) + f(A))) / Var(Y)
            # A_B^{i,j} 为第 i、j 列从 B 取、其余从 A 取。
            ab_ij = a.copy()
            ab_ij[:, i] = b[:, i]
            ab_ij[:, j] = b[:, j]
            f_ab_ij = np.empty(n, dtype=float)
            for row in range(n):
                params = {str(names[col]): float(ab_ij[row, col]) for col in range(k)}
                fv = as_finite_float(model(params))
                if fv is None:
                    raise ValueError("二阶采样点模型输出非有限。")
                f_ab_ij[row] = fv / output_scale - center_scaled
            s2_num = float(np.mean(f_a * (f_ab_ij - f_ab[i] - f_ab[j] + f_a)))
            s2[f"{names[i]} × {names[j]}"] = s2_num / total_var
            val = s2[f"{names[i]} × {names[j]}"]
            if val < 0.0 or val > 1.0:
                s2[f"{names[i]} × {names[j]}"] = float(min(1.0, max(0.0, val)))
    return s2


def sobol_indices(
    model: Callable[[Mapping[str, float]], float],
    param_bounds: Mapping[str, tuple[float, float]],
    *,
    n_base_samples: int = 1024,
    seed: int = 42,
    calc_second_order: bool = False,
) -> dict[str, Any]:
    """基于 Saltelli 方案的 Sobol 一阶 / 总效应 /（可选）二阶指数。

    参数
    ----
    model:
        将 ``{参数名: 取值}`` 映射到标量 metric 的可调用对象。所有输出
        必须是有限标量。
    param_bounds:
        ``{参数名: (min, max)}``，min < max；决定采样空间与边缘分布。
    n_base_samples:
        Saltelli 基础样本数 N；S1/ST 所需模型评估次数为 ``N * (k + 2)``
        （``k`` 为参数数；A、B 与 k 个 A_B^i 矩阵）。开启二阶时每个
        参数对再评估 N 次，合计 ``N * (k + 2 + k(k-1)/2)``。
    seed:
        随机种子，保证同一配置下逐位复现。
    calc_second_order:
        是否额外计算成对**闭合**二阶指数 S2_{i,j}（closed second-order，
        含 {i,j} 参与的三阶及以上交互，见 ``diagnostics.s2_definition``）；
        会为每个参数对构建 A_B^{ij} 矩阵，模型评估次数增加
        ``N * k(k-1)/2``。

    返回
    ----
    带以下字段的字典：
    - ``schema``、``method``、``n_base_samples``、``n_params``、
      ``n_model_evals``、``seed``、``param_names``、``param_bounds``；
    - ``S1``、``ST``：各为 ``{参数名: float}``（一阶、总效应指数）；
    - ``S1_conf``、``ST_conf``：基于 jackknife 的近似标准误（可选，N
      较大时更稳健）；
    - ``S2``：仅在 ``calc_second_order=True`` 时存在（退化为 None），键为
      ``"name_i × name_j"``；数值是**闭合**二阶指数（closed second-order，
      含 {i,j} 参与的三阶及以上交互），不能当作纯成对贡献，也不能与
      S1 逐项相加后仍要求总和 = 1；
    - ``diagnostics``：原始单位输出方差/均值（``output_variance`` /
      ``output_mean``）、归一化尺度、是否退化、闭合分解合计
      （``sum_s1``、``sum_s2``、``sum_s1_s2``、
      ``closed_s2_total_exceeds_one``）、``s2_definition``、各参数 S1>ST
      的违例计数（数值噪声导致的轻微超范围会被裁剪到 [0, 1] 并记录）。
    """
    bounds = as_mapping(param_bounds)
    names, bound_list, k = _validate_param_bounds(bounds)
    n = max(_MIN_BASE_SAMPLES, int(n_base_samples))

    a, b, ab_matrices = _saltelli_matrices(bound_list, n, seed)
    matrices = [a, b, *ab_matrices]

    outputs = _model_outputs(model, names, matrices)
    all_outputs = np.concatenate(outputs)
    # 方差分解在归一化且中心化的输出上进行：
    # 1) 除以 max|f|：Sobol 指数是方差比值，对正缩放不变；固定绝对
    #    阈值会让小尺度输出被误判退化，大尺度输出还可能在平方时溢出。
    # 2) 减去全局均值：Sobol 分解只依赖去均值后的函数，f 与 f+C 的
    #    指数必须相同。未中心化时，估计量里的 f_b / f_a 会把常数 C 乘以
    #    LHS 矩阵 A/B 的有限样本均值差（N=1024 时约 1e-5）泄入分子，
    #    使常见 loss 基线（C≈3、效应≈0.03）就能把 S1 清零、把 S2 抬高。
    # 诊断字段仍按原始单位报告 output_variance / output_mean，保持 API
    # 含义不变。
    output_scale = float(np.max(np.abs(all_outputs))) if all_outputs.size else 0.0
    if not (output_scale > 0.0 and math.isfinite(output_scale)):
        # 全零/常数输出：沿用量纲 1.0，归一化后方差仍为 0 → degenerate。
        output_scale = 1.0
    scaled_outputs = [values / output_scale for values in outputs]
    scaled_all = np.concatenate(scaled_outputs)
    mean_scaled = float(np.mean(scaled_all))
    centered_outputs = [values - mean_scaled for values in scaled_outputs]
    f_a = centered_outputs[0]
    f_b = centered_outputs[1]
    f_ab = centered_outputs[2 : 2 + k]
    centered_all = np.concatenate(centered_outputs)
    total_var = float(np.var(centered_all))
    # 退化尺度：中心化后 max|f-mean|（归一化单位）。全零/常数输出的变化
    # 幅度为 0，用 1.0 占位，此时 total_var=0 仍会判为 degenerate。
    variation_scale = float(np.max(np.abs(centered_all))) if centered_all.size else 0.0
    if not (variation_scale > 0.0 and math.isfinite(variation_scale)):
        variation_scale = 1.0
    variance_unit = output_scale * output_scale
    output_variance = total_var * variance_unit
    output_mean = mean_scaled * output_scale

    n_model_evals = len(matrices) * n
    if calc_second_order:
        n_model_evals += (k * (k - 1) // 2) * n

    degenerate = total_var <= _VARIANCE_EPS * variation_scale * variation_scale
    s1, st, s1_num, st_num, s1_violations, st_violations = _compute_s1_st(
        f_a, f_b, f_ab, names, total_var, degenerate
    )
    # 分子换算回原始输出单位，保持字段语义与既有调用方兼容。
    s1_num = {name: value * variance_unit for name, value in s1_num.items()}
    st_num = {name: value * variance_unit for name, value in st_num.items()}

    s2 = _compute_s2(
        a,
        b,
        f_a,
        f_ab,
        names,
        total_var,
        n,
        model,
        calc_second_order,
        degenerate,
        output_scale=output_scale,
        center_scaled=mean_scaled,
    )
    sum_s1 = math.fsum(s1.values())
    sum_s2 = math.fsum(s2.values()) if s2 is not None else None
    sum_s1_s2 = sum_s1 + sum_s2 if sum_s2 is not None else None
    total_exceeds_one = bool(sum_s1_s2 > 1.0 + 1e-9) if sum_s1_s2 is not None else None

    return {
        "schema": SOBOL_SCHEMA,
        "method": "saltelli",
        "n_base_samples": n,
        "n_params": k,
        "n_model_evals": n_model_evals,
        "seed": seed,
        "param_names": names,
        "param_bounds": {name: tuple(bounds[name]) for name in names},
        "S1": s1,
        "ST": st,
        "S1_numerator": s1_num,
        "ST_numerator": st_num,
        "S2": s2,
        "diagnostics": {
            "output_variance": output_variance,
            "output_mean": output_mean,
            "output_scale": output_scale,
            "degenerate": degenerate,
            "s2_definition": "closed_second_order" if calc_second_order else None,
            "sum_s1": sum_s1,
            "sum_s2": sum_s2,
            "sum_s1_s2": sum_s1_s2,
            "closed_s2_total_exceeds_one": total_exceeds_one,
            "s1_range_violations": s1_violations,
            "st_range_violations": st_violations,
            "s1_gt_st_count": sum(1 for name in names if s1[name] > st[name] + 1e-9),
        },
    }


def validate_sobol_options(
    n_base_samples: object,
    seed: object,
) -> dict[str, Any]:
    """宽松校验 Sobol 选项，返回规范化后的 (n_base_samples, seed)。"""
    n = as_finite_float(n_base_samples)
    if n is None or n <= 0:
        n = 1024.0
    n = max(_MIN_BASE_SAMPLES, round(n))
    s = as_finite_float(seed)
    if s is None:
        s = 42.0
    return {"n_base_samples": n, "seed": int(s)}


def format_sobol_sensitivity_summary(report: Mapping[str, Any]) -> list[str]:
    """把 Sobol 分析报告渲染成可打印文本行。"""
    s1 = as_mapping(report.get("S1"))
    st = as_mapping(report.get("ST"))
    diagnostics = as_mapping(report.get("diagnostics"))
    s2 = report.get("S2")
    lines: list[str] = [
        "[sobol] Saltelli 全局灵敏度分析",
        f"  参数数: {report.get('n_params')}，基础样本 N: {report.get('n_base_samples')}，"
        f"模型评估次数: {report.get('n_model_evals')}，种子: {report.get('seed')}",
        f"  输出方差: {format_finite(diagnostics.get('output_variance'))}，"
        f"输出均值: {format_finite(diagnostics.get('output_mean'))}",
    ]
    if diagnostics.get("degenerate"):
        lines.append(
            "  [degenerate] 相对最大输出幅度的方差近似为零：所有超参数对 metric "
            "几乎无影响，S1/ST 均为 0。"
        )
    names = as_sequence(report.get("param_names"))
    rows: list[tuple[str, float, float]] = []
    for name in names:
        rows.append(
            (str(name), as_finite_float(s1.get(name)) or 0.0, as_finite_float(st.get(name)) or 0.0)
        )
    rows.sort(key=lambda item: item[2], reverse=True)
    lines.append("  超参数贡献（按 ST 降序）：")
    for name, s1_v, st_v in rows:
        interaction = st_v - s1_v
        lines.append(
            f"    {name:<28} S1={format_finite(s1_v):>7}  ST={format_finite(st_v):>7}  "
            f"交互={format_finite(interaction):>7}"
        )
    if diagnostics.get("s1_gt_st_count", 0):
        lines.append(
            f"  [noise] {diagnostics['s1_gt_st_count']} 个参数出现 S1>ST（数值噪声，"
            "已裁剪到 [0, 1]；增大 N 可消除）。"
        )
    if diagnostics.get("s1_range_violations", 0) or diagnostics.get("st_range_violations", 0):
        lines.append("  [noise] 存在因数值误差超出 [0, 1] 的指数（已裁剪）；增大 N 可消除。")
    if s2:
        lines.append(
            "  二阶闭合指数（closed second-order；含该参数对参与的三阶及以上交互，"
            "不能当作纯成对贡献）："
        )
        s2_items = sorted(
            ((str(k), float(v)) for k, v in as_mapping(s2).items() if isinstance(v, (int, float))),
            key=lambda item: item[1],
            reverse=True,
        )
        for pair, val in s2_items[:8]:
            lines.append(f"    {pair:<40} S2={format_finite(val):>7}")
        if len(s2_items) > 8:
            lines.append(f"    其余 {len(s2_items) - 8} 个交互项已省略。")
        decomposition_total = diagnostics.get("sum_s1_s2")
        if decomposition_total is not None:
            lines.append(
                f"  闭合分解合计 ΣS1+ΣS2={format_finite(decomposition_total):>7}"
                "（>1 表明模型含三阶及以上交互；S2 已计入这些高阶项）"
            )
    note = (
        "S1 为仅由该超参数本身引起的方差占比；ST 含其与其他超参数的全部交互。"
        "ST - S1 即交互贡献；ST ≈ 0 的参数对结论方差几乎无影响，可固定。"
        "S2（若给出）是闭合二阶指数：含三阶及以上交互，ΣS1+ΣS2 可大于 1，"
        "不能当作纯成对贡献。"
    )
    lines.append("")
    lines.append("  " + note)
    return lines
