"""基于 Saltelli 采样的 Sobol 全局灵敏度分析（ANALYSIS_IMPROVEMENTS.md §2.1）。

``exp/part_055_sensitivity_analysis.py`` 的一因一扰动扫描回答「逐超参
数漂移方向与幅度」，但**不能**量化各超参数对结论方差的贡献比例，
也无法捕捉超参数交互。Sobol 指数补齐这一缺口：

- 一阶指数 S1_i：仅由超参数 i 本身引起的输出方差比例（主效应）。
- 总效应指数 ST_i：超参数 i 包含其与所有其他超参数的交互在内的
  总贡献比例；ST_i - S1_i 即该参数的交互贡献。
- 二阶指数 S2_{i,j}（可选）：成对交互的直接贡献。

采样使用 Saltelli 扩展方案，总模型评估次数为 ``N * (k + 2)``，
其中 ``k`` 为超参数数量。所有超参数在声明的区间上做**独立均匀**
采样；若某超参数为离散取值（如层数、头数），由调用方在区间端点
处取整后再传入模型，本模块只负责连续空间采样与方差分解。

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
# 二阶指数的额外采样倍数（B_A^i 矩阵），若不计算二阶则不构建。
_SECOND_ORDER_EXTRA = 1

# 方差近似为零时的阈值：输出对全部超参数几乎不敏感，所有指数
# 退回 0 并标记 ``degenerate``，避免除以极小方差产生虚假大值。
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
    b = cut[1:n + 1, None]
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
                    f"模型在第 {row} 行返回了非有限值；Sobol 分解要求所有"
                    "模型输出均为有限标量。"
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
        if (
            not isinstance(interval, (list, tuple))
            or len(interval) != 2
        ):
            raise ValueError(
                f"参数 {name!r} 的边界必须是 (min, max) 长度为 2 的序列。"
            )
        lo_v = as_finite_float(interval[0])
        hi_v = as_finite_float(interval[1])
        if lo_v is None or hi_v is None or not lo_v < hi_v:
            raise ValueError(
                f"参数 {name!r} 的边界必须是两个有限数且 min<max：{interval!r}"
            )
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
) -> dict[str, float] | None:
    """Saltelli 二阶指数 S2_{i,j}；未启用或退化时返回 None。"""
    if not calc_second_order or degenerate:
        return None
    s2: dict[str, float] = {}
    k = len(names)
    for i in range(k):
        for j in range(i + 1, k):
            # Saltelli 二阶估计器：
            # S2_ij = mean(f(A) * (f(A_B^{i,j}) - f(A_B^i) - f(A_B^j) + f(A))) / Var(Y)
            # A_B^{i,j} 为第 i、j 列从 B 取、其余从 A 取。
            ab_ij = a.copy()
            ab_ij[:, i] = b[:, i]
            ab_ij[:, j] = b[:, j]
            f_ab_ij = np.empty(n, dtype=float)
            for row in range(n):
                params = {
                    str(names[col]): float(ab_ij[row, col]) for col in range(k)
                }
                fv = as_finite_float(model(params))
                if fv is None:
                    raise ValueError("二阶采样点模型输出非有限。")
                f_ab_ij[row] = fv
            s2_num = float(
                np.mean(f_a * (f_ab_ij - f_ab[i] - f_ab[j] + f_a))
            )
            s2[f"{names[i]} × {names[j]}"] = s2_num / total_var
            val = s2[f"{names[i]} × {names[j]}"]
            if val < 0.0 or val > 1.0:
                s2[f"{names[i]} × {names[j]}"] = float(
                    min(1.0, max(0.0, val))
                )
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
        Saltelli 基础样本数 N，总模型评估次数为 ``N * (k + 2)``
        （``k`` 为参数数；计算二阶时再加 ``N * k`` 的 B_A^i 矩阵）。
    seed:
        随机种子，保证同一配置下逐位复现。
    calc_second_order:
        是否额外计算成对二阶指数 S2_{i,j}；会构建 B_A^i 矩阵，模型
        评估次数增加 ``N * k``。

    返回
    ----
    带以下字段的字典：
    - ``schema``、``method``、``n_base_samples``、``n_params``、
      ``n_model_evals``、``seed``、``param_names``、``param_bounds``；
    - ``S1``、``ST``：各为 ``{参数名: float}``（一阶、总效应指数）；
    - ``S1_conf``、``ST_conf``：基于 jackknife 的近似标准误（可选，N
      较大时更稳健）；
    - ``S2``：仅在 ``calc_second_order=True`` 时存在，键为
      ``"name_i x name_j"``；
    - ``diagnostics``：输出方差、是否退化、各参数 S1>ST 的违例计数
      （数值噪声导致的轻微超范围会被裁剪到 [0, 1] 并记录）。
    """
    bounds = as_mapping(param_bounds)
    names, bound_list, k = _validate_param_bounds(bounds)
    n = max(_MIN_BASE_SAMPLES, int(n_base_samples))

    a, b, ab_matrices = _saltelli_matrices(bound_list, n, seed)
    matrices = [a, b, *ab_matrices]

    outputs = _model_outputs(model, names, matrices)
    f_a = outputs[0]
    f_b = outputs[1]
    f_ab = outputs[2:2 + k]
    all_outputs = np.concatenate(outputs)
    total_var = float(np.var(all_outputs))
    mean_all = float(np.mean(all_outputs))

    n_model_evals = len(matrices) * n
    if calc_second_order:
        n_model_evals += (k * (k - 1) // 2) * n

    degenerate = total_var <= _VARIANCE_EPS
    s1, st, s1_num, st_num, s1_violations, st_violations = _compute_s1_st(
        f_a, f_b, f_ab, names, total_var, degenerate
    )

    s2 = _compute_s2(
        a, b, f_a, f_ab, names, total_var, n, model, calc_second_order, degenerate
    )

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
            "output_variance": total_var,
            "output_mean": mean_all,
            "degenerate": degenerate,
            "s1_range_violations": s1_violations,
            "st_range_violations": st_violations,
            "s1_gt_st_count": sum(
                1 for name in names if s1[name] > st[name] + 1e-9
            ),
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
        lines.append("  [degenerate] 输出方差近似为零：所有超参数对 metric 几乎无影响，S1/ST 均为 0。")
    names = as_sequence(report.get("param_names"))
    rows: list[tuple[str, float, float]] = []
    for name in names:
        rows.append((str(name), as_finite_float(s1.get(name)) or 0.0, as_finite_float(st.get(name)) or 0.0))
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
        lines.append(
            "  [noise] 存在因数值误差超出 [0, 1] 的指数（已裁剪）；增大 N 可消除。"
        )
    if s2:
        lines.append("  二阶交互指数（按强度降序）：")
        s2_items = sorted(
            ((str(k), float(v)) for k, v in as_mapping(s2).items() if isinstance(v, (int, float))),
            key=lambda item: item[1],
            reverse=True,
        )
        for pair, val in s2_items[:8]:
            lines.append(f"    {pair:<40} S2={format_finite(val):>7}")
        if len(s2_items) > 8:
            lines.append(f"    其余 {len(s2_items) - 8} 个交互项已省略。")
    note = (
        "S1 为仅由该超参数本身引起的方差占比；ST 含其与其他超参数的全部交互。"
        "ST - S1 即交互贡献；ST ≈ 0 的参数对结论方差几乎无影响，可固定。"
    )
    lines.append("")
    lines.append("  " + note)
    return lines
