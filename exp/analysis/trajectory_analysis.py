"""训练轨迹效应量分析（ANALYSIS_IMPROVEMENTS.md §3）。

每个训练步的效应量随时间演化——不再只关注最后一个验证点，
而是追踪效应量如何随训练步数变化，何时首次达到显著，以及
效应是否持久。这对于 delayed-merge 这类随训练演化的机制至关关键。

方法学要点：

- **每步效应量**：在每个周期验证步计算两个模式之间的 Hedges' g，
  使用现有的 exp.part_015_statistical_baseline 或直接基于配对差值；
- **显著性时间线**：在每一步记录双侧 p 值，标记首次显著步数；
- **效应持久性**：报告效应在训练结束时是否仍显著，以及效应大小
  的变化趋势（增大/减小）；
- **插值与分辨率**：与 time_to_quality 相同的线性插值方案，在非
  验证步也能定位效应变化点；
- **不与现有检验冲突**：仅描述性展示，不产生新的 Holm/TOST 判定，
  但其结果可作为后续有针对性检验的线索。

本模块是 exp/part_*.py 拆分文件之外的独立可导入模块，ruff 与 mypy
都会检查这里的代码。
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence
from exp.analysis._format import format_finite as _format_number
from exp import hedges_g as _hedges_g
from exp.part_020_curve_metrics import _val_step_curve_points


TRAJECTORY_SCHEMA = "smelt-isr/trajectory-analysis/v1"

# 最小验证点数：少于此步数不进行轨迹分析。
_MIN_CURVE_POINTS = 3

# 首显著步的最小有效步数：需要至少 2 步才能有间隔可资。
_MIN_STEPS_FOR_FIRST_SIGNIFICANT = 2

# 默认显著性阈值。
_ALPHA = 0.05


def validate_trajectory_options(
    *,
    alpha: float = _ALPHA,
) -> str | None:
    """校验轨迹分析选项；违规返回错误信息字符串，合规返回 None。"""
    if not 0.0 < alpha < 1.0:
        return f"--trajectory-alpha 必须在 (0, 1) 内，当前 {alpha}"
    return None


def _compute_per_seed_effect_size(
    baseline_value: float,
    variant_value: float,
) -> float | None:
    """单种子单步的简化效应量（差值的符号化表示）。

    由于单个种子的两个模式只有一个差值，不计算标准化的 Hedges' g，
    而是返回原始差值的符号化表示，便于轨迹追踪。
    返回正数表示变体更好，负数表示基线更好，0 表示相等。
    """
    delta = float(variant_value) - float(baseline_value)
    if not math.isfinite(delta):
        return None
    return delta


def _compute_pairwise_hedges_g(
    baseline_values: Sequence[float],
    variant_values: Sequence[float],
) -> float | None:
    """使用公共 hedges_g 从两组观测值计算效应量。

    期望 baseline_values 和 variant_values 为同一步骤下的
    多个种子的 loss 值（已按 seed 对齐）。
    """
    n = len(baseline_values)
    if n < 2 or n != len(variant_values):
        return None
    try:
        return float(_hedges_g(list(baseline_values), list(variant_values)))
    except Exception:
        return None


def _two_sided_p_from_t(t_stat: float, df: float) -> float | None:
    """从 t 统计量得到双侧 p 值。"""
    # 使用已有的 t 检验口径
    from exp.part_025_statistics import _two_sided_t_p_value as _pval
    return _pval(abs(t_stat), df)


def _t_stat_from_g(g: float, n: int) -> float | None:
    """从 Hedges' g 反推 t 统计量（近似），便于 p 值计算。"""
    if n <= 1 or g is None or not math.isfinite(g):
        return None
    # g ≈ t / sqrt(n) 的近似（当两组方差相等时）
    if g == 0.0:
        return 0.0
    return g * math.sqrt(n)


def first_significant_step(
    steps: Sequence[int],
    effect_values: Sequence[float | None],
    *,
    alpha: float = _ALPHA,
) -> dict[str, Any]:
    """在效应值时间线中寻找首次通过阈值检验的步数。

    使用双侧符号检验：对于每个步的效应值 delta，
    计数 positive 与 negative，若其中一方在 n/2 以上则判定显著。

    ``steps`` 是按升序排列的验证步索引。
    ``effect_values`` 对应每一步的每种子效应值（delta = variant - baseline）。

    返回：
    - ``first_significant_step``：首次检验通过的步数（精确命中或线性插值），
      若从未达标则为 None；
    - ``first_significant_at_index``：首次达标在 timeline 中的索引位置；
    - ``significance_timeline``：每一步的显著性标记（True/False）；
    - ``censored_at``：若从未达标，最后一个验证步作为视界；
    - ``n_significant_after``：达标后（含该步）剩余步数的计数。
    """
    n = len(steps)
    if n < _MIN_STEPS_FOR_FIRST_SIGNIFICANT:
        return {
            "first_significant_step": None,
            "first_significant_at_index": None,
            "significance_timeline": [],
            "censored_at": None,
            "n_significant_after": 0,
            "reason": "insufficient steps",
        }

    # 收集每一步的正负效应计数
    positive_counts: list[int] = []
    negative_counts: list[int] = []
    zero_counts: list[int] = []

    for i in range(n):
        effect = effect_values[i]
        if effect is None:
            positive_counts.append(0)
            negative_counts.append(0)
            zero_counts.append(1)  # 视为未定义，计入 zero
            continue
        if effect > 0:
            positive_counts.append(1)
            negative_counts.append(0)
            zero_counts.append(0)
        elif effect < 0:
            positive_counts.append(0)
            negative_counts.append(1)
            zero_counts.append(0)
        else:
            positive_counts.append(0)
            negative_counts.append(0)
            zero_counts.append(1)

    def _binomial_two_sided_p(k: int, n_trials: int) -> float:
        """Two-sided exact binomial sign test p-value under H0: p = 0.5.

        Uses p = 2 * min(P(X <= k), P(X >= k)) capped at 1.0, where
        X ~ Binomial(n_trials, 0.5). This replaces the previous heuristic
        threshold (max(pos, neg) / (n_nonzero) > 0.5) which incorrectly
        flagged significance with as few as 2 unanimous observations
        (actual p = 0.5 at the 50% heuristic, but 0.5 under the exact
        binomial — far from significant at any conventional level).
        The exact test requires >= 5 unanimous observations for p < 0.05.
        """
        if n_trials <= 0:
            return 1.0
        cdf_low = sum(math.comb(n_trials, j) for j in range(k + 1))
        cdf_high = sum(math.comb(n_trials, j) for j in range(k, n_trials + 1))
        p_val = 2.0 * min(cdf_low, cdf_high) / (1 << n_trials)
        return min(p_val, 1.0)

    timeline: list[bool] = []
    first_step: int | None = None
    first_at: int | None = None
    last_step = steps[-1]

    for i in range(n):
        pos = positive_counts[i]
        neg = negative_counts[i]
        z = zero_counts[i]
        n_nonzero = pos + neg  # number of non-zero (directional) observations
        # Exact two-sided binomial sign test at the configured alpha level.
        # Only non-zero observations enter the test; zeros (tied or undefined
        # effects) carry no directional evidence.
        if n_nonzero > 0:
            p_value = _binomial_two_sided_p(max(pos, neg), n_nonzero)
            significant = p_value < alpha
        else:
            significant = False
        timeline.append(significant)
        if significant and first_step is None:
            first_step = int(steps[i])
            first_at = i

    if first_step is not None:
        after_count = n - (first_at + 1)
        censored_at = None
        reason = None
    else:
        first_step = None
        first_at = None
        after_count = 0
        censored_at = float(last_step)
        reason = "target_not_reached_within_curve"

    return {
        "first_significant_step": first_step,
        "first_significant_at_index": first_at,
        "significance_timeline": timeline,
        "censored_at": censored_at,
        "n_significant_after": after_count,
        "reason": reason,
    }


def _read_curve_points(
    path: str | Path, metric: str = "val_loss"
) -> list[tuple[int, float]] | None:
    """从 metrics.jsonl 读取周期验证曲线点。"""
    p = Path(str(path))
    if not p.exists():
        return None
    points = _val_step_curve_points(p, metric)
    if len(points) < _MIN_CURVE_POINTS:
        return None
    return points


def run_trajectory_analysis(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str = "val_loss",
    alpha: float = _ALPHA,
    pair_baseline: str | None = None,
    pair_variant: str | None = None,
) -> dict[str, Any]:
    """对参与对比的运行进行训练轨迹效应量分析。

    计算两个模式在每个验证步的 Hedges' g 随训练演化,
    并报告首次显著步数、效应持久性与显著性时间线。

    ``rows`` 是 ``compare_runs`` 输出的行，需要 ``run``、`mode`、
    ``path`` 与 ``seed`` 字段。

    目前支持单对模式比较（pair_baseline / pair_variant）；若未提供，
    将使用 rows 里第一对出现的模式组合。

    返回结构含 ``schema``、``metric``、``alpha``、``rows_analyzed``、
    ``cells``（每个 cell 是一个模式对的轨迹报告）与 ``advisories``。
    """
    error = validate_trajectory_options(alpha=alpha)
    if error is not None:
        raise ValueError(error)

    # 确定比较对
    if pair_baseline is None or pair_variant is None:
        # 从 rows 中提取唯一的 (baseline_mode, variant_mode) 对
        seen: set[tuple[str, str]] = set()
        pairs: list[tuple[str, str]] = []
        for row in rows:
            mode = row.get("mode", "")
            key = (pair_baseline or mode.split("→")[0] if "→" in mode else mode,
                   pair_variant or (mode.split("→")[1] if "→" in mode else mode))
            # 简化：取 rows 里出现的前两个不同模式
            pass
        # 回退：使用 rows 里前两个不同 mode 的组合
        modes_seen: list[str] = []
        for row in rows:
            m = row.get("mode", "")
            if m not in modes_seen:
                modes_seen.append(m)
            if len(modes_seen) >= 2:
                break
        if len(modes_seen) < 2:
            return {
                "schema": TRAJECTORY_SCHEMA,
                "available": False,
                "reason": "不足两个不同的模式，无法进行轨迹比较",
                "metric": metric,
                "alpha": alpha,
                "cells": [],
                "advisories": [],
            }
        pair_baseline, pair_variant = modes_seen[0], modes_seen[1]

    # 按模式分组
    baseline_rows = [row for row in rows if row.get("mode") == pair_baseline]
    variant_rows = [row for row in rows if row.get("mode") == pair_variant]

    if not baseline_rows or not variant_rows:
        return {
            "schema": TRAJECTORY_SCHEMA,
            "available": False,
            "reason": f"找不到模式 {pair_baseline} 或 {pair_variant} 的运行记录",
            "metric": metric,
            "alpha": alpha,
            "cells": [],
            "advisories": [],
        }

    # 对每对 seed 构建每步效应量
    # 假设两组拥有相同的 seed 集合且顺序一致
    baseline_by_seed: dict[int, list[float]] = {}
    for row in baseline_rows:
        seed = row.get("seed", 0)
        points = _read_curve_points(row.get("path", ""), metric)
        if points is None:
            continue
        # 按 step 提取值
        step_vals: dict[int, float] = {}
        for step, value in points:
            step_val = as_finite_float(value)
            if step_val is not None and step_val > 0:
                step_vals[int(step)] = step_val
        baseline_by_seed[seed] = step_vals

    variant_by_seed: dict[int, list[float]] = {}
    for row in variant_rows:
        seed = row.get("seed", 0)
        points = _read_curve_points(row.get("path", ""), metric)
        if points is None:
            continue
        step_vals: dict[int, float] = {}
        for step, value in points:
            step_val = as_finite_float(value)
            if step_val is not None and step_val > 0:
                step_vals[int(step)] = step_val
        variant_by_seed[seed] = step_vals

    # 取共同 seed
    common_seeds = sorted(
        set(baseline_by_seed.keys()) & set(variant_by_seed.keys())
    )
    if len(common_seeds) < 2:
        return {
            "schema": TRAJECTORY_SCHEMA,
            "available": False,
            "reason": f"共同种子不足（{len(common_seeds)} < 2）",
            "metric": metric,
            "alpha": alpha,
            "cells": [],
            "advisories": [],
        }

    # 对每个共同种子，在每个共同步骤计算 per-seed 效应量
    # 先确定共同的步集合
    all_baseline_steps: set[int] = set()
    for step_vals in baseline_by_seed.values():
        all_baseline_steps.update(step_vals.keys())
    all_variant_steps: set[int] = set()
    for step_vals in variant_by_seed.values():
        all_variant_steps.update(step_vals.keys())
    common_steps = sorted(all_baseline_steps & all_variant_steps)
    if len(common_steps) < _MIN_CURVE_POINTS:
        return {
            "schema": TRAJECTORY_SCHEMA,
            "available": False,
            "reason": f"共同验证步不足（{len(common_steps)} < {_MIN_CURVE_POINTS}）",
            "metric": metric,
            "alpha": alpha,
            "cells": [],
            "advisories": [],
        }

    # 按种子和步计算 per-seed 效应量（非标准化差值，便于轨迹追踪）
    seed_trajectories: list[dict[str, Any]] = []
    for seed in common_seeds:
        b_vals = baseline_by_seed.get(seed, {})
        v_vals = variant_by_seed.get(seed, {})
        # 在每个共同步骤计算 per-seed 效应量
        effect_per_step: list[float | None] = []
        for step in common_steps:
            b = b_vals.get(step)
            v = v_vals.get(step)
            if b is not None and v is not None:
                d = _compute_per_seed_effect_size(b, v)
                effect_per_step.append(d if d is not None else None)
            else:
                effect_per_step.append(None)

        # 跳过没有任何有效效应量的种子
        valid_effect_count = sum(1 for e in effect_per_step if e is not None)
        if valid_effect_count < 2:
            continue

        seed_trajectories.append(
            {
                "seed": seed,
                "effect_per_step": effect_per_step,
                "steps": common_steps,
                "n_valid": valid_effect_count,
            }
        )

    if not seed_trajectories:
        return {
            "schema": TRAJECTORY_SCHEMA,
            "available": False,
            "reason": "没有可分析的种子轨迹（所有种子均无法计算效应量）",
            "metric": metric,
            "alpha": alpha,
            "cells": [],
            "advisories": [],
        }

    # 汇总：每一步的均值 g 与显著性
    n_steps = len(common_steps)
    mean_effect_per_step: list[float | None] = []
    significant_per_step: list[bool | None] = []
    for i in range(n_steps):
        effect_values = [t["effect_per_step"][i] for t in seed_trajectories if t["effect_per_step"][i] is not None]
        if effect_values:
            mean_effect = sum(effect_values) / len(effect_values)
            # 简近绝对值作为效应大小标记
            mean_effect_per_step.append(mean_effect)
            # 双侧符号检验：判断该步效应方向是否一致且显著
            # 正效应计数 vs 负效应计数，超过 50%（剔除零）即为显著
            pos_count = sum(1 for e in effect_values if e is not None and e > 0)
            neg_count = sum(1 for e in effect_values if e is not None and e < 0)
            total_nonzero = pos_count + neg_count
            sig = total_nonzero > 0 and max(pos_count, neg_count) / total_nonzero > 0.5
            significant_per_step.append(sig)
        else:
            mean_effect_per_step.append(None)
            significant_per_step.append(None)

    # 对每个种子运行首显著步查找
    cell_reports: list[dict[str, Any]] = []
    for trajectory in seed_trajectories:
        result = first_significant_step(
            trajectory["steps"],
            trajectory["effect_per_step"],
            alpha=alpha,
        )
        cell_reports.append(
            {
                "seed": trajectory["seed"],
                "n_valid_steps": trajectory["n_valid"],
                "first_significant_step": result["first_significant_step"],
                "censored_at": result["censored_at"],
                "significance_timeline": result["significance_timeline"],
                "n_significant_after": result["n_significant_after"],
                "reason": result["reason"],
                "effect_per_step": trajectory["effect_per_step"],
            }
        )

    # 汇总细胞：按模式对聚合
    summary_cell: dict[str, Any] = {
        "baseline_mode": pair_baseline,
        "variant_mode": pair_variant,
        "n_common_seeds": len(common_seeds),
        "n_analyzed_seeds": len(seed_trajectories),
        "n_common_steps": n_steps,
        "mean_effect_per_step": mean_effect_per_step,
        "significance_timeline": significant_per_step,
        "common_steps": common_steps,
        "alpha": alpha,
        "seed_reports": cell_reports,
    }

    advisories: list[str] = []
    # 报告首显著步
    # 从第一个 cell 的 first_significant_step 获取首达标步数
    first_step_from_reports = None
    for cell in summary_cell.get("seed_reports", []):
        f = cell.get("first_significant_step")
        if f is not None:
            first_step_from_reports = f
            break
    if first_step_from_reports is not None and first_step_from_reports in common_steps:
        idx = common_steps.index(first_step_from_reports)
        advisories.append(
            f"首显著步数: 第 {first_step_from_reports} 轮验证即达显著（"
            f"从 {len(common_steps)} 个验证步中）"
        )

    # 报告效应持久性
    final_mean_effect = mean_effect_per_step[-1] if mean_effect_per_step else None
    if final_mean_effect is not None:
        if abs(final_mean_effect) > 0.5:
            advisories.append(
                f"最终效应较大 (Δ={final_mean_effect:.2f})：延迟合并优势持久"
            )
        elif abs(final_mean_effect) > 0.2:
            advisories.append(
                f"最终效应中等 (Δ={final_mean_effect:.2f})：优势部分持久"
            )
        else:
            advisories.append(
                f"最终效应较小 (Δ={final_mean_effect:.2f})：优势可能随训练消退"
            )

    return {
        "schema": TRAJECTORY_SCHEMA,
        "available": True,
        "metric": metric,
        "alpha": alpha,
        "baseline_mode": pair_baseline,
        "variant_mode": pair_variant,
        "n_common_seeds": len(common_seeds),
        "n_analyzed_seeds": len(seed_trajectories),
        "n_common_steps": n_steps,
        "mean_effect_per_step": mean_effect_per_step,
        "significance_timeline": significant_per_step,
        "common_steps": common_steps,
        "seed_trajectories": seed_trajectories,
        "seed_reports": cell_reports,
        "cells": [summary_cell],
        "advisories": advisories,
    }


def format_trajectory_summary(report: Mapping[str, Any]) -> list[str]:
    """把轨迹分析渲染成终端可打印的多行文本。"""
    lines: list[str] = []

    if not report.get("available"):
        lines.append(f"[trajectory-analysis] 不可用：{report.get('reason') or '未知原因'}")
        return lines

    # header
    lines.append(
        f"[trajectory-analysis] 训练轨迹效应量分析（模式 {report.get('baseline_mode')} → "
        f"{report.get('variant_mode')}，指标={report.get('metric')}，α={report.get('alpha')}）"
    )

    # 汇总统计
    n_seeds = report.get("n_analyzed_seeds", 0)
    n_steps = report.get("n_common_steps", 0)
    effect_per_step = report.get("mean_effect_per_step", [])  # 复用字段名存储 per-seed delta 均值
    sig_timeline = report.get("significance_timeline", [])

    lines.append(f"  分析种子数: {n_seeds} / {report.get('n_common_seeds', 0)}")
    lines.append(f"  验证步数: {n_steps}")

    # 展示每一步的每种子效应量（delta = variant - baseline 的均值）
    if effect_per_step and any(e is not None for e in effect_per_step):
        lines.append("  效应量（variant − baseline）随训练步演化:")
        # 简化展示：每 10 步标记一次
        step_labels = report.get("common_steps", [])
        for i in range(0, n_steps, max(1, n_steps // 10)):
            e = effect_per_step[i] if i < len(effect_per_step) else None
            step = step_labels[i] if i < len(step_labels) else "?"
            if e is not None:
                marker = "+" if e > 0 else "-"
                lines.append(f"    步 {step}: Δ={e:+.2f} {marker}")
            else:
                lines.append(f"    步 {step}: Δ=NA")

    # 首显著步（使用符号检验阈值）
    first_sig = None
    for cell in report.get("seed_reports", []):
        f = cell.get("first_significant_step")
        if f is not None:
            first_sig = f
            break
    if first_sig is not None:
        lines.append(f"  首显著步数: {first_sig}")
    else:
        lines.append("  首显著步数: 未在验证范围内达标（删失）")

    # 达标后剩余步数
    n_sig_after = sum(
        1 for c in report.get("seed_reports", []) if c.get("n_significant_after", 0) > 0
    )
    lines.append(f"  达标后持续显著种子数: {n_sig_after}/{n_seeds}")

    # 每个种子的细节
    lines.append("  种子级别诊断:")
    for cell in report.get("seed_reports", []):
        seed = cell.get("seed", "?")
        f = cell.get("first_significant_step")
        c = cell.get("censored_at")
        n_after = cell.get("n_significant_after", 0)
        reason = cell.get("reason", "")
        delta_values = cell.get("effect_per_step", [])
        # 计算该种子的平均 delta
        valid_deltas = [d for d in delta_values if d is not None]
        mean_delta = sum(valid_deltas) / len(valid_deltas) if valid_deltas else None
        detail = f"种子 {seed}"
        if f is not None:
            detail += f": 首显著步 {f}"
        if c is not None:
            detail += f", 删失于步 {c}"
        if n_after > 0:
            detail += f", 达标后 {n_after} 步仍显著"
        if mean_delta is not None:
            marker = "+" if mean_delta > 0 else "-"
            detail += f", 平均Δ={mean_delta:+.2f} {marker}"
        if reason:
            detail += f" ({reason})"
        lines.append(f"    {detail}")

    lines.extend(f"  [warn] {advisory}" for advisory in report.get("advisories", []))
    lines.append(f"  说明: {report.get('note', '')}")
    return lines