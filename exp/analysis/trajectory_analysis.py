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

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from exp.analysis._coerce import as_finite_float
from exp.part_020_curve_metrics import _val_step_curve_points
from exp.part_041_run_records import read_metrics_records

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


TRAJECTORY_SCHEMA = "smelt-isr/trajectory-analysis/v1"

# 最小验证点数：少于此步数不进行轨迹分析。
_MIN_CURVE_POINTS = 3

# 首显著步的最小有效步数：需要至少 2 步才能有间隔可资。
_MIN_STEPS_FOR_FIRST_SIGNIFICANT = 2

# 默认显著性阈值。
_ALPHA = 0.05

_MIN_PAIRWISE_SEEDS = 2
_MIN_MODE_COUNT = 2
_MIN_COMMON_SEEDS = 2
_MIN_VALID_EFFECTS = 2
_LARGE_EFFECT_THRESHOLD = 0.5
_MODERATE_EFFECT_THRESHOLD = 0.2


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
    而是返回原始差值，便于轨迹追踪。返回 Δ = variant − baseline
    （与逐步效应量的展示口径一致）：Δ 的符号本身不表示「谁更好」，
    其含义由指标方向决定（loss 类指标 Δ<0 表示变体更好）。
    """
    delta = float(variant_value) - float(baseline_value)
    if not math.isfinite(delta):
        return None
    return delta


def _paired_standardized_effect(per_seed_effects: Sequence[float]) -> float | None:
    """配对设计的标准化效应 d_z = mean(d) / sd(d)（跨种子）。

    单步只有「逐种子差值」这一种观测：与主管线配对 t 检验同口径的
    标准化量是均值除以差值标准差。sd 为 0 且均值非 0 时所有种子
    完全一致地指向同方向（确定性差异），返回按方向放大的大效应；
    观测不足 2 个或 sd 非有限时返回 None。
    """
    values = [value for value in per_seed_effects if math.isfinite(value)]
    n = len(values)
    if n < _MIN_PAIRWISE_SEEDS:
        return None
    mean = math.fsum(values) / n
    variance = math.fsum((value - mean) ** 2 for value in values) / (n - 1)
    if not math.isfinite(variance) or variance < 0.0:
        return None
    sd = math.sqrt(variance)
    if sd <= 0.0:
        if mean == 0.0:
            return 0.0
        # 所有种子的差值完全相同且非零：无噪声可分离，按方向放大
        return math.copysign(1e6, mean)
    return mean / sd


def _binomial_two_sided_p(k: int, n_trials: int) -> float:
    """Two-sided exact binomial sign test p-value under H0: p = 0.5.

    Uses p = 2 * min(P(X <= k), P(X >= k)) capped at 1.0, where
    X ~ Binomial(n_trials, 0.5). This replaces the previous heuristic
    threshold (max(pos, neg) / (n_nonzero) > 0.5) which incorrectly
    flagged significance with as few as 2 unanimous observations
    (actual p = 0.5 at the 50% heuristic, but 0.5 under the exact
    binomial — far from significant at any conventional level).
    The exact test needs >= 6 unanimous observations for p < 0.05
    (5 unanimous observations give p = 0.0625).
    """
    if n_trials <= 0:
        return 1.0
    cdf_low = sum(math.comb(n_trials, j) for j in range(k + 1))
    cdf_high = sum(math.comb(n_trials, j) for j in range(k, n_trials + 1))
    p_val = 2.0 * min(cdf_low, cdf_high) / (1 << n_trials)
    return min(p_val, 1.0)


def _effect_sign_counts(
    effect_values: Sequence[float | None],
    n: int,
) -> tuple[list[int], list[int]]:
    positive_counts: list[int] = []
    negative_counts: list[int] = []
    for i in range(n):
        effect = effect_values[i]
        if effect is None:
            positive_counts.append(0)
            negative_counts.append(0)
        elif effect > 0:
            positive_counts.append(1)
            negative_counts.append(0)
        elif effect < 0:
            positive_counts.append(0)
            negative_counts.append(1)
        else:
            positive_counts.append(0)
            negative_counts.append(0)
    return positive_counts, negative_counts


def first_significant_step(
    steps: Sequence[int],
    effect_values: Sequence[float | None],
    *,
    alpha: float = _ALPHA,
) -> dict[str, Any]:
    """在效应值时间线中寻找首次通过阈值检验的步数。

    使用双侧精确符号检验：对每一步的效应值 delta 统计非零观测的
    正负个数，按二项精确 p 值判定该步是否显著（零值不进入检验）。

    ``steps`` 是按升序排列的验证步索引。
    ``effect_values`` 对应每一步的每种子效应值（delta = variant - baseline）。

    返回：
    - ``first_significant_step``：首次检验通过的步数（精确命中或线性插值），
      若从未达标则为 None；
    - ``first_significant_at_index``：首次达标在 timeline 中的索引位置；
    - ``significance_timeline``：每一步的显著性标记（True/False）；
    - ``censored_at``：若从未达标，最后一个验证步作为视界；
    - ``n_significant_after``：首显著步之后仍显著的验证步数（不含首显著步
      本身；从未达标时为 0）。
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
    positive_counts, negative_counts = _effect_sign_counts(effect_values, n)

    timeline: list[bool] = []
    first_step: int | None = None
    first_at: int | None = None
    last_step = steps[-1]

    for i in range(n):
        pos = positive_counts[i]
        neg = negative_counts[i]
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

    if first_at is not None:
        # 「达标后仍显著」按字面语义统计首显著步之后 timeline 仍为 True
        # 的步数，而不是剩余步总数（否则效应随后消失也会被计为持续显著）。
        after_count = sum(1 for s in timeline[first_at + 1 :] if s)
        censored_at = None
        reason = None
    else:
        first_step = None
        first_at = None
        after_count = 0
        censored_at = int(last_step)
        reason = "target_not_reached_within_curve"

    return {
        "first_significant_step": first_step,
        "first_significant_at_index": first_at,
        "significance_timeline": timeline,
        "censored_at": censored_at,
        "n_significant_after": after_count,
        "reason": reason,
    }


def _read_curve_points_status(
    path: str | Path,
    metric: str = "val_loss",
) -> tuple[list[tuple[float, float]] | None, str | None, str, int]:
    """读取周期验证曲线点，并给出不可用时的结构化原因。

    返回 ``(points, reason, detail, n_points)``：``points`` 非 None 时
    ``reason`` 为 None；不可用时 ``reason`` 取值为：

    - ``unreadable``：运行目录/metrics.jsonl 不可读或没有周期验证记录；
    - ``missing_metric``：周期验证记录没有写出 ``metric``；
    - ``insufficient_curve_points``：该指标的有限周期验证点少于
      ``_MIN_CURVE_POINTS``。

    旧实现用 ``None`` 同时表达这三种情况，上层只能看到「共同种子
    不足」，把「验证点太少」误导成「种子不够」。``n_points`` 是
    该指标实际可用的有限周期验证点数。
    """
    raw_path = str(path or "").strip()
    if not raw_path:
        return None, "unreadable", "运行行缺少 path，无法定位 metrics.jsonl", 0
    p = Path(raw_path)
    try:
        exists = p.exists()
    except OSError:
        exists = False
    if not exists:
        return None, "unreadable", "运行目录不存在或不可访问", 0
    points = _val_step_curve_points(p, metric)
    if len(points) >= _MIN_CURVE_POINTS:
        return points, None, "", len(points)
    # 未达最小验证点数：区分「指标没写出」与「验证点太少」——
    # 前者要核对 --compare-metric 是否逐周期写出，后者要增加
    # --eval-interval 对应的周期验证点。
    records = read_metrics_records(p / "metrics.jsonl")
    periodic_records = 0
    metric_key_records = 0
    finite_metric_records = 0
    for record in records:
        step = as_finite_float(record.get("step"))
        if step is None or step <= 0.0:
            continue
        periodic_records += 1
        if metric in record:
            metric_key_records += 1
        if as_finite_float(record.get(metric)) is not None:
            finite_metric_records += 1
    if periodic_records == 0:
        return None, "unreadable", "metrics.jsonl 缺失或没有周期验证记录", 0
    if metric_key_records == 0:
        return None, "missing_metric", f"周期验证记录中没有写出指标 {metric}", 0
    if finite_metric_records == 0:
        detail = (
            f"周期验证记录中的 {metric} 均非有限值，可用验证点 0 个"
            f"（至少需要 {_MIN_CURVE_POINTS} 个）"
        )
    else:
        detail = (
            f"周期验证点仅 {len(points)} 个（至少需要 {_MIN_CURVE_POINTS} 个）"
        )
    return None, "insufficient_curve_points", detail, len(points)


def _read_curve_points(
    path: str | Path, metric: str = "val_loss"
) -> list[tuple[float, float]] | None:
    """从 metrics.jsonl 读取周期验证曲线点（兼容旧调用）。"""
    points, _reason, _detail, _n_points = _read_curve_points_status(path, metric)
    return points


_EXCLUSION_REASON_LABELS = {
    "insufficient_curve_points": f"验证点不足（<{_MIN_CURVE_POINTS}）",
    "missing_metric": "指标未在周期验证中写出",
    "unreadable": "曲线不可读",
}


def _exclusion_summary(
    excluded_runs: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """按原因汇总被排除的运行数，供不可用原因与报告复现。"""
    counts: dict[str, int] = dict.fromkeys(_EXCLUSION_REASON_LABELS, 0)
    for excluded in excluded_runs:
        reason = str(excluded.get("reason") or "unreadable")
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def _exclusion_counts_text(summary: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key, label in _EXCLUSION_REASON_LABELS.items():
        count = summary.get(key)
        if isinstance(count, int) and count > 0:
            parts.append(f"{label} {count} 个运行")
    for key in sorted(summary):
        if key in _EXCLUSION_REASON_LABELS:
            continue
        count = summary.get(key)
        if isinstance(count, int) and count > 0:
            parts.append(f"{key} {count} 个运行")
    return "，".join(parts) if parts else "无可用曲线"


def _insufficient_curves_reason(
    *,
    raw_common_seeds: Sequence[Any],
    common_seeds: Sequence[int],
    excluded_runs: Sequence[Mapping[str, Any]],
    exclusion_summary: Mapping[str, Any],
) -> str:
    """生成「共同种子不足以做轨迹分析」的可操作原因。

    只有原始运行行确实缺少共同种子时才报「共同种子不足」；若共同
    种子存在、只是逐运行曲线因验证点不足/指标缺失被过滤掉，必须
    直接披露过滤口径，避免用户误以为补种子就能解决。
    """
    counts_text = _exclusion_counts_text(exclusion_summary)
    excluded_count = len(excluded_runs)
    min_seeds = _MIN_COMMON_SEEDS
    seed_count = len(raw_common_seeds)
    if seed_count >= min_seeds and len(common_seeds) == 0:
        seed_list = ", ".join(str(seed) for seed in raw_common_seeds)
        only_points = (
            exclusion_summary.get("insufficient_curve_points", 0) > 0
            and exclusion_summary.get("missing_metric", 0) == 0
            and exclusion_summary.get("unreadable", 0) == 0
        )
        if only_points:
            return (
                f"逐运行验证点不足（每个运行至少需要 {_MIN_CURVE_POINTS} 个周期验证点）："
                f"{seed_count} 个共同种子（{seed_list}）上的运行均被排除"
                f"（{counts_text}，共 {excluded_count} 个运行），无法形成轨迹；"
                "请增加周期验证点（--eval-interval）或核对 --compare-metric 是否逐周期写出"
            )
        if exclusion_summary.get("insufficient_curve_points", 0) > 0:
            return (
                f"逐运行验证曲线不足：{seed_count} 个共同种子（{seed_list}）上的运行均被排除"
                f"（{counts_text}，共 {excluded_count} 个运行），其中包含验证点不足；"
                "请增加周期验证点（--eval-interval）并核对 --compare-metric 是否逐周期写出"
            )
        return (
            f"逐运行验证曲线不可用：{seed_count} 个共同种子（{seed_list}）上的运行均被排除"
            f"（{counts_text}，共 {excluded_count} 个运行），无法形成轨迹；"
            "请核对 --compare-metric 是否在周期验证中写出、运行目录与 metrics.jsonl 是否完整"
        )
    if seed_count >= min_seeds:
        suffix = (
            f"；{seed_count} 个共同种子中有运行被排除（{counts_text}）"
            if excluded_runs
            else ""
        )
        return f"可用共同种子不足（{len(common_seeds)} < {min_seeds}）{suffix}"
    suffix = (
        f"；另有 {excluded_count} 个运行因曲线数据不可用被排除（{counts_text}）"
        if excluded_runs
        else ""
    )
    return f"共同种子不足（{seed_count} < {min_seeds}）{suffix}"


def _unavailable_report(
    reason: str,
    metric: str,
    alpha: float,
    *,
    excluded_runs: Sequence[Mapping[str, Any]] | None = None,
    exclusion_summary: Mapping[str, Any] | None = None,
    baseline_mode: str | None = None,
    variant_mode: str | None = None,
    n_common_seeds: int | None = None,
    raw_common_seeds: Sequence[Any] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": TRAJECTORY_SCHEMA,
        "available": False,
        "reason": reason,
        "metric": metric,
        "alpha": alpha,
        "cells": [],
        "advisories": [],
        # 不可用不等于「没有可说的」：逐运行被排除的原因必须随
        # 报告落盘，读者才能判断该补种子、补验证点还是换指标。
        "excluded_runs": [dict(item) for item in (excluded_runs or [])],
        "exclusion_summary": dict(exclusion_summary or {}),
    }
    if baseline_mode is not None:
        report["baseline_mode"] = baseline_mode
    if variant_mode is not None:
        report["variant_mode"] = variant_mode
    if n_common_seeds is not None:
        report["n_common_seeds"] = n_common_seeds
    if raw_common_seeds is not None:
        report["raw_common_seeds"] = list(raw_common_seeds)
    return report


def _select_mode_pair(
    rows: Sequence[Mapping[str, Any]],
    pair_baseline: str | None,
    pair_variant: str | None,
) -> tuple[str, str] | None:
    if pair_baseline is not None and pair_variant is not None:
        return pair_baseline, pair_variant
    modes_seen: list[str] = []
    for row in rows:
        mode = row.get("mode", "")
        if mode not in modes_seen:
            modes_seen.append(mode)
        if len(modes_seen) >= _MIN_MODE_COUNT:
            break
    if len(modes_seen) < _MIN_MODE_COUNT:
        return None
    return modes_seen[0], modes_seen[1]


def _curve_values_by_seed(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    excluded_runs: list[dict[str, Any]] | None = None,
) -> dict[int, dict[int, float]]:
    """按种子读取逐运行曲线；不可用的运行写入 ``excluded_runs``。

    ``excluded_runs`` 为可选输出列表：传入时记录每个被过滤运行
    （run/mode/seed/reason/detail/n_validation_points），默认不记录，
    保持旧调用方的返回值契约不变。
    """
    values_by_seed: dict[int, dict[int, float]] = {}
    for row in rows:
        seed: int = row.get("seed", 0)
        points, reason, detail, n_points = _read_curve_points_status(
            row.get("path", ""),
            metric,
        )
        if points is None:
            if excluded_runs is not None:
                excluded_runs.append(
                    {
                        "run": str(row.get("run") or row.get("path") or seed),
                        "mode": row.get("mode"),
                        "seed": seed,
                        "reason": reason or "unreadable",
                        "detail": detail,
                        "n_validation_points": n_points,
                    }
                )
            continue
        step_vals: dict[int, float] = {}
        for step, value in points:
            step_val = as_finite_float(value)
            # 只要求有限：本模块接受任意 metric（默认 val_loss，
            # 但 val_pr_auc_macro_lift 等指标可取负值），按 >0 过滤
            # 会把非正值指标的合法观测整步丢掉、使轨迹失真。
            if step_val is not None:
                step_vals[int(step)] = step_val
        values_by_seed[seed] = step_vals
    return values_by_seed


def _common_validation_steps(
    baseline_by_seed: Mapping[int, Mapping[int, float]],
    variant_by_seed: Mapping[int, Mapping[int, float]],
) -> list[int]:
    all_baseline_steps: set[int] = set()
    for step_vals in baseline_by_seed.values():
        all_baseline_steps.update(step_vals.keys())
    all_variant_steps: set[int] = set()
    for step_vals in variant_by_seed.values():
        all_variant_steps.update(step_vals.keys())
    return sorted(all_baseline_steps & all_variant_steps)


def _build_seed_trajectories(
    common_seeds: Sequence[int],
    common_steps: Sequence[int],
    baseline_by_seed: Mapping[int, Mapping[int, float]],
    variant_by_seed: Mapping[int, Mapping[int, float]],
) -> list[dict[str, Any]]:
    seed_trajectories: list[dict[str, Any]] = []
    for seed in common_seeds:
        b_vals = baseline_by_seed.get(seed, {})
        v_vals = variant_by_seed.get(seed, {})
        effect_per_step: list[float | None] = []
        for step in common_steps:
            b = b_vals.get(step)
            v = v_vals.get(step)
            if b is not None and v is not None:
                d = _compute_per_seed_effect_size(b, v)
                effect_per_step.append(d if d is not None else None)
            else:
                effect_per_step.append(None)

        valid_effect_count = sum(1 for e in effect_per_step if e is not None)
        if valid_effect_count < _MIN_VALID_EFFECTS:
            continue

        seed_trajectories.append(
            {
                "seed": seed,
                "effect_per_step": effect_per_step,
                "steps": common_steps,
                "n_valid": valid_effect_count,
            }
        )
    return seed_trajectories


def _aggregate_effects(
    seed_trajectories: Sequence[Mapping[str, Any]],
    common_steps: Sequence[int],
    alpha: float = _ALPHA,
) -> tuple[list[float | None], list[bool | None]]:
    mean_effect_per_step: list[float | None] = []
    significant_per_step: list[bool | None] = []
    for i in range(len(common_steps)):
        effect_values = [
            trajectory["effect_per_step"][i]
            for trajectory in seed_trajectories
            if trajectory["effect_per_step"][i] is not None
        ]
        if effect_values:
            mean_effect = sum(effect_values) / len(effect_values)
            mean_effect_per_step.append(mean_effect)
            pos_count = sum(1 for e in effect_values if e is not None and e > 0)
            neg_count = sum(1 for e in effect_values if e is not None and e < 0)
            total_nonzero = pos_count + neg_count
            if total_nonzero > 0:
                p_value = _binomial_two_sided_p(
                    max(pos_count, neg_count),
                    total_nonzero,
                )
                sig = p_value < alpha
            else:
                sig = False
            significant_per_step.append(sig)
        else:
            mean_effect_per_step.append(None)
            significant_per_step.append(None)
    return mean_effect_per_step, significant_per_step


def _build_seed_reports(
    seed_trajectories: Sequence[Mapping[str, Any]],
    alpha: float,
) -> list[dict[str, Any]]:
    """逐种子描述统计。

    每个验证步上每个种子只有一个效应差值（n=1），精确符号检验在
    单观测下 p 恒为 1.0、永远不可能显著；因此逐种子报告不再做
    「首显著步/删失」判定，只保留效应序列与描述统计，并显式标记
    ``per_seed_test_applicable=False``。首显著步与删失视界只由
    ``_first_significant_from_timeline`` 的跨种子时间线给出。

    ``alpha`` 仅为保持函数签名兼容而保留，不参与逐种子计算。
    """
    del alpha
    cell_reports: list[dict[str, Any]] = []
    for trajectory in seed_trajectories:
        deltas = list(trajectory["effect_per_step"])
        valid_deltas = [float(value) for value in deltas if value is not None]
        mean_delta = (
            sum(valid_deltas) / len(valid_deltas) if valid_deltas else None
        )
        positive_steps = sum(1 for value in valid_deltas if value > 0.0)
        negative_steps = sum(1 for value in valid_deltas if value < 0.0)
        cell_reports.append(
            {
                "seed": trajectory["seed"],
                "n_valid_steps": trajectory["n_valid"],
                "per_seed_test_applicable": False,
                "per_seed_test_note": (
                    "每个验证步每种子的效应只有一个观测（n=1），单观测精确"
                    "符号检验无功效；首显著步与删失判定见跨种子时间线"
                ),
                # 保留既有键名但不再伪造逐种子结论：None/空列表表示
                # 不适用，而不是「未达显著/删失」。
                "first_significant_step": None,
                "first_significant_at_index": None,
                "censored_at": None,
                "significance_timeline": [],
                "n_significant_after": 0,
                "reason": "per_seed_sign_test_not_applicable",
                "mean_effect": mean_delta,
                "n_positive_steps": positive_steps,
                "n_negative_steps": negative_steps,
                "effect_per_step": deltas,
            }
        )
    return cell_reports


def _first_significant_from_reports(
    reports: Sequence[Mapping[str, Any]],
) -> int | None:
    for report in reports:
        first_step = report.get("first_significant_step")
        if first_step is not None:
            return cast("int | None", first_step)
    return None


def _first_significant_from_timeline(
    steps: Sequence[int],
    timeline: Sequence[bool | None],
) -> tuple[int | None, int | None]:
    """从跨种子逐步显著性时间线定位首个显著步。

    每步的显著性由 ``_aggregate_effects`` 用跨种子符号检验判定
    （每步有 n_seeds 个方向观测，统计上可判读）；单种子轨迹每步只有
    一个差值，单观测精确符号检验 p 恒为 1.0，永远不可能显著，
    因此「首显著步数」必须取自跨种子时间线。
    """
    for i, sig in enumerate(timeline):
        if sig:
            return int(steps[i]), i
    return None, None


def _significant_after_index(
    timeline: Sequence[bool | None],
    first_index: int | None,
) -> int:
    """统计首显著步（timeline 索引）之后仍显著的步数。"""
    if first_index is None:
        return 0
    return sum(1 for sig in timeline[first_index + 1 :] if sig)


def _trajectory_advisories(
    mean_effect_per_step: Sequence[float | None],
    first_significant_step: int | None,
    common_steps: Sequence[int],
    final_step_effects: Sequence[float] | None = None,
    *,
    metric: str = "val_loss",
    pair_label: str = "变体相对对照",
) -> list[str]:
    advisories: list[str] = []
    if first_significant_step is not None and first_significant_step in common_steps:
        advisories.append(
            f"首显著步数: 第 {first_significant_step} 轮验证即达显著（"
            f"从 {len(common_steps)} 个验证步中，跨种子符号检验）"
        )

    final_mean_effect = mean_effect_per_step[-1] if mean_effect_per_step else None
    if final_mean_effect is not None:
        # Δ = variant − baseline。谁更好由指标方向决定：loss 类指标
        # Δ<0 才是变体更好；此前只按 |d_z| 分级就写「延迟合并优势
        # 持久」，变体持续更差时也会被读成优势。
        from exp.analysis.time_to_quality import metric_is_lower_better

        variant_better = (
            final_mean_effect < 0.0 if metric_is_lower_better(metric) else final_mean_effect > 0.0
        )
        stance = "优势" if variant_better else "劣势"
        persist = "持久" if variant_better else "持续存在"
        # 分级用标准化效应（配对口径 d_z，与主管线配对 t 检验同一
        # 观测结构），阈值 0.5/0.2 才有统计含义；原始 Δ 的量纲随
        # metric 变化（val_loss 与 acc 型指标差几个数量级），不能
        # 直接套 Cohen 阈值。
        standardized = (
            _paired_standardized_effect(final_step_effects)
            if final_step_effects is not None
            else None
        )
        if standardized is None:
            advisories.append(
                f"最终平均效应 Δ={final_mean_effect:.2f}（{pair_label}；"
                f"种子数不足或无离散度，不做效应量分级）"
            )
        elif abs(standardized) > _LARGE_EFFECT_THRESHOLD:
            advisories.append(
                f"最终效应较大 (Δ={final_mean_effect:.2f}，"
                f"d_z={standardized:.2f})：{pair_label}的{stance}{persist}"
            )
        elif abs(standardized) > _MODERATE_EFFECT_THRESHOLD:
            advisories.append(
                f"最终效应中等 (Δ={final_mean_effect:.2f}，d_z={standardized:.2f})："
                f"{pair_label}的{stance}部分持续"
            )
        else:
            advisories.append(
                f"最终效应较小 (Δ={final_mean_effect:.2f}，"
                f"d_z={standardized:.2f})：{pair_label}的{stance}可能随训练消退"
            )
    return advisories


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

    ``rows`` 是 ``compare_runs`` 输出的行，需要 ``run``、``mode``、
    ``path`` 与 ``seed`` 字段。

    目前支持单对模式比较（pair_baseline / pair_variant）；若未提供，
    将使用 rows 里第一对出现的模式组合。

    返回结构含 ``schema``、``metric``、``alpha``、``baseline_mode``、
    ``variant_mode``、``significance_timeline``（跨种子逐步显著性）、
    ``first_significant_step``（跨种子符号检验的首次达标步）与
    ``cells``（每个 cell 是一个模式对的轨迹报告）、``advisories``。

    无论可用与否，报告都带 ``excluded_runs`` 与 ``exclusion_summary``：
    逐运行被过滤的原因（``insufficient_curve_points`` /
    ``missing_metric`` / ``unreadable``）不会被吞成一句
    「共同种子不足」。``common_seeds`` 是实际进入分析的共同种子，
    ``raw_common_seeds`` 是仅按运行行种子算出的共同种子（含因曲线
    不可用被排除的种子）。
    """
    error = validate_trajectory_options(alpha=alpha)
    if error is not None:
        raise ValueError(error)

    selected_pair = _select_mode_pair(rows, pair_baseline, pair_variant)
    if selected_pair is None:
        return _unavailable_report(
            "不足两个不同的模式，无法进行轨迹比较",
            metric,
            alpha,
        )
    pair_baseline, pair_variant = selected_pair

    baseline_rows = [row for row in rows if row.get("mode") == pair_baseline]
    variant_rows = [row for row in rows if row.get("mode") == pair_variant]
    if not baseline_rows or not variant_rows:
        return _unavailable_report(
            f"找不到模式 {pair_baseline} 或 {pair_variant} 的运行记录",
            metric,
            alpha,
        )

    baseline_excluded: list[dict[str, Any]] = []
    variant_excluded: list[dict[str, Any]] = []
    baseline_by_seed = _curve_values_by_seed(
        baseline_rows,
        metric,
        excluded_runs=baseline_excluded,
    )
    variant_by_seed = _curve_values_by_seed(
        variant_rows,
        metric,
        excluded_runs=variant_excluded,
    )
    excluded_runs = baseline_excluded + variant_excluded
    exclusion_summary = _exclusion_summary(excluded_runs)
    raw_common_seeds = sorted(
        {
            row.get("seed")
            for row in baseline_rows
            if row.get("seed") is not None
        }
        & {
            row.get("seed")
            for row in variant_rows
            if row.get("seed") is not None
        },
        key=str,
    )
    common_seeds = sorted(set(baseline_by_seed.keys()) & set(variant_by_seed.keys()))
    if len(common_seeds) < _MIN_COMMON_SEEDS:
        return _unavailable_report(
            _insufficient_curves_reason(
                raw_common_seeds=raw_common_seeds,
                common_seeds=common_seeds,
                excluded_runs=excluded_runs,
                exclusion_summary=exclusion_summary,
            ),
            metric,
            alpha,
            excluded_runs=excluded_runs,
            exclusion_summary=exclusion_summary,
            baseline_mode=pair_baseline,
            variant_mode=pair_variant,
            n_common_seeds=len(common_seeds),
            raw_common_seeds=raw_common_seeds,
        )

    common_steps = _common_validation_steps(baseline_by_seed, variant_by_seed)
    if len(common_steps) < _MIN_CURVE_POINTS:
        reason = f"共同验证步不足（{len(common_steps)} < {_MIN_CURVE_POINTS}）"
        if excluded_runs:
            reason += (
                f"；另有 {len(excluded_runs)} 个运行因曲线数据不可用被排除"
                f"（{_exclusion_counts_text(exclusion_summary)}）"
            )
        return _unavailable_report(
            reason,
            metric,
            alpha,
            excluded_runs=excluded_runs,
            exclusion_summary=exclusion_summary,
            baseline_mode=pair_baseline,
            variant_mode=pair_variant,
            n_common_seeds=len(common_seeds),
            raw_common_seeds=raw_common_seeds,
        )

    seed_trajectories = _build_seed_trajectories(
        common_seeds,
        common_steps,
        baseline_by_seed,
        variant_by_seed,
    )
    if not seed_trajectories:
        reason = "没有可分析的种子轨迹（所有种子均无法计算效应量）"
        if excluded_runs:
            reason += (
                f"；另有 {len(excluded_runs)} 个运行因曲线数据不可用被排除"
                f"（{_exclusion_counts_text(exclusion_summary)}）"
            )
        return _unavailable_report(
            reason,
            metric,
            alpha,
            excluded_runs=excluded_runs,
            exclusion_summary=exclusion_summary,
            baseline_mode=pair_baseline,
            variant_mode=pair_variant,
            n_common_seeds=len(common_seeds),
            raw_common_seeds=raw_common_seeds,
        )

    n_steps = len(common_steps)
    mean_effect_per_step, significant_per_step = _aggregate_effects(
        seed_trajectories,
        common_steps,
        alpha,
    )
    # 「首显著步数」与「达标后仍显著」取自跨种子逐步符号检验时间线：
    # 单种子每步只有一个差值，单观测精确符号检验恒不显著，因此逐种子
    # 报告不做显著性/删失判定（per_seed_test_applicable=False），只保留
    # 描述统计；首显著/删失只由这里的时间线给出。
    agg_first_step, agg_first_index = _first_significant_from_timeline(
        common_steps,
        significant_per_step,
    )
    agg_n_significant_after = _significant_after_index(
        significant_per_step,
        agg_first_index,
    )
    cell_reports = _build_seed_reports(seed_trajectories, alpha)
    summary_cell: dict[str, Any] = {
        "baseline_mode": pair_baseline,
        "variant_mode": pair_variant,
        "n_common_seeds": len(common_seeds),
        "n_analyzed_seeds": len(seed_trajectories),
        "n_common_steps": n_steps,
        "mean_effect_per_step": mean_effect_per_step,
        "significance_timeline": significant_per_step,
        "first_significant_step": agg_first_step,
        "first_significant_at_index": agg_first_index,
        "n_significant_after": agg_n_significant_after,
        "common_steps": common_steps,
        "alpha": alpha,
        "seed_reports": cell_reports,
    }
    final_index = n_steps - 1
    final_step_effects = [
        trajectory["effect_per_step"][final_index]
        for trajectory in seed_trajectories
        if trajectory["effect_per_step"][final_index] is not None
    ]
    advisories = _trajectory_advisories(
        mean_effect_per_step,
        agg_first_step,
        common_steps,
        final_step_effects=final_step_effects,
        metric=metric,
        pair_label=f"{pair_variant} 相对 {pair_baseline}",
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
        "common_seeds": common_seeds,
        "raw_common_seeds": raw_common_seeds,
        "excluded_runs": excluded_runs,
        "exclusion_summary": exclusion_summary,
        "mean_effect_per_step": mean_effect_per_step,
        "significance_timeline": significant_per_step,
        "first_significant_step": agg_first_step,
        "first_significant_at_index": agg_first_index,
        "n_significant_after": agg_n_significant_after,
        "common_steps": common_steps,
        "seed_trajectories": seed_trajectories,
        "seed_reports": cell_reports,
        "cells": [summary_cell],
        "advisories": advisories,
        # format_trajectory_summary 会打印「说明」一行。
        "note": (
            "逐验证步的配对效应 Δ = variant − baseline，为描述性证据，"
            "不产生新的显著性/等价性判定；Δ 的符号含义由指标方向决定"
            "（loss 类指标 Δ<0 表示变体更好）。"
        ),
    }


def _append_effect_evolution(
    lines: list[str],
    effect_per_step: Sequence[float | None],
    step_labels: Sequence[Any],
    n_steps: int,
) -> None:
    if effect_per_step and any(e is not None for e in effect_per_step):
        lines.append("  效应量（variant − baseline）随训练步演化:")
        for i in range(0, n_steps, max(1, n_steps // 10)):
            e = effect_per_step[i] if i < len(effect_per_step) else None
            step = step_labels[i] if i < len(step_labels) else "?"
            if e is not None:
                marker = "+" if e > 0 else "-"
                lines.append(f"    步 {step}: Δ={e:+.2f} {marker}")
            else:
                lines.append(f"    步 {step}: Δ=NA")


def _append_seed_diagnostics(
    lines: list[str],
    reports: Sequence[Mapping[str, Any]],
) -> None:
    lines.append("  种子级别描述统计（逐种子显著性检验不适用；首显著/删失见跨种子时间线）:")
    for cell in reports:
        seed = cell.get("seed", "?")
        delta_values = cell.get("effect_per_step", [])
        valid_deltas = [d for d in delta_values if d is not None]
        mean_delta = sum(valid_deltas) / len(valid_deltas) if valid_deltas else None
        n_valid = cell.get("n_valid_steps", len(valid_deltas))
        detail = f"种子 {seed}: 有效步数={n_valid}"
        if mean_delta is not None:
            marker = "+" if mean_delta > 0 else "-"
            detail += f", 平均Δ={mean_delta:+.2f} {marker}"
        n_positive = cell.get("n_positive_steps")
        n_negative = cell.get("n_negative_steps")
        if n_positive is not None and n_negative is not None:
            detail += f", 正向步={n_positive}/负向步={n_negative}"
        detail += "（仅描述统计）"
        lines.append(f"    {detail}")


def _append_excluded_runs(
    lines: list[str],
    excluded_runs: Any,
    exclusion_summary: Any,
    *,
    limit: int = 5,
) -> None:
    """把被排除运行及原因写入终端摘要（不吞成一句未知原因）。"""
    excluded = excluded_runs if isinstance(excluded_runs, list) else []
    if not excluded:
        return
    summary = exclusion_summary if isinstance(exclusion_summary, dict) else {}
    counts_text = _exclusion_counts_text(summary)
    lines.append(f"  已排除运行: {len(excluded)} 个（{counts_text}）")
    for item in excluded[:limit]:
        if not hasattr(item, "get"):
            continue
        run = item.get("run") or "?"
        mode = item.get("mode")
        seed = item.get("seed")
        detail = item.get("detail") or item.get("reason") or "未知原因"
        prefix = str(run)
        if mode is not None:
            prefix = f"{prefix}（mode={mode}, seed={seed}）"
        lines.append(f"    - {prefix}: {detail}")
    if len(excluded) > limit:
        lines.append(
            f"    - ... 另有 {len(excluded) - limit} 个被排除运行，见报告 excluded_runs"
        )


def format_trajectory_summary(report: Mapping[str, Any]) -> list[str]:
    """把轨迹分析渲染成终端可打印的多行文本。"""
    lines: list[str] = []

    if not report.get("available"):
        lines.append(f"[trajectory-analysis] 不可用：{report.get('reason') or '未知原因'}")
        _append_excluded_runs(
            lines,
            report.get("excluded_runs"),
            report.get("exclusion_summary"),
        )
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

    lines.append(f"  分析种子数: {n_seeds} / {report.get('n_common_seeds', 0)}")
    lines.append(f"  验证步数: {n_steps}")

    # 展示每一步的每种子效应量（delta = variant - baseline 的均值）
    step_labels = report.get("common_steps", [])
    _append_effect_evolution(lines, effect_per_step, step_labels, n_steps)

    # 首显著步（取自跨种子逐步符号检验时间线；逐种子单差值检验恒不显著）
    first_sig = report.get("first_significant_step")
    if first_sig is not None:
        lines.append(f"  首显著步数: {first_sig}（跨种子符号检验）")
    else:
        lines.append("  首显著步数: 未在验证范围内达标（删失）")

    # 首显著步之后仍显著的验证步数
    if first_sig is not None:
        n_sig_after = report.get("n_significant_after", 0)
        lines.append(f"  达标后仍显著的验证步数: {n_sig_after}/{max(0, n_steps - 1)}")

    _append_seed_diagnostics(lines, report.get("seed_reports", []))
    lines.extend(f"  [warn] {advisory}" for advisory in report.get("advisories", []))
    _append_excluded_runs(
        lines,
        report.get("excluded_runs"),
        report.get("exclusion_summary"),
    )
    lines.append(f"  说明: {report.get('note', '')}")
    return lines
