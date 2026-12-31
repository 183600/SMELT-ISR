from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

from .part_029_ablation import (
    factorial_effects,
    mechanism_control_report,
    _DELAYED_MERGE_MECHANISM_CONTROLS,
)
from .part_031_ablation_coverage import ablation_coverage
from .part_028_contrasts import factor_contrasts
from .part_023_factorial_helpers import (
    _stable_factor_key,
    _finite_float,
    _row_factor_value,
    _mean,
    check_controlled_variables,
)
from .part_028_contrasts import _apply_multiple_comparison_correction
from .part_021_comparison import compare_runs
from .part_060_cross_metric import _primary_evidence_entry
from .part_030_factorial import (
    _DELAYED_MERGE_MODES,
    _ABLATION_STRUCTURAL_KEYS,
)
from .part_027_aggregation import metric_higher_is_better


# Default scales for multi-scale ablation (corresponding to paper scales)
DEFAULT_ABLATION_SCALES: Tuple[Dict[str, object], ...] = (
    {"name": "100M", "d_model": 672, "n_layers": 10, "n_experts": 64, "top_k": 8},
    {"name": "200M", "d_model": 1280, "n_layers": 12, "n_experts": 64, "top_k": 8},
    {"name": "600M", "d_model": 1792, "n_layers": 20, "n_experts": 64, "top_k": 8},
    {"name": "1.6B", "d_model": 2304, "n_layers": 30, "n_experts": 64, "top_k": 8},
)

# Scale factor keys that define a scale configuration
SCALE_FACTOR_KEYS: Tuple[str, ...] = (
    "d_model",
    "n_layers",
    "n_experts",
    "top_k",
)

# 子进程 CLI 选项序列化：argparse 的 store_true 开关只接受 flag
# （不接收 True/False 值），而 amp_dtype 由训练入口按设备自动推导、
# 当前 CLI 没有 --amp-dtype 选项，不能透传给子进程。把这两个口径集中
# 到 helper，避免各 runner 各自拼接时再次把布尔开关写成 "--flag False"。
_CLI_STORE_TRUE_KEYS = frozenset(
    {
        "document_masks",
        "allow_tf32",
        "grad_checkpoint",
        "compile",
        "skip_sanity_check",
        "skip_efficiency",
        "skip_routing_analysis",
        "allow_data_leakage",
    }
)
_CLI_SKIP_KEYS = frozenset({"amp_dtype"})


def _cli_flag_enabled(value: object) -> bool:
    """把 argparse/JSON 的布尔表示统一成开关是否启用。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _append_cli_option(cmd: List[str], key: str, value: object) -> None:
    """按 argparse 真正接受的格式，把单个配置项追加到子命令。"""
    if value is None or key in _CLI_SKIP_KEYS:
        return
    flag = "--" + key.replace("_", "-")
    if key in _CLI_STORE_TRUE_KEYS:
        if _cli_flag_enabled(value):
            cmd.append(flag)
        return
    cmd.extend([flag, str(value)])


def _append_hypothesis_option(cmd: List[str], hypothesis: object) -> None:
    """为程序化启动的子运行补假设门参数。

    训练入口要求全新训练显式给出 ``--hypothesis``，或用
    ``--skip-hypothesis-check`` 声明这是纯工程运行。runner 生成的
    子命令只带单个 ``--seed``，不会触发多 seed 套件的假设检查，
    但仍会走到训练入口的统一假设门；不传参数会让每个子运行在
    argparse 之后直接失败。调用方提供非空假设时原样透传，否则
    显式跳过并随 config 存档。
    """
    if isinstance(hypothesis, str) and hypothesis.strip():
        cmd.extend(["--hypothesis", hypothesis])
    else:
        cmd.append("--skip-hypothesis-check")


# 子进程运行器需要从父运行继承的公共训练上下文键。各 runner 在此
# 基础上追加自己的模型结构/因子键；新增 Config 训练字段（如
# loop_depth）只需维护这一处，避免子运行静默回退 CLI 默认值。
_COMMON_RUNNER_INHERITED_KEYS: Tuple[str, ...] = (
    "batch_size",
    "lr",
    "warmup_steps",
    "weight_decay",
    "grad_clip",
    "seq_len",
    "n_heads",
    "n_kv_heads",
    "expert_hidden",
    "loop_depth",
    "residual_scale",
    "residual_scaling",
    "init_scheme",
    "document_masks",
    "group_separator",
    "eval_interval",
    "eval_batches",
    "early_stop_patience",
    "early_stop_min_delta",
    # 训练入口的执行/数据协议控制：父运行显式跳过昂贵检查或允许
    # 特定数据条件时，子运行必须继承同一口径，否则真实子命令会在
    # sanity/数据门阶段被默认行为卡住或耗费大量时间。
    "skip_sanity_check",
    "skip_efficiency",
    "skip_routing_analysis",
    "allow_data_leakage",
    "amp_dtype",
    "device",
    "allow_tf32",
    "grad_checkpoint",
    "compile",
)

# Config 字段中训练 CLI 没有对应选项、不能透传给子进程的键：
# vocab_size 在 CLI 中固定为 256；document_separator 由
# --group-separator 推导，CLI 不接受 --document-separator 列表。
_CLI_UNSUPPORTED_CONFIG_KEYS = frozenset({"vocab_size", "document_separator"})


def _training_cli_option_keys() -> frozenset:
    """训练 CLI 真正可接收的配置键白名单。

    包括两类：
    - ``Config`` 数据类字段（排除 vocab_size/document_separator）；
    - ``_COMMON_RUNNER_INHERITED_KEYS`` 中的训练上下文键（batch_size /
      lr / device / eval_interval / allow_tf32 等不属于 Config 数据类
      但训练 CLI 支持并从父运行继承的键）。

    运行时元数据（data_sha256 / paper_fidelity / cost_profile /
    equivalence_margin_explicit 等）不在该集合内，会被过滤。
    """
    import dataclasses

    from .part_000_config import Config

    config_keys = frozenset(field.name for field in dataclasses.fields(Config))
    return (
        (config_keys - _CLI_UNSUPPORTED_CONFIG_KEYS)
        | frozenset(_COMMON_RUNNER_INHERITED_KEYS)
    )


def _append_inherited_config_options(
    cmd: List[str],
    mapping: Optional[Dict[str, Any]],
    base_config: Optional[Dict[str, Any]] = None,
    *,
    skip_keys: Tuple[str, ...] = (),
) -> set:
    """把映射/基线中 CLI 可接收的训练配置键追加到子命令。

    只透传 ``Config`` 字段与训练 CLI 选项的交集：

    - 运行时元数据（data_sha256 / paper_fidelity / cost_profile /
      equivalence_margin_explicit 等）不是 Config 字段，直接过滤；
    - vocab_size / document_separator 是 Config 字段但没有 CLI 选项，
      显式过滤，绝不把列表/字典值按 ``str()`` 透传；
    - ``mapping`` 中出现的键视为已覆盖（即使值为 ``None``/``False``），
      不再由 ``base_config`` 回填；只有 ``mapping`` 缺省的键才从
      ``base_config`` 继承，避免子运行静默回退 CLI 默认值。

    返回已处理（含被显式覆盖）的键集合。
    """
    supported = _training_cli_option_keys()
    skip = set(skip_keys)
    handled: set = set()
    for source in (mapping or {}, base_config or {}):
        for key, value in source.items():
            if key in skip or key not in supported or key in handled:
                continue
            handled.add(key)
            if isinstance(value, (dict, list, tuple, set)):
                # 防御未来 Config 字段出现非标量值：CLI 不接受，且不能
                # 用 str(value) 伪造一个看似合法的字符串参数。
                continue
            _append_cli_option(cmd, key, value)
    return handled


def _scale_compute_proxy(scales: List[Dict[str, object]]) -> Dict[str, float]:
    """scale name -> 用于缩放律拟合的算力/参数近似 proxy。"""
    scale_to_compute: Dict[str, float] = {}
    for s in scales:
        name = s.get("name")
        if not isinstance(name, str) or not name:
            continue
        d_model = _finite_float(s.get("d_model", 0)) or 0.0
        n_layers = _finite_float(s.get("n_layers", 0)) or 0.0
        n_experts = _finite_float(s.get("n_experts", 0)) or 0.0
        compute = d_model * d_model * n_layers
        compute += d_model * n_experts * 3 * 256
        if compute > 0.0:
            scale_to_compute[name] = compute
    return scale_to_compute


def build_multi_scale_ablation_plan(
    seeds: List[int],
    scales: List[Dict[str, object]],
    ablation_modes: Optional[List[str]] = None,
    balance_coef: float = 0.01,
    mechanism_controls: bool = False,
) -> List[Dict[str, object]]:
    """
    Build a multi-scale ablation plan.

    For each scale, runs the full (1+N)×2 factorial ablation:
    - modes: local_base + delayed merge schemes (A, B by default)
    - balance_coef: 0 (off) and current value (on)
    - seeds: all provided seeds

    Each run gets a unique label like: scale_200M_mode_A_bal0.01_seed42
    """
    plan: List[Dict[str, object]] = []

    delayed_modes = (
        list(dict.fromkeys(ablation_modes)) if ablation_modes else list(_DELAYED_MERGE_MODES)
    )
    arm_modes = ["local_base", *delayed_modes]

    if mechanism_controls:
        for mode in delayed_modes:
            control = _DELAYED_MERGE_MECHANISM_CONTROLS.get(mode)
            if control and control not in arm_modes:
                arm_modes.append(control)

    for scale in scales:
        scale_name = scale.get("name", "unknown")
        for mode in arm_modes:
            for coefficient in (0.0, balance_coef):
                label_coefficient = format(coefficient, "g")
                for seed in seeds:
                    plan.append(
                        {
                            "label": f"scale_{scale_name}_mode_{mode}_bal{label_coefficient}_seed{seed}",
                            "mode": mode,
                            "balance_coef": coefficient,
                            "seed": seed,
                            "scale": scale_name,
                            "scale_config": scale,
                        }
                    )

    return plan


def run_multi_scale_ablation(
    args: Any,
    out_root: Any,
    scales: List[Dict[str, object]],
    ablation_modes: Optional[List[str]] = None,
    balance_coef: float = 0.01,
    mechanism_controls: bool = False,
    equivalence_margin: Optional[float] = 0.01,
) -> Dict[str, object]:
    """
    Execute multi-scale ablation and analyze results.

    Runs the full factorial ablation at each scale, then performs:
    1. Per-scale factorial analysis
    2. Cross-scale component stability analysis (scale × component interaction)
    3. Scaling law analysis for each component
    """
    from pathlib import Path
    import subprocess
    import sys

    seeds = list(args.seeds)
    plan = build_multi_scale_ablation_plan(
        seeds=seeds,
        scales=scales,
        ablation_modes=ablation_modes,
        balance_coef=balance_coef,
        mechanism_controls=mechanism_controls,
    )

    # Execute each run
    run_paths = []

    for run_spec in plan:
        run_label = run_spec["label"]
        run_dir = out_root / run_label
        run_dir.mkdir(parents=True, exist_ok=True)

        # Build command for this run
        cmd = [
            sys.executable,
            "experiment.py",
            "--data",
            str(args.data),
            "--mode",
            run_spec["mode"],
            "--balance-coef",
            str(run_spec["balance_coef"]),
            "--seed",
            str(run_spec["seed"]),
            "--out",
            str(run_dir),
            "--steps",
            str(args.steps),
        ]

        # Add scale configuration
        scale_config = run_spec["scale_config"]
        for key, value in scale_config.items():
            if key != "name":
                _append_cli_option(cmd, key, value)

        # Add other args that should be consistent
        # 公共继承键（含 loop_depth / init_scheme）与尺度无关的模型因子；
        # scale_config 已显式提供 d_model/n_layers/n_experts/top_k。
        for key in [
            *_COMMON_RUNNER_INHERITED_KEYS,
            "k1",
            "k2",
            "dense_fnn_hidden",
        ]:
            _append_cli_option(cmd, key, getattr(args, key, None))
        _append_hypothesis_option(cmd, getattr(args, "hypothesis", None))

        print(f"[multi-scale] Running: {run_label}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[multi-scale] FAILED: {run_label}")
            print(result.stderr)
        else:
            print(f"[multi-scale] OK: {run_label}")

        run_paths.append(str(run_dir))

    # Analyze results
    rows = compare_runs(run_paths)
    # compare_runs 的行不携带 scale（scale 只在计划条目与运行目录
    # 名上）：按 label -> scale 映射回填，否则每个 scale 的行集
    # 恒为空，整套多尺度分析静默输出空报告。
    scale_by_label = {str(spec["label"]): str(spec["scale"]) for spec in plan}
    for row in rows:
        label_scale = scale_by_label.get(str(row.get("run")))
        if label_scale is not None:
            row["scale"] = label_scale
    analysis = analyze_multi_scale_ablation(
        rows,
        scales=scales,
        ablation_modes=ablation_modes,
        equivalence_margin=equivalence_margin,
        metric=getattr(args, "compare_metric", "val_loss"),
    )

    return analysis


def analyze_multi_scale_ablation(
    rows: List[Dict[str, object]],
    scales: List[Dict[str, object]],
    ablation_modes: Optional[List[str]] = None,
    equivalence_margin: Optional[float] = None,
    metric: str = "val_loss",
) -> Dict[str, object]:
    """
    Analyze multi-scale ablation results.

    Performs:
    1. Per-scale factorial analysis
    2. Cross-scale component stability (does component effect depend on scale?)
    3. Scaling law fitting for each component
    """
    from .part_021_comparison import DEFAULT_COMPARISON_FACTORS
    from .part_029_ablation import ablation_component_verdicts

    factors = list(DEFAULT_COMPARISON_FACTORS) + ["scale"]
    scale_names = [s.get("name", "unknown") for s in scales]

    # 直接调用（未经 run_multi_scale_ablation 回填）的行没有
    # scale 键：按规模配置签名（d_model/n_layers/n_experts/top_k）
    # 匹配回填，匹配不上的行保持无 scale（会进入 advisories）。
    signature_to_scale: Dict[tuple, object] = {}
    for scale in scales:
        signature = tuple(sorted((key, scale.get(key)) for key in SCALE_FACTOR_KEYS))
        signature_to_scale[signature] = scale.get("name", "unknown")
    for row in rows:
        if row.get("scale") is None:
            # compare_runs 的行上 d_model / n_layers 只存在于
            # row["protocol"]（行级只有 n_experts / top_k 等），必须用
            # _row_factor_value 读取；此前用 row.get(key) 组签名，真实
            # 运行记录永远匹配不上任何尺度。
            signature = tuple(
                sorted((key, _row_factor_value(row, key)) for key in SCALE_FACTOR_KEYS)
            )
            matched = signature_to_scale.get(signature)
            if matched is not None:
                row["scale"] = matched

    report: Dict[str, object] = {
        "scales": scale_names,
        "ablation_modes": ablation_modes or list(_DELAYED_MERGE_MODES),
        "per_scale": {},
        "cross_scale": {},
        "scaling_laws": {},
        "component_stability": {},
        "advisories": [],
    }

    # Per-scale analysis
    for scale_name in scale_names:
        scale_rows = [r for r in rows if r.get("scale") == scale_name]
        if not scale_rows:
            report["advisories"].append(f"No runs found for scale {scale_name}")
            continue

        # Run standard ablation analysis for this scale
        coverage = ablation_coverage(
            scale_rows,
            factors=[f for f in factors if f != "scale"],
            ablation_modes=ablation_modes,
            allow_partial=False,
        )

        # Aggregate runs by experimental cell
        from .part_027_aggregation import aggregate_runs

        group_keys = [k for k in factors if k not in ("seed", "scale")]
        aggregates = aggregate_runs(scale_rows, group_keys)

        # Factorial effects
        factorial = factorial_effects(aggregates, group_keys, metric, equivalence_margin)

        # Mechanism controls
        mechanism = mechanism_control_report(
            aggregates,
            group_keys,
            metric,
            equivalence_margin=equivalence_margin,
            controlled_variables=check_controlled_variables(scale_rows, factors),
            expected_modes=coverage.get("expected_delayed_modes"),
            rows=scale_rows,
        )

        # Component verdicts
        verdicts = ablation_component_verdicts(factorial, coverage, mechanism=mechanism)

        # 逐 mode 的绝对指标均值（balance=off 单元，跨种子平均）：
        # 缩放律拟合需要绝对量（loss ~ compute^alpha），因子效应
        # 里只有差值。metric 缺失/非有限的运行不计入。
        mode_metric_values: Dict[str, List[float]] = defaultdict(list)
        for row in scale_rows:
            if row.get("balance_coef") != 0.0 and row.get("balance_coef") != 0:
                continue
            value = _finite_float(row.get(metric))
            if value is not None:
                mode_metric_values[str(row.get("mode"))].append(value)
        mode_metric_means = {
            mode: sum(values) / len(values)
            for mode, values in sorted(mode_metric_values.items())
            if values
        }

        report["per_scale"][scale_name] = {
            "coverage": coverage,
            "factorial": factorial,
            "mechanism": mechanism,
            "verdicts": verdicts,
            "mode_metric_means": mode_metric_means,
            "n_runs": len(scale_rows),
        }

    # Cross-scale analysis: check if component effects are stable across scales
    report["cross_scale"] = analyze_cross_scale_stability(
        report["per_scale"],
        scales,
        ablation_modes,
        equivalence_margin,
        metric=metric,
    )

    # Scaling law analysis
    report["scaling_laws"] = analyze_scaling_laws(
        report["per_scale"],
        scales,
        metric=metric,
    )

    # Overall component stability verdict
    report["component_stability"] = compute_component_stability(
        report["per_scale"],
        scales,
        ablation_modes,
        metric=metric,
    )

    return report


def _component_direction(
    mean_effect: Optional[float],
    metric: str,
) -> Optional[str]:
    """把带符号效应量映射成 improvement/regression（按指标方向）。"""
    if mean_effect is None:
        return None
    higher_better = metric_higher_is_better(metric)
    return "improvement" if (mean_effect > 0.0) == higher_better else "regression"


def analyze_cross_scale_stability(
    per_scale: Dict[str, Dict[str, object]],
    scales: List[Dict[str, object]],
    ablation_modes: Optional[List[str]] = None,
    equivalence_margin: Optional[float] = None,
    metric: str = "val_loss",
) -> Dict[str, object]:
    """
    Analyze whether component effects are consistent across scales.

    For each component (delayed_merge_A, delayed_merge_B, balance_loss):
    - Check if effect direction is consistent across scales
    - Check if effect magnitude scales predictably
    - Test for scale × component interaction
    """
    delayed_modes = ablation_modes or list(_DELAYED_MERGE_MODES)
    components = [f"delayed_merge_{mode}" for mode in delayed_modes] + ["balance_loss"]

    cross_scale: Dict[str, object] = {
        "components": {},
        "scale_interactions": {},
        "advisories": [],
    }

    for component in components:
        # Collect effect estimates across scales
        scale_effects = {}
        for scale_name, scale_data in per_scale.items():
            verdicts = scale_data.get("verdicts", {})
            if not verdicts.get("applicable"):
                continue
            for comp in verdicts.get("components", []):
                if comp.get("component") == component:
                    # primary 是 _component_evidence_summary 的输出
                    # （status/reason/evidence），效应量与显著性在
                    # evidence 列表里，不在顶层。
                    entry = _primary_evidence_entry(comp.get("primary"))
                    mean_effect = entry.get("mean_effect") if entry else None
                    scale_effects[scale_name] = {
                        "status": comp.get("status"),
                        "mean_effect": mean_effect,
                        "significant": bool(
                            entry.get("significant", False) if entry is not None else False
                        ),
                        "direction": _component_direction(
                            mean_effect if isinstance(mean_effect, (int, float)) else None,
                            metric,
                        ),
                    }
                    break

        if not scale_effects:
            continue

        # Check direction consistency
        directions = [e.get("direction") for e in scale_effects.values() if e.get("direction")]
        statuses = [e.get("status") for e in scale_effects.values()]

        # 方向数据缺失（所有 scale 都拿不到效应量）时记为未知，
        # 不能当成「方向不一致」——那是与事实相反的裁决。
        direction_consistent: Optional[bool] = len(set(directions)) <= 1 if directions else None
        all_supported = all(s == "supported" for s in statuses) if statuses else False

        cross_scale["components"][component] = {
            "scale_effects": scale_effects,
            "direction_consistent": direction_consistent,
            "all_supported": all_supported,
            "n_scales_tested": len(scale_effects),
        }

        if not direction_consistent and len(directions) > 1:
            cross_scale["advisories"].append(
                f"{component}: effect direction differs across scales "
                f"({', '.join(f'{k}={v}' for k, v in scale_effects.items())})"
            )

        # Fit scaling law if we have numeric effects
        numeric_effects = {
            k: v["mean_effect"]
            for k, v in scale_effects.items()
            if v.get("mean_effect") is not None
        }
        if len(numeric_effects) >= 3:
            cross_scale["scale_interactions"][component] = fit_scaling_law(
                numeric_effects,
                scales,
                metric=metric,
            )

    return cross_scale


def fit_scaling_law(
    scale_effects: Dict[str, float],
    scales: List[Dict[str, object]],
    metric: Optional[str] = None,
) -> Dict[str, object]:
    """
    Fit a power-law scaling relationship: |effect| ~ scale^alpha.

    组件效应量是带符号的指标差（``mean_effect``）：对 lower-is-better
    指标（如 ``val_loss``），改善对应负效应，不能因为 ``effect <= 0``
    就把所有改善规模丢掉。这里按指标方向折算成“改善幅度”
    （``improvement``），并在 log-log 空间拟合
    ``log(|effect|) = intercept + alpha * log(compute_proxy)``；每个点
    同时记录原始 ``effect``、``improvement``、``direction`` 与
    ``magnitude``，零效应/非有限/未知 scale 的点写入 ``skipped`` 并
    给出原因。

    ``metric`` 可选：不传时方向未知，``direction`` 只标记
    ``positive``/``negative``；传入时按 ``metric_higher_is_better``
    标记 ``improvement``/``regression``。无论方向如何，拟合使用
    ``abs(effect)`` 作为效应幅度，因此 all-improvement 与
    all-regression 都能得到同一个幂律指数，方向一致性由调用方
    （``analyze_cross_scale_stability``）单独报告。
    """
    import math

    higher_is_better = None if metric is None else metric_higher_is_better(str(metric))
    scale_to_compute = _scale_compute_proxy(scales)

    points: List[Tuple[float, float]] = []
    skipped: List[Dict[str, object]] = []
    point_details: Dict[str, Dict[str, object]] = {}
    for raw_name, raw_effect in scale_effects.items():
        name = str(raw_name)
        effect = _finite_float(raw_effect)
        if effect is None:
            skipped.append({"scale": name, "reason": "nonfinite_effect"})
            continue
        compute = scale_to_compute.get(name)
        if compute is None:
            skipped.append({"scale": name, "reason": "unknown_scale"})
            continue
        if higher_is_better is None:
            improvement = effect
            direction = (
                "positive" if effect > 0.0 else "negative" if effect < 0.0 else "zero"
            )
        else:
            improvement = effect if higher_is_better else -effect
            direction = (
                "improvement"
                if improvement > 0.0
                else "regression"
                if improvement < 0.0
                else "zero"
            )
        magnitude = abs(effect)
        if magnitude <= 0.0:
            skipped.append({"scale": name, "reason": "zero_effect"})
            continue
        points.append((compute, magnitude))
        point_details[name] = {
            "effect": effect,
            "improvement": improvement,
            "magnitude": magnitude,
            "direction": direction,
            "compute_proxy": compute,
        }

    if len(points) < 3:
        return {
            "available": False,
            "reason": "Insufficient nonzero finite effects for scaling law",
            "fit": "log_log_power_law",
            "effect_basis": "abs(mean_effect)",
            "metric": metric,
            "higher_is_better": higher_is_better,
            "n_points": len(points),
            "skipped": skipped,
        }

    # Linear regression in log-log space: log(|effect|) ~ log(compute)
    x_vals = [math.log(compute) for compute, _ in points]
    y_vals = [math.log(magnitude) for _, magnitude in points]
    n = len(points)

    x_mean = sum(x_vals) / n
    y_mean = sum(y_vals) / n

    x_var = sum((x - x_mean) ** 2 for x in x_vals)
    if x_var == 0:
        return {
            "available": False,
            "reason": "No variance in scale",
            "fit": "log_log_power_law",
            "effect_basis": "abs(mean_effect)",
            "metric": metric,
            "higher_is_better": higher_is_better,
            "n_points": n,
            "skipped": skipped,
        }

    xy_cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    alpha = xy_cov / x_var  # Scaling exponent
    intercept = y_mean - alpha * x_mean

    # R-squared
    y_pred = [intercept + alpha * x for x in x_vals]
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    ss_res = sum((y - yp) ** 2 for y, yp in zip(y_vals, y_pred))
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {
        "available": True,
        "fit": "log_log_power_law",
        "effect_basis": "abs(mean_effect)",
        "metric": metric,
        "higher_is_better": higher_is_better,
        "scaling_exponent": alpha,
        "intercept": intercept,
        "r_squared": r2,
        "n_points": n,
        "points": {
            name: {
                **detail,
                "log_compute": math.log(float(detail["compute_proxy"])),
                "log_magnitude": math.log(float(detail["magnitude"])),
            }
            for name, detail in point_details.items()
        },
        "skipped": skipped,
        "scale_proxy": {
            k: math.log(v) for k, v in scale_to_compute.items() if k in point_details
        },
        "effects_log": {
            name: math.log(float(detail["magnitude"]))
            for name, detail in point_details.items()
        },
    }


def analyze_scaling_laws(
    per_scale: Dict[str, Dict[str, object]],
    scales: List[Dict[str, object]],
    metric: str = "val_loss",
) -> Dict[str, object]:
    """
    Analyze scaling laws for overall performance metrics.

    对每个 mode 在跨规模数据上拟合真正的 log-log 幂律
    ``metric ~ compute^alpha``：只在 ``metric > 0`` 的规模点取
    ``log(metric)`` 作为 y、``log(compute proxy)`` 作为 x；非正、
    非有限、缺 scale/缺均值的点写入 ``skipped`` 并记录原因。
    """
    import math

    higher_is_better = metric_higher_is_better(str(metric))
    scale_to_compute = _scale_compute_proxy(scales)

    scaling_laws: Dict[str, object] = {}

    # Get all modes present
    all_modes = set()
    for scale_data in per_scale.values():
        coverage = scale_data.get("coverage", {})
        for mode in coverage.get("expected_delayed_modes", []):
            all_modes.add(mode)
        all_modes.add("local_base")

    for mode in all_modes:
        # Collect metric value at each scale（balance=off 单元的
        # mode_metric_means；此前该循环只枚举 present_cells 后
        # break，points 从不 append，scaling_laws 恒为空）
        points: List[Tuple[str, float, float]] = []
        skipped: List[Dict[str, object]] = []
        for scale_name, scale_data in per_scale.items():
            name = str(scale_name)
            compute = scale_to_compute.get(name)
            if compute is None:
                skipped.append({"scale": name, "reason": "unknown_scale"})
                continue
            means = scale_data.get("mode_metric_means", {})
            if not isinstance(means, dict):
                skipped.append({"scale": name, "reason": "missing_mode_metric_means"})
                continue
            value = _finite_float(means.get(mode))
            if value is None:
                skipped.append({"scale": name, "reason": "missing_or_nonfinite_metric"})
                continue
            if value <= 0.0:
                skipped.append(
                    {
                        "scale": name,
                        "reason": "non_positive_metric_for_log_log",
                        "value": value,
                    }
                )
                continue
            points.append((name, compute, value))

        if len(points) < 3:
            scaling_laws[mode] = {
                "available": False,
                "reason": "Insufficient positive finite metric points for log-log scaling law",
                "fit": "log_log_power_law",
                "metric": metric,
                "higher_is_better": higher_is_better,
                "n_scales": len(points),
                "skipped": skipped,
            }
            continue

        x_vals = [math.log(compute) for _, compute, _ in points]
        y_vals = [math.log(value) for _, _, value in points]
        n = len(points)
        x_mean = sum(x_vals) / n
        y_mean = sum(y_vals) / n
        x_var = sum((x - x_mean) ** 2 for x in x_vals)
        if x_var <= 0:
            scaling_laws[mode] = {
                "available": False,
                "reason": "No variance in scale",
                "fit": "log_log_power_law",
                "metric": metric,
                "higher_is_better": higher_is_better,
                "n_scales": n,
                "skipped": skipped,
            }
            continue

        xy_cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
        alpha = xy_cov / x_var
        intercept = y_mean - alpha * x_mean
        y_pred = [intercept + alpha * x for x in x_vals]
        y_var_total = sum((y - y_mean) ** 2 for y in y_vals)
        ss_res = sum((y - yp) ** 2 for y, yp in zip(y_vals, y_pred))
        scaling_laws[mode] = {
            "available": True,
            "fit": "log_log_power_law",
            "metric": metric,
            "higher_is_better": higher_is_better,
            "scaling_exponent": alpha,
            "intercept": intercept,
            "r_squared": (1 - (ss_res / y_var_total) if y_var_total > 0 else 0),
            "n_scales": n,
            "points": {
                name: {"compute_proxy": compute, "metric": value}
                for name, compute, value in points
            },
            "skipped": skipped,
        }

    return scaling_laws


def compute_component_stability(
    per_scale: Dict[str, Dict[str, object]],
    scales: List[Dict[str, object]],
    ablation_modes: Optional[List[str]] = None,
    metric: str = "val_loss",
) -> Dict[str, object]:
    """
    Compute overall component stability verdict across scales.

    A component is "stable" if:
    - It is supported at all scales (or at largest scales)
    - Effect direction is consistent
    - No scale × component interaction detected
    """
    delayed_modes = ablation_modes or list(_DELAYED_MERGE_MODES)
    components = [f"delayed_merge_{mode}" for mode in delayed_modes] + ["balance_loss"]

    stability: Dict[str, object] = {
        "components": {},
        "overall": "unknown",
        "blockers": [],
    }

    for component in components:
        scale_statuses: Dict[str, Optional[str]] = {}
        directions = []
        for scale_name, scale_data in per_scale.items():
            verdicts = scale_data.get("verdicts", {})
            for comp in verdicts.get("components", []):
                if comp.get("component") == component:
                    scale_statuses[str(scale_name)] = comp.get("status")
                    # primary 是 _component_evidence_summary 的输出，
                    # 效应量在 evidence 列表里，不在顶层。
                    entry = _primary_evidence_entry(comp.get("primary"))
                    effect = entry.get("mean_effect") if entry is not None else None
                    if isinstance(effect, (int, float)):
                        directions.append(_component_direction(float(effect), metric))
                    break

        if not scale_statuses:
            stability["components"][component] = {
                "status": "missing",
                "reason": "No data across scales",
            }
            continue

        # Check if all supported
        statuses = [s for s in scale_statuses.values() if s is not None]
        all_supported = bool(statuses) and all(s == "supported" for s in statuses)
        # 方向数据缺失时记为未知（None）：没有任何方向证据不能
        # 裁决「方向跨规模翻转」——那是与事实相反的 blocker。
        direction_consistent: Optional[bool] = len(set(directions)) <= 1 if directions else None

        if all_supported and direction_consistent is True:
            comp_status = "stable"
        elif all_supported and direction_consistent is False:
            comp_status = "direction_inconsistent"
            stability["blockers"].append(f"{component}: direction flips across scales")
        elif all_supported:
            comp_status = "stable"
            stability["blockers"].append(f"{component}: 方向数据缺失，无法核对跨规模方向一致性")
        elif any(s == "supported" for s in statuses):
            comp_status = "partially_stable"
        else:
            comp_status = "unstable"

        stability["components"][component] = {
            "status": comp_status,
            "scale_statuses": scale_statuses,
            "directions": directions,
            "direction_consistent": direction_consistent,
        }

    if all(c.get("status") == "stable" for c in stability["components"].values()):
        stability["overall"] = "all_stable"
    elif any(c.get("status") == "direction_inconsistent" for c in stability["components"].values()):
        stability["overall"] = "blocked"
    elif all(
        c.get("status") in ("stable", "partially_stable") for c in stability["components"].values()
    ):
        stability["overall"] = "partially_stable"
    else:
        stability["overall"] = "unstable"

    return stability


def print_multi_scale_ablation_report(analysis: Dict[str, object]) -> None:
    """Print a formatted multi-scale ablation report."""
    print("\n" + "=" * 80)
    print("MULTI-SCALE ABLATION REPORT")
    print("=" * 80)

    print(f"\nScales tested: {', '.join(analysis.get('scales', []))}")
    print(f"Ablation modes: {', '.join(analysis.get('ablation_modes', []))}")

    # Per-scale summary
    print("\n--- Per-Scale Component Verdicts ---")
    for scale_name, scale_data in analysis.get("per_scale", {}).items():
        print(f"\n  Scale: {scale_name}")
        verdicts = scale_data.get("verdicts", {})
        for comp in verdicts.get("components", []):
            status = comp.get("status")
            label = comp.get("label")
            print(f"    {label}: {status}")

    # Cross-scale stability
    print("\n--- Cross-Scale Stability ---")
    cross = analysis.get("cross_scale", {})
    for comp_name, comp_data in cross.get("components", {}).items():
        consistent = comp_data.get("direction_consistent")
        all_supp = comp_data.get("all_supported")
        print(f"  {comp_name}: direction_consistent={consistent}, all_supported={all_supp}")

    # Component stability
    print("\n--- Component Stability Verdict ---")
    stability = analysis.get("component_stability", {})
    print(f"  Overall: {stability.get('overall')}")
    for comp_name, comp_data in stability.get("components", {}).items():
        print(f"  {comp_name}: {comp_data.get('status')}")

    # Scaling laws
    print("\n--- Scaling Laws ---")
    for comp_name, law in analysis.get("scaling_laws", {}).items():
        if law.get("available"):
            print(
                f"  {comp_name}: exponent={law.get('scaling_exponent'):.3f}, R²={law.get('r_squared'):.3f}"
            )

    # Advisories
    all_advisories = []
    for scale_data in analysis.get("per_scale", {}).values():
        all_advisories.extend(scale_data.get("verdicts", {}).get("advisories", []))
    all_advisories.extend(analysis.get("cross_scale", {}).get("advisories", []))
    all_advisories.extend(stability.get("blockers", []))

    if all_advisories:
        print("\n--- Advisories ---")
        for adv in all_advisories:
            print(f"  [adv] {adv}")


# Integration with existing sweep infrastructure
def add_multi_scale_ablation_args(parser: Any) -> None:
    """Add multi-scale ablation arguments to the parser."""
    parser.add_argument(
        "--suite-ablation-scales",
        action="store_true",
        help="Run multi-scale ablation: full factorial at each scale (100M, 200M, 600M, 1.6B).",
    )
    parser.add_argument(
        "--ablation-scales",
        nargs="+",
        type=str,
        default=None,
        metavar="SCALE",
        help="Scales to include in multi-scale ablation (default: all paper scales).",
    )
    parser.add_argument(
        "--ablation-scale-config",
        type=str,
        default=None,
        metavar="JSON",
        help="JSON file with custom scale configurations.",
    )
