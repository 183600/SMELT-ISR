from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any, Callable
from collections import defaultdict
import math
import random

from .part_021_comparison import compare_runs
from .part_025_statistics import (
    paired_t_test,
    welch_t_test,
    cohens_d,
    _t_critical,
    _SIGNIFICANCE_LEVEL,
)
from .part_023_factorial_helpers import (
    _finite_float,
    _stable_factor_key,
    check_controlled_variables,
)
from .part_026_equivalence import _tost_test
from .part_029_ablation import (
    _DELAYED_MERGE_MECHANISM_CONTROLS,
    factorial_effects,
    mechanism_control_report,
)
from .part_030_factorial import _DELAYED_MERGE_MODES
from .part_031_ablation_coverage import ablation_coverage


# Sequential testing boundaries
SEQUENTIAL_BOUNDARIES = {
    "pocock": {
        "description": "Pocock boundary: constant critical value across looks",
        "shape": "constant",
        "calibration": "union_bound_fwer",
    },
    "obrien_fleming": {
        "description": "O'Brien-Fleming: conservative early, liberal late",
        "shape": "t^-0.5",
        "calibration": "union_bound_fwer",
    },
    "wang_tsiatis": {
        "description": "Wang-Tsiatis (rho=0.5): intermediate",
        "shape": "t^-0.25",
        "calibration": "union_bound_fwer",
    },
}


def _sequential_seed_order(
    max_seeds: int,
    randomization_seed: int,
    seeds: Optional[List[int]] = None,
) -> List[int]:
    if seeds is None:
        if isinstance(max_seeds, bool) or not isinstance(max_seeds, int):
            raise ValueError("max_seeds 必须是整数")
        if max_seeds < 1:
            raise ValueError("max_seeds 必须至少为 1")
        pool = list(range(max_seeds))
    else:
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("seeds 必须是非空整数列表")
        if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
            raise ValueError("seeds 必须只包含非负整数")
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds 存在重复随机种子")
        pool = list(seeds)
    if (
        isinstance(randomization_seed, bool)
        or not isinstance(randomization_seed, int)
        or randomization_seed < 0
        or randomization_seed > MAX_SEED
    ):
        raise ValueError(f"randomization_seed 必须是 [0, {MAX_SEED}] 内的整数")
    generator = random.Random(randomization_seed)
    generator.shuffle(pool)
    return pool


def run_sequential_ablation(
    args: Any,
    base_config: Dict[str, Any],
    metric: str = "val_loss",
    ablation_modes: Optional[List[str]] = None,
    max_seeds: int = 20,
    min_seeds: int = 6,
    alpha: float = 0.05,
    beta: float = 0.2,
    boundary: str = "obrien_fleming",
    equivalence_margin: Optional[float] = 0.01,
    futility_threshold: float = 0.1,
    seeds: Optional[List[int]] = None,
    randomization_seed: int = 20261129,
) -> Dict[str, object]:
    """
    Run sequential ablation: add seeds one at a time and test for significance.

    This implements group sequential testing for the ablation components,
    allowing early stopping for efficacy or futility.

    Parameters:
    - max_seeds: Maximum number of seeds to collect
    - min_seeds: Minimum seeds before first test
    - alpha: Type I error rate (spent across looks)
    - beta: Type II error rate (for power)
    - boundary: Sequential boundary type (pocock, obrien_fleming, wang_tsiatis)
    - equivalence_margin: For TOST equivalence testing; a proportion of the
      reference (baseline) cell mean, converted to an absolute margin per
      effect exactly like ``--equivalence-margin`` in ``factorial_effects``
    - futility_threshold: Stop if effect size < threshold with high confidence
    """
    from pathlib import Path
    import subprocess
    import sys

    delayed_modes = ablation_modes or list(_DELAYED_MERGE_MODES)
    arm_modes = ["local_base", *delayed_modes]

    # Add mechanism controls if configured
    if base_config.get("mechanism_controls"):
        for mode in delayed_modes:
            control = _DELAYED_MERGE_MECHANISM_CONTROLS.get(mode)
            if control and control not in arm_modes:
                arm_modes.append(control)

    balance_coef = base_config.get("balance_coef", 0.01)

    all_seeds = _sequential_seed_order(
        max_seeds,
        randomization_seed,
        seeds,
    )
    max_seeds = len(all_seeds)
    if max_seeds < min_seeds:
        raise ValueError("序贯设计至少需要 min_seeds 个种子")

    report: Dict[str, object] = {
        "metric": metric,
        "max_seeds": max_seeds,
        "min_seeds": min_seeds,
        "alpha": alpha,
        "beta": beta,
        "boundary": boundary,
        "randomization_seed": randomization_seed,
        "seed_order": list(all_seeds),
        "equivalence_margin": equivalence_margin,
        "futility_threshold": futility_threshold,
        "looks": [],
        "final_verdict": None,
        "seeds_used": 0,
        "stopped_early": False,
        "stop_reason": None,
        "advisories": [],
    }

    boundaries = compute_sequential_boundaries(
        max_seeds - min_seeds + 1,
        alpha=alpha,
        shape=boundary,
    )

    completed_seeds = 0
    completed_looks = 0
    decision_boundary = None
    all_run_paths = []

    for seed in all_seeds:
        completed_seeds += 1

        # Run all conditions for this seed
        seed_paths = []
        for mode in arm_modes:
            for coefficient in (0.0, balance_coef):
                run_label = f"seq_{mode}_bal{format(coefficient, 'g')}_seed{seed}"
                run_dir = Path(base_config["out"]) / run_label
                run_dir.mkdir(parents=True, exist_ok=True)

                cmd = [
                    sys.executable,
                    "experiment.py",
                    "--data",
                    str(base_config["data"]),
                    "--mode",
                    mode,
                    "--balance-coef",
                    str(coefficient),
                    "--seed",
                    str(seed),
                    "--out",
                    str(run_dir),
                    "--steps",
                    str(base_config.get("steps", 1000)),
                ]

                for key in [
                    "batch_size",
                    "lr",
                    "warmup_steps",
                    "weight_decay",
                    "grad_clip",
                    "seq_len",
                    "d_model",
                    "n_heads",
                    "n_layers",
                    "n_experts",
                    "expert_hidden",
                    "top_k",
                    "k1",
                    "k2",
                    "residual_scale",
                    "residual_scaling",
                    "n_kv_heads",
                    "init_scheme",
                    "dense_fnn_hidden",
                    "document_masks",
                    "group_separator",
                    "eval_interval",
                    "eval_batches",
                    "early_stop_patience",
                    "early_stop_min_delta",
                    "amp_dtype",
                    "device",
                    "allow_tf32",
                    "grad_checkpoint",
                    "compile",
                ]:
                    if key in base_config:
                        cmd.extend([f"--{key.replace('_', '-')}", str(base_config[key])])
                for option, key in (
                    ("--hypothesis", "hypothesis"),
                    ("--rq", "research_question"),
                    ("--primary-metric", "primary_metric"),
                    ("--common-step", "common_step"),
                    ("--budget-match", "budget_match"),
                ):
                    value = base_config.get(key)
                    if value is not None and value != "":
                        cmd.extend([option, str(value)])
                preregistration = base_config.get(
                    "preregistration_path",
                    base_config.get("preregistration"),
                )
                if isinstance(preregistration, (str, Path)) and str(preregistration):
                    cmd.extend(["--preregistration", str(preregistration)])

                print(f"[sequential] Seed {seed}: {run_label}")
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    seed_paths.append(str(run_dir))
                else:
                    print(f"[sequential] FAILED: {run_label}")

        all_run_paths.extend(seed_paths)

        # Analyze after each seed (or batch)
        if completed_seeds >= min_seeds:
            rows = compare_runs(all_run_paths)
            # 逐次查看也必须核对受控变量：中期功效停机同样是在
            # 下结论，如果臂间协议（除 mode/balance_coef 外）不一致，
            # 停机依据本身就是混杂对比，不能作为早期成功的证据。
            controlled = check_controlled_variables(rows, ["mode", "balance_coef"])
            look_result = analyze_sequential_look(
                rows=rows,
                look_number=completed_seeds - min_seeds + 1,
                total_looks=max_seeds - min_seeds + 1,
                alpha=alpha,
                beta=beta,
                equivalence_margin=equivalence_margin,
                boundary=boundaries[completed_seeds - min_seeds],
                boundary_type=boundary,
                futility_threshold=futility_threshold,
                metric=metric,
                ablation_modes=ablation_modes,
                controlled_variables=controlled,
            )
            completed_looks += 1
            decision_boundary = look_result.get("boundary")

            report["looks"].append(look_result)

            # Check stopping rules
            if look_result.get("stop_for_efficacy"):
                report["final_verdict"] = "efficacy"
                report["stopped_early"] = True
                report["stop_reason"] = "Efficacy boundary crossed"
                report["seeds_used"] = completed_seeds
                break

            if look_result.get("stop_for_futility"):
                report["final_verdict"] = "futility"
                report["stopped_early"] = True
                report["stop_reason"] = "Futility boundary crossed"
                report["seeds_used"] = completed_seeds
                break

            if look_result.get("stop_for_equivalence"):
                report["final_verdict"] = "equivalence"
                report["stopped_early"] = True
                report["stop_reason"] = "Equivalence established"
                report["seeds_used"] = completed_seeds
                break

    if not report["stopped_early"]:
        report["final_verdict"] = "inconclusive"
        report["seeds_used"] = completed_seeds
        report["stop_reason"] = "Max seeds reached"

    # Final analysis with all collected seeds
    if all_run_paths:
        final_rows = compare_runs(all_run_paths)
        report["final_analysis"] = analyze_final_sequential(
            final_rows,
            metric=metric,
            ablation_modes=ablation_modes,
            equivalence_margin=equivalence_margin,
            alpha=alpha,
            boundary_type=boundary,
            n_looks=max(completed_looks, 1),
            decision_boundary=decision_boundary,
        )

    return report


def analyze_sequential_look(
    rows: List[Dict[str, object]],
    look_number: int,
    total_looks: int,
    alpha: float,
    beta: float,
    equivalence_margin: Optional[float],
    boundary: Dict[str, object],
    metric: str,
    ablation_modes: Optional[List[str]] = None,
    boundary_type: str = "obrien_fleming",
    futility_threshold: float = 0.1,
    controlled_variables: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Analyze a single sequential look.

    ``controlled_variables`` 是当次查看的受控变量检查结果：
    臂间协议不一致时，本次查看的效应差异无法归因到声明的因子，
    功效/等价停机被抑制（继续收集种子），futility 停机保留
    （它是保守方向，不会把混杂误判成早期成功）。

    ``ablation_coverage`` 的结果同样作为停机门：被结构设置/
    路由宽度/计算量/参数量/数值失败混杂的效应（与
    ``annotate_factorial_confounds`` 同口径，见
    ``_effect_coverage_confounds``）不能作为功效或等价停机的
    依据，逐效应记入 ``coverage_confounds``；futility 停机保留。
    """
    from .part_027_aggregation import aggregate_runs

    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("序贯 alpha 必须落在 (0, 1) 内")
    if not 0.0 < float(beta) < 1.0:
        raise ValueError("beta 必须落在 (0, 1) 内")
    if not 0.0 < float(futility_threshold) < 1.0:
        raise ValueError("futility_threshold 必须落在 (0, 1) 内")
    if total_looks < 1 or not 1 <= look_number <= total_looks:
        raise ValueError("look_number 必须落在 [1, total_looks] 内")

    coverage = ablation_coverage(rows, ["mode", "balance_coef"], ablation_modes)
    aggregates = aggregate_runs(rows, ["mode", "balance_coef"])
    factorial = factorial_effects(
        aggregates,
        ["mode", "balance_coef"],
        metric,
        equivalence_margin,
    )
    effects = [
        effect
        for effect in factorial.get("effects", [])
        if isinstance(effect, dict) and _finite_float(effect.get("p_value")) is not None
    ]
    family_alpha = float(alpha) / len(effects) if effects else float(alpha)
    shape = str(boundary.get("shape") or boundary_type)
    family_boundaries = compute_sequential_boundaries(
        total_looks,
        alpha=family_alpha,
        shape=shape,
    )
    current_boundary = {
        **family_boundaries[look_number - 1],
        "family_alpha": family_alpha,
    }
    critical_p = float(current_boundary["critical_p"])

    result: Dict[str, object] = {
        "look": look_number,
        "n_seeds": len({row.get("seed") for row in rows if row.get("seed") is not None}),
        "boundary": current_boundary,
        "alpha": float(alpha),
        "family_alpha": family_alpha,
        "n_effects": len(effects),
        "futility_threshold": float(futility_threshold),
        "components": {},
        "stop_for_efficacy": False,
        "stop_for_futility": False,
        "stop_for_equivalence": False,
        # 消融覆盖检查里会让效应不可归因的混杂（按效应列出）：
        # 被混杂的效应不能作为功效/等价停机的依据。
        "coverage_confounds": {},
    }

    # 受控变量门：协议违规时本次查看的对比不是单因子差异，
    # 不能作为停机依据。功效/等价停机被抑制并点名违规键；
    # futility 停机保留（放弃收集种子不会产生假阳性结论）。
    protocol_violations: List[str] = []
    if isinstance(controlled_variables, dict):
        violations = controlled_variables.get("violations") or []
        protocol_violations = sorted(
            {
                str(violation.get("key"))
                for violation in violations
                if isinstance(violation, dict) and violation.get("key") is not None
            }
        )
        result["protocol_ok"] = not protocol_violations
        result["protocol_violation_keys"] = protocol_violations
        if protocol_violations:
            result["advisories"] = [
                "受控变量检查未通过（"
                + ", ".join(protocol_violations)
                + "）：本次查看的效应差异无法归因到声明因子，"
                "功效/等价停机被抑制；请统一协议后重跑或把该键"
                "显式声明为实验因子"
            ]

    if factorial.get("applicable"):
        for effect in effects:
            comp_name = str(effect.get("effect_name"))
            t_stat = _finite_float(effect.get("t"))
            p_val = _finite_float(effect.get("p_value"))
            mean_effect = _finite_float(effect.get("mean_effect"))
            se = _finite_float(effect.get("se"))
            df = _finite_float(effect.get("df"))
            if p_val is None:
                continue
            effect_confounds = _effect_coverage_confounds(
                coverage,
                effect.get("delayed_mode"),
            )
            if effect_confounds:
                result["coverage_confounds"][comp_name] = effect_confounds
            significant = bool(effect.get("significant"))
            observed_z = (
                abs(mean_effect / se)
                if mean_effect is not None and se is not None and se > 0.0
                else None
            )
            if (
                significant
                and p_val <= critical_p
                and not protocol_violations
                and not effect_confounds
            ):
                result["stop_for_efficacy"] = True
                result["components"][comp_name] = {
                    "z": observed_z,
                    "t": t_stat,
                    "p": p_val,
                    "critical_p": critical_p,
                    "effect": mean_effect,
                    "verdict": "efficacy",
                }
            if not significant and comp_name not in result["components"] and observed_z is not None:
                info_frac = float(current_boundary.get("information_fraction", 1.0))
                cp = conditional_power(
                    mean_effect,
                    se,
                    family_alpha,
                    observed_z,
                    info_fraction=info_frac,
                )
                if cp < float(futility_threshold):
                    result["stop_for_futility"] = True
                    result["components"][comp_name] = {
                        "z": observed_z,
                        "t": t_stat,
                        "p": p_val,
                        "effect": mean_effect,
                        "conditional_power": cp,
                        "verdict": "futility",
                    }
            # ``equivalence_margin`` 是相对参考单元（基线）均值的比例
            # （见 part_026 _attach_power_equivalence / factor_contrasts）：
            # TOST 需要绝对界 = 相对界 × |基线均值|，即 factorial_effects
            # 经 _attach_power_equivalence 写到效应上的
            # equivalence_margin_abs。直接把相对界当绝对界用，会在
            # val_loss≈3 时把界收紧 3 倍、在 accuracy≈0.5 时放宽 2 倍。
            # 基线均值为 0 或效应缺参考均值时绝对界无定义，不做 TOST。
            margin_abs = _finite_float(effect.get("equivalence_margin_abs"))
            if (
                equivalence_margin is not None
                and equivalence_margin > 0
                and margin_abs is not None
                and margin_abs > 0.0
                and mean_effect is not None
                and se is not None
                and df is not None
                and se > 0.0
            ):
                tost = _tost_test(
                    mean_effect,
                    se,
                    df,
                    margin_abs,
                    family_alpha,
                )
                tost_p = _finite_float(tost.get("tost_p_value")) if isinstance(tost, dict) else None
                entry = result["components"].setdefault(comp_name, {})
                entry["equivalence_margin_abs"] = margin_abs
                entry["equivalence_check"] = bool(tost_p is not None and tost_p <= family_alpha)
                if tost_p is not None:
                    entry["tost_p_value"] = tost_p
                if (
                    entry["equivalence_check"]
                    and abs(mean_effect) < margin_abs
                    and not protocol_violations
                    and not effect_confounds
                ):
                    result["stop_for_equivalence"] = True

    # 消融覆盖门：与受控变量门同理，混杂效应上的功效/等价停机
    # 被抑制并点名；futility 停机保留。
    if result["coverage_confounds"]:
        confounded_names = sorted(result["coverage_confounds"])
        result.setdefault("advisories", []).append(
            "消融覆盖检查报告混杂（涉及效应 "
            + ", ".join(confounded_names)
            + "）：这些效应的差异不能归因到声明因子，功效/等价停机"
            "被抑制；请统一结构/计算量设置或补齐失败运行后重跑"
        )
    return result


def _effect_coverage_confounds(
    coverage: Optional[Dict[str, object]],
    delayed_mode: object,
) -> List[str]:
    """消融覆盖检查里会让某方案（delayed_mode）的效应不可归因的混杂类型。

    与 part_036 ``annotate_factorial_confounds`` 同口径：消融单元
    之间的结构设置混杂影响全部主效应/交互；路由宽度、计算量、
    参数量与数值失败混杂只涉及特定方案（或 local_base）。
    """
    if not isinstance(coverage, dict):
        return []
    confounds: List[str] = []
    if coverage.get("structural_confounds"):
        confounds.append("structural_confounds")
    mode = str(delayed_mode)
    if any(
        isinstance(entry, dict) and str(entry.get("delayed_mode")) == mode
        for entry in (coverage.get("width_confounds") or [])
    ):
        confounds.append("width_confounds")
    for key in ("compute_parity", "capacity_parity"):
        if any(
            isinstance(entry, dict)
            and not entry.get("matched")
            and str(entry.get("delayed_mode")) == mode
            for entry in (coverage.get(key) or [])
        ):
            confounds.append(key)
    if any(
        isinstance(entry, dict)
        and {"local_base", mode} & {str(value) for value in (entry.get("affected_modes") or [])}
        for entry in (coverage.get("attrition_confounds") or [])
    ):
        confounds.append("attrition_confounds")
    return confounds


def conditional_power(
    observed_effect: float,
    se: float,
    alpha: float,
    current_z: float,
    info_fraction: float = 1.0,
) -> float:
    """
    Compute conditional power given current data.

    Probability of rejecting H0 at final analysis given current effect estimate.
    Uses current_z directly (avoids redundant recomputation from observed_effect/se).

    When called at an interim look with information fraction t < 1, the interim
    z-statistic has se = sigma/sqrt(n_interim) while the final analysis will use
    se = sigma/sqrt(n_final). If the current effect estimate is the true effect,
    the expected final z is current_z / sqrt(t), not current_z itself.

    Parameters
    ----------
    info_fraction : float
        Information fraction t = n_interim / n_final (default 1.0 = final analysis).
        When t < 1, the function adjusts: expected_final_z = current_z / sqrt(t).
        This correction is essential for interim futility monitoring: without it,
        conditional power is systematically underestimated at interim looks,
        potentially triggering premature futility stopping.
    """
    z_alpha = _t_critical(float("inf"), alpha) or 1.96

    # Adjust current_z for information fraction: the interim z has
    # se_interim = sigma/sqrt(n_interim), while the final z will have
    # se_final = sigma/sqrt(n_final). Under H1 (effect = observed),
    # E[z_final] = effect/se_final = (effect/se_interim) * sqrt(n_interim/n_final)
    #            = current_z / sqrt(t).
    if info_fraction > 0.0 and info_fraction < 1.0:
        expected_final_z = abs(current_z) / math.sqrt(info_fraction)
    else:
        expected_final_z = abs(current_z)

    # Power = P(Z > z_alpha - expected_final_z) + P(Z < -z_alpha - expected_final_z)
    # Using normal approximation (erfc for numerical stability in tails)
    from math import erfc, sqrt

    power = 0.5 * erfc((z_alpha - expected_final_z) / sqrt(2)) + 0.5 * erfc(
        (z_alpha + expected_final_z) / sqrt(2)
    )

    return max(0.0, min(1.0, power))


def analyze_final_sequential(
    rows: List[Dict[str, object]],
    metric: str,
    ablation_modes: Optional[List[str]] = None,
    equivalence_margin: Optional[float] = None,
    alpha: float = 0.05,
    boundary_type: str = "obrien_fleming",
    n_looks: int = 1,
    decision_boundary: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Final analysis with all collected seeds, adjusting for sequential testing.
    """
    from .part_027_aggregation import aggregate_runs
    from .part_029_ablation import ablation_component_verdicts

    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("序贯 alpha 必须落在 (0, 1) 内")
    if n_looks < 1:
        raise ValueError("n_looks 必须至少为 1")

    coverage = ablation_coverage(rows, ["mode", "balance_coef"], ablation_modes)
    aggregates = aggregate_runs(rows, ["mode", "balance_coef"])
    factorial = factorial_effects(aggregates, ["mode", "balance_coef"], metric, equivalence_margin)
    mechanism = mechanism_control_report(
        aggregates,
        ["mode", "balance_coef"],
        metric,
        equivalence_margin,
        controlled_variables=check_controlled_variables(rows, ["mode", "balance_coef"]),
        expected_modes=coverage.get("expected_delayed_modes"),
        rows=rows,
    )

    effects = [effect for effect in factorial.get("effects", []) if isinstance(effect, dict)]
    family_alpha = float(alpha) / len(effects) if effects else float(alpha)
    if decision_boundary is not None:
        final_boundary = dict(decision_boundary)
        family_alpha = float(final_boundary.get("family_alpha", family_alpha))
    else:
        final_boundary = dict(
            compute_sequential_boundaries(
                n_looks,
                alpha=family_alpha,
                shape=boundary_type,
            )[-1]
        )
    critical_p = float(final_boundary["critical_p"])

    for effect in effects:
        p_value = _finite_float(effect.get("p_value"))
        effect["significant_holm"] = bool(effect.get("significant"))
        effect["p_value_sequential_threshold"] = critical_p
        effect["sequential_significant"] = bool(p_value is not None and p_value <= critical_p)
        effect["significant"] = effect["sequential_significant"]
        if not effect["sequential_significant"]:
            effect["claim"] = "not_significant"
        elif effect.get("kind") == "interaction":
            effect["claim"] = "interaction_detected"
        elif effect.get("direction") == "improvement":
            effect["claim"] = "supports_component"
        elif effect.get("direction") == "regression":
            effect["claim"] = "harms_component"
        else:
            effect["claim"] = "not_significant"
        # 显著但 TOST 判定落在等价界内的效应没有预注册意义上的
        # 实际效应：factorial_effects 已把这类 claim 降级为
        # not_practically_significant，序贯重判时按方向重新赋值
        # 会把它写回 supports_component。与 part_029 的同一段
        # 判定保持同一口径。
        if effect["claim"] == "supports_component" and effect.get("equivalent"):
            effect["claim"] = "not_practically_significant"

    verdicts = None
    if factorial.get("applicable"):
        verdicts = ablation_component_verdicts(factorial, coverage, mechanism=mechanism)

    seeds_used = len({row.get("seed") for row in rows if row.get("seed") is not None})

    return {
        "coverage": coverage,
        "factorial": factorial,
        "mechanism": mechanism,
        "verdicts": verdicts,
        "n_seeds": seeds_used,
        "n_looks": int(n_looks),
        "alpha": float(alpha),
        "family_alpha": family_alpha,
        "boundary": final_boundary,
        "critical_p": critical_p,
        "sequential_adjustment": (
            "union-bound alpha-spending boundary with family-wise error "
            "control across effects and looks"
        ),
    }


def run_adaptive_experiment(
    args: Any,
    base_config: Dict[str, Any],
    metric: str = "val_loss",
    ablation_modes: Optional[List[str]] = None,
    adaptation_rules: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, object]:
    """
    Run adaptive experiment design: modify experiment parameters based on interim results.

    Adaptation rules can include:
    - Increase seeds for underpowered components
    - Drop arms that are clearly inferior
    - Adjust balance_coef for modes showing instability
    - Change compute allocation across scales
    """
    # This is a framework - specific adaptations would be implemented per experiment
    default_rules = [
        {
            "name": "increase_seeds_underpowered",
            "condition": "any component has conditional_power < 0.5",
            "action": "add_seeds",
            "params": {"additional_seeds": 5},
        },
        {
            "name": "drop_inferior_arms",
            "condition": "any mode shows harm with p < 0.01",
            "action": "drop_mode",
            "params": {"harm_threshold": -0.01},
        },
        {
            "name": "stabilize_balance",
            "condition": "high attrition in balance=on arm",
            "action": "reduce_balance_coef",
            "params": {"factor": 0.5},
        },
    ]

    rules = adaptation_rules or default_rules

    return {
        "applicable": False,
        "reason": "Adaptive experiment design requires interactive execution framework. "
        "Rules defined but need integration with experiment orchestration.",
        "rules": rules,
        "design_guidance": [
            "1. Run initial batch of seeds (e.g., 6)",
            "2. Analyze interim results",
            "3. Apply adaptation rules",
            "4. Modify experiment plan (add/drop arms, adjust params)",
            "5. Continue with updated plan",
            "6. Repeat until stopping criteria met",
        ],
    }


def print_sequential_report(report: Dict[str, object]) -> None:
    """Print formatted sequential testing report."""
    print("\n" + "=" * 80)
    print("SEQUENTIAL TESTING REPORT")
    print("=" * 80)

    print(f"\nMetric: {report.get('metric')}")
    print(f"Max seeds: {report.get('max_seeds')}")
    print(f"Min seeds: {report.get('min_seeds')}")
    print(f"Alpha: {report.get('alpha')}")
    print(f"Beta: {report.get('beta')}")
    print(f"Boundary: {report.get('boundary')}")

    print(f"\nFinal verdict: {report.get('final_verdict')}")
    print(f"Seeds used: {report.get('seeds_used')}")
    print(f"Stopped early: {report.get('stopped_early')}")
    print(f"Stop reason: {report.get('stop_reason')}")

    # Looks
    print("\n--- Sequential Looks ---")
    for look in report.get("looks", []):
        print(f"\n  Look {look.get('look')}: n_seeds={look.get('n_seeds')}")
        print(f"    Efficacy boundary (z): {look.get('boundary', {}).get('efficacy_z', 0):.3f}")
        print(f"    Futility boundary (z): {look.get('boundary', {}).get('futility_z', 0):.3f}")
        for comp, data in look.get("components", {}).items():
            print(
                f"    {comp}: z={data.get('z', 0):.3f}, p={data.get('p', 1):.4f}, "
                f"effect={data.get('effect', 0):.6f}, verdict={data.get('verdict')}"
            )

    # Final analysis
    final = report.get("final_analysis", {})
    if final:
        print("\n--- Final Analysis ---")
        verdicts = final.get("verdicts", {})
        for comp in verdicts.get("components", []):
            print(f"  {comp.get('label')}: {comp.get('status')}")

    # Advisories
    if report.get("advisories"):
        print("\n--- Advisories ---")
        for adv in report["advisories"]:
            print(f"  [adv] {adv}")
