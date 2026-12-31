from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Any
from collections import defaultdict
import math

from .part_021_comparison import compare_runs
from .part_027_aggregation import aggregate_runs
from .part_060_cross_metric import _primary_evidence_entry
from .part_053_multi_scale_ablation import (
    _append_cli_option,
    _append_hypothesis_option,
)
from .part_029_ablation import (
    factorial_effects,
    mechanism_control_report,
    _DELAYED_MERGE_MECHANISM_CONTROLS,
)
from .part_031_ablation_coverage import ablation_coverage
from .part_030_factorial import _DELAYED_MERGE_MODES
from .part_023_factorial_helpers import (
    _finite_float,
    _stable_factor_key,
    check_controlled_variables,
)
from .part_027_aggregation import metric_higher_is_better
from .part_025_statistics import paired_t_test, welch_t_test, cohens_d


def _observed_cross_dataset_components(
    per_dataset: Dict[str, Dict[str, object]],
) -> List[str]:
    """从逐数据集 verdicts 的并集按首次出现顺序提取实际评估组件。"""
    observed: List[str] = []
    for data in per_dataset.values():
        if not isinstance(data, dict):
            continue
        verdicts = data.get("verdicts") or {}
        if not isinstance(verdicts, dict):
            continue
        for component in verdicts.get("components", []) or []:
            if not isinstance(component, dict):
                continue
            name = component.get("component")
            if isinstance(name, str) and name and name not in observed:
                observed.append(name)
    return observed


def _resolve_cross_dataset_components(
    per_dataset: Dict[str, Dict[str, object]],
    components: Optional[Sequence[str]] = None,
    ablation_modes: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """确定跨数据集分析实际纳入对比的组件集合。

    返回 ``(resolved, declared, missing)``：

    - ``declared``：调用方显式给出的 ``components``，否则按
      ``ablation_modes``（缺省为默认延迟合并模式全集）推导为
      ``delayed_merge_<mode>`` + ``balance_loss``；
    - ``resolved``：``declared`` 中实际有数据的组件（保持声明顺序），
      再追加声明之外的实测组件（避免静默漏掉数据）；
    - ``missing``：声明了但任何数据集结果中都没有的组件。它们
      不计入对比总数，避免把「未运行/无数据」的组件算进
      ``not_robust`` 判定。
    """
    observed = _observed_cross_dataset_components(per_dataset)
    if components is not None:
        declared = [str(name) for name in dict.fromkeys(components)]
    else:
        modes = (
            list(dict.fromkeys(str(mode) for mode in ablation_modes))
            if ablation_modes
            else list(_DELAYED_MERGE_MODES)
        )
        declared = [f"delayed_merge_{mode}" for mode in modes] + ["balance_loss"]
    resolved = [name for name in declared if name in observed]
    for name in observed:
        if name not in resolved:
            resolved.append(name)
    missing = [name for name in declared if name not in observed]
    return resolved, declared, missing


def _cross_dataset_advisories(
    label: str,
    declared: List[str],
    missing: List[str],
    insufficient: Optional[List[str]] = None,
) -> List[str]:
    """显式披露「声明但未评估」与「有效数据集不足」的组件。"""
    advisories: List[str] = []
    if missing:
        advisories.append(
            f"{label}：应分析组件 {', '.join(declared)} 中，"
            f"{', '.join(missing)} 未在任何数据集的评估结果中出现"
            "（未运行或数据缺失），不计入对比总数，也不作为 "
            "not_robust 判定的依据"
        )
    if insufficient:
        advisories.append(
            f"{label}：组件 {', '.join(insufficient)} 的有效数据集不足 2 个，"
            "未参与合并/一致性判定"
        )
    return advisories


def run_cross_dataset_validation(
    args: Any,
    base_config: Dict[str, Any],
    datasets: List[Dict[str, Any]],
    metric: str = "val_loss",
    ablation_modes: Optional[List[str]] = None,
    n_seeds: int = 3,
) -> Dict[str, object]:
    """
    Run cross-dataset validation: train and evaluate on multiple datasets.

    This tests whether experimental conclusions generalize across
    different data distributions.
    """
    from pathlib import Path
    import subprocess
    import sys

    all_run_paths = []
    # 名称默认值只在这里算一次：运行循环与分析循环必须用同一份
    # 名字（此前运行侧默认 "unknown"、分析侧默认 "dataset_i"，
    # 清单项缺 name 时两边对不上，每个数据集都报 No runs found）。
    dataset_names = [str(d.get("name", f"dataset_{i}")) for i, d in enumerate(datasets)]
    # 运行目录名 → 数据集名的映射：compare_runs 的行只带目录名，
    # 不带数据集标签；不做这个映射，逐数据集的单因子检查
    # （覆盖/受控变量/机制对照）会因为过滤结果恒为空而静默失效。
    dataset_by_run: Dict[str, str] = {}

    for dataset, dataset_name in zip(datasets, dataset_names):
        dataset_path = dataset.get("path")
        if not dataset_path:
            continue

        # Run full ablation on this dataset
        run_paths = run_ablation_on_dataset(
            args=args,
            base_config=base_config,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            ablation_modes=ablation_modes,
            n_seeds=n_seeds,
        )
        all_run_paths.extend(run_paths)
        for run_path in run_paths:
            dataset_by_run[Path(run_path).name] = dataset_name

    # Analyze cross-dataset results
    rows = compare_runs(all_run_paths)
    for row in rows:
        dataset_name = dataset_by_run.get(str(row.get("run")))
        if dataset_name is not None:
            row["dataset"] = dataset_name
    analysis = analyze_cross_dataset_results(rows, dataset_names, metric, ablation_modes)

    return analysis


def run_ablation_on_dataset(
    args: Any,
    base_config: Dict[str, Any],
    dataset_name: str,
    dataset_path: str,
    ablation_modes: Optional[List[str]] = None,
    n_seeds: int = 3,
) -> List[str]:
    """Run the standard ablation suite on a single dataset."""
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
    run_paths = []

    for mode in arm_modes:
        for coefficient in (0.0, balance_coef):
            for seed in range(n_seeds):
                run_label = (
                    f"crossds_{dataset_name}_{mode}_bal{format(coefficient, 'g')}_seed{seed}"
                )
                run_dir = Path(base_config["out"]) / run_label
                run_dir.mkdir(parents=True, exist_ok=True)

                cmd = [
                    sys.executable,
                    "experiment.py",
                    "--data",
                    dataset_path,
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

                # Add other config。这份透传清单必须覆盖受控变量
                # 协议里会改变实验单元口径的键：漏掉 dense_fnn_hidden
                # 等键时，子运行会静默回退到 CLI 默认值——各数据集
                # 的「同一配置」臂实际上结构不同，跨数据集对比就
                # 同时改变了数据集与结构两个因子。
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
                        _append_cli_option(cmd, key, base_config[key])
                _append_hypothesis_option(cmd, base_config.get("hypothesis"))

                print(f"[cross-dataset] {dataset_name}: {run_label}")
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    run_paths.append(str(run_dir))
                else:
                    print(f"[cross-dataset] FAILED: {run_label}")

    return run_paths


def analyze_cross_dataset_results(
    rows: List[Dict[str, object]],
    dataset_names: List[str],
    metric: str,
    ablation_modes: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Analyze results across datasets.

    Performs:
    1. Per-dataset ablation analysis
    2. Cross-dataset component consistency (meta-analysis)
    3. Dataset heterogeneity quantification
    4. Generalization gap analysis
    """
    from .part_027_aggregation import aggregate_runs

    delayed_modes = ablation_modes or list(_DELAYED_MERGE_MODES)

    report: Dict[str, object] = {
        "metric": metric,
        "datasets": dataset_names,
        "ablation_modes": delayed_modes,
        # 数据集是声明因子：跨数据集直接汇总是 dataset × mode ×
        # balance 的多因素对比，组件归因只在逐数据集分析内做
        # （每个数据集内部仍是 mode × balance 的单因子设计），
        # 元分析只合并逐数据集的组件效应，不跨数据集聚合原始格。
        "factors_note": (
            "dataset 是声明因子：跨数据集汇总是多因素对比，"
            "组件归因以逐数据集的 mode × balance 单因子分析为准"
        ),
        "per_dataset": {},
        "cross_dataset": {},
        "meta_analysis": {},
        "heterogeneity": {},
        "generalization": {},
        "advisories": [],
    }

    # Per-dataset analysis
    for dataset in dataset_names:
        ds_rows = [r for r in rows if r.get("dataset") == dataset]
        if not ds_rows:
            report["advisories"].append(f"No runs found for dataset {dataset}")
            continue

        # Standard ablation analysis
        coverage = ablation_coverage(ds_rows, ["mode", "balance_coef"], ablation_modes)
        aggregates = aggregate_runs(ds_rows, ["mode", "balance_coef"])
        factorial = factorial_effects(aggregates, ["mode", "balance_coef"], metric)
        mechanism = mechanism_control_report(
            aggregates,
            ["mode", "balance_coef"],
            metric,
            controlled_variables=check_controlled_variables(ds_rows, ["mode", "balance_coef"]),
            expected_modes=coverage.get("expected_delayed_modes"),
            rows=ds_rows,
        )

        verdicts = None
        if factorial.get("applicable"):
            from .part_029_ablation import ablation_component_verdicts

            verdicts = ablation_component_verdicts(factorial, coverage, mechanism=mechanism)

        report["per_dataset"][dataset] = {
            "coverage": coverage,
            "factorial": factorial,
            "mechanism": mechanism,
            "verdicts": verdicts,
            "n_runs": len(ds_rows),
        }

    # Cross-dataset meta-analysis
    report["meta_analysis"] = run_meta_analysis(
        report["per_dataset"], metric, ablation_modes=delayed_modes
    )

    # Heterogeneity analysis
    report["heterogeneity"] = analyze_heterogeneity(
        report["per_dataset"], metric, ablation_modes=delayed_modes
    )

    # Generalization analysis
    report["generalization"] = analyze_generalization(
        report["per_dataset"], metric, ablation_modes=delayed_modes
    )

    # 三个子分析的组件清单/缺失组件 advisory 汇总到顶层，避免
    # 未运行组件被静默忽略或误计入 not_robust。
    for section_key in ("meta_analysis", "heterogeneity", "generalization"):
        section = report.get(section_key)
        if isinstance(section, dict):
            report["advisories"].extend(section.get("advisories", []) or [])

    return report


def run_meta_analysis(
    per_dataset: Dict[str, Dict[str, object]],
    metric: str,
    components: Optional[Sequence[str]] = None,
    ablation_modes: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Meta-analysis of component effects across datasets.

    Uses fixed-effect and random-effects models to combine
    effect sizes across datasets. ``components``/``ablation_modes``
    缺省时从 ``per_dataset`` 实际出现的组件派生（不再写死
    A/B/balance_loss）；只有实际有数据的组件参与合并与 overall
    判定，声明但无数据的组件记录在 ``missing_components`` 并给出
    advisory。
    """
    resolved_components, declared, missing = _resolve_cross_dataset_components(
        per_dataset, components, ablation_modes
    )
    meta: Dict[str, object] = {
        "components": {},
        "overall": {},
        "declared_components": declared,
        "evaluated_components": [],
        "missing_components": missing,
        "advisories": [],
    }

    for comp in resolved_components:
        # Collect effect sizes and standard errors from each dataset
        # primary 是 _component_evidence_summary 的输出（status/
        # reason/evidence），效应量与 se 在 evidence 列表里，不在
        # 顶层——直接读顶层会恒拿不到，元分析恒 insufficient。
        effects = []
        for dataset, data in per_dataset.items():
            if not isinstance(data, dict):
                continue
            verdicts = data.get("verdicts") or {}
            if not isinstance(verdicts, dict):
                continue
            for c in verdicts.get("components", []) or []:
                if isinstance(c, dict) and c.get("component") == comp:
                    entry = _primary_evidence_entry(c.get("primary"))
                    mean_effect = entry.get("mean_effect") if entry else None
                    se = entry.get("se") if entry else None
                    n = entry.get("n_pairs", 0) if entry is not None else 0
                    se_value = (
                        float(se)
                        if isinstance(se, (int, float)) and math.isfinite(float(se))
                        else None
                    )
                    effect_value = (
                        float(mean_effect)
                        if isinstance(mean_effect, (int, float))
                        and math.isfinite(float(mean_effect))
                        else None
                    )
                    if effect_value is not None and se_value is not None and se_value > 0:
                        effects.append(
                            {
                                "dataset": dataset,
                                "effect": effect_value,
                                "se": se_value,
                                "n": n,
                                "weight": 1.0 / (se_value**2),  # Inverse variance weight
                            }
                        )
                    break

        if len(effects) < 2:
            meta["components"][comp] = {"applicable": False, "reason": "Insufficient datasets"}
            continue

        # Fixed-effect meta-analysis
        total_weight = sum(e["weight"] for e in effects)
        fixed_effect = sum(e["effect"] * e["weight"] for e in effects) / total_weight
        fixed_se = math.sqrt(1.0 / total_weight)
        fixed_z = fixed_effect / fixed_se if fixed_se > 0 else 0

        # Heterogeneity (Q statistic)
        Q = sum(e["weight"] * (e["effect"] - fixed_effect) ** 2 for e in effects)
        df = len(effects) - 1
        # Chi-square survival approximation (Wilson-Hilferty normal approx)
        if df > 0 and Q > 0:
            z_wh = ((Q / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(
                2.0 / (9.0 * df)
            )
            p_het = 0.5 * math.erfc(z_wh / math.sqrt(2))
            p_het = max(0.0, min(1.0, p_het))
        else:
            p_het = 1.0

        # Random-effects (DerSimonian-Laird)
        tau2 = (
            max(
                0, (Q - df) / (total_weight - sum(e["weight"] ** 2 for e in effects) / total_weight)
            )
            if total_weight > 0
            else 0
        )
        re_weights = [1.0 / (e["se"] ** 2 + tau2) for e in effects]
        total_re_weight = sum(re_weights)
        random_effect = (
            sum(e["effect"] * w for e, w in zip(effects, re_weights)) / total_re_weight
            if total_re_weight > 0
            else 0
        )
        random_se = math.sqrt(1.0 / total_re_weight) if total_re_weight > 0 else 0

        # I² statistic
        I2 = max(0, (Q - df) / Q * 100) if Q > 0 else 0

        meta["components"][comp] = {
            "n_datasets": len(effects),
            "fixed_effect": fixed_effect,
            "fixed_se": fixed_se,
            "fixed_z": fixed_z,
            "random_effect": random_effect,
            "random_se": random_se,
            "tau2": tau2,
            "I2": I2,
            "Q": Q,
            "df": df,
            "p_heterogeneity": p_het,
            "dataset_effects": {e["dataset"]: e["effect"] for e in effects},
        }

        # Overall verdict
        if abs(fixed_effect) > 1.96 * fixed_se:
            meta["components"][comp]["verdict"] = "significant_fixed"
        elif abs(random_effect) > 1.96 * random_se:
            meta["components"][comp]["verdict"] = "significant_random"
        else:
            meta["components"][comp]["verdict"] = "not_significant"

    # Overall meta-analysis：n_components 只统计实际有数据、可合并的
    # 组件（有 verdict）；声明但无数据/数据不足的组件不计入分母。
    evaluated = [comp for comp, data in meta["components"].items() if "verdict" in data]
    insufficient = [comp for comp, data in meta["components"].items() if "verdict" not in data]
    sig_fixed = sum(
        1
        for comp in evaluated
        if meta["components"][comp].get("verdict") == "significant_fixed"
    )
    sig_random = sum(
        1
        for comp in evaluated
        if meta["components"][comp].get("verdict") == "significant_random"
    )
    n_components = len(evaluated)
    if n_components > 0 and sig_fixed == n_components:
        verdict = "robust"
    elif sig_random > 0:
        verdict = "partially_robust"
    else:
        verdict = "not_robust"

    meta["evaluated_components"] = evaluated
    meta["overall"] = {
        "n_components": n_components,
        "significant_fixed": sig_fixed,
        "significant_random": sig_random,
        "verdict": verdict,
        "evaluated_components": evaluated,
        "declared_components": declared,
        "missing_components": missing,
        "insufficient_components": insufficient,
    }
    meta["advisories"] = _cross_dataset_advisories(
        "跨数据集元分析", declared, missing, insufficient
    )
    if n_components == 0:
        meta["advisories"].append(
            "跨数据集元分析没有任何组件拥有 >=2 个数据集的有效效应量，无法给出 robust 判定"
        )

    return meta


def analyze_heterogeneity(
    per_dataset: Dict[str, Dict[str, object]],
    metric: str,
    components: Optional[Sequence[str]] = None,
    ablation_modes: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Analyze heterogeneity of results across datasets.

    Quantifies how much results vary across datasets beyond sampling error.
    ``components``/``ablation_modes`` 缺省时从 ``per_dataset`` 实际出现
    的组件派生；声明但无数据的组件不计入异质性判定，并在 advisories
    中显式说明。
    """
    resolved_components, declared, missing = _resolve_cross_dataset_components(
        per_dataset, components, ablation_modes
    )
    heterogeneity: Dict[str, object] = {
        "components": {},
        "overall": {},
        "declared_components": declared,
        "evaluated_components": [],
        "missing_components": missing,
        "advisories": [],
    }
    insufficient: List[str] = []

    for comp in resolved_components:
        effects = []
        for dataset, data in per_dataset.items():
            if not isinstance(data, dict):
                continue
            verdicts = data.get("verdicts") or {}
            if not isinstance(verdicts, dict):
                continue
            for c in verdicts.get("components", []) or []:
                if isinstance(c, dict) and c.get("component") == comp:
                    # 效应量在 primary.evidence 里（见 run_meta_analysis）
                    entry = _primary_evidence_entry(c.get("primary"))
                    mean_effect = entry.get("mean_effect") if entry else None
                    if isinstance(mean_effect, (int, float)) and math.isfinite(float(mean_effect)):
                        effects.append((dataset, float(mean_effect)))
                    break

        if len(effects) < 2:
            insufficient.append(comp)
            continue

        dataset_names = [e[0] for e in effects]
        effect_vals = [e[1] for e in effects]

        mean_effect = sum(effect_vals) / len(effect_vals)
        var_effect = sum((e - mean_effect) ** 2 for e in effect_vals) / len(effect_vals)
        sd_effect = math.sqrt(var_effect)

        # Coefficient of variation
        cv = sd_effect / abs(mean_effect) if mean_effect != 0 else float("inf")

        # Range
        effect_range = max(effect_vals) - min(effect_vals)

        heterogeneity["components"][comp] = {
            "datasets": dataset_names,
            "effects": dict(effects),
            "mean_effect": mean_effect,
            "sd_effect": sd_effect,
            "cv": cv,
            "range": effect_range,
            "heterogeneous": cv > 0.5 or effect_range > abs(mean_effect),
        }

    # Overall heterogeneity
    evaluated = list(heterogeneity["components"].keys())
    het_components = [c for c, h in heterogeneity["components"].items() if h.get("heterogeneous")]
    heterogeneity["evaluated_components"] = evaluated
    heterogeneity["overall"] = {
        "n_components": len(evaluated),
        "n_heterogeneous": len(het_components),
        "heterogeneous_components": het_components,
        "verdict": "homogeneous" if len(het_components) == 0 else "heterogeneous",
        "evaluated_components": evaluated,
        "declared_components": declared,
        "missing_components": missing,
        "insufficient_components": insufficient,
    }
    heterogeneity["advisories"] = _cross_dataset_advisories(
        "跨数据集异质性分析", declared, missing, insufficient
    )

    return heterogeneity


def analyze_generalization(
    per_dataset: Dict[str, Dict[str, object]],
    metric: str,
    components: Optional[Sequence[str]] = None,
    ablation_modes: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Analyze generalization: do conclusions from one dataset hold on others?

    Uses leave-one-dataset-out cross-validation style analysis.
    ``components``/``ablation_modes`` 缺省时从 ``per_dataset`` 实际出现
    的组件派生；声明但无数据的组件不计入 components_total，并在
    advisories 中显式说明。
    """
    datasets = list(per_dataset.keys())
    if len(datasets) < 2:
        return {"applicable": False, "reason": "Need at least 2 datasets"}

    resolved_components, declared, missing = _resolve_cross_dataset_components(
        per_dataset, components, ablation_modes
    )
    generalization: Dict[str, object] = {
        "leave_one_out": {},
        "components": {},
        "overall": {},
        "declared_components": declared,
        "evaluated_components": [],
        "missing_components": missing,
        "advisories": [],
    }
    insufficient: List[str] = []

    for comp in resolved_components:
        # Get verdict for each dataset
        dataset_verdicts = {}
        for dataset in datasets:
            data = per_dataset[dataset]
            if not isinstance(data, dict):
                continue
            verdicts = data.get("verdicts") or {}
            if not isinstance(verdicts, dict):
                continue
            for c in verdicts.get("components", []) or []:
                if isinstance(c, dict) and c.get("component") == comp:
                    dataset_verdicts[dataset] = c.get("status")
                    break

        if len(dataset_verdicts) < 2:
            insufficient.append(comp)
            continue

        # Leave-one-out: if we exclude each dataset, does the conclusion change?
        loo_results = {}
        for holdout in datasets:
            train_verdicts = {d: v for d, v in dataset_verdicts.items() if d != holdout}
            if not train_verdicts:
                continue

            # Majority verdict on training datasets. 平局时的选择必须
            # 确定：max(set(...)) 在平局时取集合迭代顺序里的第一个，
            # 而字符串的集合顺序随 PYTHONHASHSEED 变化，同一输入在
            # 不同进程里会得到不同的 consistency_rate。先排序再取。
            statuses = list(train_verdicts.values())
            majority = max(sorted(set(statuses)), key=statuses.count)
            holdout_status = dataset_verdicts.get(holdout)

            loo_results[holdout] = {
                "train_majority": majority,
                "holdout_status": holdout_status,
                "consistent": holdout_status == majority,
            }

        # Overall consistency
        consistent_count = sum(1 for r in loo_results.values() if r.get("consistent"))

        generalization["components"][comp] = {
            "dataset_verdicts": dataset_verdicts,
            "leave_one_out": loo_results,
            "consistency_rate": consistent_count / len(loo_results) if loo_results else 0,
            "verdict": "consistent" if consistent_count == len(loo_results) else "inconsistent",
        }

    # Overall：components_total 就是实际可判定的组件数，与
    # run_meta_analysis.overall.n_components 同口径。
    evaluated = list(generalization["components"].keys())
    comp_verdicts = [g.get("verdict") for g in generalization["components"].values()]
    if not comp_verdicts:
        overall_verdict = "insufficient_data"
    elif all(v == "consistent" for v in comp_verdicts):
        overall_verdict = "consistent"
    else:
        overall_verdict = "inconsistent"
    generalization["evaluated_components"] = evaluated
    generalization["overall"] = {
        "verdict": overall_verdict,
        "n_components": len(comp_verdicts),
        "components_consistent": sum(1 for v in comp_verdicts if v == "consistent"),
        "components_total": len(comp_verdicts),
        "evaluated_components": evaluated,
        "declared_components": declared,
        "missing_components": missing,
        "insufficient_components": insufficient,
    }
    generalization["advisories"] = _cross_dataset_advisories(
        "跨数据集泛化分析", declared, missing, insufficient
    )
    if not comp_verdicts:
        generalization["advisories"].append(
            "跨数据集泛化分析没有任何组件在 >=2 个数据集上可判定，无法给出 consistent 结论"
        )

    return generalization


def print_cross_dataset_report(report: Dict[str, object]) -> None:
    """Print formatted cross-dataset validation report."""
    print("\n" + "=" * 80)
    print("CROSS-DATASET VALIDATION REPORT")
    print("=" * 80)

    print(f"\nMetric: {report.get('metric')}")
    print(f"Datasets: {', '.join(report.get('datasets', []))}")
    print(f"Ablation modes: {', '.join(report.get('ablation_modes', []))}")

    # Per-dataset verdicts
    print("\n--- Per-Dataset Component Verdicts ---")
    for dataset, data in report.get("per_dataset", {}).items():
        print(f"\n  {dataset}:")
        verdicts = data.get("verdicts", {})
        for comp in verdicts.get("components", []):
            print(f"    {comp.get('label')}: {comp.get('status')}")

    # Meta-analysis
    print("\n--- Meta-Analysis (Fixed & Random Effects) ---")
    for comp, meta in report.get("meta_analysis", {}).get("components", {}).items():
        if meta.get("applicable", True):
            print(f"\n  {comp}:")
            print(
                f"    Fixed effect: {meta.get('fixed_effect', 0):.6f} ± {meta.get('fixed_se', 0):.6f}"
            )
            print(
                f"    Random effect: {meta.get('random_effect', 0):.6f} ± {meta.get('random_se', 0):.6f}"
            )
            print(f"    I²: {meta.get('I2', 0):.1f}%, τ²: {meta.get('tau2', 0):.6f}")
            print(f"    Verdict: {meta.get('verdict')}")

    # Heterogeneity
    print("\n--- Heterogeneity ---")
    for comp, het in report.get("heterogeneity", {}).get("components", {}).items():
        print(
            f"  {comp}: CV={het.get('cv', 0):.2f}, range={het.get('range', 0):.6f}, "
            f"heterogeneous={het.get('heterogeneous')}"
        )

    # Generalization
    print("\n--- Generalization (Leave-One-Out) ---")
    for comp, gen in report.get("generalization", {}).get("components", {}).items():
        print(
            f"  {comp}: consistency={gen.get('consistency_rate', 0):.1%}, "
            f"verdict={gen.get('verdict')}"
        )
        for holdout, res in gen.get("leave_one_out", {}).items():
            print(
                f"    Exclude {holdout}: train majority={res.get('train_majority')}, "
                f"holdout={res.get('holdout_status')}, consistent={res.get('consistent')}"
            )

    # Overall
    meta_overall = report.get("meta_analysis", {}).get("overall", {})
    print(f"\n--- Overall Meta-Analysis Verdict: {meta_overall.get('verdict')} ---")
    print(
        f"  Significant (fixed): {meta_overall.get('significant_fixed')}/{meta_overall.get('n_components')}"
    )
    print(
        f"  Significant (random): {meta_overall.get('significant_random')}/{meta_overall.get('n_components')}"
    )

    het_overall = report.get("heterogeneity", {}).get("overall", {})
    print(f"\n--- Overall Heterogeneity Verdict: {het_overall.get('verdict')} ---")
    print(
        f"  Heterogeneous components: {', '.join(het_overall.get('heterogeneous_components', [])) or 'none'}"
    )

    gen_overall = report.get("generalization", {}).get("overall", {})
    print(f"\n--- Overall Generalization Verdict: {gen_overall.get('verdict')} ---")
    print(
        f"  Consistent components: {gen_overall.get('components_consistent')}/{gen_overall.get('components_total')}"
    )

    # Advisories
    if report.get("advisories"):
        print("\n--- Advisories ---")
        for adv in report["advisories"]:
            print(f"  [adv] {adv}")
