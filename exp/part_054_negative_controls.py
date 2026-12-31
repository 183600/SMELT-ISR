from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any, Callable
from collections import defaultdict
from pathlib import Path
import random
import math
import copy

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - torch 是运行时依赖，此处仅做防御性导入
    torch = None  # type: ignore

from .part_021_comparison import compare_runs
from .part_025_statistics import paired_t_test, welch_t_test, cohens_d, hedges_g
from .part_023_factorial_helpers import _finite_float, _stable_factor_key
from .part_029_ablation import factorial_effects
from .part_031_ablation_coverage import ablation_coverage
from .part_053_multi_scale_ablation import (
    _append_cli_option,
    _append_hypothesis_option,
)


# Types of negative controls
NEGATIVE_CONTROL_TYPES = (
    "label_permutation",  # Randomly permute labels - should destroy signal
    "input_shuffling",  # Shuffle input tokens - should destroy temporal structure
    "random_initialization",  # Compare different random inits of same architecture
    "zero_weight",  # Zero out specific weight matrices
    "ablation_known_null",  # Ablate component known to have no effect
    "synthetic_null",  # Synthetic data with known null effect
)


def run_label_permutation_control(
    rows: List[Dict[str, object]],
    metric: str,
    n_permutations: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Label permutation test: randomly permute the metric values across conditions
    to establish a null distribution.

    This tests whether the observed effect could arise by chance if there were
    no true difference between conditions.
    """
    # Group rows by experimental condition
    condition_values: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        mode = str(row.get("mode", "unknown"))
        balance = _finite_float(row.get("balance_coef"))
        balance_str = "on" if balance and balance > 0 else "off"
        condition = f"{mode}_bal{balance_str}"
        value = _finite_float(row.get(metric))
        if value is not None:
            condition_values[condition].append(value)

    if len(condition_values) < 2:
        return {
            "applicable": False,
            "reason": "Need at least 2 conditions for permutation test",
        }

    conditions = list(condition_values.keys())
    condition_data = [condition_values[c] for c in conditions]

    # Compute observed test statistic (e.g., max pairwise difference)
    observed_stats = []
    for i in range(len(conditions)):
        for j in range(i + 1, len(conditions)):
            ni, nj = len(condition_data[i]), len(condition_data[j])
            if ni == 0 or nj == 0:
                continue
            diff = abs(sum(condition_data[i]) / ni - sum(condition_data[j]) / nj)
            observed_stats.append(diff)

    observed_max = max(observed_stats) if observed_stats else 0

    # Permutation test
    all_values = []
    for vals in condition_data:
        all_values.extend(vals)

    rng = random.Random(seed)
    null_distribution = []

    for _ in range(n_permutations):
        rng.shuffle(all_values)
        permuted = []
        idx = 0
        for vals in condition_data:
            n = len(vals)
            permuted.append(all_values[idx : idx + n])
            idx += n

        permuted_stats = []
        for i in range(len(permuted)):
            for j in range(i + 1, len(permuted)):
                if permuted[i] and permuted[j]:
                    diff = abs(
                        sum(permuted[i]) / len(permuted[i]) - sum(permuted[j]) / len(permuted[j])
                    )
                    permuted_stats.append(diff)

        if permuted_stats:
            null_distribution.append(max(permuted_stats))

    # p-value = proportion of null >= observed (including observed itself: (k+1)/(n+1))
    n_null = len(null_distribution)
    k_ge = sum(1 for x in null_distribution if x >= observed_max)
    p_value = (k_ge + 1) / (n_null + 1) if n_null > 0 else 1.0

    return {
        "applicable": True,
        "control_type": "label_permutation",
        "observed_max_diff": observed_max,
        "null_distribution": {
            "mean": sum(null_distribution) / len(null_distribution) if null_distribution else 0,
            "std": (
                math.sqrt(
                    sum(
                        (x - sum(null_distribution) / len(null_distribution)) ** 2
                        for x in null_distribution
                    )
                    / max(len(null_distribution) - 1, 1)
                )
                if len(null_distribution) > 1
                else 0.0
            )
            if null_distribution
            else 0,
            "p95": sorted(null_distribution)[int(0.95 * len(null_distribution))]
            if null_distribution
            else 0,
        },
        "p_value": p_value,
        "n_permutations": n_permutations,
        "interpretation": (
            "Low p-value (<0.05) suggests observed differences are unlikely under null. "
            "High p-value suggests observed effects could be due to chance."
        ),
    }


def run_input_shuffling_control(
    args: Any,
    base_config: Dict[str, Any],
    metric: str,
    n_seeds: int = 3,
) -> Dict[str, object]:
    """
    Input shuffling control: 在已有运行结果基础上评估输入顺序敏感性。

    原设计意图是训练一组输入顺序被打乱的模型，若模型在打乱输入后
    仍取得相近性能，说明模型未学到有意义的时序结构。但本仓库的
    数据管线目前未暴露 `--shuffle-input` 等独立开关，且在分析阶段
    启动新训练子进程会显著增加算力开销，因此本函数不再自行
     spawn 训练子进程，而是返回明确的实现指南与可选的基于已有
    运行结果的替代证据（标签置换零分布已部分覆盖此类检验）。
    """
    baseline_rows = compare_runs([base_config.get("out", "")])
    baseline_values = [
        _finite_float(r.get(metric))
        for r in baseline_rows
        if _finite_float(r.get(metric)) is not None
    ]

    if not baseline_values:
        return {
            "applicable": False,
            "reason": "无可用基线指标值，无法评估输入顺序敏感性",
            "control_type": "input_shuffling",
        }

    baseline_mean = sum(baseline_values) / len(baseline_values)

    return {
        "applicable": False,
        "control_type": "input_shuffling",
        "baseline_mean": baseline_mean,
        "n_baseline_runs": len(baseline_values),
        "reason": (
            "数据管线未暴露独立的输入顺序打乱开关（如 --shuffle-input），"
            "且分析阶段自行 spawn 训练子进程开销过大。"
        ),
        "implementation_guide": [
            "1. 在数据管线中增加 `--shuffle-input` 开关：启用后在构建训练窗口前"
            " 对 token 序列做固定种子随机置换（仅破坏时序结构，保留边际分布）。",
            "2. 用相同超参数与随机种子训练一组打乱输入的对照运行。",
            "3. 将打乱输入运行的验证损失与基线对比：若两者相近（小 |d|），"
            " 模型可能未学到有意义时序结构；若打乱后显著更差，是预期结果。",
        ],
        "alternative_evidence": (
            "可先用 --negative-controls 的标签置换零分布（label_permutation）"
            " 判定观测差异是否超出偶然范围，作为低成本替代证据。"
        ),
    }


def run_random_initialization_control(
    args: Any,
    base_config: Dict[str, Any],
    metric: str,
    n_inits: int = 10,
) -> Dict[str, object]:
    """
    Random initialization control: train the same configuration with
    different random seeds to quantify seed-level variance ("noise floor").

    注意口径：本管线里训练种子同时控制初始化与训练窗口的采样
    顺序（以及其它种子派生的随机性），CLI 未暴露「固定数据顺序、
    只换初始化」的开关，所以本对照改变的是完整种子，而不是
    「只改初始化」的单因子实验。测得的是种子层面的噪声下限
    （初始化 + 数据顺序 + 全部种子随机性的合成波动），解读时
    不能把它当作纯初始化方差。
    """
    from pathlib import Path
    import subprocess
    import sys

    results = []

    for init_seed in range(n_inits):
        run_dir = Path(base_config["out"]) / f"init_control_seed{init_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "experiment.py",
            "--data",
            str(base_config["data"]),
            "--mode",
            base_config["mode"],
            # 种子同时改变初始化与数据顺序：这是「种子层面」的
            # 对照，不是「只改初始化」的单因子实验（见 docstring）。
            "--seed",
            str(init_seed),
            "--out",
            str(run_dir),
            "--steps",
            str(base_config.get("steps", 1000)),
        ]

        # init_scheme 继承基线配置：硬编码 name_hash 会让对照臂
        # 与参照运行的初始化协议不同，测得的波动就不再是参照
        # 配置的噪声下限。未声明时省略该旗标，走 CLI 默认值。
        if base_config.get("init_scheme"):
            _append_cli_option(cmd, "init_scheme", base_config["init_scheme"])

        # 继承基线配置：统一走 part_053 的 CLI 序列化 helper。
        # 必须跳过 None（非 dense 模式的 dense_fnn_hidden=None 写成
        # "--dense-fnn-hidden None" 会让 argparse 直接报 invalid int
        # value），布尔开关只输出 flag 而不输出 True/False 值。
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
            "balance_coef",
            "residual_scale",
            "residual_scaling",
            "n_kv_heads",
            "dense_fnn_hidden",
            "group_separator",
            "eval_interval",
            "eval_batches",
            "early_stop_patience",
            "early_stop_min_delta",
            "amp_dtype",
            "device",
            "document_masks",
            "allow_tf32",
            "grad_checkpoint",
            "compile",
        ]:
            _append_cli_option(cmd, key, base_config.get(key))

        # 训练入口统一假设门：子运行未提供假设文本时必须显式跳过，
        # 否则所有子运行都会在 argparse 之后失败（T3-2）。优先沿用
        # 基线配置里记录的假设，其次取本次运行 args 的假设。
        hypothesis = base_config.get("hypothesis")
        if not (isinstance(hypothesis, str) and hypothesis.strip()):
            hypothesis = getattr(args, "hypothesis", None)
        _append_hypothesis_option(cmd, hypothesis)

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            rows = compare_runs([str(run_dir)])
            if rows:
                value = _finite_float(rows[0].get(metric))
                if value is not None:
                    results.append(value)

    if len(results) < 2:
        return {"applicable": False, "reason": "Need at least 2 successful runs"}

    mean_val = sum(results) / len(results)
    std_val = math.sqrt(sum((x - mean_val) ** 2 for x in results) / (len(results) - 1))
    cv = std_val / abs(mean_val) if mean_val != 0 else float("inf")

    return {
        "applicable": True,
        "control_type": "random_initialization",
        "n_inits": n_inits,
        "mean": mean_val,
        "std": std_val,
        "cv": cv,  # Coefficient of variation
        "min": min(results),
        "max": max(results),
        "range": max(results) - min(results),
        "variance_scope": "seed_level",
        "interpretation": (
            "This quantifies seed-level variance: with this pipeline the training "
            "seed controls initialization AND data sampling order (and all other "
            "seed-derived randomness), so this is a seed-level noise floor, not a "
            "single-factor initialization-only measurement. Any experimental effect "
            "smaller than this range may not be distinguishable from seed noise. "
            "CV > 0.1 suggests high seed sensitivity."
        ),
    }


def run_zero_weight_control(
    state_dict: Optional[Dict[str, object]] = None,
    checkpoint_path: Optional[str] = None,
    metric: str = "val_loss",
    weight_patterns: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Zero weight control: 零化特定权重矩阵以验证其必要性。

    给定模型 state_dict（或检查点路径），将参数名匹配任一
    ``weight_patterns``（如 "router2"（第二轮路由器）、
    "expert_down"（专家下投影）、"merge_weight"（合并权重）、
    "branch_attn"（分支注意力）的参数置零，并返回零化计划与统计。
    调用者可根据零化计划手动修改 state_dict、保存为检查点，再用
    ``experiment.py`` 在验证集上评估，将修改后指标与原检查点对比：
    若验证损失显著变差，说明被零化组件对任务有贡献；若损失基本
    不变，说明该组件未贡献可检出的信息，延迟合并机制中的对应
    环节可能可被简化。

    本函数不修改传入的 state_dict（如需实际得到修改后的权重，请
    根据返回的 ``zeroing_plan`` 自行置零匹配键），返回结果可 JSON
    序列化，可直接落盘进分析报告。
    """
    patterns = list(
        weight_patterns
        or [
            "router2",  # 第二轮路由器
            "expert_down2",  # 第二轮专家下投影
            "merge_weight",  # 合并权重
            "branch_attn",  # 分支特定注意力（方案 B）
        ]
    )

    # 从检查点加载 state_dict（best.pt / last.pt 通常把模型权重放在
    # payload["model"]；旧/简化检查点可能直接就是 state_dict）。
    loaded_from = None
    if state_dict is None:
        if checkpoint_path is None:
            return {
                "applicable": False,
                "reason": "需要 state_dict 或 checkpoint_path 之一",
                "control_type": "zero_weight",
                "suggested_patterns": patterns,
            }
        if torch is None:
            return {
                "applicable": False,
                "reason": "torch 未安装，无法加载检查点",
                "control_type": "zero_weight",
                "suggested_patterns": patterns,
            }
        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            return {
                "applicable": False,
                "reason": f"无法加载检查点: {exc}",
                "control_type": "zero_weight",
                "suggested_patterns": patterns,
            }
        loaded_from = checkpoint_path
        if isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], dict):
            state_dict = payload["model"]
        elif isinstance(payload, dict):
            state_dict = payload
        else:
            return {
                "applicable": False,
                "reason": "检查点中未找到可识别的模型 state_dict",
                "control_type": "zero_weight",
                "suggested_patterns": patterns,
            }

    if not isinstance(state_dict, dict) or not state_dict:
        return {
            "applicable": False,
            "reason": "state_dict 为空或不是字典",
            "control_type": "zero_weight",
            "suggested_patterns": patterns,
        }

    matched_keys: List[str] = []
    zeroing_plan: List[Dict[str, object]] = []
    total_params = 0
    total_zeroed_params = 0
    total_zeroed_elements = 0

    for key, value in state_dict.items():
        total_params += 1
        if not any(pattern in key for pattern in patterns):
            continue
        if torch is not None:
            try:
                tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
            except (TypeError, ValueError):
                continue
            if not torch.is_tensor(tensor) or tensor.numel() == 0:
                continue
        else:
            # torch 不可用时只做键名匹配，无法统计张量大小/范数。
            matched_keys.append(key)
            total_zeroed_params += 1
            zeroing_plan.append(
                {
                    "key": key,
                    "num_params": None,
                    "norm_before": None,
                    "torch_unavailable": True,
                }
            )
            continue

        matched_keys.append(key)
        try:
            norm_before = float(tensor.norm().item())
        except (RuntimeError, TypeError):
            norm_before = None
        total_zeroed_params += 1
        total_zeroed_elements += int(tensor.numel())
        zeroing_plan.append(
            {
                "key": key,
                "num_params": int(tensor.numel()),
                "norm_before": (round(norm_before, 6) if norm_before is not None else None),
            }
        )

    if not matched_keys:
        return {
            "applicable": False,
            "reason": (
                f"state_dict 中未匹配任何零化模式 {patterns}"
                + (f"（加载自 {loaded_from}）" if loaded_from else "")
            ),
            "control_type": "zero_weight",
            "matched_keys": [],
            "suggested_patterns": patterns,
        }

    return {
        "applicable": True,
        "control_type": "zero_weight",
        "metric": metric,
        "source": loaded_from or "state_dict",
        "matched_keys": matched_keys,
        "n_matched": len(matched_keys),
        "n_total_params": total_params,
        "n_zeroed_params": total_zeroed_params,
        "n_zeroed_elements": total_zeroed_elements,
        "zeroing_plan": zeroing_plan,
        "patterns": patterns,
        "interpretation": (
            "将 matched_keys 对应的参数置零后，用修改后的 state_dict 重新评估模型："
            "若验证损失显著变差，说明被零化组件对任务有贡献；若损失基本不变，"
            "说明该组件未贡献可检出的信息，延迟合并机制中的对应环节可能可被简化。"
        ),
        "application_steps": [
            "1. 对 zeroing_plan 中的每个 key，将对应张量置零（torch.zeros_like）。",
            "2. 将修改后的 state_dict 保存为检查点文件（torch.save）。",
            "3. 用 experiment.py 加载修改后的检查点并在验证集上评估。",
            "4. 将修改后评估指标与原检查点对比：损失变大即说明零化组件有贡献。",
        ],
    }


def run_synthetic_null_control(
    args: Any,
    base_config: Dict[str, Any],
    metric: str,
    null_type: str = "random_tokens",
) -> Dict[str, object]:
    """
    Synthetic null control: generate synthetic data with known properties.

    Types:
    - random_tokens: i.i.d. random tokens (no learnable structure)
    - markov_chain: first-order Markov chain (limited structure)
    - shuffled_corpus: real corpus with tokens randomly permuted
    """
    # Placeholder - would need synthetic data generation
    return {
        "applicable": False,
        "reason": "Requires synthetic data generation pipeline. Generate data with known "
        "statistical properties (e.g., uniform random, Markov chain) and verify "
        "model cannot achieve better than chance performance.",
        "control_type": "synthetic_null",
        "null_type": null_type,
    }


def run_negative_control_suite(
    args: Any,
    base_config: Dict[str, Any],
    metric: str = "val_loss",
    controls: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Run a suite of negative controls to validate experimental setup.

    Returns a report indicating whether the experimental setup can detect
    known null effects (sanity check for the methodology).
    """
    controls_to_run = controls or [
        "label_permutation",
        "random_initialization",
    ]

    report: Dict[str, object] = {
        "metric": metric,
        "controls_run": [],
        "controls": {},
        "overall_pass": True,
        "advisories": [],
    }

    for control in controls_to_run:
        if control == "label_permutation":
            rows = compare_runs([base_config["out"]])
            result = run_label_permutation_control(rows, metric)
            report["controls"][control] = result
            report["controls_run"].append(control)

        elif control == "random_initialization":
            result = run_random_initialization_control(args, base_config, metric)
            report["controls"][control] = result
            report["controls_run"].append(control)

        elif control == "input_shuffling":
            result = run_input_shuffling_control(args, base_config, metric)
            report["controls"][control] = result
            report["controls_run"].append(control)

        elif control == "zero_weight":
            # 零权重控制需要模型权重：优先从 base_config 的 out 目录读取 best.pt，
            # 未找到时返回 not applicable 并给出手动应用指南。
            out_dir = base_config.get("out") if isinstance(base_config, dict) else None
            ckpt_path = str(Path(out_dir) / "best.pt") if out_dir else None
            result = run_zero_weight_control(
                checkpoint_path=ckpt_path if (ckpt_path and Path(ckpt_path).exists()) else None,
                metric=metric,
            )
            report["controls"][control] = result
            report["controls_run"].append(control)

        elif control == "synthetic_null":
            result = run_synthetic_null_control(args, base_config, metric)
            report["controls"][control] = result
            report["controls_run"].append(control)

    # Evaluate overall pass/fail
    for control_name, result in report["controls"].items():
        if not result.get("applicable"):
            report["advisories"].append(f"{control_name}: not applicable - {result.get('reason')}")
            continue

        # Check if control behaves as expected
        if control_name == "label_permutation":
            p_val = result.get("p_value", 1.0)
            if p_val < 0.05:
                # Good - permutation test correctly detects structure
                pass
            else:
                report["advisories"].append(
                    f"{control_name}: permutation p={p_val:.3f} - "
                    "observed effects may not be distinguishable from chance"
                )
                report["overall_pass"] = False

        elif control_name == "random_initialization":
            cv = result.get("cv", float("inf"))
            range_val = result.get("range", float("inf"))
            if cv > 0.1 or range_val > 0.1:  # Threshold for "high" seed-level variance
                report["advisories"].append(
                    f"{control_name}: high seed-level variance (CV={cv:.3f}, range={range_val:.3f}) - "
                    "effects smaller than this may be seed noise "
                    "(initialization + data order, not initialization alone)"
                )

    return report


def placebo_test_report(
    experimental_rows: List[Dict[str, object]],
    null_rows: List[Dict[str, object]],
    metric: str,
) -> Dict[str, object]:
    """
    Placebo test: compare experimental effect size against null distribution.

    If the experimental effect is not significantly larger than effects
    observed under known-null conditions, the result may be spurious.
    """
    exp_values = [
        _finite_float(r.get(metric))
        for r in experimental_rows
        if _finite_float(r.get(metric)) is not None
    ]
    null_values = [
        _finite_float(r.get(metric)) for r in null_rows if _finite_float(r.get(metric)) is not None
    ]

    if len(exp_values) < 2 or len(null_values) < 2:
        return {"applicable": False, "reason": "Insufficient data for placebo test"}

    # Effect size in experimental condition vs null
    exp_mean = sum(exp_values) / len(exp_values)
    null_mean = sum(null_values) / len(null_values)

    # welch_t_test(a, b) 的统计量对应 mean(b) - mean(a)：要与下面的
    # difference（exp - null）和 cohens_d 同号，实参必须是 (null, exp)。
    # 此前写成 (exp, null)，报告里的 t 与差值、效应量符号相反。
    t_stat, p_val = welch_t_test(null_values, exp_values)
    d = cohens_d(exp_values, null_values)

    return {
        "applicable": True,
        "experimental_mean": exp_mean,
        "null_mean": null_mean,
        "difference": exp_mean - null_mean,
        "welch_t": t_stat,
        "p_value": p_val,
        "cohens_d": d,
        "interpretation": (
            "If p > 0.05 and |d| < 0.2, experimental effect is not distinguishable "
            "from null condition. This suggests the observed effect may be spurious "
            "or the experimental design lacks sensitivity."
        ),
    }


def calibration_check(
    rows: List[Dict[str, object]],
    metric: str,
    known_effect_sizes: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """
    Calibration check: verify that the analysis pipeline correctly recovers
    known effect sizes when they are artificially injected.

    This can be done by:
    1. Adding a known constant to one condition's metric values
    2. Checking if the analysis detects the injected effect
    3. Verifying the estimated effect size matches the injected size
    """
    # This is a meta-analysis tool - would be run on simulated/augmented data
    return {
        "applicable": False,
        "reason": "Calibration check requires synthetic data generation with injected effects. "
        "Run by: (1) take real data, (2) add known effect to one condition, "
        "(3) run analysis pipeline, (4) verify recovered effect matches injected.",
        "suggested_procedure": [
            "Take baseline experimental data",
            "Add constant C to metric values for treatment condition",
            "Run full analysis pipeline (compare, ablation, etc.)",
            "Check if estimated effect ≈ C with correct significance",
            "Repeat for multiple C values to verify linearity",
        ],
    }


def print_negative_control_report(report: Dict[str, object]) -> None:
    """Print formatted negative control report."""
    print("\n" + "=" * 80)
    print("NEGATIVE CONTROL / PLACEBO TEST REPORT")
    print("=" * 80)

    print(f"\nMetric: {report.get('metric')}")
    print(f"Controls run: {', '.join(report.get('controls_run', []))}")
    print(f"Overall pass: {report.get('overall_pass')}")

    for control_name, result in report.get("controls", {}).items():
        print(f"\n--- {control_name} ---")
        if not result.get("applicable"):
            print(f"  Not applicable: {result.get('reason')}")
            continue

        if control_name == "label_permutation":
            print(f"  Observed max diff: {result.get('observed_max_diff'):.6f}")
            print(f"  Null mean: {result.get('null_distribution', {}).get('mean'):.6f}")
            print(f"  Null p95: {result.get('null_distribution', {}).get('p95'):.6f}")
            print(f"  p-value: {result.get('p_value'):.4f}")

        elif control_name == "random_initialization":
            print(f"  Mean: {result.get('mean'):.6f}")
            print(f"  Std: {result.get('std'):.6f}")
            print(f"  CV: {result.get('cv'):.6f}")
            print(f"  Range: {result.get('range'):.6f}")
            print("  Scope: seed-level (init + data order), not init-only")

    if report.get("advisories"):
        print("\n--- Advisories ---")
        for adv in report["advisories"]:
            print(f"  [adv] {adv}")
