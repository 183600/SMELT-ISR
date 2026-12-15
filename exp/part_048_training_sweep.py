from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def run_experiment_sweep(args: argparse.Namespace) -> None:
    """
    执行多随机种子 / 模式套件 / 全因子消融 / 基线调参套件，
    并输出受控变量检查 + Mean ± Std + 显著性检验 + 消融
    覆盖报告（基线调参套件输出调参报告）。
    """
    if args.suite_baseline_tuning:
        try:
            run_baseline_tuning_sweep(args)
        except ValueError as error:
            raise SystemExit(f"[design] {error}") from error
        return

    if getattr(args, "suite_cleaning_ablation", False):
        from .part_073_cleaning_ablation import (
            run_cleaning_ablation_suite,
        )

        try:
            run_cleaning_ablation_suite(args)
        except ValueError as error:
            raise SystemExit(f"[design] {error}") from error
        return

    factors = parse_factor_spec(args.compare_factors)

    base_argv = strip_sweep_args(sys.argv[1:])
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    try:
        plan, design, planned_comparisons = build_sweep_execution(
            args, out_root
        )
    except ValueError as error:
        raise SystemExit(f"[design] {error}") from error

    # 预注册入口只能按文件声明的家族/对比类型做功效检查；套件
    # 实际展开的家族可能更大（全部臂两两对比），消融还会估计
    # 方差更大的交互。设计计划重算后仍不足时，必须在第一个子
    # 进程启动前拒绝，不能等分析阶段再解释「交互不显著」。
    power_gate_error = design_power_gate_error(
        design,
        allow_underpowered=bool(
            getattr(args, "allow_underpowered", False)
        ),
    )
    if power_gate_error is not None:
        raise SystemExit(f"[design] {power_gate_error}")

    # 预注册 compute_budget 的启动门：试点外推的墙钟估计超出
    # 声明上限时，在第一个子进程启动前拒绝，避免把算力不足的
    # 设计跑到一半留下缺格区组。
    budget_gate_error = design_budget_gate_error(
        design,
        allow_over_budget=bool(
            getattr(args, "allow_over_compute_budget", False)
        ),
    )
    if budget_gate_error is not None:
        raise SystemExit(f"[design] {budget_gate_error}")
    if isinstance(
        (design.get("training_budget") or {}).get("compute_budget"),
        dict,
    ) and (design["training_budget"]["compute_budget"].get(
        "acknowledged_over_budget"
    )):
        print(
            "[design][budget][warn] 已通过 --allow-over-compute-budget "
            "显式允许超出预注册算力预算：豁免随报告落盘，本轮不能"
            "称为按预算执行的设计"
        )

    # 预注册/声明显存的启动门：显存峰值估计超出可用显存时，
    # 在第一个子进程启动前拒绝。OOM 是配置 × 设备的确定性失败，
    # 跑到中途只会留下缺格区组与差异化失败率，必须在准备阶段
    # 拦截而不是事后按脱落解释。
    memory_gate_error = design_memory_gate_error(
        design,
        allow_over_budget=bool(
            getattr(args, "allow_over_memory_budget", False)
        ),
    )
    if memory_gate_error is not None:
        raise SystemExit(f"[design] {memory_gate_error}")
    if isinstance(
        (design.get("training_budget") or {}).get(
            "memory_feasibility"
        ),
        dict,
    ) and (design["training_budget"]["memory_feasibility"].get(
        "acknowledged_over_memory_budget"
    )):
        print(
            "[design][memory][warn] 已通过 --allow-over-memory-budget "
            "显式允许显存峰值估计超出可用显存：豁免随报告落盘，"
            "本轮不能称为按显存预算执行的设计"
        )

    # 种子数下限是无条件的启动门（与预算/显存豁免无关）：
    # 少于 3 个独立种子的套件不满足统计结论的最低要求；
    # 冒烟/调试必须显式 --allow-underpowered 豁免并随报告留痕。
    if (
        len(args.seeds) < 3
        and not bool(getattr(args, "allow_underpowered", False))
    ):
        print(
            "[sweep] [error] 种子数不足：至少需要 3 个不同随机种子，"
            f"当前只有 {len(args.seeds)} 个，不满足最低要求。"
        )
        raise SystemExit(1)

    print_design_summary(design)
    execution = _execute_sweep_plan(
        base_argv, plan, out_root, design=design
    )
    run_paths = execution["run_paths"]

    # 每个子进程都会重新读取预注册文件；文件在套件运行中途被
    # 修改时，各子运行会基于不同 sha256 训练。父进程必须核对
    # 全部子运行的 file_sha256 与本次冻结文件一致，不能把混合
    # 协议当成同一项预注册研究。
    prereg_record = getattr(
        args, "preregistration_record", None
    )
    if (
        isinstance(prereg_record, dict)
        and prereg_record.get("file_sha256")
    ):
        sweep_prereg_error = preregistration_sweep_error(
            [str(path) for path in run_paths],
            str(prereg_record["file_sha256"]),
        )
        if sweep_prereg_error is not None:
            raise SystemExit(sweep_prereg_error)

    design_error = design_plan_consistency_error(
        [str(path) for path in run_paths],
        str(design["plan_id"]),
    )
    if design_error is not None:
        raise SystemExit(design_error)

    rows = compare_runs(run_paths)
    analysis = print_comparison_analysis(
        rows,
        factors=factors,
        baseline_mode=args.compare_baseline,
        metric=args.compare_metric,
        ablation_modes=(
            list(args.ablation_modes)
            if args.suite_ablation and args.ablation_modes
            else None
        ),
        equivalence_margin=args.equivalence_margin,
        allow_partial_ablation=bool(
            args.allow_partial_ablation
        ),
        common_step=args.common_step,
    )
    # 种子计划随报告落盘：事后能核对本轮结论是在几个种子上
    # 得出的、是否使用了低统计功效豁免。家族规模用预注册/
    # 计划中的比较数，避免把稳健符号翻转所需种子数说少。
    analysis["seed_plan"] = _build_seed_plan(
        args.seeds,
        args.allow_underpowered,
        planned_comparisons=planned_comparisons,
    )
    analysis["design"] = {
        key: design.get(key)
        for key in (
            "path",
            "file_sha256",
            "plan_id",
            "schema_version",
            "kind",
            "order_scheme",
            "order_seed",
            "order_balance",
            "failure_policy",
            "planned_runs",
            "planned_comparisons",
            "planned_contrasts",
            "power",
            "seed_plan",
            "training_budget",
        )
    }
    analysis_power = analysis["design"].get("power")
    if isinstance(analysis_power, dict):
        if (
            analysis_power.get("plan_equivalence")
            and not analysis_power.get("equivalence_adequate")
        ):
            equivalence = (
                analysis_power.get("equivalence") or {}
            )
            print(
                "[analysis][warn] 本轮设计的等价性（TOST）功效"
                "不足（等价界 ±"
                f"{float(equivalence.get('margin_relative') or 0.0):g}，"
                "需要 "
                f"{equivalence.get('required_seeds_with_attrition')} "
                "个启动种子，计划 "
                f"{analysis_power.get('planned_seeds')} 个）："
                "不能把 TOST 未通过读成「两者不同」，也不能"
                "事后放宽等价界；等价结论只能作为探索性证据"
            )
        elif not analysis_power.get("adequate"):
            print(
                "[analysis][warn] 本轮设计功效不足（最吃种子的对比 "
                f"{analysis_power.get('binding_contrast')}，需要 "
                f"{analysis_power.get('required_seeds_with_attrition')} "
                "个启动种子，计划 "
                f"{analysis_power.get('planned_seeds')} 个）："
                "结论只能作为探索性证据，不能把交互/主效应的不显著"
                "读成「没有效应」；该豁免已随 design.power 落盘"
            )
    analysis["sweep_execution"] = {
        "failure_policy": execution["failure_policy"],
        "planned_runs": execution["planned_runs"],
        "completed_runs": execution["completed_runs"],
        "failed_runs": execution["failed_runs"],
        "stopped_early": execution["stopped_early"],
        "failures": execution["failures"],
        "note": (
            "continue 策略下，训练期失败运行仍保留目录并作为"
            "失败/缺失进入 failure_rates 与 attrition_bounds；"
            "报告写完后父进程以非零退出码标记本轮不完整。"
            "启动前失败（无 config.json）仍立即停止。"
        ),
    }
    analysis["run_order"] = run_order_drift_report(
        rows, args.compare_metric
    )
    write_comparison_report(out_root, analysis)
    if execution["failed_runs"]:
        print(
            "[sweep][warn] 本轮有 "
            f"{execution['failed_runs']}/{execution['planned_runs']} "
            "个计划运行失败；完整分析已写入 "
            f"{out_root / 'comparison_analysis.json'}，但本轮"
            "不能作为完整设计的成功复现，退出码将为非零"
        )
        raise SystemExit(1)


def main():
    from exp._runner import run_isolated
    from exp import _manifest

    _root = os.path.dirname(os.path.abspath(__file__))
    _paths = [os.path.join(_root, 'exp', 'mainflow', _name) for _name in _manifest.MAIN_PARTS]
    return run_isolated(_paths, globals(), _manifest.MAIN_OWNED, _manifest.MAIN_ENTRY, {})
