from __future__ import annotations
import sys

from .part_041_run_records import read_metrics_records

_CLEANING_ABLATION_SCHEMA = "smelt-isr/cleaning-ablation/v1"

# 清洗消融的「处理单元」表：每个 kind 是一种训练集清洗，
# 由若干布尔 CLI 开关定义；params 是随 kind 一起声明的数值
# 参数（它们在所有臂之间保持受控，只有 kind 的开/关是因子）。
# 顺序即报告展示顺序；键名与 COMPARISON_PROTOCOL_KEYS /
# 预注册 data.cleaning 完全一致。
CLEANING_ABLATION_KINDS: Tuple[Dict[str, object], ...] = (
    {
        "kind": "dedup",
        "label": "群组级精确去重",
        "flags": ("deduplicate_train_groups",),
        "params": (),
    },
    {
        "kind": "shared_chunks",
        "label": "跨 split 共享分块清洗",
        "flags": ("drop_train_shared_chunks",),
        "params": (),
    },
    {
        "kind": "near_dup",
        "label": "近重复群组清洗",
        "flags": ("drop_train_near_duplicate_groups",),
        "params": ("near_duplicate_threshold", "near_duplicate_shingle_bytes"),
    },
    {
        "kind": "corrupt_groups",
        "label": "损坏字节群组剔除",
        "flags": ("drop_train_corrupt_groups",),
        "params": (),
    },
    {
        "kind": "corrupt_bytes",
        "label": "损坏字节剔除（无群组）",
        "flags": ("drop_train_corrupt_bytes",),
        "params": (),
    },
    {
        "kind": "degenerate_groups",
        "label": "退化群组剔除",
        "flags": ("drop_train_degenerate_groups",),
        "params": (),
    },
    {
        "kind": "degenerate_runs",
        "label": "退化字节段剔除（无群组）",
        "flags": ("drop_train_degenerate_runs",),
        "params": (),
    },
)

# clean_train_against_test 不是处理单元：它是前三种跨 split
# 清洗的「读取范围」修饰符（val vs val+test）。它在声明为 True
# 的套件里随引用它的臂保持一致，只在 noclean 臂被剥离（没有
# 清洗时读取范围无意义，且数据协议校验会直接拒绝该组合）。
_CLEANING_SCOPE_DEST = "clean_train_against_test"
_SCOPE_DEPENDENT_KINDS = ("dedup", "shared_chunks", "near_dup")

# 消融臂之间的受控数值参数：无论 near_dup 开关如何，所有臂都
# 显式携带同一组参数值。否则 noclean 臂回退到 CLI 默认值，
# 协议里的 near_duplicate_threshold 会「假性不同」，触发与
# 处理无关的受控变量违规。
_CLEANING_PARAM_DESTS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        str(param)
        for kind in CLEANING_ABLATION_KINDS
        for param in kind["params"]
    )
)

_CLEANING_KIND_BOOL_DESTS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        str(dest)
        for kind in CLEANING_ABLATION_KINDS
        for dest in kind["flags"]
    )
)

# 全部清洗相关 CLI 标志（dest → --flag）。套件父进程把它们从
# 透传 argv 里剥离，再由每个臂显式重建：臂与臂之间的清洗
# 配置差异只来自计划声明，不来自「argv 里恰好还留着什么」。
_CLEANING_ABLATION_BOOL_DESTS: Tuple[str, ...] = (
    *_CLEANING_KIND_BOOL_DESTS,
    _CLEANING_SCOPE_DEST,
)


def _cleaning_flag(dest: str) -> str:
    return "--" + str(dest).replace("_", "-")


_CLEANING_ABLATION_BOOL_FLAGS: Tuple[str, ...] = tuple(
    _cleaning_flag(dest)
    for dest in _CLEANING_ABLATION_BOOL_DESTS
)
_CLEANING_ABLATION_VALUE_FLAGS: Tuple[str, ...] = tuple(
    _cleaning_flag(dest) for dest in _CLEANING_PARAM_DESTS
)


def cleaning_ablation_enabled_kinds(
    args: argparse.Namespace,
) -> List[str]:
    """当前命令行声明启用的清洗 kind 列表（按表顺序）。"""
    enabled: List[str] = []
    for spec in CLEANING_ABLATION_KINDS:
        if any(
            bool(getattr(args, str(dest), False))
            for dest in spec["flags"]  # type: ignore[index]
        ):
            enabled.append(str(spec["kind"]))
    return enabled


def cleaning_ablation_cli_error(args: argparse.Namespace) -> Optional[str]:
    """
    清洗消融套件的启动前校验；返回错误文本或 None。

    消融需要「有东西可消融」：没有任何清洗 kind 启用时，
    full 臂与 noclean 臂是同一配置，套件只会烧算力复制同一
    个实验。错误在第一个子进程启动前给出。
    """
    enabled = cleaning_ablation_enabled_kinds(args)
    if not enabled:
        return (
            "--suite-cleaning-ablation 需要至少启用一种训练集清洗"
            "（如 --deduplicate-train-groups / --drop-train-shared-chunks / "
            "--drop-train-near-duplicate-groups / --drop-train-corrupt-* / "
            "--drop-train-degenerate-*）：没有清洗时 noclean 与 full "
            "是同一配置，不构成消融"
        )
    kinds_arg = getattr(args, "cleaning_ablation_kinds", None)
    if kinds_arg:
        unknown = [
            kind for kind in kinds_arg
            if kind not in {str(spec["kind"]) for spec in CLEANING_ABLATION_KINDS}
        ]
        if unknown:
            return (
                "--cleaning-ablation-kinds 含未知清洗类型: "
                + ", ".join(sorted(unknown))
                + "（可用: "
                + ", ".join(str(spec["kind"]) for spec in CLEANING_ABLATION_KINDS)
                + "）"
            )
        declared = set(kinds_arg)
        missing = [
            kind for kind in enabled if kind not in declared
        ]
        if missing:
            return (
                "--cleaning-ablation-kinds 未覆盖当前启用的清洗类型: "
                + ", ".join(missing)
                + "；套件只消融声明过的类型，请把启用的清洗全部列入声明，"
                "或去掉该参数以消融全部启用类型"
            )
    if getattr(args, "preregistration", None) is not None:
        return (
            "--suite-cleaning-ablation 目前不支持 --preregistration："
            "预注册的 data.cleaning 按单次运行严格核对，而消融的"
            "处理正是清洗开关本身。设计冻结由 design_plan.json 承担"
            "（臂集合/顺序/计划指纹/功效门），每臂的清洗配置随计划"
            "逐条落盘；按臂预注册属后续扩展"
        )
    return None


def cleaning_ablation_arm_configs(
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    """
    构造消融臂的清洗配置（坐标式单因子设计）。

    - ``noclean``：全部清洗关闭（参照臂）；
    - ``full``：与命令行声明完全一致的处理臂；
    - ``{kind}_only``：只保留该 kind、其余关闭——单因子臂，
      使每个清洗种类的边际效应都能与「全部一起开」区分开。

    只启用一种 kind 时 full 与该 kind 的 only 臂是同一配置：
    去重后 full 臂兼任该 kind 的单因子臂，不重复训练。
    """
    enabled = cleaning_ablation_enabled_kinds(args)
    declared = _cleaning_config_from_args(args)
    arms: List[Dict[str, object]] = [
        {"arm": "noclean", "cleaning": _cleaning_config_all_off(args)}
    ]
    arms.append({"arm": "full", "cleaning": dict(declared)})
    if len(enabled) > 1:
        for kind in enabled:
            arms.append({
                "arm": f"{kind}_only",
                "cleaning": _cleaning_config_single_kind(args, kind),
            })
    return arms


def _cleaning_config_from_args(
    args: argparse.Namespace,
) -> Dict[str, object]:
    config: Dict[str, object] = {}
    for spec in CLEANING_ABLATION_KINDS:
        for dest in spec["flags"]:  # type: ignore[index]
            config[str(dest)] = bool(
                getattr(args, str(dest), False)
            )
    for dest in _CLEANING_PARAM_DESTS:
        config[str(dest)] = getattr(args, str(dest))
    config[_CLEANING_SCOPE_DEST] = bool(
        getattr(args, _CLEANING_SCOPE_DEST, False)
    )
    return config


def _cleaning_config_all_off(
    args: argparse.Namespace,
) -> Dict[str, object]:
    """全清洗关闭的参照配置。

    数值参数仍取命令行声明值：它们在所有臂显式携带（见
    ``_cleaning_arm_extra_cli``），协议核对按同一值回读——
    参数是套件级受控常量，只有 kind 的开/关是处理。
    """
    config: Dict[str, object] = {}
    for spec in CLEANING_ABLATION_KINDS:
        for dest in spec["flags"]:  # type: ignore[index]
            config[str(dest)] = False
    for dest in _CLEANING_PARAM_DESTS:
        config[str(dest)] = getattr(args, str(dest))
    config[_CLEANING_SCOPE_DEST] = False
    return config


def _cleaning_config_single_kind(
    args: argparse.Namespace,
    kind: str,
) -> Dict[str, object]:
    config = _cleaning_config_all_off(args)
    for spec in CLEANING_ABLATION_KINDS:
        if str(spec["kind"]) != kind:
            continue
        for dest in spec["flags"]:  # type: ignore[index]
            config[str(dest)] = bool(
                getattr(args, str(dest), False)
            )
    # 引用跨 split 内容的 kind 保留声明的读取范围；其余 kind
    # 不读取 val/test，范围修饰符保持关闭，避免「单因子臂隐式
    # 携带与该 kind 无关的读取范围」。
    if kind in _SCOPE_DEPENDENT_KINDS:
        config[_CLEANING_SCOPE_DEST] = bool(
            getattr(args, _CLEANING_SCOPE_DEST, False)
        )
    return config


def _cleaning_arm_extra_cli(
    cleaning: Dict[str, object],
) -> List[str]:
    """把臂的清洗配置编译成显式 CLI 片段。

    基线 argv 已剥离全部清洗标志；这里为每个臂重建它需要的
    标志。数值参数在所有臂中显式携带同一声明值（协议受控），
    布尔开关只在使用它的臂出现。
    """
    tokens: List[str] = []
    for spec in CLEANING_ABLATION_KINDS:
        for dest in spec["flags"]:  # type: ignore[index]
            if bool(cleaning.get(str(dest), False)):
                tokens.append(_cleaning_flag(str(dest)))
    for dest in _CLEANING_PARAM_DESTS:
        value = cleaning.get(str(dest))
        if value is None:
            continue
        if isinstance(value, float):
            tokens.extend(
                (_cleaning_flag(str(dest)), repr(float(value)))
            )
        else:
            tokens.extend(
                (_cleaning_flag(str(dest)), str(int(value)))
            )
    if bool(cleaning.get(_CLEANING_SCOPE_DEST, False)):
        tokens.append(_cleaning_flag(_CLEANING_SCOPE_DEST))
    return tokens


def build_cleaning_ablation_plan(
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    """
    清洗消融的运行计划：臂 × 种子，每个条目带显式清洗 CLI。

    条目同时携带 ``mode``/``balance_coef``（各臂相同、受控），
    子进程的设计计划核对才能按既有口径验证分配未被替换；
    ``cleaning_arm``/``cleaning`` 是处理身份，进入计划指纹——
    看到结果后改臂配置会让 design_plan 的 plan_id 失配。
    """
    seeds = [int(seed) for seed in (args.seeds or [])]
    arms = cleaning_ablation_arm_configs(args)
    plan: List[Dict[str, object]] = []
    for arm in arms:
        arm_tag = str(arm["arm"])
        extra_cli = _cleaning_arm_extra_cli(
            dict(arm["cleaning"])  # type: ignore[arg-type]
        )
        for seed in seeds:
            plan.append({
                "label": f"{arm_tag}_seed{seed}",
                "mode": args.mode,
                "balance_coef": args.balance_coef,
                "seed": seed,
                "cleaning_arm": arm_tag,
                "cleaning": dict(arm["cleaning"]),  # type: ignore[arg-type]
                "extra_cli": list(extra_cli),
            })
    return plan


def cleaning_ablation_factor_keys(
    args: argparse.Namespace,
) -> List[str]:
    """
    套件声明为实验因子的协议键：实际在臂间变化的清洗开关
    （数值参数在所有臂显式同值，按受控变量核对），加上随清洗
    内容变化的派生指纹（逐 split 指纹与有效训练集指纹——它们
    是处理的下游结果，必须允许跨臂不同，否则受控变量检查会把
    处理效应误报为协议违规）。
    """
    arms = cleaning_ablation_arm_configs(args)
    candidates = [*_CLEANING_KIND_BOOL_DESTS, _CLEANING_SCOPE_DEST]
    varying: List[str] = []
    for key in candidates:
        values = {
            _stable_factor_key(
                arm["cleaning"].get(key)  # type: ignore[union-attr]
            )
            for arm in arms
        }
        if len(values) > 1 and key not in varying:
            varying.append(key)
    factors = list(varying)
    for derived in ("split_sha256", "effective_train_sha256"):
        if derived not in factors:
            factors.append(derived)
    return factors


def _holm_adjust(p_values: List[float]) -> List[float]:
    """Holm 步降校正（家族 = 套件计划声明的全部对比）。"""
    order = sorted(
        range(len(p_values)), key=lambda index: p_values[index]
    )
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    family_size = max(len(p_values), 1)
    for rank, index in enumerate(order):
        candidate = min(
            1.0,
            p_values[index] * float(family_size - rank),
        )
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def _arm_metric_by_seed(
    rows: List[Dict[str, object]],
    metric: str,
) -> Dict[str, Dict[int, float]]:
    """按臂聚合各种子的指标值；缺指标/非有限的种子不计入。"""
    by_arm: Dict[str, Dict[int, float]] = {}
    for row in rows:
        arm = str(row.get("cleaning_arm") or "")
        if not arm:
            continue
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            continue
        value = row.get(metric)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            continue
        by_arm.setdefault(arm, {})[int(seed)] = float(value)
    return by_arm


def _arm_summary(
    values: Dict[int, float],
) -> Dict[str, object]:
    ordered = [values[seed] for seed in sorted(values)]
    count = len(ordered)
    if count == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "seeds": [],
        }
    mean = math.fsum(ordered) / count
    if count > 1:
        variance = math.fsum(
            (value - mean) ** 2 for value in ordered
        ) / (count - 1)
        std = math.sqrt(variance)
    else:
        std = None
    return {
        "n": count,
        "mean": mean,
        "std": std,
        "min": min(ordered),
        "max": max(ordered),
        "seeds": sorted(values),
    }


def _cleaning_deletion_record(
    run_path: str,
) -> Dict[str, object]:
    """从运行目录回读清洗删除量（删除偏差与效应的连接证据）。"""
    record: Dict[str, object] = {
        "available": False,
        "cleaning_kinds": [],
        "dropped_train_bytes": None,
        "effective_train_bytes": None,
        "retained_train_fraction": None,
        "dropped_bytes_by_reason": {},
    }
    final_record: Optional[Dict[str, object]] = None
    try:
        for candidate in read_metrics_records(
            Path(run_path) / "metrics.jsonl"
        ):
            if candidate.get("step") == "final":
                final_record = candidate
    except (OSError, ValueError):
        return record
    if not isinstance(final_record, dict):
        return record
    processing = final_record.get("data_processing")
    if not isinstance(processing, dict):
        return record
    record["available"] = True
    record["cleaning_kinds"] = list(
        processing.get("cleaning_kinds") or []
    )
    record["dropped_train_bytes"] = processing.get(
        "dropped_train_bytes"
    )
    record["effective_train_bytes"] = processing.get(
        "effective_train_bytes"
    )
    record["retained_train_fraction"] = processing.get(
        "retained_train_fraction"
    )
    reasons = processing.get("dropped_bytes_by_reason")
    if isinstance(reasons, dict):
        record["dropped_bytes_by_reason"] = {
            str(key): int(value)
            for key, value in reasons.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
    return record


def analyze_cleaning_ablation(
    rows: List[Dict[str, object]],
    plan: List[Dict[str, object]],
    args: argparse.Namespace,
    metric: str,
) -> Dict[str, object]:
    """
    清洗消融报告：臂摘要 + 计划内对比 + 受控变量核对。

    对比全部相对 noclean 参照臂、按种子配对：
    - ``full − noclean``：整条声明清洗管线的总效应；
    - ``{kind}_only − noclean``：单清洗种类的边际效应。
    家族 = 计划声明的全部对比，Holm 校正在报告内完成；
    Wilcoxon 符号秩与 rank-biserial 作为稳健性对照同报。
    """
    declared_config = _cleaning_config_from_args(args)
    arm_by_label: Dict[str, str] = {}
    arm_order: List[str] = []
    for item in plan:
        label = str(item.get("label"))
        arm = str(item.get("cleaning_arm"))
        arm_by_label[label] = arm
        if arm not in arm_order:
            arm_order.append(arm)
    for row in rows:
        row["cleaning_arm"] = arm_by_label.get(
            str(row.get("run")), ""
        )

    controlled = check_controlled_variables(
        rows, cleaning_ablation_factor_keys(args)
    )

    metric_by_arm = _arm_metric_by_seed(rows, metric)
    arms_report: Dict[str, object] = {}
    for arm in arm_order:
        entry: Dict[str, object] = _arm_summary(
            metric_by_arm.get(arm, {})
        )
        entry["runs"] = sorted(
            str(row.get("run"))
            for row in rows
            if row.get("cleaning_arm") == arm
        )
        entry["cleaning"] = next(
            (
                dict(item.get("cleaning") or {})  # type: ignore[arg-type]
                for item in plan
                if str(item.get("cleaning_arm")) == arm
            ),
            {},
        )
        entry["deletion"] = _cleaning_deletion_records_for_arm(
            rows, arm
        )
        arms_report[arm] = entry

    enabled = cleaning_ablation_enabled_kinds(args)
    if len(enabled) > 1:
        contrast_specs: List[Tuple[str, str, str, Optional[str]]] = [
            (
                "full_vs_noclean",
                "full",
                "noclean",
                "全部声明清洗的总效应",
            )
        ]
        for kind in enabled:
            contrast_specs.append((
                f"{kind}_only_vs_noclean",
                f"{kind}_only",
                "noclean",
                f"单清洗种类 {kind} 的边际效应",
            ))
    else:
        # 只启用一种 kind：full 臂兼任其单因子臂（见
        # cleaning_ablation_arm_configs 的去重规则），总效应与
        # 边际效应是同一次对比，不重复计入 Holm 家族。
        contrast_specs = [(
            f"{enabled[0]}_only_vs_noclean",
            "full",
            "noclean",
            f"单清洗种类 {enabled[0]} 的边际效应（即清洗总效应）",
        )]

    raw_p_values: List[float] = []
    contrasts: List[Dict[str, object]] = []
    for name, treatment, reference, question in contrast_specs:
        contrast = _cleaning_contrast_entry(
            name, treatment, reference, question,
            metric_by_arm, metric,
        )
        p_value = contrast.get("paired_t", {}).get(  # type: ignore[union-attr]
            "p_value"
        )
        raw_p_values.append(
            float(p_value)
            if isinstance(p_value, (int, float))
            and math.isfinite(float(p_value))
            else 1.0
        )
        contrasts.append(contrast)
    adjusted = _holm_adjust(raw_p_values)
    for contrast, p_holm in zip(contrasts, adjusted):
        contrast["p_value_holm"] = p_holm
        contrast["significant_holm"] = bool(p_holm < 0.05)

    report: Dict[str, object] = {
        "schema": _CLEANING_ABLATION_SCHEMA,
        "metric": metric,
        "metric_direction_note": (
            "loss 类指标下降（差值为负）表示清洗有益；"
            "accuracy/F1 类指标上升表示有益。报告只转述差值符号，"
            "因果解读必须结合各臂删除量与受控变量结论"
        ),
        "declared_cleaning": declared_config,
        "enabled_kinds": enabled,
        "factor_keys": cleaning_ablation_factor_keys(args),
        "arms": arms_report,
        "contrasts": contrasts,
        "controlled_variables": {
            "factors": list(cleaning_ablation_factor_keys(args)),
            "ok": bool(controlled.get("ok")),
            "violations": list(controlled.get("violations") or []),
            "unchecked_keys": list(
                controlled.get("unchecked_keys") or []
            ),
        },
        "note": (
            "清洗消融量化的是「该清洗管线在当前语料/训练预算下的"
            "因果效应」：效应不显著且未等价时，既不能声称清洗有益，"
            "也不能据此删除清洗步骤——删除偏差审计（data_audit."
            "deletion_bias）与效应量须一并解读；单清洗种类的边际"
            "效应在种类间高度重叠时（删除字节大量重合），边际值"
            "不能相加"
        ),
    }
    return report


def _cleaning_deletion_records_for_arm(
    rows: List[Dict[str, object]],
    arm: str,
) -> Dict[str, object]:
    records = [
        _cleaning_deletion_record(str(row.get("path")))
        for row in rows
        if row.get("cleaning_arm") == arm
    ]
    available = [record for record in records if record["available"]]
    dropped = [
        int(record["dropped_train_bytes"])  # type: ignore[arg-type]
        for record in available
        if isinstance(record.get("dropped_train_bytes"), int)
    ]
    payload: Dict[str, object] = {
        "n_runs": len(records),
        "n_available": len(available),
    }
    if dropped:
        payload["dropped_train_bytes_mean"] = (
            math.fsum(dropped) / len(dropped)
        )
        payload["dropped_train_bytes_min"] = min(dropped)
        payload["dropped_train_bytes_max"] = max(dropped)
    merged_reasons: Dict[str, int] = {}
    for record in available:
        reasons = record.get("dropped_bytes_by_reason") or {}
        if isinstance(reasons, dict):
            for key, value in reasons.items():
                merged_reasons[str(key)] = max(
                    merged_reasons.get(str(key), 0), int(value)
                )
    if merged_reasons:
        payload["dropped_bytes_by_reason_max"] = merged_reasons
    return payload


def _cleaning_contrast_entry(
    name: str,
    treatment: str,
    reference: str,
    question: str,
    metric_by_arm: Dict[str, Dict[int, float]],
    metric: str,
) -> Dict[str, object]:
    treatment_values = metric_by_arm.get(treatment, {})
    reference_values = metric_by_arm.get(reference, {})
    common_seeds = sorted(
        set(treatment_values) & set(reference_values)
    )
    differences = [
        treatment_values[seed] - reference_values[seed]
        for seed in common_seeds
    ]
    entry: Dict[str, object] = {
        "name": name,
        "treatment_arm": treatment,
        "reference_arm": reference,
        "question": question,
        "metric": metric,
        "n_pairs": len(common_seeds),
        "paired_seeds": common_seeds,
        "missing_seeds": sorted(
            set(treatment_values) ^ set(reference_values)
        ),
    }
    if not common_seeds:
        entry["paired_t"] = {"test": "insufficient_seeds"}
        entry["wilcoxon"] = {"test": "insufficient_seeds"}
        entry["note"] = "两臂没有共同种子，无法配对"
        return entry
    paired = _paired_t_test(differences)
    entry["paired_t"] = paired
    entry["wilcoxon"] = _wilcoxon_signed_rank_test(differences)
    mean_diff = math.fsum(differences) / len(differences)
    entry["mean_difference"] = mean_diff
    reference_mean = math.fsum(
        reference_values[seed] for seed in common_seeds
    ) / len(common_seeds)
    entry["reference_mean"] = reference_mean
    entry["relative_difference"] = (
        mean_diff / abs(reference_mean)
        if reference_mean != 0.0
        else None
    )
    entry["n_better"] = sum(1 for value in differences if value < 0.0)
    entry["n_worse"] = sum(1 for value in differences if value > 0.0)
    entry["n_tie"] = sum(
        1 for value in differences if value == 0.0
    )
    return entry


def print_cleaning_ablation_report(
    report: Dict[str, object],
) -> None:
    """人类可读摘要：臂均值 → 对比 → 受控变量结论。"""
    metric = str(report.get("metric"))
    print(f"[cleaning-ablation] 指标: {metric}")
    arms = report.get("arms") or {}
    for arm in sorted(arms):
        entry = arms[arm]  # type: ignore[index]
        mean = entry.get("mean")  # type: ignore[union-attr]
        std = entry.get("std")  # type: ignore[union-attr]
        count = entry.get("n")  # type: ignore[union-attr]
        deletion = entry.get("deletion") or {}  # type: ignore[union-attr]
        dropped = deletion.get("dropped_train_bytes_mean")  # type: ignore[union-attr]
        dropped_text = (
            f"，平均剔除 {dropped:.0f}B"
            if isinstance(dropped, (int, float))
            else ""
        )
        mean_text = f"{mean:.6f}" if isinstance(mean, (int, float)) else "NA"
        std_text = f"{std:.6f}" if isinstance(std, (int, float)) else "NA"
        print(
            f"  {arm:<24} n={count} {metric}={mean_text} ± {std_text}"
            f"{dropped_text}"
        )
    for contrast in report.get("contrasts") or []:  # type: ignore[union-attr]
        name = contrast.get("name")  # type: ignore[union-attr]
        mean_diff = contrast.get("mean_difference")  # type: ignore[union-attr]
        p_raw = (contrast.get("paired_t") or {}).get("p_value")  # type: ignore[union-attr]
        p_holm = contrast.get("p_value_holm")  # type: ignore[union-attr]
        pairs = contrast.get("n_pairs")  # type: ignore[union-attr]
        diff_text = (
            f"{float(mean_diff):+.6f}"
            if isinstance(mean_diff, (int, float))
            else "NA"
        )
        print(
            f"  对比 {name}: Δ={diff_text}（n={pairs} 对，"
            f"p={p_raw if p_raw is not None else 'NA'}，"
            f"Holm p={p_holm if p_holm is not None else 'NA'}）"
        )
    controlled = report.get("controlled_variables") or {}
    if not controlled.get("ok", False):
        print(
            "[cleaning-ablation][warn] 受控变量核对未通过："
            "报告中的对比不能全部归因于清洗差异"
        )


def run_cleaning_ablation_suite(args: argparse.Namespace) -> None:
    """
    执行清洗消融套件：设计计划 → 顺序随机化 → 子进程逐臂
    运行 → 汇总为 cleaning_ablation.json。

    与既有套件共用设计计划、顺序方案、失败策略与子进程核对；
    差异只在处理单元（清洗配置而非 mode/balance）与报告结构
    （计划内对比而非两两全对比）。
    """
    suite_error = cleaning_ablation_cli_error(args)
    if suite_error is not None:
        raise ValueError(suite_error)

    factors = cleaning_ablation_factor_keys(args)
    try:
        parse_factor_spec(",".join(factors))
    except ValueError as error:
        raise ValueError(f"清洗消融因子声明无效: {error}") from error

    base_argv = strip_sweep_args(
        sys.argv[1:],
        extra_bool_flags=_CLEANING_ABLATION_BOOL_FLAGS,
        extra_single_value_flags=_CLEANING_ABLATION_VALUE_FLAGS,
    )
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    plan = build_cleaning_ablation_plan(args)
    scheme, order_seed = resolve_run_order(args)
    planned_comparisons = planned_comparisons_for_plan(plan)
    ordered = order_sweep_plan(plan, scheme, order_seed)
    design = write_design_plan(
        out_root,
        ordered,
        scheme,
        order_seed,
        args,
        kind="cleaning_ablation",
        planned_comparisons=planned_comparisons,
    )

    power_gate_error = design_power_gate_error(
        design,
        allow_underpowered=bool(
            getattr(args, "allow_underpowered", False)
        ),
    )
    if power_gate_error is not None:
        raise SystemExit(f"[design] {power_gate_error}")
    budget_gate_error = design_budget_gate_error(
        design,
        allow_over_budget=bool(
            getattr(args, "allow_over_compute_budget", False)
        ),
    )
    if budget_gate_error is not None:
        raise SystemExit(f"[design] {budget_gate_error}")
    memory_gate_error = design_memory_gate_error(
        design,
        allow_over_budget=bool(
            getattr(args, "allow_over_memory_budget", False)
        ),
    )
    if memory_gate_error is not None:
        raise SystemExit(f"[design] {memory_gate_error}")

    print_design_summary(design)
    print(
        "[cleaning-ablation] 臂（全部相对 noclean 参照）: "
        + ", ".join(
            dict.fromkeys(
                str(item.get("cleaning_arm")) for item in ordered
            )
        )
    )

    execution = _execute_sweep_plan(
        base_argv, ordered, out_root, design=design
    )
    run_paths = execution["run_paths"]

    design_error = design_plan_consistency_error(
        [str(path) for path in run_paths],
        str(design["plan_id"]),
    )
    if design_error is not None:
        raise SystemExit(design_error)

    rows = compare_runs(run_paths)
    common_step = getattr(args, "common_step", None)
    if common_step is not None:
        annotate_common_step_metrics(
            rows, target_step=float(common_step)
        )
    report = analyze_cleaning_ablation(
        rows, ordered, args, metric=str(args.compare_metric)
    )
    report["seed_plan"] = _build_seed_plan(
        [int(seed) for seed in (args.seeds or [])],
        bool(getattr(args, "allow_underpowered", False)),
        planned_comparisons=planned_comparisons,
    )
    report["design"] = {
        key: design.get(key)
        for key in (
            "path",
            "file_sha256",
            "plan_id",
            "kind",
            "order_scheme",
            "order_seed",
            "planned_runs",
            "planned_comparisons",
            "power",
            "seed_plan",
            "training_budget",
        )
    }
    report["sweep_execution"] = {
        "failure_policy": execution["failure_policy"],
        "planned_runs": execution["planned_runs"],
        "completed_runs": execution["completed_runs"],
        "failed_runs": execution["failed_runs"],
        "stopped_early": execution["stopped_early"],
        "failures": execution["failures"],
    }
    write_cleaning_ablation_report(out_root, report)
    print_cleaning_ablation_report(report)

    if execution["failed_runs"]:
        print(
            "[sweep][warn] 本轮有 "
            f"{execution['failed_runs']}/{execution['planned_runs']} "
            "个计划运行失败；报告已写入，但本轮不能作为完整设计"
            "的成功复现，退出码将为非零"
        )
        raise SystemExit(1)


def write_cleaning_ablation_report(
    out_root: Path,
    report: Dict[str, object],
) -> Path:
    path = Path(out_root) / "cleaning_ablation.json"
    _atomic_write_json(path, report)
    print(f"[cleaning-ablation] 报告已写入 {path}")
    return path
