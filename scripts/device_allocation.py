#!/usr/bin/env python3
"""多设备并行执行的区组分配与核对（实验设计与准备阶段的只读工具）。

背景：算力申请允许多卡/多节点只用于「并行独立的 run」；`--run-order`
平衡的是时间位置（区组 = 种子，区组内臂轮换），但把设计计划拆到
多台设备并行时，「哪台设备跑哪些运行」是一个没有设计的维度：
设备间热特性、负载、驱动/微码差异会与臂效应混杂。最干净的处理是
把**设备当作区组因子的载体**——同一种子区组的全部臂落在同一台
设备上执行，配对差值（同种子跨臂）在设备内完成，设备效应只通过
区组（种子）方差进入模型，不污染配对比较。

两个子命令：

- ``allocate``：读取 ``design_plan.json``（``--plan-design`` 的产物），
  以种子区组为分配单元把全部运行分配到声明的设备列表。两种策略：
  ``round_robin``（默认，按区组执行顺序轮转设备，简单可审计）与
  ``lpt``（按运行数贪心均衡，适合区组运行数不等的设计，如调参轴）。
  分配由 ``--allocation-seed`` 确定性驱动：同一计划、同一设备清单、
  同一种子得到同一份分配（``allocation_id`` 指纹一致）。输出包含
  源计划 SHA-256、逐设备 × 模式计数矩阵与极差，供冻结前评审。

- ``verify``：正式运行结束后核对「实际执行设备 = 计划分配」。从
  每个运行目录的 ``environment.json`` 自学习「别名 → 物理设备身份」
  映射（优先物理 GPU UUID ``device_uuid``，缺 UUID 时回退
  ``hostname + device_name``），要求同别名全部运行身份一致、且同一
  物理设备不被两个别名占用。任一不一致以退出码 1 报告——此时
  设备与臂混杂，配对差值不能按「设备内配对」解释，必须先调查。

退出码：0 = 通过；1 = 分配不可行/核对失败；2 = 输入错误。
只读：不修改 design_plan.json 与任何运行目录；分配文件是独立产物，
随设计计划与预注册文件一起归档。

用法：
    python scripts/device_allocation.py allocate \\
        --from-plan runs/confirm/design_plan.json \\
        --devices hostA/gpu0 hostA/gpu1 hostB/gpu0 \\
        --allocation-seed 20261217 \\
        --out runs/confirm/device_allocation.json
    python scripts/device_allocation.py verify \\
        --allocation runs/confirm/device_allocation.json \\
        --runs runs/confirm
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import cast

ALLOCATION_SCHEMA = "smelt-isr/device-allocation/v1"

_STRATEGIES = ("round_robin", "lpt")

# 区组数超过该值时不穷举最小可达极差（组合数指数增长），
# 如实报告「未计算」。
_BRUTE_FORCE_MAX_BLOCKS = 12

# verify 自学习身份映射时，单别名内偏离多数派的运行即判定错位。
_VERIFY_SCHEMA = "smelt-isr/device-allocation-verify/v1"


class _InputError(ValueError):
    """输入不可用（文件缺失/结构损坏/参数矛盾），退出码 2。"""


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _load_json_object(path: Path) -> dict[str, object]:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise _InputError(f"无法读取 {path}: {error}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _InputError(f"{path} 不是有效的 UTF-8 JSON: {error}") from None
    if not isinstance(payload, dict):
        raise _InputError(f"{path} 顶层必须是 JSON 对象")
    return cast("dict[str, object]", payload)


def _plan_run_entries(plan: dict[str, object]) -> list[dict[str, object]]:
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise _InputError("design_plan.json 缺少非空的 runs 列表")
    entries: list[dict[str, object]] = []
    for index, item in enumerate(runs):
        if not isinstance(item, dict):
            raise _InputError(f"runs[{index}] 必须是对象")
        label = item.get("label")
        if not isinstance(label, str) or not label:
            raise _InputError(f"runs[{index}].label 必须是非空字符串")
        entries.append(cast("dict[str, object]", item))
    labels = [str(entry.get("label")) for entry in entries]
    duplicates = sorted(label for label, count in Counter(labels).items() if count > 1)
    if duplicates:
        raise _InputError("design_plan.json 的 label 重复: " + ", ".join(duplicates))
    return entries


def _group_blocks(
    runs: list[dict[str, object]],
) -> list[dict[str, object]]:
    """按种子区组分组；block 缺失时每个 label 自成一个区组。"""
    grouped: dict[str, dict[str, object]] = {}
    for index, entry in enumerate(runs):
        block_raw = entry.get("block")
        if isinstance(block_raw, (str, int)) and not isinstance(block_raw, bool):
            block_key = str(block_raw)
        else:
            block_key = str(entry.get("label"))
        order_raw = entry.get("order_index")
        order = (
            int(order_raw)
            if isinstance(order_raw, int) and not isinstance(order_raw, bool)
            else index
        )
        record = grouped.setdefault(
            block_key,
            {"block": block_key, "labels": [], "runs": 0, "order_min": order},
        )
        record["labels"] = [*cast("list[str]", record["labels"]), str(entry.get("label"))]
        record["runs"] = int(cast("int", record["runs"])) + 1
        record["order_min"] = min(int(cast("int", record["order_min"])), order)
    return sorted(grouped.values(), key=lambda item: int(cast("int", item["order_min"])))


def _device_cycle(devices: list[str], seed: int) -> list[str]:
    """设备名确定性洗牌：避免「别名清单顺序」决定谁是 0 号设备。"""
    cycle = list(devices)
    random.Random(f"smelt-isr/device-allocation:{int(seed)}").shuffle(cycle)
    return cycle


def _assign_blocks(
    blocks: list[dict[str, object]],
    cycle: list[str],
    strategy: str,
) -> list[str]:
    """返回与 blocks 等长的设备别名列表（区组 = 分配单元）。"""
    if strategy == "round_robin":
        return [cycle[index % len(cycle)] for index in range(len(blocks))]
    # lpt：按区组顺序取「已分配运行数最少」的设备；并列时按洗牌
    # 后的设备顺序取第一个，保证同一输入得到同一分配。
    loads = dict.fromkeys(cycle, 0)
    order = {device: index for index, device in enumerate(cycle)}
    assignments: list[str] = []
    for block in blocks:
        device = min(
            cycle,
            key=lambda name: (
                loads[name],
                order[name],
            ),
        )
        assignments.append(device)
        loads[device] += int(cast("int", block["runs"]))
    return assignments


def _mode_label(entry: dict[str, object]) -> str:
    """运行条目的模式标签（缺失模式归为 ``?``，与计数矩阵同口径）。"""
    mode = entry.get("mode")
    return str(mode) if mode is not None else "?"


def _mode_counts(runs: list[dict[str, object]]) -> dict[str, int]:
    counts: Counter[str] = Counter(_mode_label(entry) for entry in runs)
    return dict(sorted(counts.items()))


def _min_partition_spread(sizes: list[int], bins: int) -> int | None:
    """把 sizes 分进 bins 个容器的最小「最大容器和 − 最小容器和」。

    区组是分配单元，逐设备运行数只能是若干区组大小之和；极差 ≤1
    是否可达由区组大小决定，而不是总运行数能否被设备数整除。区组
    数 ≤ 12 时穷举（≤ 3^12 次组合，毫秒级）给出精确下界；更大时
    返回 None 并如实标注「未计算」。
    """
    if bins <= 0:
        return None
    if not sizes:
        return 0
    if len(sizes) > _BRUTE_FORCE_MAX_BLOCKS:
        return None
    best: int | None = None

    def recurse(index: int, loads: tuple[int, ...]) -> None:
        nonlocal best
        if best == 0:
            return
        if index == len(sizes):
            spread = max(loads) - min(loads)
            if best is None or spread < best:
                best = spread
            return
        size = sizes[index]
        for position in range(bins):
            # 空容器彼此对称：只允许把新区组放进第一个空容器
            # （负载始终左密集，枚举量从 bins^n 降到 n! 量级）。
            if loads[position] == 0 and position > 0 and loads[position - 1] == 0:
                break
            candidate = list(loads)
            candidate[position] += size
            recurse(index + 1, tuple(candidate))

    recurse(0, tuple([0] * bins))
    return best


def build_allocation(
    plan_path: Path,
    devices: list[str],
    strategy: str,
    allocation_seed: int,
) -> dict[str, object]:
    plan = _load_json_object(plan_path)
    runs = _plan_run_entries(plan)
    blocks = _group_blocks(runs)
    cycle = _device_cycle(devices, allocation_seed)
    assignments = _assign_blocks(blocks, cycle, strategy)

    by_device: dict[str, list[dict[str, object]]] = {device: [] for device in devices}
    block_records: list[dict[str, object]] = []
    for block, device in zip(blocks, assignments, strict=True):
        by_device[device].append(block)
        block_records.append(
            {
                "block": block["block"],
                "device": device,
                "runs": block["runs"],
                "labels": block["labels"],
                "order_index_min": block["order_min"],
            }
        )

    run_by_label = {str(entry.get("label")): entry for entry in runs}
    device_labels_by_device: dict[str, list[str]] = {}
    for device in devices:
        labels: list[str] = []
        for block in by_device[device]:
            labels.extend(cast("list[str]", block["labels"]))
        device_labels_by_device[device] = labels

    run_counts = {device: len(device_labels_by_device[device]) for device in devices}
    # 逐设备 × 模式计数矩阵：设备内某模式缺失/过多都意味着该模式
    # 的跨设备比较会混入设备差异，冻结前应看到极差而不是事后解释。
    mode_matrix: dict[str, dict[str, int]] = {
        device: _mode_counts([run_by_label[label] for label in device_labels_by_device[device]])
        for device in devices
    }
    all_modes = sorted({mode for counts in mode_matrix.values() for mode in counts})
    mode_imbalance = {
        mode: max(
            (mode_matrix[device].get(mode, 0) for device in devices),
            default=0,
        )
        - min(
            (mode_matrix[device].get(mode, 0) for device in devices),
            default=0,
        )
        for mode in all_modes
    }
    run_imbalance = max(run_counts.values()) - min(run_counts.values())
    balanced = run_imbalance <= 1 and all(value <= 1 for value in mode_imbalance.values())
    # 极差 ≤1 是否因区组粒度天然不可达：逐设备运行数只能是若干区组
    # 大小之和，穷举最小可达极差作为下界；超过穷举上限时如实标注
    # 「未计算」。避免把「数学上不可均衡」误读成「分配做得差」。
    # 逐模式收集「每个含该模式的区组里有多少个该模式运行」作为分配
    # 权重：同一区组可能有多个同模式运行（调参/清洗消融轴），下界必须
    # 按区组权重计算，只数含该模式的区组个数会低估任何分配都躲不开的
    # 模式失衡。
    mode_block_sizes: dict[str, list[int]] = {}
    for block in blocks:
        block_mode_counts: Counter[str] = Counter(
            _mode_label(run_by_label[label]) for label in cast("list[str]", block["labels"])
        )
        for mode, count in block_mode_counts.items():
            mode_block_sizes.setdefault(mode, []).append(count)
    computed = len(blocks) <= _BRUTE_FORCE_MAX_BLOCKS
    divisibility = {
        "computed": computed,
        "run_imbalance_lower_bound": _min_partition_spread(
            [int(cast("int", block["runs"])) for block in blocks],
            len(devices),
        )
        if computed
        else None,
        "mode_imbalance_lower_bound": {
            mode: _min_partition_spread(mode_block_sizes[mode], len(devices)) for mode in all_modes
        }
        if computed
        else None,
    }

    device_summary: list[dict[str, object]] = []
    for device in devices:
        labels = device_labels_by_device[device]
        device_summary.append(
            {
                "device": device,
                "blocks": len(by_device[device]),
                "runs": len(labels),
                "mode_counts": mode_matrix[device],
            }
        )

    payload: dict[str, object] = {
        "schema": ALLOCATION_SCHEMA,
        "kind": "allocation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_plan": str(plan_path),
        "source_plan_sha256": _sha256_bytes(plan_path.read_bytes()),
        "source_plan_id": plan.get("plan_id"),
        "planned_runs": len(runs),
        "unit": "seed_block",
        "strategy": strategy,
        "allocation_seed": int(allocation_seed),
        "devices": list(devices),
        "blocks": block_records,
        "device_summary": device_summary,
        "balance": {
            "run_count_max_imbalance": run_imbalance,
            "mode_count_max_imbalance": mode_imbalance,
            "balanced": balanced,
            "divisibility": divisibility,
            "note": (
                "区组 = 分配单元：同一区组的全部臂在同一设备上执行，"
                "配对差值不跨设备。极差 ≤1 视为均衡；区组粒度（或区组"
                "运行数不等）导致均衡不可达时，lower_bound 给出任何"
                "分配都躲不开的最小极差，如实报告而不是放宽声明。"
            ),
        },
    }
    payload["allocation_id"] = _sha256_text(
        _canonical_json(
            {
                key: value
                for key, value in payload.items()
                if key not in ("allocation_id", "created_utc")
            }
        )
    )
    return payload


def _expand_run_dirs(
    inputs: list[str],
    known_labels: set[str],
) -> list[Path]:
    """把输入展开为运行目录列表：单个 label 目录或其父目录皆可。"""
    expanded: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if not path.is_dir():
            raise _InputError(f"运行目录不存在或不是目录: {path}")
        if path.name in known_labels:
            expanded.append(path)
            continue
        children = sorted(
            child for child in path.iterdir() if child.is_dir() and child.name in known_labels
        )
        if not children:
            raise _InputError(f"{path} 的子目录没有匹配任何计划 label（共 {len(known_labels)} 个）")
        expanded.extend(children)
    return expanded


def _run_identity(environment: dict[str, object]) -> tuple[str, ...] | None:
    """物理设备身份：UUID 优先；无 UUID 回退主机 + 设备名。"""
    uuid_value = environment.get("device_uuid")
    if isinstance(uuid_value, str) and uuid_value:
        return ("uuid", uuid_value)
    hostname = environment.get("hostname")
    device_name = environment.get("device_name")
    device = environment.get("device")
    if (
        isinstance(hostname, str)
        and hostname
        and ((isinstance(device_name, str) and device_name) or (isinstance(device, str) and device))
    ):
        return (
            "host",
            hostname,
            str(device_name) if isinstance(device_name, str) else str(device),
        )
    return None


def _run_identity_from_config(run_dir: Path) -> tuple[str, ...] | None:
    """从 ``config.json`` 的运行元数据读取设备身份。

    生产路径写出的 ``environment.json`` 是环境快照（``build_environment_snapshot``）：
    设备信息嵌套在 ``device={type,index,name,...}`` 中，快照有意不含
    UUID 与主机名。物理设备身份记录在 ``config.json`` 的
    ``original_run_metadata`` / ``run_metadata`` 顶层（``device_uuid``、
    ``hostname``、``device_name``）。若不回退到这份记录，所有真实运行
    都会被判成 ``unidentifiable_device``，verify 门形同虚设。
    """
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return None
    config = _load_json_object(config_path)
    for key in ("original_run_metadata", "run_metadata"):
        metadata = config.get(key)
        if isinstance(metadata, dict):
            identity = _run_identity(metadata)
            if identity is not None:
                return identity
    return None


def _allocation_label_map(blocks: object) -> dict[str, str]:
    """校验分配文件的 blocks 结构并展开成 label → 设备别名映射。"""
    if not isinstance(blocks, list) or not blocks:
        raise _InputError("分配文件缺少非空的 blocks 列表")
    label_device: dict[str, str] = {}
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise _InputError(f"blocks[{index}] 必须是对象")
        device = block.get("device")
        labels = block.get("labels")
        if not isinstance(device, str) or not device:
            raise _InputError(f"blocks[{index}].device 必须是非空字符串")
        if not isinstance(labels, list):
            raise _InputError(f"blocks[{index}].labels 必须是列表")
        for label in labels:
            if not isinstance(label, str) or not label:
                raise _InputError(f"blocks[{index}].labels 含非字符串/空 label")
            if label in label_device:
                raise _InputError(f"label {label} 在分配文件中出现两次")
            label_device[label] = device
    return label_device


def _observed_identities(
    run_dirs: list[Path],
) -> tuple[dict[str, tuple[str, ...]], list[dict[str, object]]]:
    """逐运行目录收集物理设备身份与问题。

    优先使用 ``environment.json`` 中的显式身份字段（兼容历史/手工
    环境记录）；生产环境快照不含 UUID/hostname，此时回退到
    ``config.json`` 的运行元数据。
    """
    identity_by_label: dict[str, tuple[str, ...]] = {}
    problems: list[dict[str, object]] = []
    for path in run_dirs:
        label = path.name
        environment_path = path / "environment.json"
        if not environment_path.is_file():
            problems.append({"label": label, "reason": "missing_environment"})
            continue
        environment = _load_json_object(environment_path)
        identity = _run_identity(environment)
        if identity is None:
            identity = _run_identity_from_config(path)
        if identity is None:
            problems.append({"label": label, "reason": "unidentifiable_device"})
            continue
        identity_by_label[label] = identity
    return identity_by_label, problems


def _alias_majority_map(
    identity_by_label: dict[str, tuple[str, ...]],
    label_device: dict[str, str],
) -> dict[str, tuple[str, ...]]:
    """自学习别名 → 物理设备身份多数派。"""
    alias_identities: dict[str, Counter[tuple[str, ...]]] = {}
    for label, identity in identity_by_label.items():
        alias_identities.setdefault(label_device[label], Counter())[identity] += 1
    return {alias: counter.most_common(1)[0][0] for alias, counter in alias_identities.items()}


def _mismatch_problems(
    identity_by_label: dict[str, tuple[str, ...]],
    label_device: dict[str, str],
    alias_majority: dict[str, tuple[str, ...]],
) -> list[dict[str, object]]:
    """同别名内偏离多数派的运行：错位或身份种类冲突。"""
    problems: list[dict[str, object]] = []
    for label in sorted(identity_by_label):
        identity = identity_by_label[label]
        alias = label_device[label]
        majority = alias_majority[alias]
        if identity == majority:
            continue
        # 身份「种类」不同（如多数派有物理 UUID、个别运行只有
        # 主机名——通常意味着 torch 版本/抓取口径不一致）时，
        # 无法确认是否同一物理设备，按保守口径单独点名。
        reason = "identity_kind_conflict" if identity[0] != majority[0] else "device_mismatch"
        problems.append(
            {
                "label": label,
                "reason": reason,
                "expected_alias": alias,
                "expected_identity": list(majority),
                "observed_identity": list(identity),
            }
        )
    return problems


def _shared_identity_problems(
    alias_majority: dict[str, tuple[str, ...]],
) -> list[dict[str, object]]:
    """同一物理设备被两个别名占用 = 别名与物理设备不再一一对应，
    按别名审计设备平衡会失真。"""
    identity_aliases: dict[tuple[str, ...], set[str]] = {}
    for alias, identity in alias_majority.items():
        identity_aliases.setdefault(identity, set()).add(alias)
    return [
        {
            "reason": "identity_shared_across_aliases",
            "identity": list(identity),
            "aliases": sorted(aliases),
        }
        for identity, aliases in sorted(identity_aliases.items())
        if len(aliases) > 1
    ]


def verify_allocation(
    allocation_path: Path,
    run_inputs: list[str],
) -> dict[str, object]:
    allocation = _load_json_object(allocation_path)
    if allocation.get("schema") != ALLOCATION_SCHEMA:
        raise _InputError(f"{allocation_path} 的 schema 不是 {ALLOCATION_SCHEMA}")
    label_device = _allocation_label_map(allocation.get("blocks"))
    run_dirs = _expand_run_dirs(run_inputs, set(label_device))
    found_labels = {path.name for path in run_dirs}
    missing_labels = sorted(set(label_device) - found_labels)

    identity_by_label, problems = _observed_identities(run_dirs)
    alias_majority = _alias_majority_map(identity_by_label, label_device)
    problems.extend(_mismatch_problems(identity_by_label, label_device, alias_majority))
    problems.extend(_shared_identity_problems(alias_majority))

    payload: dict[str, object] = {
        "schema": _VERIFY_SCHEMA,
        "allocation": str(allocation_path),
        "allocation_sha256": _sha256_bytes(allocation_path.read_bytes()),
        "allocation_id": allocation.get("allocation_id"),
        "planned_labels": len(label_device),
        "verified_labels": len(identity_by_label),
        "missing_labels": missing_labels,
        "problems": problems,
        "alias_identity_map": {
            alias: list(identity) for alias, identity in sorted(alias_majority.items())
        },
        "ok": not problems and not missing_labels,
    }
    return payload


def _print_report(payload: dict[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def cmd_allocate(args: argparse.Namespace) -> int:
    devices = [str(device) for device in (args.devices or [])]
    if len(devices) != len(set(devices)) or not devices:
        raise _InputError("--devices 必须是至少一个、且互不相同的设备别名")
    allocation = build_allocation(
        Path(args.from_plan),
        devices,
        str(args.strategy),
        int(args.allocation_seed),
    )
    out = getattr(args, "out", None)
    balance = cast("dict[str, object]", allocation["balance"])
    summary = (
        f"[device-allocation] {allocation['planned_runs']} 个运行 / "
        f"{len(devices)} 台设备（策略 {args.strategy}）；"
        f"运行数极差 {balance['run_count_max_imbalance']}, "
        f"balanced={balance['balanced']}, "
        f"allocation_id={str(allocation['allocation_id'])[:16]}"
    )
    if out:
        destination = Path(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(allocation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"{summary} → {destination}")
    else:
        _print_report(allocation)
        print(summary, file=sys.stderr)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = verify_allocation(
        Path(args.allocation),
        [str(path) for path in (args.runs or [])],
    )
    if getattr(args, "out", None):
        destination = Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        _print_report(report)
    problems = cast("list[dict[str, object]]", report["problems"])
    missing_labels = cast("list[str]", report["missing_labels"])
    if report["ok"]:
        summary = (
            f"[device-allocation] 核对通过：{report['verified_labels']}"
            f"/{report['planned_labels']} 个运行与计划分配一致"
        )
    else:
        summary = (
            f"[device-allocation][error] 核对失败：{len(problems)} "
            f"个问题、{len(missing_labels)} 个计划 label 缺失运行目录"
        )
    print(summary, file=sys.stderr)
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="多设备并行执行的区组分配与核对（只读工具）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    allocate = subparsers.add_parser(
        "allocate", help="把 design_plan.json 的运行按种子区组分配到设备"
    )
    allocate.add_argument("--from-plan", required=True, help="design_plan.json 路径")
    allocate.add_argument(
        "--devices",
        nargs="+",
        required=True,
        metavar="ALIAS",
        help="设备别名清单（如 hostA/gpu0 hostA/gpu1）",
    )
    allocate.add_argument(
        "--strategy",
        choices=_STRATEGIES,
        default="round_robin",
        help="区组→设备策略：round_robin（默认）/ lpt（按运行数均衡）",
    )
    allocate.add_argument(
        "--allocation-seed",
        type=int,
        default=0,
        help="确定性洗牌种子（同一值得到同一分配）",
    )
    allocate.add_argument("--out", default=None, help="输出 JSON 路径（缺省打印）")
    allocate.set_defaults(func=cmd_allocate)

    verify = subparsers.add_parser("verify", help="核对运行目录的实际设备身份与分配一致")
    verify.add_argument("--allocation", required=True, help="allocate 的输出 JSON")
    verify.add_argument(
        "--runs",
        nargs="+",
        required=True,
        metavar="DIR",
        help="运行目录（单个 label 目录，或包含全部 label 子目录的父目录）",
    )
    verify.add_argument("--out", default=None, help="核对报告输出路径（缺省打印）")
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except _InputError as error:
        print(f"[device-allocation][error] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
