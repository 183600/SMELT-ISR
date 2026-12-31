from __future__ import annotations

import argparse
import codecs
import datetime
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch

from .part_022_comparison_protocol import _MIN_SEEDS_FOR_STATS
from .part_033_preregistration_core import preregistration_power_plan
from .part_034_preregistration_schema import (
    load_preregistration,
    preregistration_frozen_commit_status,
    preregistration_apply,
)
from .part_035_preregistration_record import (
    hypothesis_preregistration_error,
    preregistration_record,
)
from .part_042_checkpoint_tracking import hypothesis_check_error
from .part_037_environment_probe import _git_output
from .part_049_data_plan import load_data_plan
from .part_043_order_sweep import (
    order_sweep_plan,
    planned_comparisons_for_plan,
    planned_contrast_types_for_plan,
)
from .part_042_checkpoint_tracking import build_sweep_plan, resolve_run_order
from .part_045_design_plan import write_design_plan
from .part_047_baseline_tuning_provenance import design_budget_gate_error
from .part_075_memory_feasibility import design_memory_gate_error
from .part_049_data_plan import data_protocol_cli_setup
from .part_037_environment_probe import _script_sha256, _source_tree_sha256
from ._helpers import _json_safe
from .part_037_environment_probe import _determinism_environment


# ============================================================
# 设计就绪度预检（stage-gate readiness gate）
# ============================================================
#
# 准备阶段的各项检查（假设声明、预注册一致性、数据协议、种子
# 与先验功效、算力预算、试点校准、代码冻结与数值环境）分散在
# 十几个入口里；研究者很容易漏掉其中一环，到第一个子进程启动
# 才发现设计不可执行。这里把「开跑前必须就绪的事」聚合成一次
# 只读预检：不训练、不加载张量管线、不在运行目录里留下任何
# 文件（设计计划写入临时目录后即删除），逐门给出
# pass / warn / fail 与建议动作，任何 fail 都意味着按当前
# 参数启动会被某个既有硬门拒绝，或设计在方法学上不成立。
#
# 复用原则：每道门直接调用训练入口将要执行的同一批函数
# （hypothesis_check_error / preregistration_apply /
# data_protocol_cli_setup / preregistration_power_plan /
# write_design_plan / design_budget_gate_error），保证「预检
# 说能跑」与「入口真的放行」是同一套判定，预检本身不引入
# 第二套协议口径。

_READINESS_SCHEMA = "smelt-isr/design-readiness/v1"

_READINESS_PASS = "pass"
_READINESS_WARN = "warn"
_READINESS_FAIL = "fail"

_READINESS_DATA_SCAN_LIMIT_BYTES = 1 << 30
_READINESS_DATA_SCAN_CHUNK = 1 << 20


def _readiness_gate(
    gate_id: str,
    title: str,
    status: str,
    summary: str,
    *,
    details: Optional[Dict[str, object]] = None,
    actions: Optional[List[str]] = None,
) -> Dict[str, object]:
    return {
        "gate": str(gate_id),
        "title": str(title),
        "status": (
            str(status)
            if status in (_READINESS_PASS, _READINESS_WARN, _READINESS_FAIL)
            else _READINESS_WARN
        ),
        "summary": str(summary),
        "details": dict(details or {}),
        "actions": [str(item) for item in (actions or [])],
    }


def _readiness_sha256_file(path: Path) -> Optional[str]:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_READINESS_DATA_SCAN_CHUNK), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _readiness_scan_text_integrity(
    path: Path,
) -> Dict[str, object]:
    """流式扫描语料的 UTF-8 完整性与 NUL 字节（准备阶段快速版）。

    训练期审计会对切分后的语料做完整审计；这里在冻结设计前
    用一次顺序扫描提前发现整份语料级别的损坏（非法 UTF-8、
    NUL 字节），避免审计警告在准备阶段被忽略。只统计、不
    修改任何字节；超过 1GiB 停止扫描并如实标注。
    """
    invalid_regions = 0
    nul_bytes = 0
    scanned = 0
    truncated = False
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(_READINESS_DATA_SCAN_CHUNK)
                if not chunk:
                    break
                scanned += len(chunk)
                if scanned > _READINESS_DATA_SCAN_LIMIT_BYTES:
                    truncated = True
                    break
                nul_bytes += chunk.count(b"\x00")
                try:
                    decoder.decode(chunk)
                except UnicodeDecodeError:
                    invalid_regions += 1
                    decoder.reset()
        if not truncated:
            try:
                decoder.decode(b"", True)
            except UnicodeDecodeError:
                invalid_regions += 1
    except OSError as error:
        return {
            "available": False,
            "reason": f"scan_failed: {error}",
        }
    return {
        "available": True,
        "scanned_bytes": scanned,
        "truncated": truncated,
        "invalid_utf8_regions": invalid_regions,
        "nul_bytes": nul_bytes,
    }


def _readiness_hypothesis_gate(
    args: argparse.Namespace,
    report_state: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    hypothesis_error = hypothesis_check_error(args)
    judgement_error = hypothesis_preregistration_error(args)
    errors = [error for error in (hypothesis_error, judgement_error) if error is not None]
    hypothesis_text = str(getattr(args, "hypothesis", "") or "")
    skipped = bool(getattr(args, "skip_hypothesis_check", False))
    applied_fields = list(
        (report_state or {}).get("preregistration_applied_fields") or []
    )
    # 这些字段必须取「预注册补齐之后」的 args：预注册文件声明的
    # primary_metric/direction/min_effect 就是训练入口实际使用的
    # 判定口径，假设门若在补齐前求值会看不到它们，出现就绪度
    # PASS 而真实入口拒绝的假阴性。
    judgement_fields = {
        "primary_metric": getattr(args, "primary_metric", None),
        "direction": getattr(args, "hypothesis_direction", None),
        "min_effect": getattr(args, "hypothesis_min_effect", None),
        "baseline": getattr(args, "hypothesis_baseline", None),
    }
    if errors:
        return _readiness_gate(
            "hypothesis",
            "假设与判定口径",
            _READINESS_FAIL,
            "假设声明或预注册判定口径不满足训练入口要求",
            details={
                "hypothesis_present": bool(hypothesis_text.strip()),
                "skip_hypothesis_check": skipped,
                "preregistration_applied_fields": applied_fields,
                **judgement_fields,
                "errors": errors,
            },
            actions=[
                "用 --hypothesis 写明预期改动、效果与判定指标，"
                "并用 --primary-metric/--hypothesis-direction/"
                "--hypothesis-min-effect 预注册判定口径",
            ],
        )
    if skipped:
        return _readiness_gate(
            "hypothesis",
            "假设与判定口径",
            _READINESS_WARN,
            "已用 --skip-hypothesis-check 跳过假设检查：该运行不能支撑任何科学主张",
            details={"skip_hypothesis_check": True},
            actions=[
                "正式实验不要跳过假设检查；调试结束后移除该豁免",
            ],
        )
    judgement_applied = [
        field
        for field in applied_fields
        if field in ("primary_metric", "direction", "min_effect", "baseline_mode")
    ]
    summary = "假设与预注册判定口径完整"
    if judgement_applied:
        summary += "（预注册补齐判定口径: " + ", ".join(judgement_applied) + "）"
    return _readiness_gate(
        "hypothesis",
        "假设与判定口径",
        _READINESS_PASS,
        summary,
        details={
            "hypothesis_present": bool(hypothesis_text.strip()),
            "preregistration_applied_fields": applied_fields,
            **judgement_fields,
            "rq": getattr(args, "rq", "") or None,
        },
    )


def _readiness_preregistration_gate(
    args: argparse.Namespace,
    report_state: Dict[str, object],
    parser: Optional[argparse.ArgumentParser] = None,
) -> Dict[str, object]:
    prereg_path = getattr(args, "preregistration", None)
    if prereg_path is None:
        return _readiness_gate(
            "preregistration",
            "预注册一致性",
            _READINESS_WARN,
            "未提供 --preregistration：本次运行不是预注册的确证实验，结论只能按探索性证据解读",
            details={"provided": False},
            actions=[
                "正式确证研究先冻结代码（EXPERIMENT_FREEZE）并"
                "用 --preregistration 在训练前固定主指标、方向、"
                "最小效应、对照臂与种子集合",
            ],
        )
    try:
        payload, file_sha256 = load_preregistration(prereg_path)
    except ValueError as error:
        return _readiness_gate(
            "preregistration",
            "预注册一致性",
            _READINESS_FAIL,
            f"预注册文件无法读取或无效: {error}",
            details={"provided": True, "path": str(prereg_path)},
            actions=[
                "修正预注册文件；无效文件在训练入口同样会被拒绝",
            ],
        )
    current_commit = _git_output("rev-parse", "HEAD")
    working_tree_dirty = bool(_git_output("status", "--porcelain"))
    current_script_sha256 = _script_sha256()
    current_source_tree_sha256 = _source_tree_sha256()
    frozen_code_matches = preregistration_frozen_commit_status(str(payload["frozen_commit"]))
    applied_fields: List[str] = []
    apply_error: Optional[str] = None
    try:
        applied_fields, apply_error = preregistration_apply(
            args,
            payload,
            current_commit=current_commit,
            working_tree_dirty=working_tree_dirty,
            current_script_sha256=current_script_sha256,
            current_source_tree_sha256=current_source_tree_sha256,
            frozen_code_matches=frozen_code_matches,
            parser=parser,
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        apply_error = f"预注册核对过程出错: {error}"
    report_state["preregistration_payload"] = payload
    report_state["preregistration_file_sha256"] = file_sha256
    report_state["preregistration_applied_fields"] = list(applied_fields)
    if apply_error is not None:
        return _readiness_gate(
            "preregistration",
            "预注册一致性",
            _READINESS_FAIL,
            "预注册与当前代码/命令行不一致，训练入口会拒绝启动",
            details={
                "provided": True,
                "path": str(prereg_path),
                "file_sha256": file_sha256,
                "study_id": payload.get("study_id"),
                "frozen_commit": payload.get("frozen_commit"),
                "git_commit": current_commit,
                "working_tree_dirty": working_tree_dirty,
                "frozen_code_matches": frozen_code_matches,
                "error": apply_error,
            },
            actions=[
                "确证实验必须在冻结的代码版本上运行：提交/还原"
                "工作区改动，或按协议用冻结提交的祖先核对"
                "（preregistration_frozen_commit_status）；"
                "协议变更须重新冻结并写新的预注册文件",
            ],
        )
    if applied_fields:
        print("[readiness] 预注册补齐命令行字段: " + ", ".join(applied_fields))
    # 冻结的数据计划核对（与训练入口同一口径）：预注册声明了
    # metadata.data_plan_id 时必须提供 --data-plan，且 plan_id
    # 一致——数据协议不能在预注册后被替换。
    metadata = payload.get("metadata")
    declared_plan_id = metadata.get("data_plan_id") if isinstance(metadata, dict) else None
    data_plan_path = getattr(args, "data_plan", None)
    if declared_plan_id is not None and data_plan_path is None:
        return _readiness_gate(
            "preregistration",
            "预注册一致性",
            _READINESS_FAIL,
            "预注册 metadata.data_plan_id 已声明，但未提供 --data-plan：冻结的数据计划无法核对",
            details={
                "provided": True,
                "path": str(prereg_path),
                "file_sha256": file_sha256,
                "study_id": payload.get("study_id"),
                "declared_data_plan_id": declared_plan_id,
            },
            actions=[
                "训练与就绪度预检都传 --data-plan FILE；核对通过后把数据计划与预注册文件一起归档",
            ],
        )
    if data_plan_path is not None:
        try:
            data_plan_payload = load_data_plan(data_plan_path)
        except ValueError as error:
            return _readiness_gate(
                "preregistration",
                "预注册一致性",
                _READINESS_FAIL,
                f"--data-plan 无法读取: {error}",
                details={
                    "provided": True,
                    "path": str(prereg_path),
                    "data_plan": str(data_plan_path),
                },
                actions=["重新用 --write-data-plan 生成数据计划"],
            )
        if declared_plan_id is not None and str(declared_plan_id) != str(
            data_plan_payload["plan_id"]
        ):
            return _readiness_gate(
                "preregistration",
                "预注册一致性",
                _READINESS_FAIL,
                "--data-plan 的 plan_id 与预注册 "
                "metadata.data_plan_id 不一致：冻结的数据计划被"
                "替换过，数据协议不能在预注册后更换",
                details={
                    "provided": True,
                    "path": str(prereg_path),
                    "data_plan": str(data_plan_path),
                    "declared_data_plan_id": declared_plan_id,
                    "actual_plan_id": data_plan_payload["plan_id"],
                },
                actions=["恢复被冻结的数据计划，或作为新研究阶段重新冻结预注册"],
            )
        report_state["data_plan_id"] = data_plan_payload["plan_id"]
    return _readiness_gate(
        "preregistration",
        "预注册一致性",
        _READINESS_PASS,
        "预注册文件有效，且与当前代码/命令行/种子集合一致",
        details={
            "provided": True,
            "path": str(prereg_path),
            "file_sha256": file_sha256,
            "study_id": payload.get("study_id"),
            "frozen_commit": payload.get("frozen_commit"),
            "applied_fields": list(applied_fields),
        },
    )


def _readiness_data_gate(
    args: argparse.Namespace,
    report_state: Dict[str, object],
) -> Dict[str, object]:
    data_path = getattr(args, "data", None)
    if data_path is None:
        return _readiness_gate(
            "data",
            "数据准备",
            _READINESS_FAIL,
            "未提供 --data：训练入口必须绑定语料才能开始",
            details={"provided": False},
            actions=["用 --data 指向 UTF-8 纯文本语料文件"],
        )
    corpus = Path(data_path)
    if not corpus.is_file():
        return _readiness_gate(
            "data",
            "数据准备",
            _READINESS_FAIL,
            f"--data 指向的语料不存在或不是常规文件: {corpus}",
            details={"provided": True, "path": str(corpus)},
            actions=["确认语料路径；训练入口同样会拒绝缺失语料"],
        )
    actions: List[str] = []
    warnings: List[str] = []
    # 数据协议参数校验（群组边界/清洗开关/时间清单）：与训练
    # 入口、数据计划入口共用同一函数，保证预检口径一致。
    protocol_error: Optional[str] = None
    try:
        data_protocol_cli_setup(args)
    except ValueError as error:
        protocol_error = str(error)
    if protocol_error is not None:
        return _readiness_gate(
            "data",
            "数据准备",
            _READINESS_FAIL,
            f"数据协议参数不满足训练入口要求: {protocol_error}",
            details={"path": str(corpus), "error": protocol_error},
            actions=[
                "按错误提示补齐 --group-separator/"
                "--domain-justification/--time-order-manifest，"
                "或关闭相应的清洗/切分开关",
            ],
        )
    val_fraction = getattr(args, "val_fraction", None)
    test_fraction = getattr(args, "test_fraction", None)
    # 切分比例与训练入口同一口径（--val-fraction 落在 (0, 1)、
    # --test-fraction 落在 [0, 1)、两者之和小于 1）。这项校验不在
    # data_protocol_cli_setup 里，就绪度预检不核对就会对注定被
    # 训练入口拒绝的比例给出 pass。
    fractions_ok = (
        isinstance(val_fraction, (int, float))
        and not isinstance(val_fraction, bool)
        and isinstance(test_fraction, (int, float))
        and not isinstance(test_fraction, bool)
        and math.isfinite(float(val_fraction))
        and math.isfinite(float(test_fraction))
        and 0.0 < float(val_fraction) < 1.0
        and 0.0 <= float(test_fraction) < 1.0
        and float(val_fraction) + float(test_fraction) < 1.0
    )
    if (
        (val_fraction is not None or test_fraction is not None)
        and not fractions_ok
    ):
        return _readiness_gate(
            "data",
            "数据准备",
            _READINESS_FAIL,
            "切分比例不满足训练入口要求：--val-fraction 必须是 (0, 1) "
            "内的有限数、--test-fraction 必须是 [0, 1) 内的有限数，"
            "且两者之和小于 1"
            f"（当前 val_fraction={val_fraction!r}, test_fraction={test_fraction!r}）",
            details={
                "provided": True,
                "path": str(corpus),
                "val_fraction": val_fraction,
                "test_fraction": test_fraction,
            },
            actions=[
                "按训练入口同一口径修正 --val-fraction / --test-fraction "
                "后重新预检"
            ],
        )
    corpus_sha256 = _readiness_sha256_file(corpus)
    size_bytes: Optional[int] = None
    try:
        size_bytes = corpus.stat().st_size
    except OSError:
        pass  # noqa
    integrity = _readiness_scan_text_integrity(corpus)
    invalid_regions = integrity.get("invalid_utf8_regions") if isinstance(integrity, dict) else None
    nul_bytes = integrity.get("nul_bytes") if isinstance(integrity, dict) else None
    truncated = integrity.get("truncated") if isinstance(integrity, dict) else False
    if isinstance(integrity, dict) and integrity.get("available"):
        if invalid_regions is not None and invalid_regions > 0:
            warnings.append(
                f"语料含 {invalid_regions} 处"
                "无法按 UTF-8 解码的字节段（训练期审计会作为标签"
                "噪声告警；--strict-data-audit 会拒绝训练）"
            )
            actions.append(
                "先清洗或确认损坏字节的领域依据（"
                "--drop-train-corrupt-groups 等需配 "
                "--domain-justification），再冻结数据协议"
            )
        if nul_bytes is not None and nul_bytes > 0:
            warnings.append(f"语料含 {nul_bytes} 个 NUL 字节（训练期审计会告警）")
    if isinstance(integrity, dict) and integrity.get("available") and truncated:
        warnings.append("语料超过 1GiB，就绪度预检只扫描了前 1GiB（完整审计仍由训练入口执行）")
    # 预注册声明的语料指纹必须与当前语料逐位一致；一致才能
    # 把「冻结的数据协议」与「实际训练的数据」绑定。
    prereg_payload = report_state.get("preregistration_payload")
    prereg_data = prereg_payload.get("data") if isinstance(prereg_payload, dict) else None
    prereg_sha = prereg_data.get("sha256") if isinstance(prereg_data, dict) else None
    fingerprint_status = "not_declared"
    if isinstance(prereg_sha, str) and prereg_sha:
        if corpus_sha256 is None:
            return _readiness_gate(
                "data",
                "数据准备",
                _READINESS_FAIL,
                "无法计算语料 SHA-256（读取失败），无法核对预注册 data.sha256",
                details={"path": str(corpus)},
                actions=["检查语料文件读取权限"],
            )
        if corpus_sha256.lower() == prereg_sha.lower():
            fingerprint_status = "matched"
        else:
            return _readiness_gate(
                "data",
                "数据准备",
                _READINESS_FAIL,
                "语料 SHA-256 与预注册 data.sha256 不一致：预注册"
                "绑定的数据协议与当前语料不是同一份内容",
                details={
                    "path": str(corpus),
                    "actual_sha256": corpus_sha256,
                    "declared_sha256": prereg_sha,
                },
                actions=["确认语料是否被改动；协议变更须用 --write-data-plan 重新冻结并更新预注册"],
            )
    elif isinstance(prereg_payload, dict):
        warnings.append("预注册未声明 data.sha256：数据身份未冻结，不能声称结论绑定在特定语料上")
        actions.append("用 --write-data-plan 生成数据计划，并把 data 块粘进预注册后重新冻结")
    details: Dict[str, object] = {
        "provided": True,
        "path": str(corpus),
        "size_bytes": size_bytes,
        "sha256": corpus_sha256,
        "split_policy": getattr(args, "split_policy", None),
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "group_separator": getattr(args, "group_separator", None),
        "text_integrity": integrity,
        "preregistration_fingerprint_status": fingerprint_status,
    }
    if warnings:
        return _readiness_gate(
            "data",
            "数据准备",
            _READINESS_WARN,
            "语料可读、协议合法，但完整性扫描发现问题（见 details）",
            details=details,
            actions=actions,
        )
    return _readiness_gate(
        "data",
        "数据准备",
        _READINESS_PASS,
        "语料存在、协议合法，指纹与预注册一致（或未声明）",
        details=details,
        actions=actions or None,
    )


def _readiness_design_gate(
    args: argparse.Namespace,
    report_state: Dict[str, object],
) -> Tuple[Dict[str, object], Optional[List[Dict[str, object]]]]:
    seeds = getattr(args, "seeds", None)
    suites = bool(
        getattr(args, "suite_modes", None)
        or getattr(args, "suite_ablation", False)
        or getattr(args, "suite_baseline_tuning", False)
        or getattr(args, "suite_cleaning_ablation", False)
    )
    details: Dict[str, object] = {
        "seeds": list(seeds) if seeds else None,
        "suite": (
            "suite_modes"
            if getattr(args, "suite_modes", None)
            else (
                "suite_ablation"
                if getattr(args, "suite_ablation", False)
                else (
                    "suite_baseline_tuning"
                    if getattr(args, "suite_baseline_tuning", False)
                    else (
                        "suite_cleaning_ablation"
                        if getattr(args, "suite_cleaning_ablation", False)
                        else "single_run"
                    )
                )
            ),
        ),
        "allow_underpowered": bool(getattr(args, "allow_underpowered", False)),
    }
    if not seeds:
        if suites:
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_FAIL,
                "套件入口必须配合 --seeds（或由预注册补齐种子集合）",
                details=details,
                actions=["用 --seeds 声明随机种子集合；确证套件按预注册固定种子"],
            ), None
        return _readiness_gate(
            "statistical_design",
            "统计设计与功效",
            _READINESS_WARN,
            "单次运行设计无法支撑统计主张（Mean±Std、显著性检验都不可用）",
            details=details,
            actions=[
                "正式对比用 --seeds 运行多种子套件；单次运行只作调试或个案证据",
            ],
        ), None
    unique_seeds = list(dict.fromkeys(int(item) for item in seeds))
    if len(unique_seeds) != len(seeds):
        return _readiness_gate(
            "statistical_design",
            "统计设计与功效",
            _READINESS_FAIL,
            "--seeds 存在重复种子：重复种子是伪重复，不增加统计信息量",
            details=details,
            actions=["去掉重复种子，或声明更多独立种子"],
        ), None
    details["n_seeds"] = len(unique_seeds)
    if len(unique_seeds) < _MIN_SEEDS_FOR_STATS:
        if not getattr(args, "allow_underpowered", False):
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_FAIL,
                f"关键套件至少需要 {_MIN_SEEDS_FOR_STATS} 个不同"
                "随机种子（当前 "
                f"{len(unique_seeds)}）；训练入口会拒绝该设计",
                details=details,
                actions=[
                    "增加独立种子；调试请显式 --allow-underpowered（豁免会记录进报告）",
                ],
            ), None
        details["underpowered_acknowledged"] = True
    prereg_payload = report_state.get("preregistration_payload")
    prereg_seeds = prereg_payload.get("seeds") if isinstance(prereg_payload, dict) else None
    if isinstance(prereg_seeds, list) and prereg_seeds:
        if sorted(int(item) for item in unique_seeds) != sorted(int(item) for item in prereg_seeds):
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_FAIL,
                "命令行 --seeds 与预注册 seeds 不一致：确证套件的种子集合必须在训练前固定",
                details={
                    **details,
                    "prereg_seeds": list(prereg_seeds),
                },
                actions=[
                    "让 --seeds 与预注册完全一致，或重新冻结预注册",
                ],
            ), None
        details["seeds_match_preregistration"] = True
    try:
        plan = build_sweep_plan(
            seeds=unique_seeds,
            modes=(
                list(getattr(args, "suite_modes")) if getattr(args, "suite_modes", None) else None
            ),
            ablation=bool(getattr(args, "suite_ablation", False)),
            balance_coef=float(getattr(args, "balance_coef", 0.0) or 0.0),
            default_mode=getattr(args, "mode", None),
            ablation_modes=(
                list(getattr(args, "ablation_modes"))
                if getattr(args, "ablation_modes", None)
                else None
            ),
            mechanism_controls=bool(getattr(args, "ablation_mechanism_controls", False)),
            multi_scale_ablation=bool(getattr(args, "suite_ablation_scales", False)),
        )
    except (KeyError, TypeError, ValueError) as error:
        return _readiness_gate(
            "statistical_design",
            "统计设计与功效",
            _READINESS_FAIL,
            f"运行计划无法构造: {error}",
            details=details,
            actions=["修正套件参数后重试"],
        ), None
    if getattr(args, "suite_cleaning_ablation", False):
        # 清洗消融的单元是清洗臂，与 build_sweep_plan 的
        # mode/balance 展开不同构；按套件自己的计划口径计数，
        # 否则就绪报告会把计划规模与家族规模算错。
        from .part_073_cleaning_ablation import (
            build_cleaning_ablation_plan,
            cleaning_ablation_cli_error,
        )

        suite_error = cleaning_ablation_cli_error(args)
        if suite_error is not None:
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_FAIL,
                f"清洗消融套件配置无效: {suite_error}",
                details=details,
                actions=[
                    "启用至少一种训练集清洗，或修正 --cleaning-ablation-kinds 声明",
                ],
            ), None
        try:
            plan = build_cleaning_ablation_plan(args)
        except (KeyError, TypeError, ValueError) as error:
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_FAIL,
                f"清洗消融计划无法构造: {error}",
                details=details,
                actions=["修正套件参数后重试"],
            ), None
    planned_comparisons = planned_comparisons_for_plan(plan)
    planned_contrasts = planned_contrast_types_for_plan(plan)
    details["planned_runs"] = len(plan)
    details["planned_comparisons"] = int(planned_comparisons)
    details["planned_contrasts"] = list(planned_contrasts)
    power_status = "not_declared"
    if isinstance(prereg_payload, dict) and isinstance(prereg_payload.get("power"), dict):
        power = dict(prereg_payload["power"])
        power_status = "declared"
        try:
            power_plan = preregistration_power_plan(
                power,
                float(prereg_payload["min_effect"]),
                len(unique_seeds),
                int(planned_comparisons),
                # 单臂/无跨臂对比的计划没有计划对比类型：
                # preregistration_power_plan 不接受空列表，此时按
                # 预注册 power 块声明的 planned_contrasts 计算，与
                # 训练入口 _design_power_for_family 的口径一致。
                contrast_types=list(planned_contrasts) or None,
                # 结构检查允许等价界声明在顶层或 power 块。
                equivalence_margin=prereg_payload.get(
                    "equivalence_margin", power.get("equivalence_margin")
                ),
            )
            # 与设计计划/训练入口同口径：预注册声明的家族规模小于
            # 计划实际展开的规模时，设计计划会把家族扩到计划规模
            # 再判定功效；预检若仍按声明值判定，就会出现「预检
            # 就绪、训练入口拒绝」的矛盾结论。
            power_plan = _design_power_for_family(
                power_plan, int(planned_comparisons), list(planned_contrasts)
            )
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            power_status = "recompute_failed"
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_WARN,
                f"先验功效重算失败: {error}；设计计划阶段会拒绝无法重算的功效记录",
                details={
                    **details,
                    "power_status": power_status,
                    "recompute_error": str(error),
                },
                actions=["补全预注册 power 块（min_effect/planned_seeds）后重新生成设计计划"],
            ), None
        details["power_status"] = power_status
        details["power_adequate"] = power_plan.get("adequate")
        details["required_seeds"] = power_plan.get("required_seeds")
        details["required_seeds_with_attrition"] = power_plan.get("required_seeds_with_attrition")
        details["target_power"] = power.get("target_power")
        details["binding_contrast"] = power_plan.get("binding_contrast_label")
        details["achieved_power_at_min_effect"] = power_plan.get("achieved_power_at_min_effect")
        report_state["power_plan"] = power_plan
        acknowledged = bool(power.get("underpowered_acknowledged"))
        details["underpowered_acknowledged"] = acknowledged
        if power_plan.get("adequate") is False and not acknowledged:
            binding = power_plan.get("binding_contrast_label")
            required = power_plan.get("required_seeds_with_attrition")
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_FAIL,
                "先验功效不足：按预注册 sd/alpha/家族规模，当前"
                f"种子数检不出预注册最小效应"
                + (
                    f"（最吃种子的对比类型 {binding}，需要 ≥{required} 个启动种子）"
                    if required
                    else ""
                )
                + "；未显式承认欠功效时训练入口会拒绝",
                details=details,
                actions=[
                    "增加种子到所需数量，或降低家族规模/提高"
                    "min_effect，或在预注册 power 中显式 "
                    "underpowered_acknowledged=true（结论须声明"
                    "欠功效）",
                ],
            ), None
        if power_plan.get("adequate") is False and acknowledged:
            return _readiness_gate(
                "statistical_design",
                "统计设计与功效",
                _READINESS_WARN,
                "设计欠功效但已在预注册中显式承认：结果只能按「无法检出」解读，不能当作阴性证据",
                details=details,
            ), None
        return _readiness_gate(
            "statistical_design",
            "统计设计与功效",
            _READINESS_PASS,
            "种子数满足先验功效要求",
            details=details,
        ), plan
    if isinstance(prereg_payload, dict):
        return _readiness_gate(
            "statistical_design",
            "统计设计与功效",
            _READINESS_WARN,
            "预注册未声明 power 块：种子数只按统计硬下限核对，无法回答「能否检出预注册最小效应」",
            details=details,
            actions=[
                "在预注册中声明 power（expected_seed_sd_relative/"
                "target_power/alpha/planned_comparisons）后重新冻结",
            ],
        ), plan
    return _readiness_gate(
        "statistical_design",
        "统计设计与功效",
        _READINESS_WARN,
        "未预注册且未声明先验功效：种子数只按硬下限核对",
        details=details,
        actions=[
            "正式确证研究先写预注册（含 power 块），再按计划执行",
        ],
    ), plan


def _readiness_budget_gate(
    args: argparse.Namespace,
    report_state: Dict[str, object],
    plan: Optional[List[Dict[str, object]]],
) -> Tuple[Dict[str, object], Optional[Dict[str, object]]]:
    if plan is None:
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "没有可执行的多单元计划，跳过设计计划落盘核对"
            "（单次运行的设计在 statistical_design 门给出建议）",
            details={"evaluated": False},
        ), None
    scheme, order_seed = resolve_run_order(args)
    prereg_payload = report_state.get("preregistration_payload")
    prereg_view: Dict[str, object] = {}
    if isinstance(prereg_payload, dict):
        # 与训练入口同一口径：入口交给设计计划的是
        # preregistration_record 计算后的记录，其 power 块是按
        # min_effect / 种子数 / 对比数重算的功效计划；直接传原始
        # 预注册块时，预算协商读不到 required_seed_blocks，会把
        # 可行设计误报成「预算与功效需求冲突」，与正式
        # --plan-design / 训练入口的结论不一致。
        prereg_view = preregistration_record(
            prereg_payload,
            getattr(args, "preregistration", None),
            str(report_state.get("preregistration_file_sha256")),
            list(report_state.get("preregistration_applied_fields") or []),
            args,
        )
    planned_comparisons = report_state.get("planned_comparisons")
    try:
        ordered = order_sweep_plan(plan, scheme, order_seed)
    except (KeyError, TypeError, ValueError) as error:
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_FAIL,
            f"运行顺序无法构造: {error}",
            details={"order_scheme": scheme, "order_seed": order_seed},
            actions=["修正 --run-order/--run-order-seed 后重试"],
        ), None
    original_record = getattr(args, "preregistration_record", None)
    try:
        # 设计计划写入临时目录：只读预检不在用户目录留下文件。
        args.preregistration_record = prereg_view or None
        with tempfile.TemporaryDirectory(prefix="smelt-readiness-plan-") as tmp:
            try:
                design = write_design_plan(
                    Path(tmp),
                    ordered,
                    scheme,
                    order_seed,
                    args,
                    planned_comparisons=planned_comparisons,
                )
            except ValueError as error:
                return _readiness_gate(
                    "compute_budget",
                    "算力预算与设计计划",
                    _READINESS_FAIL,
                    f"设计计划无法冻结: {error}",
                    details={"order_scheme": scheme},
                    actions=["按错误修正设计（数据指纹/试点可比性/运行上限），再重新预检"],
                ), None
    finally:
        args.preregistration_record = original_record
    report_state["design_plan_preview"] = {
        "plan_id": design.get("plan_id"),
        "planned_runs": design.get("planned_runs"),
        "order_scheme": design.get("order_scheme"),
    }
    budget = design.get("training_budget")
    budget = budget if isinstance(budget, dict) else {}
    budget_error = design_budget_gate_error(
        design,
        allow_over_budget=bool(getattr(args, "allow_over_compute_budget", False)),
    )
    memory_error = design_memory_gate_error(
        design,
        allow_over_budget=bool(getattr(args, "allow_over_memory_budget", False)),
    )
    details: Dict[str, object] = {
        "evaluated": True,
        "plan_id": design.get("plan_id"),
        "planned_runs": design.get("planned_runs"),
        "order_scheme": design.get("order_scheme"),
        "order_balance": design.get("order_balance"),
        "failure_policy": design.get("failure_policy"),
        "training_budget": {
            "total_tokens": budget.get("total_tokens"),
            "tokens_per_run": budget.get("tokens_per_run"),
        },
        "data_file": budget.get("data_file"),
        "wall_clock": budget.get("wall_clock"),
        "compute_budget": budget.get("compute_budget"),
        "memory_feasibility": budget.get("memory_feasibility"),
        "budget_design": design.get("budget_design"),
        "stopping_rules": design.get("stopping_rules"),
    }
    actions: List[str] = []
    budget_design = design.get("budget_design")
    if (
        isinstance(budget_design, dict)
        and budget_design.get("available")
        and budget_design.get("feasible_within_budget") is False
    ):
        actions.append(
            "预算与功效需求冲突：申报预算只支撑 "
            f"{budget_design.get('affordable_seed_blocks')} 个"
            "种子区组，功效需求 "
            f"{budget_design.get('required_seed_blocks')} 个。"
            "提高预注册 compute_budget.max_total_training_hours、"
            "重新设计（减臂/减步数/减对比类型）或在新预注册中"
            "显式承认功效不足——三者都是新研究阶段；不允许砍"
            "种子后沿用同一份预注册"
        )
    if budget_error is not None:
        actions.append(
            "降低运行数/步数，或在预注册 compute_budget 中提高"
            " max_total_training_hours 后重新冻结；显式豁免用 "
            "--allow-over-compute-budget（会随报告落盘）"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_FAIL,
            f"算力预算门拦截: {budget_error}",
            details=details,
            actions=actions,
        ), design
    if memory_error is not None:
        actions.append(
            "减小 --batch-size/--seq-len 或模型规模、开启 "
            "--grad-checkpoint，或在预注册 compute_budget 中把 "
            "device_memory_gb 更新为真实训练设备显存后重新冻结；"
            "显式豁免用 --allow-over-memory-budget（会随报告落盘）"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_FAIL,
            f"显存可行性门拦截: {memory_error}",
            details=details,
            actions=actions,
        ), design
    memory = budget.get("memory_feasibility")
    if isinstance(memory, dict) and not memory.get("available"):
        actions.append(
            "带结构参数（--seq-len/--batch-size/--d-model 等）重新"
            "预检，或在预注册 compute_budget 中显式声明 "
            "device_memory_gb；显存可行性无法判定时 OOM 只能在"
            "训练中途暴露"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "设计计划可冻结，但没有显存峰值估计（计划里没有可评估的处理单元）：显存可行性无法判定",
            details=details,
            actions=actions,
        ), design
    if isinstance(memory, dict) and not memory.get("gate_enforced"):
        actions.append(
            "在 CLI 加 --device-memory-gb 或在预注册 compute_budget "
            "中声明 device_memory_gb，把「当前进程可见的设备」换成"
            "对训练设备的正式声明"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "有显存峰值估计，但可用显存只来自主机内存探测（信息"
            "字段）：显存启动门不拦截，也不代表显存充足",
            details=details,
            actions=actions,
        ), design
    if isinstance(memory, dict) and (
        memory.get("within_budget") is False
        or memory.get("acknowledged_over_memory_budget") is True
    ):
        # 与超墙钟预算分支对称：显存超限已被 --allow-over-memory-budget
        # 显式豁免（否则上面的 memory_error 已返回 FAIL）。豁免不等于
        # 按显存预算执行，不能落到下面的 PASS 分支声称设计已就绪。
        if memory.get("acknowledged_over_memory_budget") is True:
            actions.append(
                "已显式启用 --allow-over-memory-budget：本轮不能称为按显存预算执行的设计，"
                "报告中须保留超显存豁免记录，并说明提高显存声明属于新研究阶段"
            )
            summary = (
                "设计计划可冻结，但已显式豁免超显存预算（显存峰值估计超出可用显存）："
                "本轮不能称为按显存预算执行的设计"
            )
        else:
            actions.append(
                "显存峰值估计超出可用显存：请减小 batch-size/seq-len、开启 "
                "--grad-checkpoint，或更新预注册 compute_budget.device_memory_gb"
                "后重新冻结；显式豁免用 --allow-over-memory-budget（会随报告落盘）"
            )
            summary = (
                "设计计划可冻结，但显存峰值估计超出可用显存："
                "本轮不能称为按显存预算执行的设计"
            )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            summary,
            details=details,
            actions=actions,
        ), design
    wall_clock = budget.get("wall_clock")
    if isinstance(wall_clock, dict) and not wall_clock.get("available"):
        actions.append(
            "用已完成试点运行的 efficiency.training_ms_per_step "
            "外推墙钟估计（--design-pilot-runs）；设计计划只有"
            "解析 token 预算时无法对照算力上限"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "设计计划可冻结，但没有墙钟估计：算力预算门无法判定"
            "（估计缺失时不拦截，也不代表预算充足）",
            details=details,
            actions=actions,
        ), design
    compute = budget.get("compute_budget")
    # 预注册未声明 compute_budget.max_total_training_hours 时，
    # write_design_plan 根本不会创建 training_budget.compute_budget；
    # 只检查「存在但 within_budget 为 None」会让这个最常见的未声明
    # 情形直接落到下面的 PASS 分支，把「未声明预算」误报成
    # 「未超出预注册上限」。
    if not isinstance(compute, dict) or compute.get("within_budget") is None:
        actions.append(
            "预注册未声明 compute_budget.max_total_training_hours："
            "排期前建议结合 --plan-design 的墙钟估计显式声明"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "设计计划可冻结，但预注册未声明训练墙钟上限",
            details=details,
            actions=actions,
        ), design
    if compute.get("within_budget") is False or compute.get("acknowledged_over_budget") is True:
        # 走到这里说明超预算已被 --allow-over-compute-budget 显式豁免
        # （否则上面的 budget_error 已返回 FAIL）。豁免不等于按预算
        # 执行：不能落到下面的 PASS 分支声称「未超出预注册上限」。
        actions.append(
            "已显式启用 --allow-over-compute-budget：本轮不能称为按预算执行的设计，"
            "报告中须保留超预算豁免记录，并说明提高预算属于新研究阶段"
        )
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "设计计划可冻结，但已显式豁免超预算（墙钟估计超出预注册上限）："
            "本轮不能称为按预算执行的设计",
            details=details,
            actions=actions,
        ), design
    if (
        isinstance(budget_design, dict)
        and budget_design.get("available")
        and budget_design.get("feasible_within_budget") is False
    ):
        # 预算-功效协商判定申报预算不足：即使墙钟估计本身未超上限，
        # 也不能裸 PASS 并把上面的协商 action 丢掉。
        return _readiness_gate(
            "compute_budget",
            "算力预算与设计计划",
            _READINESS_WARN,
            "设计计划可冻结，但申报预算不足以支撑预注册功效需求："
            f"预算最多支撑 {budget_design.get('affordable_seed_blocks')} 个"
            "种子区组，功效需求 "
            f"{budget_design.get('required_seed_blocks')} 个",
            details=details,
            actions=actions,
        ), design
    return _readiness_gate(
        "compute_budget",
        "算力预算与设计计划",
        _READINESS_PASS,
        "设计计划可冻结，且墙钟估计（如可用）未超出预注册上限",
        details=details,
        actions=actions,
    ), design


def _readiness_pilot_gate(
    args: argparse.Namespace,
    report_state: Dict[str, object],
    design: Optional[Dict[str, object]],
) -> Dict[str, object]:
    pilot_runs = getattr(args, "design_pilot_runs", None)
    prereg_payload = report_state.get("preregistration_payload")
    has_power = isinstance(prereg_payload, dict) and isinstance(prereg_payload.get("power"), dict)
    if pilot_runs:
        evidence = design.get("pilot_evidence") if isinstance(design, dict) else None
        evidence = evidence if isinstance(evidence, dict) else None
        if evidence is None:
            return _readiness_gate(
                "pilot_calibration",
                "试点校准",
                _READINESS_WARN,
                "提供了试点运行，但没有生成试点证据（设计计划阶段未执行或试点不可比被跳过）",
                details={"pilot_runs": [str(p) for p in pilot_runs]},
                actions=["用 --plan-design --design-pilot-runs 重新生成带试点证据的设计计划"],
            )
        details: Dict[str, object] = {
            "pilot_runs": [str(p) for p in pilot_runs],
            "comparability": evidence.get("comparability"),
            "calibration": {
                "observed_paired_sd_relative": evidence.get("observed_paired_sd_relative"),
                "observed_attrition_rate": evidence.get("observed_attrition_rate"),
                "declared_expected_seed_sd_relative": evidence.get(
                    "declared_expected_seed_sd_relative"
                ),
                "declared_expected_attrition_rate": evidence.get(
                    "declared_expected_attrition_rate"
                ),
            },
            "sd_check": evidence.get("sd_check"),
            "attrition_check": evidence.get("attrition_check"),
            "arm_coverage": evidence.get("arm_coverage"),
            "power_recompute_ok": evidence.get("power_recompute_ok"),
        }
        if evidence.get("power_recompute_ok") is False:
            return _readiness_gate(
                "pilot_calibration",
                "试点校准",
                _READINESS_WARN,
                "试点观测值上调后功效重算失败：不能宣称「已按试点"
                "校准」，请补全预注册 power 原始字段",
                details=details,
                actions=["补全预注册 power（min_effect/planned_seeds）后重新生成设计计划"],
            )
        return _readiness_gate(
            "pilot_calibration",
            "试点校准",
            _READINESS_PASS,
            "试点证据已生成并与正式计划协议可比；功效按试点观测值校准",
            details=details,
        )
    if has_power:
        return _readiness_gate(
            "pilot_calibration",
            "试点校准",
            _READINESS_WARN,
            "未提供试点运行：先验 sd/脱落率未被实测校准；预注册"
            " pilot_calibration=upper_confidence_bound 时尤其"
            "需要足够大的试点",
            details={"pilot_runs": None},
            actions=[
                "先跑小规模试点（--design-pilot-runs 核对可比性后"
                "校准），或确认先验 sd 有可靠文献依据"
            ],
        )
    return _readiness_gate(
        "pilot_calibration",
        "试点校准",
        _READINESS_PASS,
        "未声明先验功效（探索性阶段），试点校准不适用",
        details={"pilot_runs": None},
    )


def _readiness_source_gate(
    args: argparse.Namespace,
    report_state: Dict[str, object],
) -> Dict[str, object]:
    commit = _git_output("rev-parse", "HEAD")
    dirty = bool(_git_output("status", "--porcelain"))
    script_sha256 = _script_sha256()
    source_tree_sha256 = _source_tree_sha256()
    determinism = _determinism_environment()
    warnings: List[str] = []
    actions: List[str] = []
    if commit is None:
        warnings.append("git 不可用：无法记录冻结提交，只能依赖脚本/源码树指纹核对代码身份")
        actions.append("在 git 仓库内运行，或显式用 --print-source-fingerprint 记录代码身份")
    if dirty:
        warnings.append(
            "git 工作区存在未提交修改：预注册入口会拒绝启动；exp/ 的改动也可能未进入指纹"
        )
        actions.append("提交或还原改动后再冻结/预注册")
    pythonhashseed = (
        determinism.get("pythonhashseed_at_start") if isinstance(determinism, dict) else None
    )
    if pythonhashseed in (None, "", "random"):
        warnings.append(
            "PYTHONHASHSEED 未固定：同种子逐位复现检查依赖固定哈希种子（--audit-strict 会判失败）"
        )
        actions.append("用 PYTHONHASHSEED=<固定值> 启动训练进程")
    details: Dict[str, object] = {
        "git_commit": commit,
        "git_dirty": dirty,
        "script_sha256": script_sha256,
        "source_tree_sha256": source_tree_sha256,
        "determinism": determinism,
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_arg": getattr(args, "device", None),
    }
    if warnings:
        return _readiness_gate(
            "source_and_environment",
            "代码冻结与数值环境",
            _READINESS_WARN,
            "代码身份/数值环境存在未就绪项（不阻塞探索性运行，但会阻塞预注册入口或复现审计）",
            details=details,
            actions=actions,
        )
    return _readiness_gate(
        "source_and_environment",
        "代码冻结与数值环境",
        _READINESS_PASS,
        "git 干净、代码指纹可读、确定性开关已记录",
        details=details,
    )


def build_design_readiness_report(
    args: argparse.Namespace,
    parser: Optional[argparse.ArgumentParser] = None,
) -> Dict[str, object]:
    """
    只读聚合准备阶段各门，返回设计就绪度报告。

    每道门直接复用训练入口的同一批检查函数，因此报告里任何
    fail 都对应「按当前参数启动会被既有硬门拒绝」；warn 表示
    不阻塞但应在冻结/预注册前处理。报告不写任何用户文件
    （设计计划写入临时目录后删除）；报告本身可随设计材料归档，
    作为「开跑前已就绪」的证据。
    """
    report_state: Dict[str, object] = {}
    gates: List[Dict[str, object]] = []
    # 预注册门必须先于假设门评估：preregistration_apply 会把预注册
    # 文件声明的 primary_metric / direction / min_effect / baseline
    # 写入 args，后续假设门、数据门与设计/预算门都必须在这份「实际
    # 生效」的参数上评估，否则就绪度可能报 ready 而相同参数在
    # --plan-design 或真实训练入口被硬门拒绝（假阴性）。
    prereg_gate = _readiness_preregistration_gate(args, report_state, parser=parser)
    gates.append(prereg_gate)
    hypothesis_gate = _readiness_hypothesis_gate(args, report_state)
    gates.append(hypothesis_gate)
    data_gate = _readiness_data_gate(args, report_state)
    gates.append(data_gate)
    design_gate, plan = _readiness_design_gate(args, report_state)
    gates.append(design_gate)
    if plan is not None:
        # 功效建议（_format_power_recommendations）从 context 读
        # power_status/n_seeds/binding_contrast/power_adequate：
        # 这些值只写在 design gate 的 details 里，不回填
        # report_state 的话 context 恒为 None，建议功能永不产出；
        # 且 n_seeds 取到 None 时 `n_seeds < 3` 会 TypeError。
        design_details = design_gate.get("details", {})
        report_state["planned_comparisons"] = design_details.get("planned_comparisons")
        for key in (
            "power_status",
            "n_seeds",
            "binding_contrast",
            "power_adequate",
            "required_seeds_with_attrition",
            "target_power",
        ):
            if key in design_details:
                report_state[key] = design_details[key]
    budget_gate, design = _readiness_budget_gate(args, report_state, plan)
    gates.append(budget_gate)
    gates.append(_readiness_pilot_gate(args, report_state, design))
    gates.append(_readiness_source_gate(args, report_state))
    failures = [gate for gate in gates if gate.get("status") == _READINESS_FAIL]
    warnings = [gate for gate in gates if gate.get("status") == _READINESS_WARN]
    next_actions: List[str] = []
    for gate in gates:
        for action in gate.get("actions") or []:
            if action not in next_actions:
                next_actions.append(action)
    prereg_payload = report_state.get("preregistration_payload")
    prereg_seeds = prereg_payload.get("seeds") if isinstance(prereg_payload, dict) else None
    report: Dict[str, object] = {
        "schema": _READINESS_SCHEMA,
        "verdict": ("ready" if not failures else "not_ready"),
        "blocking_gates": [gate["gate"] for gate in failures],
        "warning_gates": [gate["gate"] for gate in warnings],
        "n_blocking": len(failures),
        "n_warnings": len(warnings),
        "gates": gates,
        "next_actions": next_actions,
        "context": {
            "mode": getattr(args, "mode", None),
            "seeds": getattr(args, "seeds", None),
            "prereg_seeds": prereg_seeds,
            "data": getattr(args, "data", None),
            "out": getattr(args, "out", None),
            "steps": getattr(args, "steps", None),
            "preregistration": getattr(args, "preregistration", None),
            "preregistration_file_sha256": report_state.get("preregistration_file_sha256"),
            "study_id": (
                prereg_payload.get("study_id") if isinstance(prereg_payload, dict) else None
            ),
            "design_plan_preview": report_state.get("design_plan_preview"),
            "power_status": report_state.get("power_status"),
            "n_seeds": report_state.get("n_seeds"),
            "planned_comparisons": report_state.get("planned_comparisons"),
            "binding_contrast": report_state.get("binding_contrast"),
            "power_adequate": report_state.get("power_adequate"),
            "required_seeds_with_attrition": report_state.get("required_seeds_with_attrition"),
            "target_power": report_state.get("target_power"),
        },
        "note": (
            "设计就绪度预检是只读诊断：fail 表示按当前参数启动"
            "会被既有硬门拒绝或设计在方法学上不成立；warn 不"
            "阻塞启动，但应在冻结/预注册前处理。本报告可作为"
            "「开跑前已就绪」的证据随设计材料归档。"
        ),
    }
    return _json_safe(report)


def _format_design_recommendations(
    report: Dict[str, object],
) -> List[str]:
    """根据就绪度报告生成行动建议列表。"""
    next_actions = report.get("next_actions") or []
    return [f"{i + 1}. {action}" for i, action in enumerate(next_actions)]


def _format_power_recommendations(
    report: Dict[str, object],
) -> List[str]:
    """根据功效门状态生成功效相关的建议。"""
    context = report.get("context", {}) or {}
    power_status = context.get("power_status") or "not_declared"
    # 键存在但值为 None（门未执行/计划未构造）时不能拿去比较：
    # `None < 3` 会 TypeError。
    n_seeds_raw = context.get("n_seeds")
    if isinstance(n_seeds_raw, bool) or not isinstance(n_seeds_raw, (int, float)):
        n_seeds_raw = None
    n_seeds = n_seeds_raw if n_seeds_raw is not None else 0
    planned_raw = context.get("planned_comparisons")
    if isinstance(planned_raw, bool) or not isinstance(planned_raw, (int, float)):
        planned_raw = None
    planned_comparisons = planned_raw if planned_raw is not None else 0
    binding_contrast = context.get("binding_contrast")
    power_adequate = context.get("power_adequate")

    recommendations: List[str] = []
    if power_status == "recompute_failed":
        recommendations.append(
            "先验功效重算失败：检查预注册 power 块是否缺少 min_effect/"
            "planned_seeds 等字段，并确保与实际计划家族规模一致"
        )
    if power_status == "declared" and not power_adequate and binding_contrast:
        # 所需种子数来自功效计划（最吃种子的对比，含脱落折算）；
        # planned_comparisons 是家族规模，不是种子数。目标功效取
        # 预注册声明的 target_power，未声明时按默认的 0.8 表述。
        required_raw = context.get("required_seeds_with_attrition")
        required_seeds = (
            required_raw
            if isinstance(required_raw, (int, float)) and not isinstance(required_raw, bool)
            else None
        )
        target_raw = context.get("target_power")
        target_power = (
            float(target_raw)
            if isinstance(target_raw, (int, float)) and not isinstance(target_raw, bool)
            else 0.8
        )
        required_text = f"需要至少 {required_seeds:g} 个启动种子" if required_seeds is not None else "需要增加启动种子"
        recommendations.append(
            f"先验功效不足：最吃种子的对比类型为 {binding_contrast}，"
            f"{required_text}（考虑脱落折算后）"
            f"方可达到 {target_power:.0%} 功效"
        )
    if power_adequate is True:
        recommendations.append(
            "种子数已满足先验功效要求：可在预注册中声明 plan_equivalence=true，进一步检查等价性功效"
        )
    if power_status == "not_declared" and n_seeds < 3:
        recommendations.append(
            "未声明先验功效且种子数 < 3：正式确证研究需在预注册中声明"
            " power（expected_seed_sd_relative/target_power/alpha/planned_comparisons）"
        )
    return recommendations


def print_design_readiness(report: Dict[str, object]) -> None:
    """打印设计就绪度报告的终端摘要。"""
    print("[readiness] 设计就绪度预检（只读：不训练、不加载张量管线、不写运行目录）")
    marks = {
        _READINESS_PASS: "PASS",
        _READINESS_WARN: "WARN",
        _READINESS_FAIL: "FAIL",
    }
    for gate in report.get("gates") or []:
        if not isinstance(gate, dict):
            continue
        status = str(gate.get("status"))
        print(
            f"[readiness] {gate.get('gate'):<22} "
            f"{marks.get(status, status):<4} {gate.get('summary')}"
        )
    blocking = report.get("blocking_gates") or []
    warning = report.get("warning_gates") or []
    verdict = str(report.get("verdict"))
    if verdict == "ready":
        power_recs = _format_power_recommendations(report)
        if power_recs:
            print("[readiness] 功效建议：")
            for rec in power_recs:
                print(f"  - {rec}")
        print(f"[readiness] 裁决: ready（{len(warning)} 个警告）——按当前参数启动不会被既有硬门拒绝")
    else:
        print(
            f"[readiness] 裁决: not_ready（阻塞门: "
            + ", ".join(str(item) for item in blocking)
            + f"；另有 {len(warning)} 个警告）——先解决阻塞项再开跑"
        )
    next_actions = _format_design_recommendations(report)
    if next_actions:
        print("[readiness] 建议：")
        # 序号只由 _format_design_recommendations 加一次；这里再
        # enumerate 会打印成「1. 1. …」。
        for action in next_actions:
            print(f"  {action}")
