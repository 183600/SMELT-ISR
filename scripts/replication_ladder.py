#!/usr/bin/env python3
"""复制阶梯（replication ladder）升级判据核对：只读预检工具。

背景：docs/design_improvements.md G6 指出，仓库在「单一研究内」的
设计-准备闭环已经完整，但**研究之间**的升级路径（试点 → 确证 →
复制）此前只是文字约定，没有机器可核对的判据。三类阶段的纪律
边界（docs/replication_ladder.md）：

- **试点**（pilot）：用 ``--design-pilot-runs`` 校准种子间 sd 与
  脱落率，**不产生效应主张**；
- **确证**（confirmatory）：主张只能在预注册的估计目标上做出；
  功效输入必须承接试点观测（单向上调，不得声明更小的 sd 蒙混
  功效门）；
- **复制**（replication）：上一轮效应量只作为新研究
  ``power.expected_seed_sd_relative`` 的先验输入，**不得直接跨轮
  合并**（跨研究汇总必须走预注册 ``meta_analysis`` 块声明的随机
  效应口径）；复制需要新的训练随机性（种子集合不得原样复用），
  且不得把上一轮的方向翻转后当作新假设（跨轮 HARKing）。

本工具在下一阶段预注册**冻结前**核对这些判据：

- ``L1 study_id_must_differ``：复制研究不得复用上一阶段 study_id；
- ``L2 seed_set_overlap``：种子集合与上一阶段完全相同 → 违规；
  部分重叠 → 警告；
- ``L3 direction_flip``：主指标相同而方向翻转 → 违规
  （``--allow-direction-flip`` 显式记录豁免；主指标不同 → 警告）；
- ``L4 meta_pooling_declaration``：文本引用上一阶段 study_id
  （声称合并/延续）而未声明 ``meta_analysis`` 块 → 违规；
- ``L5 pilot_calibration``：确证研究声明的
  ``power.expected_seed_sd_relative`` / ``expected_attrition_rate``
  低于试点观测值 → 违规（试点协议不可比时降级为警告）；
- ``L6 confirmatory_prerequisites``：确证研究缺 ``power`` /
  ``stopping_rules`` / ``exclusion_criteria`` → 警告（schema 允许
  省略，但确证协议要求声明）。

退出码：0 = 通过（``--strict`` 下警告也算失败）；1 = 存在违规；
2 = 输入错误。只读：不修改任何输入文件，报告写到 ``--out``。

用法：
    python scripts/replication_ladder.py check \\
        --next prereg_confirm_002.json \\
        --prior prereg_confirm_001.json \\
        --out archive/ladder_check.json
    python scripts/replication_ladder.py check \\
        --next prereg_confirm_001.json \\
        --prior-plan runs/pilot/design_plan.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import cast

LADDER_SCHEMA = "smelt-isr/replication-ladder/v1"

MODES = ("pilot", "confirmatory", "replication")

_NOTE_STANDARD = (
    "升级判据是设计-准备阶段的预检：通过只说明跨阶段口径没有明显"
    "矛盾，不构成效应主张；确证结论仍只能由预注册协议下的运行做出，"
    "跨研究汇总只能走预注册 meta_analysis 声明的随机效应口径。"
)


class _InputError(ValueError):
    """输入不可用（文件缺失/结构损坏/参数矛盾），退出码 2。"""


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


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


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_text_fragments(payload: dict[str, object]) -> list[str]:
    """收集承载「研究叙事」的文本字段，供合并/延续声明检测。

    覆盖 notes、min_effect_justification 与 metadata 里全部字符串
    值（metadata 是自由结构，hypothesis/rq 等都写在那里）。
    """
    fragments: list[str] = []
    for key in ("notes", "min_effect_justification"):
        value = payload.get(key)
        if isinstance(value, str):
            fragments.append(value)
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        stack: list[object] = [metadata]
        while stack:
            node = stack.pop()
            if isinstance(node, str):
                fragments.append(node)
            elif isinstance(node, dict):
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
    return fragments


def _check_input_validity(
    payload: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """下一阶段协议自身的最小完整性：study_id 与冻结提交。"""
    problems: list[dict[str, object]] = []
    study_id = payload.get("study_id")
    if not isinstance(study_id, str) or not study_id.strip():
        problems.append(
            {
                "rule": "input_validity",
                "reason": "missing_study_id",
                "message": "下一阶段协议缺少非空 study_id",
            }
        )
    frozen_commit = payload.get("frozen_commit")
    if not isinstance(frozen_commit, str) or not frozen_commit.strip():
        problems.append(
            {
                "rule": "input_validity",
                "reason": "missing_frozen_commit",
                "message": "下一阶段协议缺少 frozen_commit：还没有冻结的协议不能进入下一阶段",
            }
        )
    elif isinstance(frozen_commit, str):
        digits = [char for char in frozen_commit if char.isdigit()]
        if digits and set(digits) == {"0"}:
            problems.append(
                {
                    "rule": "input_validity",
                    "reason": "placeholder_frozen_commit",
                    "message": "frozen_commit 是全零占位符：请先冻结代码再写预注册",
                }
            )
    return problems, []


def _check_seed_overlap(
    next_payload: dict[str, object],
    prior_payload: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """L2：复制需要新的训练随机性。"""
    problems: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    next_seeds = next_payload.get("seeds")
    prior_seeds = prior_payload.get("seeds")
    if not isinstance(next_seeds, list):
        warnings.append(
            {
                "rule": "seed_set_overlap",
                "reason": "next_missing_seeds",
                "message": "下一阶段协议没有 seeds 字段：无法核对训练随机性是否更新",
            }
        )
        return problems, warnings
    if not isinstance(prior_seeds, list):
        return problems, warnings
    next_set = {seed for seed in next_seeds if isinstance(seed, int) and not isinstance(seed, bool)}
    prior_set = {
        seed for seed in prior_seeds if isinstance(seed, int) and not isinstance(seed, bool)
    }
    if not next_set or not prior_set:
        return problems, warnings
    overlap = sorted(next_set & prior_set)
    if next_set == prior_set:
        problems.append(
            {
                "rule": "seed_set_overlap",
                "reason": "seeds_identical",
                "message": (
                    "复制研究的种子集合与上一阶段完全相同：复制需要新的"
                    "训练随机性；如确需沿用，请在新预注册 notes 中说明并"
                    "改用全新种子集合"
                ),
                "overlap": overlap,
            }
        )
    elif overlap:
        warnings.append(
            {
                "rule": "seed_set_overlap",
                "reason": "seeds_partial_overlap",
                "message": "部分种子与上一阶段重叠：复制主张的独立性会打折扣",
                "overlap": overlap,
            }
        )
    return problems, warnings


def _check_direction_flip(
    next_payload: dict[str, object],
    prior_payload: dict[str, object],
    allow_flip: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """L3：主指标相同而方向翻转是跨轮 HARKing 红旗。"""
    problems: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    overrides: list[dict[str, object]] = []
    next_direction = next_payload.get("direction")
    prior_direction = prior_payload.get("direction")
    if not isinstance(next_direction, str):
        problems.append(
            {
                "rule": "direction_flip",
                "reason": "missing_direction",
                "message": "下一阶段协议缺少 direction：确证/复制主张必须固定方向",
            }
        )
        return problems, warnings, overrides
    if not isinstance(prior_direction, str):
        return problems, warnings, overrides
    if next_direction == prior_direction:
        return problems, warnings, overrides
    metric_flip = next_payload.get("primary_metric") == prior_payload.get("primary_metric")
    if metric_flip:
        if allow_flip:
            overrides.append(
                {
                    "rule": "direction_flip",
                    "reason": "allow_direction_flip",
                    "message": (
                        "方向翻转已通过 --allow-direction-flip 显式承认并"
                        "记录；报告必须把翻转列为新假设，不得引用上一轮"
                        "方向的显著性"
                    ),
                    "prior_direction": prior_direction,
                    "next_direction": next_direction,
                }
            )
        else:
            problems.append(
                {
                    "rule": "direction_flip",
                    "reason": "direction_flip_same_metric",
                    "message": (
                        "同一主指标上把方向从 "
                        f"{prior_direction!r} 翻转为 {next_direction!r}"
                        "：跨轮方向翻转是 HARKing 红旗；若方向本身是新"
                        "研究问题，用 --allow-direction-flip 显式记录豁免"
                    ),
                    "prior_direction": prior_direction,
                    "next_direction": next_direction,
                    "primary_metric": next_payload.get("primary_metric"),
                }
            )
    else:
        warnings.append(
            {
                "rule": "direction_flip",
                "reason": "direction_flip_different_metric",
                "message": "主指标不同且方向不同：方向翻转与换指标同时发生，报告必须分开陈述两轮研究问题",
                "prior_direction": prior_direction,
                "next_direction": next_direction,
            }
        )
    return problems, warnings, overrides


def _check_meta_pooling(
    next_payload: dict[str, object],
    prior_study_id: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """L4：跨轮合并只能走预注册 meta_analysis 声明的口径。"""
    problems: list[dict[str, object]] = []
    # 上一阶段协议缺 study_id（不合规输入）时，空字符串是所有文本的
    # 子串：不早退会把下一阶段的任意 notes 误判成「引用了上一阶段」。
    if not prior_study_id:
        return problems, []
    references = [
        fragment for fragment in _collect_text_fragments(next_payload) if prior_study_id in fragment
    ]
    if not references:
        return problems, []
    if "meta_analysis" in next_payload:
        return [], []
    problems.append(
        {
            "rule": "meta_pooling_declaration",
            "reason": "pooling_referenced_without_meta_declaration",
            "message": (
                f"下一阶段协议文本引用了上一阶段 study_id {prior_study_id!r}"
                "但未声明 meta_analysis 块：跨研究汇总必须走预注册声明的"
                "随机效应口径，不能把两轮种子拼进同一个均值"
            ),
            "referencing_fragments": references[:4],
        }
    )
    return problems, []


def _pilot_evidence_of(plan: dict[str, object]) -> dict[str, object] | None:
    evidence = plan.get("pilot_evidence")
    if isinstance(evidence, dict):
        return cast("dict[str, object]", evidence)
    return None


def _check_pilot_calibration(
    next_payload: dict[str, object],
    plan: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """L5：确证研究的功效输入必须承接试点观测（单向上调口径）。"""
    problems: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    evidence = _pilot_evidence_of(plan)
    if evidence is None:
        warnings.append(
            {
                "rule": "pilot_calibration",
                "reason": "pilot_evidence_missing",
                "message": (
                    "设计计划不含 pilot_evidence 块：无法核对功效输入是否"
                    "承接试点观测；确证研究没有试点校准时，功效输入只能靠"
                    "声明，报告必须交代这一局限"
                ),
            }
        )
        return problems, warnings
    comparability = evidence.get("comparability")
    if isinstance(comparability, dict) and comparability.get("usable_for_calibration") is False:
        warnings.append(
            {
                "rule": "pilot_calibration",
                "reason": "pilot_protocol_incomparable",
                "message": (
                    "试点协议与正式协议不可比（pilot_evidence.comparability"
                    ".usable_for_calibration=false）：观测值不能用于校准，"
                    "数值核对跳过"
                ),
            }
        )
        return problems, warnings
    power = next_payload.get("power")
    if not isinstance(power, dict):
        warnings.append(
            {
                "rule": "pilot_calibration",
                "reason": "power_missing",
                "message": "下一阶段协议没有 power 块：试点校准无处落地",
            }
        )
        return problems, warnings
    declared_sd = power.get("expected_seed_sd_relative")
    observed_sd = evidence.get("observed_paired_sd_relative")
    if (
        isinstance(declared_sd, (int, float))
        and isinstance(observed_sd, (int, float))
        and float(declared_sd) < float(observed_sd)
    ):
        problems.append(
            {
                "rule": "pilot_calibration",
                "reason": "sd_declared_below_pilot",
                "message": (
                    "power.expected_seed_sd_relative 低于试点观测 sd："
                    "声明更小的 sd 会让功效门按偏乐观的输入放行；请按"
                    "观测值声明（设计计划会单向上调，但预注册草案应在"
                    "冻结前就写对）"
                ),
                "declared": declared_sd,
                "observed": observed_sd,
            }
        )
    declared_attrition = power.get("expected_attrition_rate")
    observed_attrition = evidence.get("observed_attrition_rate")
    if (
        isinstance(declared_attrition, (int, float))
        and isinstance(observed_attrition, (int, float))
        and float(declared_attrition) < float(observed_attrition)
    ):
        problems.append(
            {
                "rule": "pilot_calibration",
                "reason": "attrition_declared_below_pilot",
                "message": (
                    "power.expected_attrition_rate 低于试点观测脱落率："
                    "种子数折算会低估脱落，按观测值声明"
                ),
                "declared": declared_attrition,
                "observed": observed_attrition,
            }
        )
    return problems, warnings


def _check_confirmatory_prerequisites(
    next_payload: dict[str, object],
) -> list[dict[str, object]]:
    """L6：确证协议应声明的可选块（schema 允许省略，故为警告）。"""
    warnings: list[dict[str, object]] = []
    for key, label in (
        ("power", "先验功效"),
        ("stopping_rules", "停止规则"),
        ("exclusion_criteria", "排除标准"),
    ):
        if key not in next_payload:
            warnings.append(
                {
                    "rule": "confirmatory_prerequisites",
                    "reason": f"{key}_missing",
                    "message": f"确证研究未声明 {label}（{key}）：协议允许省略，但缺省会在分析期留下事后自由度",
                }
            )
    return warnings


def _resolve_mode(
    mode_arg: str,
    prior_given: bool,
    prior_plan_given: bool,
) -> tuple[str, str]:
    if mode_arg == "auto":
        if prior_given:
            return "replication", "inferred"
        if prior_plan_given:
            return "confirmatory", "inferred"
        return "pilot", "inferred"
    if mode_arg == "pilot" and (prior_given or prior_plan_given):
        raise _InputError("--mode pilot 不接受上一阶段输入（--prior/--prior-plan）")
    if mode_arg == "confirmatory" and not prior_plan_given:
        raise _InputError("--mode confirmatory 需要 --prior-plan（含 pilot_evidence 的设计计划）")
    if mode_arg == "confirmatory" and prior_given:
        raise _InputError(
            "--mode confirmatory 只对照试点计划；与上一阶段确证预注册的"
            "核对请用 --mode replication（--prior）"
        )
    if mode_arg == "replication" and not prior_given:
        raise _InputError("--mode replication 需要 --prior（上一阶段确证预注册）")
    return mode_arg, "explicit"


def _run_replication_checks(
    next_payload: dict[str, object],
    prior_payload: dict[str, object],
    allow_direction_flip: bool,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """复制阶段的 L1-L4 判据，返回 (checks, problems, warnings, overrides)。"""
    checks: list[dict[str, object]] = []
    problems: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    overrides: list[dict[str, object]] = []
    prior_study_id = prior_payload.get("study_id")
    prior_study_id = prior_study_id if isinstance(prior_study_id, str) else ""

    study_id_reused = bool(prior_study_id) and prior_study_id == next_payload.get("study_id")
    checks.append(
        {"rule": "study_id_must_differ", "status": "violation" if study_id_reused else "pass"}
    )
    if study_id_reused:
        problems.append(
            {
                "rule": "study_id_must_differ",
                "reason": "study_id_reused",
                "message": (
                    f"复制研究复用了上一阶段 study_id {prior_study_id!r}："
                    "同一研究不得重复预注册冒充复制，请新建 study_id 并"
                    "在新预注册 notes 中写明与上一阶段的关系"
                ),
            }
        )

    seed_problems, seed_warnings = _check_seed_overlap(next_payload, prior_payload)
    checks.append(
        {
            "rule": "seed_set_overlap",
            "status": "violation" if seed_problems else ("warning" if seed_warnings else "pass"),
        }
    )
    problems.extend(seed_problems)
    warnings.extend(seed_warnings)

    flip_problems, flip_warnings, flip_overrides = _check_direction_flip(
        next_payload, prior_payload, allow_direction_flip
    )
    checks.append(
        {
            "rule": "direction_flip",
            "status": "violation" if flip_problems else ("warning" if flip_warnings else "pass"),
        }
    )
    problems.extend(flip_problems)
    warnings.extend(flip_warnings)
    overrides.extend(flip_overrides)

    pooling_problems, _pooling_warnings = _check_meta_pooling(next_payload, prior_study_id)
    checks.append(
        {
            "rule": "meta_pooling_declaration",
            "status": "violation" if pooling_problems else "pass",
        }
    )
    problems.extend(pooling_problems)
    return checks, problems, warnings, overrides


def build_check_report(
    next_path: Path,
    prior_path: Path | None,
    prior_plan_path: Path | None,
    mode_arg: str,
    allow_direction_flip: bool,
) -> dict[str, object]:
    next_payload = _load_json_object(next_path)
    prior_payload = _load_json_object(prior_path) if prior_path is not None else None
    plan_payload = _load_json_object(prior_plan_path) if prior_plan_path is not None else None
    mode, mode_source = _resolve_mode(
        mode_arg,
        prior_payload is not None,
        plan_payload is not None,
    )

    checks: list[dict[str, object]] = []
    problems: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    overrides: list[dict[str, object]] = []

    validity_problems, validity_warnings = _check_input_validity(next_payload)
    if validity_problems or validity_warnings:
        checks.append(
            {
                "rule": "input_validity",
                "status": "violation" if validity_problems else "warning",
            }
        )
    else:
        checks.append({"rule": "input_validity", "status": "pass"})
    problems.extend(validity_problems)
    warnings.extend(validity_warnings)

    if mode == "pilot":
        checks.append({"rule": "pilot_no_effect_claims", "status": "warning"})
        warnings.append(
            {
                "rule": "pilot_no_effect_claims",
                "reason": "pilot_phase_scope",
                "message": (
                    "试点阶段只校准种子间 sd 与脱落率（--design-pilot-runs），"
                    "不产生效应主张；效应结论只能由后续确证阶段的预注册"
                    "协议做出"
                ),
            }
        )
    elif mode == "confirmatory":
        if plan_payload is None:
            raise _InputError(
                "--mode confirmatory 需要 --prior-plan（含 pilot_evidence 的设计计划）"
            )
        cal_problems, cal_warnings = _check_pilot_calibration(next_payload, plan_payload)
        prereq_warnings = _check_confirmatory_prerequisites(next_payload)
        checks.append(
            {
                "rule": "pilot_calibration",
                "status": "violation" if cal_problems else ("warning" if cal_warnings else "pass"),
            }
        )
        checks.append(
            {
                "rule": "confirmatory_prerequisites",
                "status": "warning" if prereq_warnings else "pass",
            }
        )
        problems.extend(cal_problems)
        warnings.extend(cal_warnings)
        warnings.extend(prereq_warnings)
    else:
        if prior_payload is None:
            raise _InputError("--mode replication 需要 --prior（上一阶段确证预注册）")
        rep_checks, rep_problems, rep_warnings, rep_overrides = _run_replication_checks(
            next_payload, prior_payload, allow_direction_flip
        )
        checks.extend(rep_checks)
        problems.extend(rep_problems)
        warnings.extend(rep_warnings)
        overrides.extend(rep_overrides)

    report: dict[str, object] = {
        "schema": LADDER_SCHEMA,
        "kind": "check",
        "mode": mode,
        "mode_source": mode_source,
        "next": {
            "path": str(next_path),
            "file_sha256": _file_sha256(next_path),
            "study_id": next_payload.get("study_id"),
            "frozen_commit": next_payload.get("frozen_commit"),
        },
        "prior": (
            {
                "path": str(prior_path),
                "file_sha256": _file_sha256(prior_path) if prior_path is not None else None,
                "study_id": (prior_payload or {}).get("study_id"),
            }
            if prior_path is not None
            else None
        ),
        "prior_plan": (
            {
                "path": str(prior_plan_path),
                "file_sha256": (
                    _file_sha256(prior_plan_path) if prior_plan_path is not None else None
                ),
            }
            if prior_plan_path is not None
            else None
        ),
        "checks": checks,
        "problems": problems,
        "warnings": warnings,
        "overrides": overrides,
        "override_flags": {"allow_direction_flip": bool(allow_direction_flip)},
        "ok": not problems,
        "note_standard": _NOTE_STANDARD,
    }
    fingerprint_basis = {
        key: value for key, value in report.items() if key not in ("ladder_id", "generated_utc")
    }
    report["generated_utc"] = datetime.now(timezone.utc).isoformat()
    report["ladder_id"] = hashlib.sha256(
        _canonical_json(fingerprint_basis).encode("utf-8")
    ).hexdigest()
    return report


def _emit(payload: dict[str, object], out: str | None) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if out:
        destination = Path(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
        print(f"[ladder] 已写入 {destination}")
    else:
        print(rendered)


def _print_summary(report: dict[str, object]) -> None:
    mode = report.get("mode")
    problems = cast("list[dict[str, object]]", report.get("problems") or [])
    warnings = cast("list[dict[str, object]]", report.get("warnings") or [])
    next_block = cast("dict[str, object]", report.get("next") or {})
    print(
        f"[ladder] mode={mode} next={next_block.get('study_id')!r} "
        f"problems={len(problems)} warnings={len(warnings)}",
        file=sys.stderr,
    )
    for problem in problems:
        print(f"[ladder][error] {problem['reason']}: {problem['message']}", file=sys.stderr)
    for warning in warnings:
        print(f"[ladder][warn] {warning['reason']}: {warning['message']}", file=sys.stderr)
    if report.get("ok"):
        print("[ladder] 升级判据核对通过", file=sys.stderr)


def cmd_check(args: argparse.Namespace) -> int:
    report = build_check_report(
        Path(args.next),
        Path(args.prior) if args.prior else None,
        Path(args.prior_plan) if args.prior_plan else None,
        args.mode,
        args.allow_direction_flip,
    )
    _emit(report, args.out)
    _print_summary(report)
    problems = cast("list[dict[str, object]]", report["problems"])
    warnings = cast("list[dict[str, object]]", report["warnings"])
    if problems:
        return 1
    if args.strict and warnings:
        print("[ladder][error] --strict：警告按失败处理", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="复制阶梯升级判据核对（只读预检工具）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="核对下一阶段预注册是否满足升级判据")
    check.add_argument("--next", required=True, help="下一阶段预注册草案（preregistration.json）")
    check.add_argument("--prior", default=None, help="上一阶段确证预注册（复制阶段核对）")
    check.add_argument(
        "--prior-plan",
        default=None,
        help="上一阶段设计计划 design_plan.json（含 pilot_evidence 时核对功效承接）",
    )
    check.add_argument(
        "--mode",
        default="auto",
        choices=("auto", *MODES),
        help="当前所处阶段；auto 按输入推断（缺省）",
    )
    check.add_argument(
        "--allow-direction-flip",
        action="store_true",
        help="显式承认方向翻转是新研究问题（记录进报告，不再算违规）",
    )
    check.add_argument("--strict", action="store_true", help="警告也按失败处理（退出码 1）")
    check.add_argument("--out", default=None, help="核对报告输出路径（缺省打印）")
    check.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except _InputError as error:
        print(f"[ladder][error] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
