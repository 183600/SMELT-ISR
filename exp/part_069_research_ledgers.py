# 研究过程账本（2026-12-04 批次：实验设计与准备方法论改进）。
#
# 动机：设计与准备阶段有三条关键纪律此前只靠研究者自律，缺少
# 机器可核对的证据链：
#
# 1. 设计沿革：试点校准（--design-pilot-runs）触发设计计划与
#    预注册的强制重算后，「修订后的设计 ← 试点证据 ← 原设计」
#    的血缘只能靠人工共同归档（docs/design_preparation.md §6
#    明确警告 pilot_evidence 需要手工随计划归档）；改了什么、
#    为什么改、依据哪份证据，事后无法核对。
# 2. 中期查看次数：--sequential-testing 的 K 是自报数字；「每加
#    一个种子就看一次结果」实际发生了几次，事后无法核对，K 被
#    低报时 α 花费校正静默失效。
# 3. 种子集合漂移：「加种子必须换新预注册」没有机械检查；跨
#    输出目录补跑的种子只能靠 --compare 的伪重复检查间接发现，
#    而补跑动机（换掉不喜欢的种子）恰恰发生在 --compare 之前。
#
# 三个账本都是只追加（append-only）的 JSONL，记录之间用
# SHA-256 哈希链连接（record_sha256 覆盖除自身外的全部字段，
# prev_record_sha256 指向前一条记录的哈希），与测试集访问账本、
# 盲分析解盲记录同一「只追加、可审计、篡改可见」的口径。
# 核对函数只读；追加函数不改动已有行。

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from .part_034_preregistration_schema import load_preregistration

# ============================================================
# 设计沿革账本（design history ledger）
# ============================================================

_DESIGN_HISTORY_SCHEMA = "smelt-isr/design-history/v1"

# 账本事件类型：覆盖设计从冻结到定稿的生命周期。design_revised
# 必须在 note 里写清修订原因，refs 里带上触发修订的试点证据与
# 修订前后的计划文件，让「pilot → 修订 → 新预注册」成为链条。
_DESIGN_HISTORY_EVENTS = (
    "plan_frozen",
    "pilot_evidence",
    "preregistration_frozen",
    "design_revised",
    "analysis_locked",
    "note",
)


def _research_ledger_canonical(record: Dict[str, object]) -> str:
    """账本记录的规范化 JSON（键排序、紧凑分隔符、保留非 ASCII）。"""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _research_ledger_record_sha256(record: Dict[str, object]) -> str:
    """记录哈希：覆盖除 record_sha256 自身外的全部字段。"""
    material = {key: value for key, value in record.items() if key != "record_sha256"}
    return hashlib.sha256(_research_ledger_canonical(material).encode("utf-8")).hexdigest()


def _research_ledger_read(path: object, schema: str) -> List[Dict[str, object]]:
    """读取只追加 JSONL 账本；损坏行/错误 schema 抛 ValueError。"""
    ledger_path = Path(path)
    try:
        text = ledger_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"无法读取账本 {ledger_path}: {error}") from error
    records: List[Dict[str, object]] = []
    # 只按 "\n" 分行，与写入端对称：账本以 ensure_ascii=False 落盘，
    # 备注里的 U+2028/U+2029/U+0085 会原样写入一行 JSON 字符串；
    # str.splitlines() 也把它们当作行尾，会把一条合法记录拆成两段
    # 「非法 JSON」，此后每次核对与追加都失败。末尾换行产生的空
    # 片段先去掉，行号与 splitlines 口径保持一致。
    raw_lines = text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    for line_number, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise ValueError(f"{ledger_path} 第 {line_number} 行不是合法 JSON: {error}") from error
        if not isinstance(record, dict) or record.get("schema") != schema:
            raise ValueError(f"{ledger_path} 第 {line_number} 行不是 {schema} 记录")
        records.append(record)
    return records


def _research_ledger_append(
    path: object,
    schema: str,
    body: Dict[str, object],
) -> Dict[str, object]:
    """向账本追加一条记录：补 index/prev 哈希/记录哈希后原子追加。"""
    ledger_path = Path(path)
    records: List[Dict[str, object]] = []
    if ledger_path.exists():
        records = _research_ledger_read(ledger_path, schema)
        # 追加前先核对已有链条：在断链账本上继续追加会把伪造
        # 记录合法化，等于账本失去防篡改意义。
        verify = _research_ledger_verify_records(records, schema, check_refs=False)
        if not verify["ok"]:
            raise ValueError(
                f"{ledger_path} 已有记录未通过完整性核对（{verify['issues'][0]}）；"
                "拒绝在断链账本上追加"
            )
    record: Dict[str, object] = {
        "schema": schema,
        "index": len(records),
        **body,
        "prev_record_sha256": (str(records[-1]["record_sha256"]) if records else ""),
    }
    record["record_sha256"] = _research_ledger_record_sha256(record)
    with open(ledger_path, "a", encoding="utf-8") as handle:
        handle.write(_research_ledger_canonical(record) + "\n")
    return record


def _research_ledger_verify_records(
    records: List[Dict[str, object]],
    schema: str,
    *,
    check_refs: bool,
) -> Dict[str, object]:
    """核对账本记录的哈希链与（可选）引用文件指纹。"""
    issues: List[str] = []
    ref_issues: List[str] = []
    events: List[str] = []
    prev_hash = ""
    for position, record in enumerate(records):
        expected_prev = str(record.get("prev_record_sha256", ""))
        if expected_prev != prev_hash:
            issues.append(
                f"记录 {position}: prev_record_sha256 与前一条记录的哈希不匹配"
                "（记录被删除、插入或重排）"
            )
        recorded_hash = str(record.get("record_sha256", ""))
        if not recorded_hash or _research_ledger_record_sha256(record) != recorded_hash:
            issues.append(f"记录 {position}: record_sha256 与记录内容不符（内容被篡改）")
        recorded_index = record.get("index", -1)
        try:
            # bool 是 int 的子类，但 true/false 不是合法的行号。
            index_matches = not isinstance(recorded_index, bool) and int(recorded_index) == position
        except (TypeError, ValueError):
            index_matches = False
        if not index_matches:
            issues.append(f"记录 {position}: index 与行号不符")
        if check_refs:
            for ref in record.get("refs") or []:
                if not isinstance(ref, dict):
                    continue
                ref_path = ref.get("path")
                ref_sha = ref.get("sha256")
                if not isinstance(ref_path, str) or not isinstance(ref_sha, str):
                    continue
                try:
                    current = hashlib.sha256(Path(ref_path).read_bytes()).hexdigest()
                except OSError:
                    ref_issues.append(f"记录 {position}: 引用文件 {ref_path} 已无法读取")
                    continue
                if current != ref_sha:
                    ref_issues.append(
                        f"记录 {position}: 引用文件 {ref_path} 的当前 SHA-256 与记录时不一致"
                        "（冻结证据被原地改写）"
                    )
        event = record.get("event")
        if isinstance(event, str):
            events.append(event)
        prev_hash = recorded_hash
    # 末条记录可能缺少 record_sha256：上面的循环已把它记为「内容被
    # 篡改」；这里再用下标取值会让核对函数先于报告抛 KeyError，
    # 调用方反而拿不到 issues 列表。
    head = str(records[-1].get("record_sha256", "")) if records else ""
    return {
        "ok": not issues and not ref_issues,
        "records": len(records),
        "events": events,
        "head_sha256": head,
        "issues": issues,
        "ref_issues": ref_issues,
    }


def design_history_append(
    path: object,
    event: str,
    note: Optional[str] = None,
    refs: Optional[List[object]] = None,
    payload: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    向设计沿革账本追加一条事件记录，返回已写入的记录。

    ``refs`` 是参与该事件的文件路径列表（设计计划、预注册、试点
    证据、报告等），每个文件的 SHA-256 写进记录；核对时发现文件
    被原地改写即判失败，冻结语义与 --write-data-plan 的
    「同一冻结路径拒绝被不同内容覆盖」一致。``payload`` 是可选的
    结构化补充信息（如修订前后的 seeds/功效输入），必须是 JSON
    对象。
    """
    if event not in _DESIGN_HISTORY_EVENTS:
        raise ValueError(f"未知的设计沿革事件 {event!r}；允许: {', '.join(_DESIGN_HISTORY_EVENTS)}")
    ref_records: List[Dict[str, object]] = []
    for ref in refs or []:
        ref_path = Path(str(ref))
        try:
            raw = ref_path.read_bytes()
            size = len(raw)
            digest = hashlib.sha256(raw).hexdigest()
        except OSError as error:
            raise ValueError(f"无法读取引用文件 {ref_path}: {error}") from error
        ref_records.append({"path": str(ref_path), "sha256": digest, "bytes": size})
    if payload is not None and not isinstance(payload, dict):
        raise ValueError("--design-history-payload 必须是 JSON 对象")
    body: Dict[str, object] = {
        "event": event,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "note": note or "",
        "refs": ref_records,
    }
    if payload is not None:
        body["payload"] = payload
    return _research_ledger_append(Path(path), _DESIGN_HISTORY_SCHEMA, body)


def _research_ledger_verify_report(
    path: object,
    *,
    schema: str,
    report_schema: str,
    check_refs: bool,
) -> Dict[str, object]:
    """核对研究账本并返回统一形状的报告。

    设计沿革账本与查看账本共用同一套哈希链格式，只有 schema 名与
    「是否核对引用文件」不同。账本缺失或断链时返回 ``ok=False`` 的
    同构报告（字段与成功路径一致），调用方只负责呈现。
    """
    ledger_path = Path(path)
    empty: Dict[str, object] = {
        "schema": report_schema,
        "ledger": str(ledger_path),
        "ok": False,
        "records": 0,
        "events": [],
        "head_sha256": "",
        "issues": [],
        "ref_issues": [],
    }
    if not ledger_path.exists():
        empty["issues"] = ["账本文件不存在"]
        return empty
    try:
        records = _research_ledger_read(ledger_path, schema)
    except ValueError as error:
        empty["issues"] = [str(error)]
        return empty
    verify = _research_ledger_verify_records(
        records,
        schema,
        check_refs=check_refs,
    )
    return {
        "schema": report_schema,
        "ledger": str(ledger_path),
        **verify,
    }


def design_history_verify(path: object, *, check_refs: bool = True) -> Dict[str, object]:
    """核对设计沿革账本：哈希链 + 引用文件指纹，返回报告。"""
    return _research_ledger_verify_report(
        path,
        schema=_DESIGN_HISTORY_SCHEMA,
        report_schema="smelt-isr/design-history-verify/v1",
        check_refs=check_refs,
    )


def print_design_history_verify(report: Dict[str, object]) -> List[str]:
    """设计沿革核对报告的行列表（不直接打印，便于测试）。"""
    lines = [
        f"[design-history] 账本: {report.get('ledger')}，"
        f"记录 {report.get('records')} 条，头哈希 {str(report.get('head_sha256'))[:12] or '-'}"
    ]
    for event in report.get("events") or []:
        lines.append(f"[design-history]   事件: {event}")
    for issue in report.get("issues") or []:
        lines.append(f"[design-history] [fail] {issue}")
    for issue in report.get("ref_issues") or []:
        lines.append(f"[design-history] [fail] {issue}")
    lines.append(
        "[design-history] 结论: "
        + ("链条完整，冻结证据未被改写" if report.get("ok") else "核对未通过")
    )
    return lines


# ============================================================
# 查看账本（peek ledger）：把 --sequential-testing 的 K 变成
# 机器核对的事实，而不是自报数字
# ============================================================

_PEEK_LEDGER_SCHEMA = "smelt-isr/peek-ledger/v1"


def peek_ledger_append(path: object, note: Optional[str] = None) -> Dict[str, object]:
    """
    记录一次对中间结果的查看（追加一条哈希链记录）。

    工作流：多种子套件每加一个种子、看过一次中间对比，就执行
    ``--record-peek <ledger> --peek-note "..."``。最终分析用
    ``--sequential-testing --peek-ledger <ledger>`` 时，查看次数
    K 直接取账本行数，不再依赖自报。
    """
    body: Dict[str, object] = {
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "note": note or "",
    }
    return _research_ledger_append(Path(path), _PEEK_LEDGER_SCHEMA, body)


def peek_ledger_verify(path: object) -> Dict[str, object]:
    """核对查看账本：哈希链完整性（引用文件核对不适用）。"""
    return _research_ledger_verify_report(
        path,
        schema=_PEEK_LEDGER_SCHEMA,
        report_schema="smelt-isr/peek-ledger-verify/v1",
        check_refs=False,
    )


def peek_ledger_looks(path: object) -> int:
    """从查看账本取实际查看次数 K；账本缺失/为空/断链即报错。"""
    verify = peek_ledger_verify(path)
    if not verify["ok"]:
        raise ValueError(
            f"查看账本 {path} 未通过完整性核对: {verify['issues'][0] if verify['issues'] else '未知原因'}"
        )
    looks = int(verify["records"])
    if looks <= 0:
        raise ValueError(
            f"查看账本 {path} 为空：K=0 意味着从未查看过中间结果，不需要 --sequential-testing"
        )
    return looks


def print_peek_ledger_verify(report: Dict[str, object]) -> List[str]:
    """查看账本核对报告的行列表。"""
    lines = [
        f"[peek-ledger] 账本: {report.get('ledger')}，查看记录 {report.get('records')} 条，"
        f"头哈希 {str(report.get('head_sha256'))[:12] or '-'}"
    ]
    for issue in report.get("issues") or []:
        lines.append(f"[peek-ledger] [fail] {issue}")
    lines.append("[peek-ledger] 结论: " + ("链条完整" if report.get("ok") else "核对未通过"))
    return lines


# ============================================================
# 种子集合守卫（seed-set guard）：跨输出目录核对实际跑过的
# (mode, seed) 单元与预注册种子集合
# ============================================================

_SEED_SET_CHECK_SCHEMA = "smelt-isr/seed-set-check/v1"


# ============================================================
# 入口模式核对：四个只读/追加入口互斥、依赖与跨模式冲突
# ============================================================

# 与研究过程账本入口互斥的其它入口/训练路径：这些入口都会在
# 主流程里短路退出或启动训练，同时传入会让其中一方被静默忽略。
_RESEARCH_LEDGER_CONFLICT_FLAGS = (
    ("--compare", "compare"),
    ("--plan-design", "plan_design"),
    ("--design-readiness", "design_readiness"),
    ("--final-test-comparison", "final_test_comparison"),
    ("--audit-run", "audit_run"),
    ("--write-data-plan", "write_data_plan"),
    ("--check-data-plan", "check_data_plan"),
    ("--write-data-manifest", "write_data_manifest"),
    ("--data-manifest", "data_manifest"),
    ("--write-manifest", "write_manifest"),
    ("--verify-manifest", "verify_manifest"),
    ("--check-environment", "check_environment"),
    ("--check-source", "check_source"),
    ("--export-repro-package", "export_repro_package"),
    ("--unblind-with", "unblind_with"),
    ("--sanity-only", "sanity_only"),
    ("--statistical-baseline", "statistical_baseline"),
    ("--suite-baseline-tuning", "suite_baseline_tuning"),
    ("--resume", "resume"),
    ("--evaluate-test", "evaluate_test"),
    ("--design-pilot-runs", "design_pilot_runs"),
)


def research_ledger_mode_error(args: object) -> Optional[str]:
    """校验研究过程账本各入口的互斥/依赖；返回错误描述或 None。"""
    active_entries = [
        ("--design-history-append", getattr(args, "design_history_append", None) is not None),
        ("--check-design-history", getattr(args, "check_design_history", None) is not None),
        ("--record-peek", getattr(args, "record_peek", None) is not None),
        ("--check-seed-set", getattr(args, "check_seed_set", None) is not None),
    ]
    active = [flag for flag, is_active in active_entries if is_active]
    if len(active) > 1:
        return "以下研究过程账本入口一次只能使用一个: " + ", ".join(active)
    if active:
        conflicts = [
            flag
            for flag, attribute in _RESEARCH_LEDGER_CONFLICT_FLAGS
            if getattr(args, attribute, None) is not None and getattr(args, attribute) is not False
        ]
        if conflicts:
            return f"{active[0]} 不能与以下入口/训练参数同时使用: " + ", ".join(conflicts)
    append_active = active_entries[0][1]
    event = getattr(args, "design_history_event", None)
    if append_active:
        if event is None:
            return "--design-history-append 需要 --design-history-event：不写明事件类型的沿革记录无法参与血缘核对"
    else:
        extras = [
            flag
            for flag, value in (
                ("--design-history-event", event is not None),
                ("--design-history-note", getattr(args, "design_history_note", None) is not None),
                ("--design-history-ref", getattr(args, "design_history_ref", None) is not None),
            )
            if value
        ]
        if extras:
            return "以下参数必须与 --design-history-append 一起使用: " + ", ".join(extras)
    if event == "design_revised" and not (getattr(args, "design_history_note", None) or "").strip():
        return "--design-history-event design_revised 需要 --design-history-note：试点后修订必须写明原因，否则血缘链无法解释设计为何变更"
    record_peek = getattr(args, "record_peek", None)
    peek_note = getattr(args, "peek_note", None)
    if record_peek is not None and peek_note is None:
        return (
            "--record-peek 需要 --peek-note：查看记录不写明看了什么，账本就退化为无法解读的计数器"
        )
    if peek_note is not None and record_peek is None:
        return "--peek-note 需要 --record-peek：单独使用会让查看说明无处记录"
    peek_ledger = getattr(args, "peek_ledger", None)
    if peek_ledger is not None:
        if not getattr(args, "sequential_testing", False):
            return "--peek-ledger 需要 --sequential-testing：它只是查看次数 K 的机器来源，单独使用没有作用"
        if getattr(args, "sequential_looks", None) is not None:
            return "--peek-ledger 与 --sequential-looks 互斥：查看次数要么来自账本（机器核对），要么来自自报，混用会掩盖低报"
    check_seed_set = getattr(args, "check_seed_set", None)
    if check_seed_set is not None and getattr(args, "preregistration", None) is None:
        return "--check-seed-set 需要 --preregistration：没有冻结的种子集合就没有「预注册之外」可言"
    if getattr(args, "allow_seed_addition", False) and check_seed_set is None:
        return "--allow-seed-addition 需要 --check-seed-set：单独使用会让种子豁免静默失效"
    return None


def _seed_set_read_run(path: Path) -> Optional[Dict[str, object]]:
    """从运行目录的 config.json 读 (mode, seed)；读不到返回 None。"""
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(config, dict):
        return None
    cfg = config.get("config") if isinstance(config.get("config"), dict) else {}
    args_block = config.get("args") if isinstance(config.get("args"), dict) else {}
    mode = cfg.get("mode")
    seed = args_block.get("seed")
    if not isinstance(mode, str) or not isinstance(seed, int) or isinstance(seed, bool):
        return None
    return {"mode": mode, "seed": int(seed)}


def seed_set_check(
    run_dirs: List[object],
    preregistration_path: object,
) -> Dict[str, object]:
    """
    把运行目录里实际出现的 (mode, seed) 与预注册种子集合核对。

    - ``extra``：预注册之外新出现的单元——「加种子必须换新预注册」
      的机械执行；默认 blocked，需显式 --allow-seed-addition 并把
      豁免写进最终报告；
    - ``missing``：预注册了但还没跑的单元——实验进行中的正常状态，
      只提示；
    - ``duplicates``：同一单元多个目录——伪重复，--compare 会拒绝
      聚合，这里提前可见；
    - ``unreadable``：没有 config.json / 无法解析的目录——按脱落
      处理，提醒补齐归档。
    """
    payload, prereg_sha256 = load_preregistration(preregistration_path)
    prereg_seeds: List[int] = []
    for value in payload.get("seeds") or []:
        if isinstance(value, int) and not isinstance(value, bool):
            prereg_seeds.append(int(value))
    planned_modes = set()
    baseline_mode = payload.get("baseline_mode")
    if isinstance(baseline_mode, str) and baseline_mode:
        planned_modes.add(baseline_mode)
    for comparison in payload.get("comparisons") or []:
        if isinstance(comparison, (list, tuple)):
            for side in comparison:
                if isinstance(side, str) and side:
                    planned_modes.add(side)
    expected = {(mode, seed) for mode in planned_modes for seed in prereg_seeds}
    observed: Dict[str, Dict[int, List[str]]] = {}
    unreadable: List[str] = []
    scanned = 0
    for run in run_dirs:
        run_path = Path(str(run))
        scanned += 1
        record = _seed_set_read_run(run_path)
        if record is None:
            unreadable.append(str(run_path))
            continue
        observed.setdefault(record["mode"], {}).setdefault(record["seed"], []).append(str(run_path))
    observed_cells = {(mode, seed) for mode, seeds in observed.items() for seed in seeds}
    extra = [
        {"mode": mode, "seed": seed, "run_dirs": sorted(observed[mode][seed])}
        for mode, seed in sorted(observed_cells - expected, key=lambda item: (item[0], item[1]))
    ]
    missing = [
        {"mode": mode, "seed": seed}
        for mode, seed in sorted(expected - observed_cells, key=lambda item: (item[0], item[1]))
    ]
    duplicates = [
        {"mode": mode, "seed": seed, "run_dirs": sorted(paths)}
        for mode, seeds in sorted(observed.items())
        for seed, paths in sorted(seeds.items())
        if len(paths) > 1
    ]
    return {
        "schema": _SEED_SET_CHECK_SCHEMA,
        "preregistration": {
            "path": str(Path(str(preregistration_path))),
            "sha256": prereg_sha256,
            "study_id": payload.get("study_id"),
            "seeds": prereg_seeds,
            "planned_modes": sorted(planned_modes),
        },
        "runs_scanned": scanned,
        "unreadable": sorted(unreadable),
        "observed_cells": len(observed_cells),
        "expected_cells": len(expected),
        "extra": extra,
        "missing": missing,
        "duplicates": duplicates,
        "blocked": bool(extra),
    }


def print_seed_set_check(report: Dict[str, object]) -> List[str]:
    """种子集合核对报告的行列表。"""
    prereg = report.get("preregistration") or {}
    lines = [
        f"[seed-set] 预注册: {prereg.get('path')} (sha256={str(prereg.get('sha256'))[:12]}..., "
        f"study_id={prereg.get('study_id')})，种子 {prereg.get('seeds')}，"
        f"计划臂 {prereg.get('planned_modes')}"
    ]
    lines.append(
        f"[seed-set] 扫描 {report.get('runs_scanned')} 个目录："
        f"观测单元 {report.get('observed_cells')} / 期望单元 {report.get('expected_cells')}"
    )
    for item in report.get("extra") or []:
        lines.append(
            f"[seed-set] [fail] 预注册之外的单元 {item['mode']} seed={item['seed']}: "
            + ", ".join(item["run_dirs"])
        )
    for item in report.get("missing") or []:
        lines.append(f"[seed-set] [warn] 预注册未跑: {item['mode']} seed={item['seed']}")
    for item in report.get("duplicates") or []:
        lines.append(
            f"[seed-set] [warn] 伪重复（同单元多目录）{item['mode']} seed={item['seed']}: "
            + ", ".join(item["run_dirs"])
        )
    for path in report.get("unreadable") or []:
        lines.append(f"[seed-set] [warn] 无法读取 config.json（按脱落处理）: {path}")
    lines.append(
        "[seed-set] 结论: "
        + (
            "发现预注册之外的种子单元：换新预注册并重新冻结后再分析，或显式 --allow-seed-addition 并在报告中披露"
            if report.get("blocked")
            else "实际种子集合与预注册一致"
        )
    )
    return lines
