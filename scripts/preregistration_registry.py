#!/usr/bin/env python3
"""预注册的外部注册锚点：生成与核对（实验设计与准备阶段的只读工具）。

背景：预注册的时间性证明目前依赖 git 提交历史——由研究者自己掌控
的版本库提供，属于「自证」。预注册方法学的标准组成部分是**外部
不可变时间戳**（OSF / Zenodo 等注册平台的登记记录）。仓库协议已
要求把冻结产物上传不可变存储并记录 DOI（docs/experiment_protocol.md
§1/§6），但没有工具把「登记事实」与「具体那份预注册文件」机器可
核对地绑定。

本工具生成**伴随锚点文件**（不修改预注册文件本身——为写锚点而改
冻结文件是循环依赖）：

- ``stamp``：对一份已冻结的 ``preregistration.json`` 记录文件
  SHA-256、``frozen_commit``、``study_id``、ISO-8601 UTC 时间戳与
  可选的外部标识（DOI/URL）。期望流程：冻结并提交预注册 → 上传
  注册平台 → 用平台返回的标识盖章 → 锚点与预注册文件一起归档。

- ``verify``：重算当前文件 SHA-256 与锚点比对（文件在盖章后被改动
  即失败）、核对 ``frozen_commit``/``study_id`` 一致、时间戳可解析
  且不晚于当前时间；``--expect-anchor-id`` 可把锚点自身指纹也纳入
  外部归档记录（与 ``--verify-manifest --expect-manifest-sha256``
  同一语义）。锚点未带外部标识（``registry.kind = "local"``）时
  给出 ``[registry][warn]``：时间戳仍是自证的，回填 DOI 前不能
  当作外部注册证据。

退出码：0 = 通过；1 = 核对失败；2 = 输入错误。
只读：不修改预注册文件与锚点文件。

用法：
    python scripts/preregistration_registry.py stamp \\
        --preregistration preregistration.json \\
        --identifier 10.5281/zenodo.XXXXXXX \\
        --out archive/preregistration_registry.json
    python scripts/preregistration_registry.py verify \\
        --preregistration archive/preregistration.json \\
        --registry archive/preregistration_registry.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import cast

REGISTRY_SCHEMA = "smelt-isr/preregistration-registry/v1"

_VERIFY_SCHEMA = "smelt-isr/preregistration-registry-verify/v1"


class _InputError(ValueError):
    """输入不可用（文件缺失/结构损坏/参数矛盾），退出码 2。"""


class _VerifyError(RuntimeError):
    """锚点核对失败（文件被改动/身份不一致），退出码 1。"""


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _optional_text(value: str | None) -> str | None:
    """把仅空白字符的可选文本视作未提供（与 _require_field 的 strip 口径一致）。"""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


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


def _require_field(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _InputError(f"预注册文件缺少非空的 {key}：还没有冻结的协议不能盖章")
    return value.strip()


def _reject_placeholder_commit(commit: str) -> None:
    """全零/全同字符的 frozen_commit 是「还没冻结」的占位符，
    预注册 schema 会拒绝，盖章同样拒绝——锚点不能为占位协议背书。"""
    digits = [char for char in commit if char.isdigit()]
    uniform = len(commit) > 1 and len(set(commit)) == 1
    if (digits and set(digits) == {"0"}) or uniform:
        raise _InputError(
            "frozen_commit 是全零/全同字符占位符：请先冻结代码（git rev-parse "
            "HEAD）并写入真实提交，再生成注册锚点"
        )


def _parse_utc(timestamp: str, context: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError:
        raise _VerifyError(f"{context} 时间戳无法解析: {timestamp!r}") from None
    if parsed.tzinfo is None:
        raise _VerifyError(f"{context} 时间戳缺少时区: {timestamp!r}")
    return parsed


def build_stamp(
    preregistration_path: Path,
    identifier: str | None,
    url: str | None,
    note: str | None,
) -> dict[str, object]:
    identifier = _optional_text(identifier)
    url = _optional_text(url)
    payload = _load_json_object(preregistration_path)
    study_id = _require_field(payload, "study_id")
    frozen_commit = _require_field(payload, "frozen_commit")
    _reject_placeholder_commit(frozen_commit)
    raw = preregistration_path.read_bytes()
    has_external = bool(identifier or url)
    stamp: dict[str, object] = {
        "schema": REGISTRY_SCHEMA,
        "kind": "stamp",
        "stamped_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration_file": str(preregistration_path),
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "file_bytes": len(raw),
        "study_id": study_id,
        "frozen_commit": frozen_commit,
        "registry": {
            "kind": "external" if has_external else "local",
            "identifier": identifier,
            "url": url,
        },
        "note": note,
        "note_standard": (
            "锚点是伴随产物：预注册文件本身保持冻结不变；归档时两者"
            "一起放入只读目录。registry.kind=local 表示时间戳仍由"
            "研究者自证，回填注册平台标识后须重新 verify。"
        ),
    }
    stamp["anchor_id"] = hashlib.sha256(
        _canonical_json(
            {key: value for key, value in stamp.items() if key not in ("anchor_id",)}
        ).encode("utf-8")
    ).hexdigest()
    return stamp


def _stamp_integrity_problems(
    registry: dict[str, object],
    expect_anchor_id: str | None,
) -> tuple[str | None, list[dict[str, object]]]:
    """锚点自身完整性：anchor_id 指纹复算 + 外部归档锚点比对。"""
    problems: list[dict[str, object]] = []
    anchor_id = registry.get("anchor_id")
    # build_stamp 总会写入 anchor_id：缺失或为空意味着锚点指纹被删除，
    # 不能因此跳过复算（否则删除 anchor_id 即可让任意改写通过核对）。
    if (
        not isinstance(anchor_id, str)
        or not anchor_id
        or hashlib.sha256(
            _canonical_json(
                {key: value for key, value in registry.items() if key != "anchor_id"}
            ).encode("utf-8")
        ).hexdigest()
        != anchor_id
    ):
        problems.append({"reason": "anchor_integrity", "field": "anchor_id"})
    if expect_anchor_id and anchor_id != expect_anchor_id:
        problems.append(
            {
                "reason": "anchor_id_mismatch",
                "expected": expect_anchor_id,
                "observed": anchor_id,
            }
        )
    return (
        anchor_id if isinstance(anchor_id, str) else None,
        problems,
    )


def _stamp_content_problems(
    preregistration_path: Path,
    registry: dict[str, object],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """文件自盖章后未被改动 + study_id/frozen_commit 仍一致。"""
    problems: list[dict[str, object]] = []
    prereg: dict[str, object] = {}
    try:
        prereg = _load_json_object(preregistration_path)
    except _InputError as error:
        # 盖章时文件是有效 JSON；现在解析失败说明文件在盖章后被
        # 改动或损坏——按核对失败处理（退出码 1），而不是输入错误。
        problems.append({"reason": "file_changed_since_stamp", "detail": str(error)})
    try:
        current_sha = hashlib.sha256(preregistration_path.read_bytes()).hexdigest()
    except OSError:
        # 文件缺失或不可读：不能让 read_bytes 抛出未处理异常，核对
        # 必须以结构化报告结束；current_sha 为 None 时下面的哈希比对
        # 会把问题记录下来。
        current_sha = None
    stamped_sha = registry.get("file_sha256")
    if not isinstance(stamped_sha, str) or current_sha != stamped_sha:
        problems.append(
            {
                "reason": "file_changed_since_stamp",
                "stamped_sha256": stamped_sha,
                "observed_sha256": current_sha,
            }
        )
    for key in ("study_id", "frozen_commit"):
        stamped = registry.get(key)
        observed = prereg.get(key)
        if observed != stamped:
            problems.append(
                {
                    "reason": "field_mismatch",
                    "field": key,
                    "stamped": stamped,
                    "observed": observed,
                }
            )
    return prereg, problems


def _stamp_timestamp_problems(
    registry: dict[str, object],
) -> list[dict[str, object]]:
    """时间戳必须存在、可解析（带时区）且不晚于当前时间。"""
    stamped_utc = registry.get("stamped_utc")
    if not isinstance(stamped_utc, str):
        return [{"reason": "missing_field", "field": "stamped_utc"}]
    parsed = _parse_utc(stamped_utc, "stamped_utc")
    if parsed > datetime.now(timezone.utc):
        return [{"reason": "timestamp_in_future", "stamped_utc": stamped_utc}]
    return []


def verify_stamp(
    preregistration_path: Path,
    registry_path: Path,
    expect_anchor_id: str | None,
) -> dict[str, object]:
    registry = _load_json_object(registry_path)
    if registry.get("schema") != REGISTRY_SCHEMA:
        raise _InputError(f"{registry_path} 的 schema 不是 {REGISTRY_SCHEMA}")
    if registry.get("kind") != "stamp":
        raise _InputError(f"{registry_path} 不是 stamp 锚点（kind 字段不符）")

    anchor_id, integrity = _stamp_integrity_problems(registry, expect_anchor_id)
    prereg, content = _stamp_content_problems(preregistration_path, registry)
    timestamps = _stamp_timestamp_problems(registry)
    problems = [*integrity, *content, *timestamps]

    warnings: list[dict[str, object]] = []
    registry_block = registry.get("registry")
    registry_kind: str | None = None
    if isinstance(registry_block, dict) and registry_block.get("kind") == "local":
        warnings.append(
            {
                "reason": "no_external_identifier",
                "message": (
                    "锚点未带外部注册标识（DOI/URL）：时间戳仍由研究者"
                    "自证；上传注册平台后用 --identifier 重新盖章并归档"
                ),
            }
        )
        registry_kind = "local"
    else:
        registry_kind = registry_block.get("kind") if isinstance(registry_block, dict) else None

    payload: dict[str, object] = {
        "schema": _VERIFY_SCHEMA,
        "preregistration": str(preregistration_path),
        "registry": str(registry_path),
        "registry_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
        "anchor_id": anchor_id,
        "study_id": prereg.get("study_id"),
        "frozen_commit": prereg.get("frozen_commit"),
        "registry_kind": registry_kind,
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }
    return payload


def _emit(payload: dict[str, object], out: str | None) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if out:
        destination = Path(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
        print(f"[registry] 已写入 {destination}")
    else:
        print(rendered)


def cmd_stamp(args: argparse.Namespace) -> int:
    stamp = build_stamp(
        Path(args.preregistration),
        args.identifier,
        args.url,
        args.note,
    )
    _emit(stamp, args.out)
    registry_kind = cast("dict[str, object]", stamp["registry"])["kind"]
    print(
        f"[registry] stamp: study_id={stamp['study_id']} "
        f"frozen_commit={str(stamp['frozen_commit'])[:12]} "
        f"kind={registry_kind} anchor_id={str(stamp['anchor_id'])[:16]}",
        file=sys.stderr,
    )
    if registry_kind == "local":
        print(
            "[registry][warn] 未提供 --identifier/--url：锚点时间戳仍是"
            "自证的；上传 OSF/Zenodo 后回填标识重新盖章",
            file=sys.stderr,
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = verify_stamp(
        Path(args.preregistration),
        Path(args.registry),
        args.expect_anchor_id,
    )
    _emit(report, args.out)
    problems = cast("list[dict[str, object]]", report["problems"])
    warnings = cast("list[dict[str, object]]", report["warnings"])
    for warning in warnings:
        message = warning.get("message")
        print(f"[registry][warn] {message}", file=sys.stderr)
    if report["ok"]:
        print(
            "[registry] 核对通过：文件自盖章后未被改动，study_id/frozen_commit 一致",
            file=sys.stderr,
        )
        return 0
    print(
        f"[registry][error] 核对失败：{len(problems)} 个问题",
        file=sys.stderr,
    )
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="预注册的外部注册锚点：生成与核对（只读工具）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    stamp = subparsers.add_parser("stamp", help="为已冻结的预注册文件生成注册锚点")
    stamp.add_argument("--preregistration", required=True, help="已冻结的 preregistration.json")
    stamp.add_argument("--identifier", default=None, help="外部注册标识（如 DOI）")
    stamp.add_argument("--url", default=None, help="外部注册记录的链接")
    stamp.add_argument("--note", default=None, help="备注（写入锚点）")
    stamp.add_argument("--out", default=None, help="锚点输出路径（缺省打印）")
    stamp.set_defaults(func=cmd_stamp)

    verify = subparsers.add_parser("verify", help="核对预注册文件与锚点仍一致")
    verify.add_argument("--preregistration", required=True, help="预注册文件")
    verify.add_argument("--registry", required=True, help="stamp 生成的锚点")
    verify.add_argument(
        "--expect-anchor-id",
        default=None,
        help="外部归档记录的锚点指纹（不一致即失败，防锚点整体替换）",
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
        print(f"[registry][error] {error}", file=sys.stderr)
        return 2
    except _VerifyError as error:
        print(f"[registry][error] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
