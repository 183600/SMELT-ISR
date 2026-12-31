"""把运行目录 data_audit 里的 train 内部重复计数推导成有效数据量口径。

仓库的数据审计已经在 config.json 的 ``data_audit`` 段分别统计了
train 内部重复（内容定义分块指纹 / 群组精确指纹 / 窗口签名抽样），
但没有把这些计数转换成「有效唯一数据占比」「重复因子」「同功效
MDE 膨胀与种子数补偿」。本脚本把 ``exp.analysis.effective_data``
接成只读事后入口：对每个 run 目录的 config.json 推导该口径并打印
对照表，写出独立 JSON。

只读：不修改任何运行产物、不重新扫描语料；输入缺失相关审计段时
该运行标记为不可用并给原因（``available=false``，不计入
``n_available``，也不能靠阈值门把缺失占比当作 1.0 放行）。

为什么需要：数据受限 scaling（Muennighoff et al., 2023）表明重复
token 的边际收益递减。train 内部重复率不可忽略时，「训练字节数」
会高估有效数据量；基于总字节数的 MDE/种子规划偏乐观。这里的推导
与训练入口的清洗统计影响（quantify_cleaning_statistical_impact）
同一公式口径（MDE 放大 √(1/fraction)，种子数放大 1/fraction），
两者可以并排解读。

用法：
    python scripts/summarize_effective_train_data.py runs/rq1/smelt_seed42 runs/rq1/A_seed42
    python scripts/summarize_effective_train_data.py runs/rq1 --out out/effective_data.json

退出码：0 = 完成；1 = 无任何可用运行、任一可用运行低于阈值或
无法核对有效唯一占比；2 = 输入错误。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.analysis.effective_data import (
    EFFECTIVE_DATA_SCHEMA,
    derive_effective_train_data,
    format_effective_train_data_summary,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 config.json 的 data_audit 推导 train 有效唯一数据量（只读）",
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="运行目录（含 config.json）或 config.json 文件路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="汇总报告输出路径（默认: effective_train_data.json）",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="当前每单元种子数（正整数）；提供时同时给出维持同功效所需种子数",
    )
    parser.add_argument(
        "--fail-below-unique-fraction",
        type=float,
        default=None,
        help=(
            "任一可用运行的有效唯一占比低于该值时以退出码 1 结束；"
            "无法推导占比的运行同样按门失败处理（预检可用；默认不启用）"
        ),
    )
    return parser.parse_args()


def _load_data_audit(path: Path) -> tuple[dict[str, object] | None, str]:
    """读取 config.json（或直接给 config 路径）并取 data_audit 段。"""
    config_path = path if path.is_file() else path / "config.json"
    if not config_path.is_file():
        return None, f"找不到 config.json（{path}）"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, f"读取 {config_path} 失败：{error}"
    if not isinstance(config, dict):
        return None, f"{config_path} 不是 JSON 对象"
    data_audit = config.get("data_audit")
    if not isinstance(data_audit, dict):
        return None, f"{config_path} 缺少 data_audit 段（旧运行）"
    return data_audit, str(config_path)


def _validate_seeds(seeds: int | None) -> str | None:
    if seeds is not None and seeds < 1:
        return f"--seeds 必须是正整数（当前 {seeds!r}）"
    return None


def _validate_threshold(threshold: float | None) -> str | None:
    if threshold is not None and (not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0):
        return f"--fail-below-unique-fraction 必须是 [0, 1] 内的有限数值（当前 {threshold!r}）"
    return None


def _threshold_gate_failures(
    entries: list[dict[str, object]],
    threshold: float,
) -> tuple[list[tuple[dict[str, object], float]], list[tuple[dict[str, object], str]]]:
    """检查可用运行的阈值门，返回 (低于阈值的运行, 无法核对占比的运行)。

    缺失/非数值 ``effective_unique_fraction`` 不能按 1.0 静默放行：
    无法核对的运行单独归类，由调用方按门失败处理并打印原因。
    """
    failures: list[tuple[dict[str, object], float]] = []
    not_evaluable: list[tuple[dict[str, object], str]] = []
    for entry in entries:
        entry_report = entry.get("report")
        fraction: object = (
            entry_report.get("effective_unique_fraction")
            if isinstance(entry_report, dict)
            else None
        )
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(float(fraction))
        ):
            not_evaluable.append((entry, f"effective_unique_fraction={fraction!r} 缺失或不可解读"))
            continue
        value = float(fraction)
        if value < threshold:
            failures.append((entry, value))
    return failures, not_evaluable


def main() -> int:
    """脚本入口：逐运行推导 → 打印对照表 → 可选落盘与阈值门。"""
    args = _parse_args()
    option_error = _validate_seeds(args.seeds) or _validate_threshold(
        args.fail_below_unique_fraction
    )
    if option_error is not None:
        print(f"[error] {option_error}", file=sys.stderr)
        return 2
    threshold = args.fail_below_unique_fraction
    entries: list[dict[str, object]] = []
    for raw in args.runs:
        path = Path(raw)
        data_audit, label = _load_data_audit(path)
        if data_audit is None:
            entries.append(
                {
                    "run": str(path),
                    "available": False,
                    "reason": label,
                }
            )
            continue
        try:
            derived = derive_effective_train_data(data_audit, current_seeds=args.seeds)
        except ValueError as error:
            entries.append({"run": str(path), "available": False, "reason": str(error)})
            continue
        derived_available = bool(derived.get("available", False))
        entry: dict[str, object] = {
            "run": str(path),
            "label": label,
            "available": derived_available,
            "report": derived,
        }
        if not derived_available:
            raw_notes = derived.get("notes")
            notes = (
                [str(note) for note in raw_notes if str(note)]
                if isinstance(raw_notes, (list, tuple))
                else []
            )
            entry["reason"] = "；".join(notes) if notes else "data_audit 缺少可推导的有效数据统计段"
        entries.append(entry)
        for line in format_effective_train_data_summary(derived, label=str(path)):
            print(line)

    available = [e for e in entries if e.get("available")]
    out_path = Path(args.out) if args.out else Path("effective_train_data.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "schema": EFFECTIVE_DATA_SCHEMA,
                "runs": entries,
                "n_runs": len(entries),
                "n_available": len(available),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[effective-data] 汇总已写入 {out_path}")

    if not available:
        print("[effective-data] 没有可用运行", file=sys.stderr)
        return 1
    if threshold is not None:
        failures, not_evaluable = _threshold_gate_failures(available, threshold)
        for entry, reason in not_evaluable:
            print(
                f"[effective-data] [gate] {entry['run']} 无法核对有效唯一占比阈值：{reason}",
                file=sys.stderr,
            )
        for entry, value in failures:
            print(
                f"[effective-data] [gate] {entry['run']} 有效唯一占比 {value} 低于阈值 {threshold}",
                file=sys.stderr,
            )
        if failures or not_evaluable:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
