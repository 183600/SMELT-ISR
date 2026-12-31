"""对已落盘的对比分析补做「跨臂择优选择膨胀审计」。

跑 K 个变体、报告与基线相比最好的那一个，会把报告的效应系统性
抬高（selection-induced winner's curse）；``--compare`` 的 Holm
家族校正只保护预注册的固定检验家族，不量化「臂间择优」本身。
本脚本读取 ``--compare --compare-report`` 产出的
``comparison_analysis.json``，对其中「变体 vs 同一基线」的对比
补做 maxT 选择膨胀审计（见 ``exp.analysis.selection_inflation``）。

只读：不重新训练、不修改任何已有统计量，也不改写输入文件；
结果写到独立 JSON（默认与输入同目录、``.selection_inflation.json``
后缀），并打印终端摘要。

用法：
    python scripts/analyze_selection.py --from-json out/comparison_analysis.json
    python scripts/analyze_selection.py --from-json out/comparison_analysis.json \
        --out out/selection_inflation.json --n-permutations 5000

审计不可用时（没有 ≥2 个变体共享同一基线、或共同种子不足）仍然
写出带原因的报告并以退出码 0 结束——「不可用」本身是需要归档的
方法学信息。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.analysis import (
    format_selection_inflation_summary,
    run_selection_inflation_analysis,
    validate_selection_inflation_options,
)

SELECTION_POSTHOC_SCHEMA = "smelt-isr/selection-inflation-posthoc/v1"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 comparison_analysis.json 补做跨臂择优选择膨胀审计（只读）",
    )
    parser.add_argument(
        "--from-json",
        required=True,
        help="--compare --compare-report 产出的 comparison_analysis.json 路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="审计报告输出路径（默认: <from-json 的词干>.selection_inflation.json）",
    )
    parser.add_argument(
        "--augmented-analysis",
        default=None,
        help="可选：把 selection_inflation 块注入分析副本后的输出路径"
        "（便于归档与 analysis_plan_coverage 复核；不改动原文件）",
    )
    parser.add_argument("--metric", default=None, help="判定指标（默认跟随报告的 metric 字段）")
    parser.add_argument(
        "--higher-is-better",
        choices=("auto", "true", "false"),
        default="auto",
        help="指标方向；auto 按受控协议注册表推断（loss 类越低越好）",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="选择校正 p 的判定水平（默认 0.05）"
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=2000,
        help="共同种子 > 16 时的蒙特卡洛翻转次数（默认 2000）",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="赢家稳定性 bootstrap 重采样次数（默认 2000）",
    )
    parser.add_argument(
        "--seed", type=int, default=20261129, help="随机化派生种子（默认 20261129）"
    )
    return parser.parse_args()


def _collect_contrasts(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """收集全部对比：reference_contrasts 优先，single_factor 补缺。

    同一 (baseline, variant) 对同时出现在两个家族时只保留
    reference 版本，避免重复计入择优集合。结构损坏的字段
    （``contrasts`` 不是列表、列表元素不是对象）按缺失处理，
    与同批 ``run_influence.py`` / ``bca_sensitivity.py`` /
    ``meta_sensitivity.py`` 的口径一致：事后审计脚本对旧版/
    损坏报告应写出「不可用」报告，而不是抛 TypeError 栈。
    """
    collected: dict[tuple[str, str], dict[str, Any]] = {}
    for family in ("reference_contrasts", "contrasts"):
        entries = analysis.get(family)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            key = (str(entry.get("baseline")), str(entry.get("variant")))
            collected.setdefault(key, dict(entry))
    return list(collected.values())


def main() -> int:
    """脚本入口：加载报告 → 运行审计 → 落盘并打印摘要。"""
    args = _parse_args()
    source = Path(args.from_json)
    if not source.is_file():
        print(f"[error] 找不到输入文件: {source}", file=sys.stderr)
        return 2
    try:
        analysis: Any = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as decode_error:
        # 损坏/不可读的输入按约定以退出码 2 结束，而不是抛出异常栈。
        print(f"[error] 输入文件无法解析为 JSON: {decode_error}", file=sys.stderr)
        return 2
    if not isinstance(analysis, dict):
        print("[error] 输入不是 JSON 对象", file=sys.stderr)
        return 2
    metric = str(args.metric or analysis.get("metric") or "val_loss")
    higher_is_better: bool | None = {"true": True, "false": False, "auto": None}[
        args.higher_is_better
    ]
    error = validate_selection_inflation_options(args.n_permutations, args.n_bootstrap, args.alpha)
    if error:
        print(f"[error] {error}", file=sys.stderr)
        return 2
    contrasts = _collect_contrasts(analysis)
    report = run_selection_inflation_analysis(
        contrasts,
        metric=metric,
        higher_is_better=higher_is_better,
        alpha=args.alpha,
        n_permutations=args.n_permutations,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    payload = {
        "schema": SELECTION_POSTHOC_SCHEMA,
        "source": str(source),
        "metric": metric,
        "n_contrasts_collected": len(contrasts),
        "report": report,
    }
    out_path = (
        Path(args.out) if args.out else source.with_name(source.stem + ".selection_inflation.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.augmented_analysis:
        augmented = dict(analysis)
        augmented["selection_inflation"] = report
        augmented_path = Path(args.augmented_analysis)
        augmented_path.parent.mkdir(parents=True, exist_ok=True)
        augmented_path.write_text(
            json.dumps(augmented, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"[selection] 注入后的分析副本已写入 {augmented_path}")
    print(f"[selection] 择优膨胀审计已写入 {out_path}")
    print("\n".join(format_selection_inflation_summary(report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
