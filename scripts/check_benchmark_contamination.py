"""对外部评测基准与训练语料做 n-gram 污染审计（只读数据准备工具）。

仓库的泄露硬门只覆盖「同一语料内部 train/val/test 之间」的重复
内容；对外部评测基准（held-out 任务的测试文本、其他论文的评测
语料）是否混进训练语料，此前没有工具。本脚本把
``exp.analysis.contamination`` 接成独立入口：给定语料与一个或多个
基准文本文件，报告每个基准 × 每个 split 的 n-gram 命中数、基准
字节覆盖率与可人工核验的命中片段，写出独立 JSON 随数据准备材料
（data plan / 预注册 / 数据卡）归档。

只读：不修改语料、基准或任何已有文件；无随机性，同一输入两次
运行逐位一致。建议在冻结 data plan（--write-data-plan）**之前**
运行一次并把 JSON 归档；预注册的 data 块可以引用其报告路径与
语料/基准 SHA-256。

用法：
    python scripts/check_benchmark_contamination.py \
        --corpus corpus.txt --benchmark heldout_task_a.txt --benchmark mmlu_sample.txt \
        --out runs/preparation/benchmark_contamination.json

退出码：0 = 审计完成；1 = train 侧基准字节覆盖率超过
--fail-above-train-coverage 阈值（默认不设阈值，不启用该门）；
2 = 输入错误。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.analysis.contamination import (
    CONTAMINATION_SCHEMA,
    DEFAULT_NGRAM_BYTES,
    audit_benchmark_contamination,
    format_contamination_summary,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="外部基准污染审计：检查评测基准内容是否混进训练语料（只读）",
    )
    parser.add_argument(
        "--corpus",
        required=True,
        help="训练语料文件（UTF-8 文本，与训练 --data 同一文件）",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        action="append",
        help="外部基准文本文件（可重复传入多个）",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="审计报告输出路径（默认: <corpus>.benchmark_contamination.json）",
    )
    parser.add_argument(
        "--ngram",
        type=int,
        default=DEFAULT_NGRAM_BYTES,
        help=f"n-gram 长度（字节），默认 {DEFAULT_NGRAM_BYTES}；越小越灵敏但高频短语基线碰撞越多",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="关闭归一化（默认 casefold + 空白折叠，捕获大小写/空白变体）",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        help="验证集占比（与训练 --val-fraction 保持一致，默认 0.05）",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.05,
        help="测试集占比（与训练 --test-fraction 保持一致，默认 0.05）",
    )
    parser.add_argument(
        "--top-spans",
        type=int,
        default=20,
        help="每个基准报告的最长命中片段数（默认 20）",
    )
    parser.add_argument(
        "--min-span-bytes",
        type=int,
        default=None,
        help="命中片段纳入报告的最小长度（默认等于 ngram）",
    )
    parser.add_argument(
        "--max-corpus-bytes",
        type=int,
        default=None,
        help="只扫描语料前缀的字节数（大语料冒烟/内存受限时使用；截断时报告会显式标注）",
    )
    parser.add_argument(
        "--fail-above-train-coverage",
        type=float,
        default=None,
        help="train 侧基准字节覆盖率超过该值时以退出码 1 结束（CI/预检可用；默认不启用）",
    )
    return parser.parse_args()


def main() -> int:
    """脚本入口：跑审计 → 落盘 → 打印摘要 → 可选覆盖率门。"""
    args = _parse_args()
    threshold = args.fail_above_train_coverage
    if threshold is not None and (not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0):
        print(
            "[error] --fail-above-train-coverage 必须是 [0, 1] 内的有限数值"
            f"（当前 {threshold!r}）",
            file=sys.stderr,
        )
        return 2
    try:
        report = audit_benchmark_contamination(
            args.corpus,
            list(args.benchmark),
            ngram_bytes=args.ngram,
            normalize=not args.no_normalize,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            top_spans=args.top_spans,
            min_span_bytes=args.min_span_bytes,
            corpus_max_bytes=args.max_corpus_bytes,
        )
    except ValueError as error:
        print(f"[error] {error}", file=sys.stderr)
        return 2

    out_path = (
        Path(args.out)
        if args.out
        else Path(args.corpus).with_name(Path(args.corpus).stem + ".benchmark_contamination.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CONTAMINATION_SCHEMA,
        "note": (
            "外部基准污染审计（只读数据准备工具）：证据随数据准备材料"
            "归档；不改变任何训练行为，也不替代跨 split 泄露硬门"
        ),
        "report": report,
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[contamination] 审计报告已写入 {out_path}")
    for line in format_contamination_summary(report):
        print(line)

    if threshold is None:
        return 0
    overall = report.get("overall")
    overall = overall if isinstance(overall, dict) else {}
    fraction = overall.get("train_bytes_covered_fraction", 0.0)
    coverage = fraction if isinstance(fraction, (int, float)) else 0.0
    if coverage > threshold:
        print(
            f"[contamination] [gate] train 侧基准字节覆盖率 "
            f"{coverage:.4%} 超过阈值 {threshold:.4%}，拒绝通过",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
