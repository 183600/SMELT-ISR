"""把 --compare 的 CSV/JSON 产物渲染成论文常用的结果图。

分析产物（``--compare-csv`` / ``--compare-report`` / 择优膨胀审计）
是机器可读的 JSON/CSV；论文出图若靠手工从表格拼图，既容易抄错
也无法随数据更新复现。本脚本提供三种**只读**的规范图：

- **森林图**（--contrasts）：每行一个对比的点估计 + 95% CI，
  按 family（single_factor / baseline / factorial）着色，显著对比
  实心、混杂对比跳过；一图核对「哪些对比跨零、方向是否一致」。
- **聚合图**（--aggregates）：各实验单元的指标均值 + 95% CI
  误差条，展示种子间波动本身。
- **择优零分布图**（--selection）：择优膨胀审计（
  ``scripts/analyze_selection.py`` 产出）的零分布直方图 +
  观测最优效应标线 + 赢家频率条形图，直观展示 winner's curse。

依赖 matplotlib（可选依赖，仓库运行依赖不包含）：
    pip install matplotlib

用法：
    python scripts/plot_compare.py --contrasts out/contrasts.csv \
        --aggregates out/contrasts.aggregates.csv \
        --selection out/comparison_analysis.selection_inflation.json \
        --out-dir out/figures --metric val_loss
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

# matplotlib 是可选依赖。不能在 except 分支里直接写 ``plt = None``：
# mypy 会报「None 赋给 Module」，而补 ``# type: ignore[assignment]``
# 又会在未安装 matplotlib 的环境里因 ``warn_unused_ignores`` 报未使用
# 的忽略。这里先保留顶层导入，再经一个 Any 类型的元组重新绑定，
# 两种环境下 ``make typecheck`` 都通过。
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _MATPLOTLIB: tuple[Any, Any] = (matplotlib, plt)
except ImportError:
    _MATPLOTLIB = (None, None)

matplotlib, plt = _MATPLOTLIB

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 --compare 的 CSV/JSON 产物渲染成结果图（只读）"
    )
    parser.add_argument("--contrasts", default=None, help="--compare-csv 写出的对比表 CSV")
    parser.add_argument("--aggregates", default=None, help="聚合表 CSV（contrasts.aggregates.csv）")
    parser.add_argument(
        "--selection", default=None, help="择优膨胀审计 JSON（analyze_selection.py 产出）"
    )
    parser.add_argument(
        "--out-dir", default=None, help="图片输出目录（默认: 与第一个输入同目录或 ./figures）"
    )
    parser.add_argument("--metric", default="val_loss", help="图注里的指标名（CSV 不含该列）")
    parser.add_argument("--format", choices=("png", "pdf"), default="png", help="图片格式")
    parser.add_argument("--dpi", type=int, default=160, help="PNG 分辨率")
    return parser.parse_args()


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _csv_truthy(value: object) -> bool:
    """解析 CSV 布尔单元格（兼容 ``true``/``True`` 等写法）。

    ``--compare-csv`` 的产出统一走 ``_comparison_csv_cell``：布尔写成
    小写 ``true``/``false``。手写或旧版 CSV 也可能写 ``True``/``False``；
    两种写法必须按同一语义解释，否则显著对比会被画成空心（不显著）。
    """
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _plot_forest(rows: list[dict[str, str]], metric: str, out_path: Path, dpi: int) -> bool:
    usable = []
    for index, row in enumerate(rows):
        # 混杂对比不进入森林图：它们同时改变了其它因子，没有可归因的
        # 单因子效应（当前 CSV 产出方对混杂行只写身份列、delta 为空，
        # 这里显式跳过，避免手工/旧版 CSV 把不可归因的差值画成证据）。
        if _csv_truthy(row.get("confounded")):
            continue
        delta = _finite(row.get("delta"))
        low = _finite(row.get("ci95_low"))
        high = _finite(row.get("ci95_high"))
        if delta is None:
            continue
        label = f"{row.get('baseline', '?')}→{row.get('variant', '?')}"
        family = row.get("family") or "contrast"
        if low is None or high is None:
            low, high = delta, delta
        usable.append((index, label, family, delta, low, high, _csv_truthy(row.get("significant"))))
    if not usable:
        print("[plot] 对比表没有可绘制的效应估计（全部缺失 delta），跳过森林图")
        return False
    family_order: list[str] = []
    for entry in usable:
        if entry[2] not in family_order:
            family_order.append(entry[2])
    palette = dict(zip(family_order, ("#4477AA", "#EE6677", "#228833", "#CCBB44"), strict=False))
    usable.sort(key=lambda entry: (family_order.index(entry[2]), entry[0]))
    figure, axis = plt.subplots(figsize=(8.0, max(2.0, 0.42 * len(usable) + 1.2)))
    y_positions = range(len(usable))
    for y, (_, label, family, delta, low, high, significant) in zip(
        y_positions, usable, strict=True
    ):
        color = palette.get(family, "#777777")
        axis.errorbar(
            delta,
            y,
            xerr=[[delta - low], [high - delta]],
            fmt="o",
            markerfacecolor=color if significant else "none",
            markeredgecolor=color,
            ecolor=color,
            capsize=3,
            markersize=6,
        )
        axis.annotate(
            label, (delta, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6
        )
    axis.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    axis.set_yticks(list(y_positions))
    axis.set_yticklabels([entry[1] for entry in usable], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel(f"effect (variant - baseline), {metric}")
    axis.set_title(f"Contrast forest plot ({metric}); filled = significant")
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=palette.get(name, "#777777"),
            markeredgecolor=palette.get(name, "#777777"),
            label=name,
        )
        for name in family_order
    ]
    axis.legend(handles=handles, loc="best", fontsize=7)
    figure.tight_layout()
    figure.savefig(out_path, dpi=dpi)
    plt.close(figure)
    return True


def _plot_aggregates(rows: list[dict[str, str]], metric: str, out_path: Path, dpi: int) -> bool:
    usable = []
    for row in rows:
        mean = _finite(row.get("metric_mean"))
        low = _finite(row.get("metric_ci95_low"))
        high = _finite(row.get("metric_ci95_high"))
        if mean is None:
            continue
        if low is None or high is None:
            low, high = mean, mean
        usable.append((str(row.get("cell") or "?"), mean, low, high))
    if not usable:
        print("[plot] 聚合表没有可绘制的均值（全部缺失 metric_mean），跳过聚合图")
        return False
    figure, axis = plt.subplots(figsize=(8.0, max(2.0, 0.42 * len(usable) + 1.2)))
    axis.errorbar(
        [entry[1] for entry in usable],
        range(len(usable)),
        xerr=[
            [entry[1] - entry[2] for entry in usable],
            [entry[3] - entry[1] for entry in usable],
        ],
        fmt="s",
        color="#4477AA",
        capsize=3,
    )
    axis.set_yticks(range(len(usable)))
    axis.set_yticklabels([entry[0] for entry in usable], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel(f"{metric} (mean ± 95% CI over seeds)")
    axis.set_title(f"Per-cell aggregation ({metric})")
    figure.tight_layout()
    figure.savefig(out_path, dpi=dpi)
    plt.close(figure)
    return True


def _plot_selection(
    payload: dict[str, Any], out_dir: Path, dpi: int, image_format: str
) -> list[Path]:
    report = payload.get("report")
    if not isinstance(report, dict):
        report = payload
    written: list[Path] = []
    for index, group in enumerate(report.get("groups") or []):
        if not isinstance(group, dict) or not group.get("available_group"):
            continue
        histogram = group.get("null_max_histogram") or {}
        edges = histogram.get("bin_edges") or []
        counts = histogram.get("counts") or []
        observed = group.get("observed_best_effect")
        figure, (axis_hist, axis_winner) = plt.subplots(1, 2, figsize=(10.0, 4.0))
        if edges and counts and len(edges) == len(counts) + 1:
            centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(counts))]
            axis_hist.bar(centers, counts, width=(edges[1] - edges[0]) * 0.95, color="#BBBBBB")
        else:
            centers = []
        if isinstance(observed, (int, float)):
            axis_hist.axvline(observed, color="#EE6677", linewidth=1.5)
            axis_hist.annotate(
                f"observed best\n{group.get('observed_best_arm')}",
                (observed, axis_hist.get_ylim()[1]),
                xytext=(5, -12),
                textcoords="offset points",
                color="#EE6677",
                fontsize=8,
            )
        axis_hist.set_xlabel("null max effect (pure selection)")
        axis_hist.set_ylabel("draws")
        p_select = group.get("p_select")
        inflation = group.get("selection_inflation_factor")
        axis_hist.set_title(
            f"{group.get('baseline')}\np_select={p_select}, inflation={inflation}x",
            fontsize=9,
        )
        stability = group.get("winner_stability") or {}
        frequencies = stability.get("winner_frequencies") or {}
        if frequencies:
            labels = list(frequencies)
            values = [frequencies[label] for label in labels]
            axis_winner.barh(labels, values, color="#4477AA")
            axis_winner.set_xlim(0, max([*values, 1]))
            threshold = 0.6 * max([*values, 1])
            axis_winner.axvline(threshold, color="#CCBB44", linestyle="--", linewidth=1.0)
            axis_winner.set_xlabel("winner frequency (seed bootstrap)")
        axis_winner.set_title("winner stability", fontsize=9)
        figure.tight_layout()
        safe_baseline = (
            str(group.get("baseline") or f"group{index}").replace("=", "_").replace("/", "_")
        )
        out_path = out_dir / f"selection_inflation_{index}_{safe_baseline}.{image_format}"
        figure.savefig(out_path, dpi=dpi)
        plt.close(figure)
        written.append(out_path)
    return written


def main() -> int:
    """脚本入口：读取 CSV/JSON → 渲染图片 → 打印产出路径。"""
    args = _parse_args()
    inputs = [args.contrasts, args.aggregates, args.selection]
    if not any(inputs):
        print("[error] 至少提供一个输入：--contrasts / --aggregates / --selection", file=sys.stderr)
        return 2
    if plt is None:
        print("[error] 需要 matplotlib（可选依赖）: pip install matplotlib", file=sys.stderr)
        return 2
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (Path(args.contrasts or args.aggregates or args.selection or ".").parent / "figures")
    )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        if args.contrasts:
            with Path(args.contrasts).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            path = out_dir / f"forest_{args.metric}.{args.format}"
            if _plot_forest(rows, args.metric, path, args.dpi):
                written.append(path)
        if args.aggregates:
            with Path(args.aggregates).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            path = out_dir / f"aggregates_{args.metric}.{args.format}"
            if _plot_aggregates(rows, args.metric, path, args.dpi):
                written.append(path)
        if args.selection:
            payload = json.loads(Path(args.selection).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                print("[error] --selection 必须是 JSON 对象", file=sys.stderr)
                return 2
            written.extend(_plot_selection(payload, out_dir, args.dpi, args.format))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        csv.Error,
        TypeError,
        ValueError,
        KeyError,
        AttributeError,
    ) as error:
        # 输入文件缺失/损坏或输出目录不可写：与同批事后脚本一致，
        # 打印明确错误并以退出码 2 结束，而不是抛未处理异常栈。
        # 结构损坏的 --selection（如 null_max_histogram/winner_frequencies
        # 类型不对）会在 `_plot_selection` 内触发 TypeError/ValueError/
        # KeyError/AttributeError，同样按输入错误处理。
        print(f"[error] 读取输入或写出图片失败: {error}", file=sys.stderr)
        return 2
    for path in written:
        print(f"[plot] 已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
