"""CLI 默认值与 docs/cli_reference.md 的一致性回归测试。

`docs/cli_reference.md` 是使用者读到的唯一 CLI 契约，但它与
`exp/mainflow/part_000.py` 的 argparse 定义之间没有任何机器校验：
参数默认值改过之后，文档会静默停留在旧值，读者按文档复现实验时拿到
与协议不同的超参（例如 `--lr` 文档写 1e-4、代码默认 3e-4；
`--compare-metric` 文档写 val_loss_at_common_step、代码默认 val_loss）。
这类漂移在科研复现里等价于「换了一个实验」。

本测试做两件事：

1. 覆盖性：代码里注册的每个 CLI 参数都必须在文档表格中出现；
2. 默认值：对**有具体字面量默认值**的高影响参数，文档默认值单元格必须
   包含同一个值（数值按浮点值比较，允许 3e-4 / 0.0003 这类等价写法）。

默认值解析直接读 argparse 源码的 AST，不 import 运行时（避免训练期
副作用），因此参数表是代码的事实来源。
"""

from _core_support import *

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SOURCE = REPO_ROOT / "exp" / "mainflow" / "part_000.py"
CLI_DOC = REPO_ROOT / "docs" / "cli_reference.md"
CONFIG_DOC = REPO_ROOT / "docs" / "config_defaults.md"

# 文档默认值单元格必须与代码字面量默认值一致的高影响参数。
# 只收「代码里有具体默认值」的参数：default=None 的参数由运行期按
# 语义回退（如 --out 必填、--paper-arch 沿用 --mode），文档写的是
# 有效默认值而非字面量，由人工维护与语义说明。
CHECKED_DEFAULTS = (
    "--mode",
    "--init-scheme",
    "--split-policy",
    "--residual-scaling",
    "--lr",
    "--batch-size",
    "--weight-decay",
    "--early-stop-patience",
    "--early-stop-min-delta",
    "--compare-metric",
    "--baseline-tuning-mode",
    "--repro-package-format",
    "--sequential-boundary",
    "--design-simulation-seed",
)

_NUMBER_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _cli_defaults() -> dict[str, object]:
    """从 argparse 源码 AST 解析 ``参数名 -> default 字面量``。"""
    tree = ast.parse(CLI_SOURCE.read_text(encoding="utf-8"))
    defaults: dict[str, object] = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        name = node.args[0].value
        if not isinstance(name, str):
            continue
        for keyword in node.keywords:
            if keyword.arg != "default":
                continue
            try:
                defaults[name] = ast.literal_eval(keyword.value)
            except (ValueError, TypeError, SyntaxError):
                defaults[name] = None
    return defaults


def _doc_rows() -> dict[str, dict[str, str]]:
    """解析文档参数表：``参数名 -> {type, default, description}``。

    一行可能同时登记多个参数（如 ``--max-byte-shift` / `...``），
    这里把行首单元格里的每个参数名都登记到同一行。
    """
    rows: dict[str, dict[str, str]] = {}
    for line in CLI_DOC.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [
            cell.strip()
            for cell in re.split(r"(?<!\\)\|", stripped.strip().strip("|"))
        ]
        if len(cells) < 4:
            continue
        option_cell, type_cell, default_cell, description = cells[:4]
        for option in re.findall(r"`(--[a-z0-9\-]+)`", option_cell):
            rows[option] = {
                "type": type_cell,
                "default": default_cell,
                "description": description,
            }
    return rows


def _doc_default_cells() -> dict[str, str]:
    """``参数名 -> 默认值单元格``（``_doc_rows`` 的便捷视图）。"""
    return {
        option: row["default"] for option, row in _doc_rows().items()
    }


def _numbers(text: str) -> list[float]:
    """抽取文本中的数值（用于 3e-4 与 0.0003 这类等价写法的比较）。"""
    return [
        float(token)
        for token in _NUMBER_PATTERN.findall(text.replace("`", ""))
    ]


class CliDocsConsistencyTests(unittest.TestCase):
    """CLI 契约文档必须与 argparse 定义同步。"""

    def test_every_cli_option_is_documented(self):
        defaults = _cli_defaults()
        documented = _doc_default_cells()
        missing = sorted(set(defaults) - set(documented))
        self.assertEqual(
            missing,
            [],
            f"CLI 参数未出现在 docs/cli_reference.md: {missing}",
        )

    def test_documented_defaults_match_code(self):
        defaults = _cli_defaults()
        documented = _doc_default_cells()
        for option in CHECKED_DEFAULTS:
            self.assertIn(option, defaults, f"{option} 不在 argparse 定义中")
            self.assertIn(option, documented, f"{option} 不在 CLI 文档表中")
            expected = defaults[option]
            cell = documented[option].replace("`", "")
            if isinstance(expected, bool):
                continue
            if isinstance(expected, (int, float)):
                values = _numbers(cell)
                self.assertTrue(
                    any(
                        abs(value - float(expected)) <= 1e-12
                        for value in values
                    ),
                    f"{option}: 代码默认 {expected!r}，文档写 {cell!r}",
                )
                continue
            self.assertIn(
                str(expected),
                cell,
                f"{option}: 代码默认 {expected!r}，文档写 {cell!r}",
            )

    def test_compare_metric_default_is_documented_without_selection_bias(self):
        """--compare-metric 默认 val_loss（选型后指标），文档必须写明偏差。"""
        defaults = _cli_defaults()
        rows = _doc_rows()
        self.assertEqual(defaults.get("--compare-metric"), "val_loss")
        self.assertIn("--compare-metric", rows)
        row = rows["--compare-metric"]
        self.assertIn("val_loss", row["default"])
        self.assertIn(
            "选型",
            row["description"],
            "文档需说明默认指标带 checkpoint 选型偏差",
        )

    def test_mode_choices_exclude_statistical_baseline(self):
        """--mode 不接受 ngram：n-gram 统计基线走 --statistical-baseline。"""
        source = CLI_SOURCE.read_text(encoding="utf-8")
        tree = ast.parse(source)
        choices = None
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            if node.args[0].value != "--mode":
                continue
            for keyword in node.keywords:
                if keyword.arg != "choices":
                    continue
                if isinstance(keyword.value, ast.Call):
                    call = keyword.value
                    if isinstance(call.func, ast.Name) and call.func.id == "sorted":
                        for inner in call.args:
                            if isinstance(inner, ast.Attribute):
                                choices = inner.attr
        self.assertEqual(choices, "MODEL_MODES")
        rows = _doc_rows()
        self.assertIn("--mode", rows)
        self.assertNotIn(
            "ngram",
            rows["--mode"]["type"],
            "--mode 的可选值不含 ngram（n-gram 统计基线走 --statistical-baseline）",
        )


def _doc_row_for(option: str) -> str:
    """返回文档中该参数所在行的完整文本。"""
    for line in CLI_DOC.read_text(encoding="utf-8").splitlines():
        if f"`{option}`" in line:
            return line
    return ""


class ConfigDocsConsistencyTests(unittest.TestCase):
    """`Config` 字段必须在 docs/config_defaults.md 全部登记。

    该文档是「改配置前先看后果」的入口；字段漏登记时读者会以为字段不存在，
    直接改代码默认值，导致跨实验口径悄悄变化。
    """

    def test_every_config_field_is_documented(self):
        import dataclasses

        fields = {
            field.name
            for field in dataclasses.fields(experiment.Config)
        }
        text = CONFIG_DOC.read_text(encoding="utf-8")
        missing = sorted(name for name in fields if f"`{name}`" not in text)
        self.assertEqual(
            missing,
            [],
            f"Config 字段未登记在 docs/config_defaults.md: {missing}",
        )

    def test_init_scheme_documents_both_defaults(self):
        text = CONFIG_DOC.read_text(encoding="utf-8")
        self.assertIn("`init_scheme`", text)
        self.assertIn("module_order", text)
        self.assertIn("name_hash", text)


if __name__ == "__main__":
    unittest.main()
