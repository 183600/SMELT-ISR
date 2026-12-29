#!/usr/bin/env python3
"""检查中英文 README 一致性。

对 `README.md`（中文）与 `README_en.md`（英文）的关键章节进行结构级对比：
- 章节标题集合应一致（允许语言差异，但层级与数量应对应）
- 关键 CLI 参数列表应在两份文档中均出现
- 版本号应与 `pyproject.toml` / `CITATION.cff` / `codemeta.json` 一致

用法：
    python scripts/check_readme_consistency.py [--strict]

--strict 时，任何不一致都会导致非零退出码；否则仅打印警告。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import cast

README_ZH = Path(__file__).resolve().parent.parent / "README.md"
README_EN = Path(__file__).resolve().parent.parent / "README_en.md"
PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
CITATION = Path(__file__).resolve().parent.parent / "CITATION.cff"
CODEMETA = Path(__file__).resolve().parent.parent / "codemeta.json"


def read_text(path: Path) -> str:
    with path.open(encoding="utf-8") as fh:
        return fh.read()


def extract_headings(text: str) -> list[tuple[int, str]]:
    """提取 Markdown 标题，返回 (level, 标题文本) 列表。

    围栏代码块（``` / ~~~，含缩进形式）内的行不参与提取：示例
    命令的 ``#`` 注释与 shell/Python 注释不是章节标题，此前被
    误计为 H1，导致中英文代码示例注释行数不同时报告虚假的
    「章节数量不一致」。
    """
    headings: list[tuple[int, str]] = []
    fence_marker: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        fence_match = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)
        if fence_match:
            marker = fence_match.group(1)[:3]
            if fence_marker is None:
                fence_marker = marker
            elif marker == fence_marker:
                fence_marker = None
            continue
        if fence_marker is not None:
            continue
        m = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            headings.append((level, title))
    return headings


def extract_version(text: str) -> str | None:
    """从文本中提取版本号（如 0.1.0）。"""
    m = re.search(r"\b(\d+\.\d+\.\d+)\b", text)
    return cast("str", m.group(1)) if m else None


def extract_cli_params(text: str) -> set[str]:
    """提取形如 `--xxx` 的 CLI 参数名。"""
    return set(re.findall(r"--[A-Za-z0-9_-]+", text))


def _read_pyproject_version() -> str | None:
    try:
        text = read_text(PYPROJECT)
    except OSError:
        return None
    match = re.search(r'^version\s*=\s*"(\d+\.\d+\.\d+)"', text, re.M)
    return cast("str", match.group(1)) if match else None


def _read_citation_version() -> tuple[str | None, str | None]:
    """返回 (CITATION.cff 版本号, 缺失警告)。"""
    try:
        text = read_text(CITATION)
    except OSError:
        return None, "CITATION.cff 缺失（README/SECURITY.md/CONTRIBUTING.md 均引用该文件）"
    match = re.search(r'^version:\s*"?(\d+\.\d+\.\d+)"?', text, re.M)
    return (cast("str", match.group(1)) if match else None), None


def _read_codemeta_version() -> tuple[str | None, str | None]:
    """返回 (codemeta.json 版本号, 缺失警告)。"""
    try:
        text = read_text(CODEMETA)
    except OSError:
        return None, "codemeta.json 缺失（README 顶部声明版本与它保持一致）"
    # 只匹配顶层 "version" 字符串，避免把嵌套字段里的 x.y.z 误当版本号。
    match = re.search(r'"version"\s*:\s*"(\d+\.\d+\.\d+)"', text)
    return (cast("str", match.group(1)) if match else None), None


def check_consistency(strict: bool = False) -> list[str]:
    warnings: list[str] = []

    zh_text = read_text(README_ZH)
    en_text = read_text(README_EN)

    # 1. 标题结构对比
    zh_headings = extract_headings(zh_text)
    en_headings = extract_headings(en_text)
    if len(zh_headings) != len(en_headings):
        warnings.append(f"章节数量不一致：中文 {len(zh_headings)} 个，英文 {len(en_headings)} 个")
    else:
        for i, ((lz, tz), (le, te)) in enumerate(zip(zh_headings, en_headings, strict=False), 1):
            if lz != le:
                warnings.append(
                    f"第 {i} 章节标题层级不一致：中文 h{lz} '{tz}' vs 英文 h{le} '{te}'"
                )

    # 2. 版本号一致性
    zh_ver = extract_version(zh_text)
    en_ver = extract_version(en_text)
    py_ver = _read_pyproject_version()
    # CITATION.cff / codemeta.json 的版本号也纳入同一口径：README
    # 顶部声明它们与 pyproject.toml 保持一致，缺失或漂移都算不一致。
    citation_ver, citation_warning = _read_citation_version()
    codemeta_ver, codemeta_warning = _read_codemeta_version()

    for name, ver, missing_warning in (
        ("README.md", zh_ver, None),
        ("README_en.md", en_ver, None),
        ("pyproject.toml", py_ver, None),
        ("CITATION.cff", citation_ver, citation_warning),
        ("codemeta.json", codemeta_ver, codemeta_warning),
    ):
        if missing_warning is not None:
            warnings.append(missing_warning)
        if ver is None:
            if missing_warning is None:
                warnings.append(f"{name} 未找到版本号")
        elif py_ver and ver != py_ver:
            warnings.append(f"{name} 版本 {ver} 与 pyproject.toml 版本 {py_ver} 不一致")

    # 3. 关键 CLI 参数应在两份文档中均出现
    zh_params = extract_cli_params(zh_text)
    en_params = extract_cli_params(en_text)
    only_zh = sorted(zh_params - en_params)
    only_en = sorted(en_params - zh_params)
    if only_zh:
        warnings.append(f"仅在 README.md 出现的 CLI 参数：{', '.join(only_zh)}")
    if only_en:
        warnings.append(f"仅在 README_en.md 出现的 CLI 参数：{', '.join(only_en)}")

    return warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查中英文 README 一致性")
    parser.add_argument("--strict", action="store_true", help="任何不一致导致非零退出码")
    args = parser.parse_args(argv)

    warnings = check_consistency(strict=args.strict)
    if warnings:
        print("README 一致性检查发现以下问题：")
        for w in warnings:
            print(f"  - {w}")
        return 1 if args.strict else 0

    print("README 一致性检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
