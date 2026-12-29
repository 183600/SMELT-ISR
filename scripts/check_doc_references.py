#!/usr/bin/env python3
"""检查手写 Markdown 文档中的文件引用是否指向真实存在的文件。

用法：
    python scripts/check_doc_references.py [--root .]

背景：docs/ 与根目录说明文档大量以相对链接（``[text](cli_reference.md)``）
和反引号仓库根路径（``docs/cli_reference.md``）互相引用，但这些引用没有
门把关：目标文件被重命名或删除后引用悄然悬空（实例：``docs/methodology_audit.md``
清理出库后，``ANALYSIS_IMPROVEMENTS.md`` 仍在引用它）。本门对引用做
只读核对，防止悬空引用继续累积。

检查范围与口径：
- 扫描 docs/**/*.md 与根目录 *.md。README*.md 不在范围内：其内容变更
  须由维护者评审（见 AGENTS.md），一致性由 readme-consistency 门单独
  负责，避免本门因 README 的历史写法误报而诱导绕过评审约定；
- Markdown 链接 ``[text](target)``：相对链接按所在文件目录解析并剥离
  ``#fragment``；若目标以已知仓库目录（docs/schemas/scripts/tests/
  selfcheck/exp/examples/requirements/.github）开头但相对解析不到，再按
  仓库根解析（兼容「docs 文档里写仓库根路径」的既有书写习惯）；
  http(s)/mailto/纯锚点跳过；
- 反引号路径引用（``docs/foo.md``）：仅核对以已知仓库目录开头且带已知
  扩展名、或命中已知根文件清单的 token，避免把模块名（``exp/part_000``）、
  可选触发文件（``.github/EXPERIMENT_FREEZE``，文档明示当前不存在）、
  配置值与运行时产物（runs/<run>）误判为文件引用；
- 含通配符（``*``/``?``）或空白（如 ``scripts/x.py --flag`` 命令行）的
  token 是模式/命令而非单一路径，跳过；
- 围栏代码块（``` / ~~~，含缩进形式）内的内容不参与核对：示例命令中
  的路径是运行时产物而非仓库内文件；但围栏必须成对闭合——未闭合的
  围栏会让后续章节被当成代码块跳过（`docs/cli_reference.md` 曾因
  多写一个围栏行导致 12.2 节之后的表格/标题不再被本门核对），因此
  围栏不平衡同样作为错误报告。

退出码：0 = 通过；1 = 存在悬空引用或未闭合围栏；2 = 输入错误。
只读检查，不修改任何文件。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

# 反引号路径引用按仓库根解析的目录前缀白名单。
RECOGNIZED_DIRS = (
    ".github",
    "docs",
    "examples",
    "exp",
    "requirements",
    "schemas",
    "scripts",
    "selfcheck",
    "tests",
)

# 反引号引用（无目录分隔符）允许核对的根文件清单。
KNOWN_ROOT_FILES = (
    "AGENTS.md",
    "CITATION.cff",
    "CODEOWNERS",
    "CONTRIBUTING.md",
    "Dockerfile",
    "LICENSE",
    "Makefile",
    "SECURITY.md",
    "codemeta.json",
    "corpus.txt",
    "experiment.py",
    "preregistration.example.json",
    "pyproject.toml",
    "requirements-ci.txt",
    "requirements-lock-gpu.txt",
    "requirements-lock.txt",
)

LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
CODE_SPAN_PATTERN = re.compile(r"`([^`\n]+)`")
FENCE_PATTERN = re.compile(r"^(`{3,}|~{3,})")
URL_PREFIXES = ("http://", "https://", "mailto:", "ftp://")
# 反引号路径引用必须带已知扩展名（根文件清单除外），模块名/触发文件
# 这类无扩展名 token 不按文件路径核对。
KNOWN_EXTENSIONS = (
    ".cff",
    ".cfg",
    ".in",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
)


def read_text(path: Path) -> str:
    with path.open(encoding="utf-8") as fh:
        return fh.read()


def active_lines(text: str) -> list[str]:
    """返回参与核对的行（剥离围栏代码块内的行）。"""
    active: list[str] = []
    fence_marker: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        fence_match = FENCE_PATTERN.match(stripped)
        if fence_match:
            marker = fence_match.group(1)[:3]
            if fence_marker is None:
                fence_marker = marker
            elif marker == fence_marker:
                fence_marker = None
            continue
        if fence_marker is None:
            active.append(line)
    return active


def fence_structure_errors(doc: Path) -> list[str]:
    """检查 Markdown 围栏代码块是否成对闭合；返回错误消息列表。

    与 ``active_lines`` 使用同一套围栏判定（首三个 ``` / ~~~ 字符），
    保证「本门实际跳过的内容」与「结构检查认为的代码块」不会分叉。
    """
    try:
        text = read_text(doc)
    except OSError as exc:
        return [f"{doc}: 读取失败: {exc}"]
    open_line: int | None = None
    open_marker: str | None = None
    for line_no, line in enumerate(text.splitlines(), start=1):
        fence_match = FENCE_PATTERN.match(line.strip())
        if not fence_match:
            continue
        marker = fence_match.group(1)[:3]
        if open_marker is None:
            open_marker = marker
            open_line = line_no
        elif marker == open_marker:
            open_marker = None
            open_line = None
    if open_marker is not None:
        return [f"{doc}: 第 {open_line} 行打开的代码围栏未闭合（检查是否漏写/多写围栏行）"]
    return []


def referenced_targets(text: str) -> list[tuple[str, str]]:
    """提取 (引用形式, 目标) 列表：form 为 link / code-span。"""
    targets: list[tuple[str, str]] = []
    for line in active_lines(text):
        targets.extend(("link", match.group(1)) for match in LINK_PATTERN.finditer(line))
        targets.extend(
            ("code-span", match.group(1).strip()) for match in CODE_SPAN_PATTERN.finditer(line)
        )
    return targets


def resolve_target(target: str, form: str, doc: Path, root: Path) -> Path | None:
    """解析引用目标；返回 None 表示该目标不属于文件引用核对范围。"""
    candidate = target.split("#", 1)[0].strip()
    if not candidate or candidate.startswith(URL_PREFIXES):
        return None
    if form == "link":
        # 相对链接一律先按所在文档目录解析；识别目录前缀的再回退仓库根。
        relative = doc.parent / candidate
        if relative.exists():
            return relative
        first = candidate.replace("\\", "/").split("/", 1)[0]
        if first in RECOGNIZED_DIRS:
            return root / candidate
        return relative
    # code-span：仅核对识别目录前缀与已知根文件，其余视为普通文本。
    normalized = candidate.replace("\\", "/")
    if any(ch in normalized for ch in "*?") or any(ch.isspace() for ch in normalized):
        # 通配符模式或命令行片段不是单一路径，不核对。
        return None
    first = normalized.split("/", 1)[0]
    result: Path | None = None
    if "/" in normalized and first in RECOGNIZED_DIRS:
        if normalized.endswith(KNOWN_EXTENSIONS):
            result = root / normalized
    elif "/" not in normalized and normalized in KNOWN_ROOT_FILES:
        result = root / normalized
    return result


def dangling_references(doc: Path, root: Path) -> list[str]:
    """返回单个文档的悬空引用消息列表，空列表表示通过。"""
    messages: list[str] = []
    try:
        text = read_text(doc)
    except OSError as exc:
        return [f"{doc}: 读取失败: {exc}"]
    for form, target in referenced_targets(text):
        resolved = resolve_target(target, form, doc, root)
        if resolved is None:
            continue
        if not resolved.exists():
            messages.append(f"{doc}: {form} 引用不存在的文件: {target}")
    return messages


def iter_doc_files(root: Path) -> list[Path]:
    """返回参与核对的文档清单（docs/ 全部 + 根目录非 README 的 *.md）。"""
    docs_dir = root / "docs"
    docs = sorted(docs_dir.rglob("*.md")) if docs_dir.is_dir() else []
    root_docs = sorted(p for p in root.glob("*.md") if not p.name.startswith("README"))
    return docs + root_docs


def main(argv: list[str] | None = None) -> int:
    """执行文档引用核对，返回进程退出码。"""
    parser = argparse.ArgumentParser(description="检查 Markdown 文档中的文件引用是否存在")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（默认脚本上级目录）")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"错误: 根目录不存在: {root}", file=sys.stderr)
        return 2

    doc_files = iter_doc_files(root)
    if not doc_files:
        print("错误: 未发现待核对的 Markdown 文档", file=sys.stderr)
        return 2

    all_errors: list[str] = []
    for doc in doc_files:
        all_errors.extend(fence_structure_errors(doc))
        all_errors.extend(dangling_references(doc, root))

    if all_errors:
        print(f"文档引用/结构核对失败（{len(all_errors)} 处问题）：", file=sys.stderr)
        for message in all_errors:
            print(f"  - {message}", file=sys.stderr)
        return 1

    print(f"文档引用核对通过（{len(doc_files)} 个文档，引用均存在且围栏闭合）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
