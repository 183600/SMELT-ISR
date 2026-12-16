# ADR-001: `exp/` 源码拆分为 exec 组合架构

## 状态

已采纳

## 背景

`exp/` 目录包含 70 多个 `part_*.py` 文件，每个文件实现一个功能片段（配置、模型层、数据管线、路由、训练、统计、预注册、研究账本等）。最初的设计将这些片段通过 `exp/__init__.py` 的 `exec(compile(...))` 合并进同一个模块命名空间，使得跨 part 的名字可以直接引用，无需显式 import。

## 决策

保留 exec 组合架构作为 `exp/` 的现状，**不在拆分文件中追加新代码**。新代码应写入：
- `exp/analysis/`、`exp/mainflow/`、`exp/analysisflow/`（手写子模块）
- `scripts/`（工具脚本）
- `tests/`（测试）
- 根目录新手写模块（如需要公共 API）

## 理由

1. **历史原因**：部分代码依赖 `global` 语句回写共享状态，跨 part 名字解析依赖合并后的命名空间，拆成独立模块会引入大量 import 重构工作，且无渐进式收益。
2. **静态检查已关闭**：`pyproject.toml` 的 `[tool.ruff.lint.per-file-ignores]` 与 `[tool.mypy] exclude` 已对拆分文件关闭所有静态检查，语义由 `py_compile` + 全量 unittest + `--self-test` 运行时门兜底。
3. **科研优先**：项目核心目标是可复现性研究，而非库级 API 设计。exec 架构在实验代码中的可维护性问题，不应以牺牲研究功能为代价进行重构。

## 后果

### 正面
- 现有 70+ 个 part 文件可继续独立维护，运行时行为不变。
- 静态检查误报（F821/F405/F401 等）被消除，CI 信号更干净。

### 负面 / 风险
- 新开发者难以理解跨 part 的名字解析规则，需阅读 `exp/__init__.py`、`exp/_manifest.py`、`exp/_runner.py`。
- 静态分析工具（IDE、mypy、ruff）无法在单文件视野内解析拆分文件中的名字，导致跳转、补全、重构受限。
- 拆分文件中若引入语法错误，仅在导入期通过 `py_compile` / unittest 捕获，无提前静态反馈。

## 缓解措施

- `docs/architecture/index.md` 已记录架构边界与新代码书写位置。
- `pyproject.toml` 的注释已明确：“新代码请写到这些文件之外（或 tests/），不要往拆分文件里追加。”
- CI 运行时门（`py_compile` + 全量 unittest + `--self-test`）在每次 push 时执行，拦截拆分文件的语法与运行时错误。

## 相关记录

- `exp/__init__.py`：exec 组合入口，合并 `CORE_PARTS` 与 `ALIASED_PARTS`。
- `exp/_manifest.py`：维护 `CORE_PARTS` / `ALIASED_PARTS` / `MAIN_PARTS` / `PA_PARTS` 清单。
- `exp/_runner.py`：`_IsolatedNamespace` 与 `run_isolated()`，提供隔离命名空间执行。
- `docs/architecture/index.md`：架构索引与手写代码边界说明。
- `pyproject.toml`：`[tool.ruff.lint.per-file-ignores]` 与 `[tool.mypy] exclude` 对拆分文件的静态检查关闭配置。

## 后续可能的重构方向（未采纳，留待未来评估）

若项目转向库级发布，可考虑将 `exp/part_*.py` 逐步重构为独立模块，通过显式 import 与 `__all__` 组织公共 API，并在 `pyproject.toml` 中重新开启静态检查。重构前应先建立完整的回归测试基线，确保数值行为逐位不变。
