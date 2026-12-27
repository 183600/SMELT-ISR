# 贡献指南

感谢你对 SMELT-ISR 的贡献。本项目是面向稀疏 MoE 路由机制研究的科研代码库，**可复现性优先于功能新增**。所有贡献必须通过本指南定义的质量门。

## 1. 贡献前必读

- 阅读 [`README.md`](README.md) 的快速开始与实验设计章节。
- 阅读 [`docs/experiment_protocol.md`](docs/experiment_protocol.md) —— 确证实验的冻结 → 预注册 → 运行 → 归档协议。
- 阅读 [`docs/cli_reference.md`](docs/cli_reference.md) —— 全部 CLI 参数与受控变量约定。
- 确认你不打算修改 `.github/` 下的任何文件（CI 配置由维护者单独评审，不可在 PR 中变动）。
- 确认你不打算删除或移动任何 `README*.md`（含中英文版本），它们是项目说明文档。

## 2. 提交流程

1. Fork 仓库，从 `main` 分出特性分支（命名：`feat/<主题>` 或 `fix/<主题>`）。
2. 在特性分支上开发，所有新代码写入拆分文件（`exp/part_*.py` 等）之外的手写文件，或 `tests/`、`scripts/`、`docs/`。
3. 本地运行全部质量门：

   ```bash
   pip install -e ".[dev]"
   pre-commit run --all-files
   make check
   ```

4. 提交时遵循 [约定式提交](https://www.conventionalcommits.org/)（如 `feat: ...`、`fix: ...`、`docs: ...`）。
5. 发起 PR，描述变更对可复现性的影响（是否改动 `Config`、`mode_cost_profile`、统计口径、预注册 schema 等）。
6. PR 必须通过维护者 Code Review 与 `make check` 全部通过后才能合并。

**不接受**：以命令行参数覆盖预注册字段的变更；改动 `.github/` 工作流的 PR；删除或移动 `README*.md` 的 PR。

## 3. 代码规范

- Python 3.10+，遵循 `pyproject.toml` 中的 ruff 配置（line-length 100）。
- 新代码加类型注解（mypy `disallow_untyped_defs` 目前为 false，但新代码应主动标注）。
- 所有中文字符串/文档可使用全角标点，ruff `RUF001/002/003` 已在项目范围内忽略。
- 不要向 `exp/part_*.py`、`exp/mainflow/*.py`、`exp/analysisflow/*.py`、`selfcheck/checks_*.py` 追加新代码；这些是机械拆分文件，静态检查已关闭，语义由运行时门兜底。
- 测试文件位于 `tests/`，遵循现有 `_core_*Tests.py` 约定。

## 4. 可复现性义务

任何改动以下内容的 PR，必须同步更新相关可复现性产物：

| 改动范围 | 必须同步更新 |
|---|---|
| `exp/part_000_config.py` Config 字段 | `config_defaults.md`、预注册 schema、默认值文档 |
| `exp/part_0xx_*.py` 训练/评估逻辑 | `docs/cli_reference.md`、测试用例、self-test |
| `schemas/*.json` | `preregestation.example.json`、验证脚本 |
| 依赖版本 | `requirements-lock.txt`（`make freeze` 重新生成）、`requirements-lock-gpu.txt`（`make freeze-gpu` 重新生成）、Dockerfile |
| CLI 参数 | `docs/cli_reference.md`、`README.md`（如涉及用户可见行为） |

## 5. 审查清单

审核 PR 时请确认：

- [ ] `pre-commit run --all-files` 无错误
- [ ] `make check`（lint + typecheck + test-cov ≥80% + self-test）全部通过
- [ ] 新增公共 API 有类型注解与 docstring
- [ ] 新增 CLI 参数已同步到 `docs/cli_reference.md`
- [ ] 涉及可复復性核心路径的改动有对应测试用例
- [ ] 未修改 `.github/` 下任何文件
- [ ] 未删除或移动任何 `README*.md`

## 6. 社区规范

- 使用中文或英文提问/讨论均可，保持尊重。
- 安全漏洞请参阅 [`SECURITY.md`](SECURITY.md)，不要在公开 Issue 中披露。
- 引用本项目请使用 [`CITATION.cff`](CITATION.cff) 或 [`codemeta.json`](codemeta.json)。
